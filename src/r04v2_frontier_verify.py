import argparse, gc, hashlib, json, os, time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

PROJS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
SEQ = 256


def quantize_weight(W, bits, group=128):
    qmax = 2 ** (bits - 1) - 1
    out, inn = W.shape
    pad = (group - inn % group) % group
    Wp = torch.nn.functional.pad(W.float(), (0, pad)) if pad else W.float()
    g = Wp.view(out, -1, group)
    scale = g.abs().amax(dim=2) / qmax
    scale = torch.where(scale == 0, torch.ones_like(scale), scale)
    q = torch.clamp(torch.round(g / scale.unsqueeze(2)), -qmax - 1, qmax)
    return (q * scale.unsqueeze(2)).view(out, -1)[:, :inn].to(W.dtype)


def get_chunks(tokenizer, split_name, lo, hi):
    from datasets import load_dataset
    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split=split_name)
    full = "\n".join(ds["text"])
    ids = tokenizer(full, add_special_tokens=False)["input_ids"]
    chunks = [ids[i:i + SEQ] for i in range(0, len(ids) - SEQ + 1, SEQ)][lo:hi]
    return torch.tensor(chunks, dtype=torch.long), hashlib.sha256(full.encode()).hexdigest()


@torch.no_grad()
def eval_nll(model, chunks, device, bs=2):
    model.eval()
    tot, nt = 0.0, 0
    for i in range(0, len(chunks), bs):
        b = chunks[i:i + bs].to(device)
        out = model(input_ids=b, labels=b, use_cache=False)
        k = b.numel() - b.shape[0]
        tot += float(out.loss.item()) * k; nt += k
    return tot / nt


def block_modules(model, li):
    blk = model.model.layers[li]
    return {pn: (getattr(blk.self_attn, pn) if pn in ("q_proj", "k_proj", "v_proj", "o_proj") else getattr(blk.mlp, pn)) for pn in PROJS}


def hvp_block(model, batch, Ws, v_list):
    out = model(input_ids=batch, labels=batch, use_cache=False)
    g = torch.autograd.grad(out.loss, Ws, create_graph=True, retain_graph=True)
    gv = sum((gi.reshape(-1).float() * v.to(device=gi.device, dtype=torch.float32)).sum() for gi, v in zip(g, v_list))
    hv = torch.autograd.grad(gv, Ws, retain_graph=False)
    return [h.detach().float().reshape(-1).cpu() for h in hv]


def dp_allocate_48(costs4, costs8, avg_bits):
    # exactly k blocks at 8 bits, rest 4; k = (avg-4)/4*24
    N = len(costs4)
    k = int(round((avg_bits - 4) / 4 * N))
    INF = float("inf")
    # dp over count of 8-bit blocks
    dp = [INF] * (k + 1); dp[0] = 0.0
    choices = []
    for i in range(N):
        ndp = [INF] * (k + 1); ch = [None] * (k + 1)
        for used in range(k + 1):
            if dp[used] == INF:
                continue
            # assign 4
            if dp[used] + costs4[i] < ndp[used]:
                ndp[used] = dp[used] + costs4[i]; ch[used] = (used, 4)
            # assign 8
            if used + 1 <= k and dp[used] + costs8[i] < ndp[used + 1]:
                ndp[used + 1] = dp[used] + costs8[i]; ch[used + 1] = (used, 8)
        dp = ndp; choices.append(ch)
    alloc = [4] * N; used = k
    for i in range(N - 1, -1, -1):
        prev, b = choices[i][used]
        alloc[i] = b; used = prev
    return alloc, dp[k]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", required=True)
    ap.add_argument("--r03v2-raw", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--dtype", default="bfloat16")
    args = ap.parse_args()
    device, dtype = args.device, getattr(torch, args.dtype)
    t0 = time.time()
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    torch.backends.cuda.enable_flash_sdp(False); torch.backends.cuda.enable_mem_efficient_sdp(False); torch.backends.cuda.enable_math_sdp(True)

    tok = AutoTokenizer.from_pretrained(args.model_path, local_files_only=True, use_fast=True)
    calib, chash = get_chunks(tok, "validation", 0, 2)
    evalc, ehash = get_chunks(tok, "test", 0, 32)
    model = AutoModelForCausalLM.from_pretrained(args.model_path, local_files_only=True, dtype=dtype, attn_implementation="eager").to(device)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    torch.cuda.reset_peak_memory_stats()
    base_eval = eval_nll(model, evalc, device)
    print(f"base_eval32={base_eval:.4f}", flush=True)

    # ---- 1) trace sign verification, different seed, 100 probes ----
    calib2 = calib.to(device)
    verify = {}
    for li in [2, 3, 21, 23, 0]:
        mods = block_modules(model, li)
        Ws = [m.weight for m in mods.values()]
        for w in Ws:
            w.requires_grad_(True)
        gen = torch.Generator(device=device).manual_seed(777000 + li)  # different seed from R03v2 (9000+li)
        dots = []
        for _ in range(100):
            vs = [torch.randint(0, 2, (w.numel(),), generator=gen, device=device, dtype=torch.float32) * 2 - 1 for w in Ws]
            hv = hvp_block(model, calib2, Ws, vs)
            dots.append(float(sum(float((v.cpu() * h).sum()) for v, h in zip(vs, hv))))
            del vs, hv
        for w in Ws:
            w.requires_grad_(False)
        dt = torch.tensor(dots)
        verify[f"block{li}"] = {"trace_mean": float(dt.mean()), "sem": float(dt.std(unbiased=False) / len(dots) ** 0.5),
                                "frac_probes_negative": float((dt < 0).float().mean()), "n_probes": len(dots)}
        print(f"verify block{li}: trace={verify[f'block{li}']['trace_mean']:.1f} sem={verify[f'block{li}']['sem']:.1f} fracneg={verify[f'block{li}']['frac_probes_negative']:.2f}", flush=True)
        gc.collect(); torch.cuda.empty_cache()

    # ---- 2) uniform frontier bits 4..8 (eval32) ----
    uniforms = {}
    with torch.no_grad():
        for bits in (5, 7):
            origs = {}
            for li in range(24):
                for pn, m in block_modules(model, li).items():
                    origs[(li, pn)] = m.weight.data.clone()
                    m.weight.data.copy_(quantize_weight(origs[(li, pn)], bits))
            uniforms[f"uniform{bits}"] = float(eval_nll(model, evalc, device) - base_eval)
            for (li, pn), o in origs.items():
                block_modules(model, li)[pn].weight.data.copy_(o)
            print(f"uniform{bits}: {uniforms[f'uniform{bits}']:+.4f}", flush=True)

    # ---- 3) allocation v2 with bits {4,8} from R03v2 sensitivities ----
    r3 = json.load(open(args.r03v2_raw, encoding="utf-8"))
    blk = sorted(r3["blocks"], key=lambda b: b["layer"])
    estmap = {"S3": ("S3_b4", "S3_b8"), "S1": ("S1_b4", "S1_b8"), "S2": ("S2_b4", "S2_b8"),
              "S9fisher": ("S9_fisher_b4", "S9_fisher_b8"), "absgrad": ("absgrad_b4", "absgrad_b8"),
              "S5": ("S5_b4", "S5_b8"), "S6": ("S6_b4", "S6_b8")}
    allocs = {}
    for avg in (5, 6, 7):
        allocs[f"avg{avg}"] = {}
        for ename, (k4, k8) in estmap.items():
            c4 = [b[k4] for b in blk]; c8 = [b[k8] for b in blk]
            alloc, pred = dp_allocate_48(c4, c8, avg)
            with torch.no_grad():
                origs = {}
                for li in range(24):
                    for pn, m in block_modules(model, li).items():
                        origs[(li, pn)] = m.weight.data.clone()
                        m.weight.data.copy_(quantize_weight(origs[(li, pn)], alloc[li]))
                realized = float(eval_nll(model, evalc, device) - base_eval)
                for (li, pn), o in origs.items():
                    block_modules(model, li)[pn].weight.data.copy_(o)
            allocs[f"avg{avg}"][ename] = {"alloc_bits": alloc, "pred_cost": float(pred), "realized_dNLL_eval32": realized}
            print(f"alloc avg{avg} {ename}: realized={realized:+.4f}", flush=True)

    out = {"status": "OK", "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
           "base_eval_nll_32chunk": base_eval,
           "trace_sign_verification_seed777000_100probes": verify,
           "uniform_frontier_eval32": uniforms,
           "allocations_v2_bits48_eval32": allocs,
           "peak_vram_bytes": torch.cuda.max_memory_allocated(),
           "wall_seconds": round(time.time() - t0, 1)}
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print("SAVED", os.path.abspath(args.out))


if __name__ == "__main__":
    main()
