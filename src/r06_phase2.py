import argparse, gc, hashlib, json, os, random, time
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

PROJS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
SEQ = 256
BITS_GRID = [4, 5, 6, 7, 8]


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


def get_chunks(tokenizer, split_name, lo, hi, revision):
    from datasets import load_dataset
    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split=split_name, revision=revision)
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


def dp_alloc(costs, avg_bits):
    # costs[i] dict bit->cost ; budget sum bits <= avg*24
    N = len(costs); budget = int(avg_bits * N)
    INF = float("inf")
    maxb = max(max(c.keys()) for c in costs) * N
    dp = [INF] * (maxb + 1); dp[0] = 0.0
    choices = []
    for i in range(N):
        ndp = [INF] * (maxb + 1); ch = [None] * (maxb + 1)
        for used in range(maxb + 1):
            if dp[used] == INF:
                continue
            for b, cst in costs[i].items():
                nu = used + b
                if nu > budget:
                    continue
                v = dp[used] + cst
                if v < ndp[nu]:
                    ndp[nu] = v; ch[nu] = (used, b)
        dp = ndp; choices.append(ch)
    best_used = min(range(budget + 1), key=lambda u: dp[u])
    alloc = [0] * N; used = best_used
    for i in range(N - 1, -1, -1):
        prev, b = choices[i][used]
        alloc[i] = b; used = prev
    return alloc, float(dp[best_used])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--dtype", default="bfloat16")
    args = ap.parse_args()
    device, dtype = args.device, getattr(torch, args.dtype)
    t0 = time.time()
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    torch.backends.cuda.enable_flash_sdp(False); torch.backends.cuda.enable_mem_efficient_sdp(False); torch.backends.cuda.enable_math_sdp(True)

    from huggingface_hub import HfApi
    ds_rev = HfApi().dataset_info("Salesforce/wikitext").sha
    tok = AutoTokenizer.from_pretrained(args.model_path, local_files_only=True, use_fast=True)
    calib, chash = get_chunks(tok, "validation", 0, 8, ds_rev)
    evalc, ehash = get_chunks(tok, "test", 0, 32, ds_rev)

    model = AutoModelForCausalLM.from_pretrained(args.model_path, local_files_only=True, dtype=dtype, attn_implementation="eager").to(device)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    torch.cuda.reset_peak_memory_stats()
    base_eval = eval_nll(model, evalc, device)
    base_calib = eval_nll(model, calib, device)
    print(f"base_eval={base_eval:.4f} base_calib={base_calib:.4f} rev={ds_rev}", flush=True)

    # ---- S12 KL + S11 GGN per block/bit (calib, chunkwise fp32) ----
    kl_ggn = {}
    with torch.no_grad():
        for li in range(24):
            mods = block_modules(model, li)
            origs = {pn: m.weight.data.clone() for pn, m in mods.items()}
            rec = {}
            for bits in (4, 8):
                for pn, m in mods.items():
                    m.weight.data.copy_(quantize_weight(origs[pn], bits))
                kl_tot, ggn_tot, ntok = 0.0, 0.0, 0
                for ci in range(len(calib)):
                    batch = calib[ci:ci+1].to(device)
                    # perturbed logits (current model state) — need baseline too; compute baseline by restoring temporarily
                    zq = model(input_ids=batch, use_cache=False).logits.float()
                    for pn, m in mods.items():
                        m.weight.data.copy_(origs[pn])
                    zb = model(input_ids=batch, use_cache=False).logits.float()
                    for pn, m in mods.items():
                        m.weight.data.copy_(quantize_weight(origs[pn], bits))
                    # shift: predict next token; use positions 0..T-2 vs 1..T-1 consistently for both
                    zb_s = zb[:, :-1, :].reshape(-1, zb.shape[-1])
                    zq_s = zq[:, :-1, :].reshape(-1, zq.shape[-1])
                    logp = F.log_softmax(zb_s, dim=-1)
                    logq = F.log_softmax(zq_s, dim=-1)
                    p = logp.exp()
                    kl = (p * (logp - logq)).sum(dim=-1).sum()
                    v = (zq_s - zb_s)
                    # v^T (diag(p)-pp^T) v = sum p*v^2 - (sum p*v)^2
                    pv = (p * v).sum(dim=-1)
                    ggn = ((p * v * v).sum(dim=-1) - pv * pv).sum()
                    kl_tot += float(kl.item()); ggn_tot += float(ggn.item()); ntok += zb_s.shape[0]
                    del zq, zb, zb_s, zq_s, logp, logq, p, v, pv
                rec[f"S12_KL_b{bits}"] = kl_tot / ntok
                rec[f"S11_GGN_b{bits}"] = ggn_tot / ntok
                for pn, m in mods.items():
                    m.weight.data.copy_(origs[pn])
            kl_ggn[li] = rec
            print(f"KL/GGN block{li}: KL4={rec['S12_KL_b4']:.5f} GGN4={rec['S11_GGN_b4']:.5f} KL8={rec['S12_KL_b8']:.6f}", flush=True)
            gc.collect(); torch.cuda.empty_cache()
    del origs

    # ---- Distortion matrix D(i,b): eval + calib ΔNLL per block/bit grid ----
    D = {}
    with torch.no_grad():
        for li in range(24):
            mods = block_modules(model, li)
            origs = {pn: m.weight.data.clone() for pn, m in mods.items()}
            D[li] = {}
            for bits in BITS_GRID:
                for pn, m in mods.items():
                    m.weight.data.copy_(quantize_weight(origs[pn], bits))
                D[li][f"b{bits}"] = {
                    "dNLL_eval": float(eval_nll(model, evalc, device) - base_eval),
                    "dNLL_calib": float(eval_nll(model, calib, device) - base_calib),
                }
            for pn, m in mods.items():
                m.weight.data.copy_(origs[pn])
            print(f"D block{li} done eval4={D[li]['b4']['dNLL_eval']:+.4f} eval8={D[li]['b8']['dNLL_eval']:+.4f}", flush=True)

    # ---- Allocations ----
    def realized(alloc):
        with torch.no_grad():
            origs = {}
            for li in range(24):
                for pn, m in block_modules(model, li).items():
                    origs[(li, pn)] = m.weight.data.clone()
                    m.weight.data.copy_(quantize_weight(origs[(li, pn)], alloc[li]))
            r = float(eval_nll(model, evalc, device) - base_eval)
            for (li, pn), o in origs.items():
                block_modules(model, li)[pn].weight.data.copy_(o)
            return r

    allocs = {}
    for avg in (5, 6, 7):
        allocs[f"avg{avg}"] = {}
        # oracle (eval costs)
        costs_or = [{b: D[li][f"b{b}"]["dNLL_eval"] for b in BITS_GRID} for li in range(24)]
        a_or, p_or = dp_alloc(costs_or, avg)
        allocs[f"avg{avg}"]["oracle"] = {"alloc": a_or, "pred": p_or, "realized": realized(a_or)}
        # S3-calib costs
        costs_s3 = [{b: D[li][f"b{b}"]["dNLL_calib"] for b in BITS_GRID} for li in range(24)]
        a_s3, p_s3 = dp_alloc(costs_s3, avg)
        allocs[f"avg{avg}"]["mckp_s3calib"] = {"alloc": a_s3, "pred": p_s3, "realized": realized(a_s3)}
        # uniform
        allocs[f"avg{avg}"]["uniform"] = {"alloc": [avg] * 24, "realized": realized([avg] * 24)}
        # random controls (seeded)
        for s in range(3):
            rng = random.Random(6000 + avg * 100 + s)
            while True:
                a = [rng.choice(BITS_GRID) for _ in range(24)]
                if sum(a) <= avg * 24:
                    break
            allocs[f"avg{avg}"][f"random{s}"] = {"alloc": a, "realized": realized(a)}
        print(f"allocs avg{avg}: " + ", ".join(f"{k}={v['realized']:+.4f}" for k, v in allocs[f"avg{avg}"].items()), flush=True)

    out = {"status": "OK", "protocol": "spec/R06P2_PROTOCOL_FROZEN.md",
           "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
           "dataset_revision": ds_rev, "hashes": {"calib": chash, "eval32": ehash},
           "base_eval": base_eval, "base_calib": base_calib,
           "S12KL_S11GGN_per_block": kl_ggn,
           "D_matrix_block_bit": {str(k): v for k, v in D.items()},
           "allocations": allocs,
           "peak_vram_bytes": torch.cuda.max_memory_allocated(),
           "wall_seconds": round(time.time() - t0, 1)}
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print("SAVED", os.path.abspath(args.out))


if __name__ == "__main__":
    main()
