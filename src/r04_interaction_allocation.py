import argparse, gc, hashlib, itertools, json, os, time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

PROJS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
SEQ, N_CALIB, N_EVAL = 256, 2, 8
TRACE_PROBES = 15
BITS_LIST = [4, 8, 16]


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


def get_chunks(tokenizer, split_name, n_chunks):
    from datasets import load_dataset
    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split=split_name)
    full = "\n".join(ds["text"])
    ids = tokenizer(full, add_special_tokens=False)["input_ids"]
    chunks = [ids[i:i + SEQ] for i in range(0, len(ids) - SEQ + 1, SEQ)][:n_chunks]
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
    mods = {}
    for pn in PROJS:
        mods[pn] = getattr(blk.self_attn, pn) if pn in ("q_proj", "k_proj", "v_proj", "o_proj") else getattr(blk.mlp, pn)
    return mods


def hvp_block(model, calib, device, Ws, v_list):
    batch = calib.to(device)
    out = model(input_ids=batch, labels=batch, use_cache=False)
    g = torch.autograd.grad(out.loss, Ws, create_graph=True, retain_graph=True)
    gv = sum((gi.reshape(-1).float() * v.to(device=device, dtype=torch.float32)).sum() for gi, v in zip(g, v_list))
    hv = torch.autograd.grad(gv, Ws, retain_graph=False)
    return [h.detach().float().reshape(-1).cpu() for h in hv], [gi.detach().float().reshape(-1).cpu() for gi in g]


def dp_allocate(costs, avg_bits):
    # costs: list of dict bit->cost, 24 blocks equal size. maximize bitsum<=avg*24 minimize sum cost
    N = len(costs); budget = int(avg_bits * N)
    INF = float("inf")
    # dp[i][b] after i blocks using b bit-units... bits are 4,8,16 -> scale by 4? use units of 1 bit, sum<=168 max fine
    dp = [INF] * (16 * N + 1); dp[0] = 0.0
    choice = []
    for i in range(N):
        ndp = [INF] * (16 * N + 1); ch = [None] * (16 * N + 1)
        for used in range(16 * N + 1):
            if dp[used] == INF:
                continue
            for b in costs[i]:
                nu = used + b
                if nu > budget:
                    continue
                val = dp[used] + costs[i][b]
                if val < ndp[nu]:
                    ndp[nu] = val; ch[nu] = (used, b)
        dp = ndp; choice.append(ch)
    best_used = min(range(budget + 1), key=lambda u: dp[u])
    alloc = [0] * N; used = best_used
    for i in range(N - 1, -1, -1):
        prev, b = choice[i][used]
        alloc[i] = b; used = prev
    return alloc, dp[best_used]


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

    tok = AutoTokenizer.from_pretrained(args.model_path, local_files_only=True, use_fast=True)
    calib, chash = get_chunks(tok, "validation", N_CALIB)
    evalc, ehash = get_chunks(tok, "test", N_EVAL)
    try:
        from huggingface_hub import HfApi
        ds_rev = HfApi().dataset_info("Salesforce/wikitext").sha
    except Exception as e:
        ds_rev = f"unknown ({e})"

    model = AutoModelForCausalLM.from_pretrained(args.model_path, local_files_only=True, dtype=dtype, attn_implementation="eager").to(device)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    torch.cuda.reset_peak_memory_stats()
    base_eval = eval_nll(model, evalc, device)
    base_calib = eval_nll(model, calib, device)
    print(f"base_eval={base_eval:.4f} base_calib={base_calib:.4f}", flush=True)

    # ---------- Part A1: per-proj and per-block dNLL eval INT4 ----------
    proj_dnll = {}
    with torch.no_grad():
        for li in range(24):
            mods = block_modules(model, li)
            s = 0.0
            for pn, mod in mods.items():
                orig = mod.weight.data.clone()
                mod.weight.data.copy_(quantize_weight(orig, 4))
                d = eval_nll(model, evalc, device) - base_eval
                proj_dnll[f"L{li}.{pn}"] = float(d); s += d
                mod.weight.data.copy_(orig); del orig
            proj_dnll[f"L{li}.SUMPROJ"] = float(s)
            print(f"A1 layer {li} sumproj={s:+.4f}", flush=True)

    block_dnll4 = []
    with torch.no_grad():
        for li in range(24):
            mods = block_modules(model, li)
            origs = {pn: m.weight.data.clone() for pn, m in mods.items()}
            for pn, m in mods.items():
                m.weight.data.copy_(quantize_weight(origs[pn], 4))
            block_dnll4.append(float(eval_nll(model, evalc, device) - base_eval))
            for pn, m in mods.items():
                m.weight.data.copy_(origs[pn])
    interaction_block = [block_dnll4[li] - proj_dnll[f"L{li}.SUMPROJ"] for li in range(24)]
    print("A1 block dnll:", [round(x, 4) for x in block_dnll4], flush=True)
    print("A1 interaction (block-sumproj):", [round(x, 4) for x in interaction_block], flush=True)

    # ---------- Part A2: adjacent pairs ----------
    pair_excess = []
    with torch.no_grad():
        for li in range(23):
            origs = {}
            for lj in (li, li + 1):
                for pn, m in block_modules(model, lj).items():
                    origs[(lj, pn)] = m.weight.data.clone()
                    m.weight.data.copy_(quantize_weight(origs[(lj, pn)], 4))
            d = eval_nll(model, evalc, device) - base_eval
            for (lj, pn), o in origs.items():
                block_modules(model, lj)[pn].weight.data.copy_(o)
            pair_excess.append(float(d - block_dnll4[li] - block_dnll4[li + 1]))
    print("A2 pair excess:", [round(x, 4) for x in pair_excess], flush=True)

    # ---------- Part B: per-block sensitivities ----------
    blocks = []
    for li in range(24):
        mods = block_modules(model, li)
        rec = {"layer": li, "n_params": int(sum(m.weight.numel() for m in mods.values()))}
        # S0/S1/S2 per bit via per-layer activation hooks
        dWs = {}
        for bits in BITS_LIST:
            dWs[bits] = {pn: (quantize_weight(m.weight.data, bits).float() - m.weight.data.float()).cpu() for pn, m in mods.items()}
            rec[f"S0_b{bits}"] = float(sum(float((d * d).sum()) for d in dWs[bits].values()))
        # hooks: accumulate S1/S2 directly
        acc = {bits: {"S1": 0.0, "S2": 0.0} for bits in BITS_LIST}
        handles = []
        def make_hook(pn):
            def hook(module, inp, out):
                x = inp[0].detach().float().reshape(-1, inp[0].shape[-1])
                diag = (x * x).mean(dim=0).cpu()
                Cx = (x.T @ x).cpu() / x.shape[0]
                for bits in BITS_LIST:
                    dW = dWs[bits][pn]
                    acc[bits]["S1"] += float(((dW * dW).sum(dim=0) * diag).sum())
                    acc[bits]["S2"] += float(torch.trace(dW @ Cx @ dW.T))
            return hook
        for pn, m in mods.items():
            handles.append(m.register_forward_hook(make_hook(pn)))
        with torch.no_grad():
            _ = model(input_ids=calib.to(device), labels=calib.to(device), use_cache=False)
        for h in handles:
            h.remove()
        for bits in BITS_LIST:
            rec[f"S1_b{bits}"] = acc[bits]["S1"]; rec[f"S2_b{bits}"] = acc[bits]["S2"]
        del dWs
        # S3 calib dNLL per bit
        with torch.no_grad():
            for bits in BITS_LIST:
                origs = {pn: m.weight.data.clone() for pn, m in mods.items()}
                for pn, m in mods.items():
                    m.weight.data.copy_(quantize_weight(origs[pn], bits))
                rec[f"S3_b{bits}"] = float(eval_nll(model, calib, device) - base_calib)
                for pn, m in mods.items():
                    m.weight.data.copy_(origs[pn])
        # Hessian: trace (15 probes) + directional per bit
        Ws = [m.weight for m in mods.values()]
        for w in Ws:
            w.requires_grad_(True)
        n = rec["n_params"]
        gen = torch.Generator(device=device).manual_seed(5000 + li)
        dots = []
        for _ in range(TRACE_PROBES):
            vs = [torch.randint(0, 2, (w.numel(),), generator=gen, device=device, dtype=torch.float32) * 2 - 1 for w in Ws]
            hv, _ = hvp_block(model, calib, device, Ws, vs)
            dots.append(float(sum(float((v.cpu() * h).sum()) for v, h in zip(vs, hv))))
        trace = sum(dots) / len(dots)
        rec["trace_raw"] = float(trace)
        rec["trace_sem"] = float(torch.tensor(dots).std(unbiased=False).item() / len(dots) ** 0.5)
        for bits in BITS_LIST:
            vlist = [(quantize_weight(w.data, bits).float() - w.data.float()).reshape(-1).clone() for w in Ws]
            hv, gflat = hvp_block(model, calib, device, Ws, vlist)
            dirv = float(sum(float((v.cpu() * h).sum()) for v, h in zip(vlist, hv)))
            gd = float(sum(float((v.cpu() * g).sum()) for v, g in zip(vlist, gflat)))
            rec[f"S6_b{bits}"] = dirv
            rec[f"absgrad_b{bits}"] = abs(gd)
            rec[f"S5_b{bits}"] = (trace / n) * rec[f"S0_b{bits}"]
            del vlist, hv, gflat
        for w in Ws:
            w.requires_grad_(False)
        blocks.append(rec)
        print(f"B block {li} trace={trace:.4g}±{rec['trace_sem']:.3g} S3b4={rec['S3_b4']:+.4f} S6b4={rec['S6_b4']:.4g}", flush=True)
        gc.collect(); torch.cuda.empty_cache()

    # ---------- Part C: allocation ----------
    est_keys = {f"S0": "S0", "S1": "S1", "S2": "S2", "S3": "S3", "S5": "S5", "S6": "S6", "absgrad": "absgrad"}
    allocations = {}
    for avg in (5, 6, 7):
        allocations[f"avg{avg}"] = {}
        for ename in est_keys:
            costs = [{b: blk[f"{ename}_b{b}"] for b in BITS_LIST} for blk in blocks]
            alloc, pred = dp_allocate(costs, avg)
            with torch.no_grad():
                origs = {}
                for li in range(24):
                    for pn, m in block_modules(model, li).items():
                        origs[(li, pn)] = m.weight.data.clone()
                        m.weight.data.copy_(quantize_weight(origs[(li, pn)], alloc[li]))
                realized = float(eval_nll(model, evalc, device) - base_eval)
                for (li, pn), o in origs.items():
                    block_modules(model, li)[pn].weight.data.copy_(o)
            allocations[f"avg{avg}"][ename] = {"alloc_bits": alloc, "pred_cost": float(pred), "realized_dNLL_eval": realized}
            print(f"C avg{avg} {ename}: realized={realized:+.4f} alloc={alloc}", flush=True)
    # uniform references
    refs = {}
    for bits in (4, 6, 8):
        with torch.no_grad():
            origs = {}
            for li in range(24):
                for pn, m in block_modules(model, li).items():
                    origs[(li, pn)] = m.weight.data.clone()
                    m.weight.data.copy_(quantize_weight(origs[(li, pn)], bits))
            refs[f"uniform{bits}"] = float(eval_nll(model, evalc, device) - base_eval)
            for (li, pn), o in origs.items():
                block_modules(model, li)[pn].weight.data.copy_(o)
    print("refs:", refs, flush=True)

    out = {
        "status": "OK", "protocol": "spec/R04_PROTOCOL_FROZEN.md",
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "dataset": {"revision": ds_rev, "calib_sha256": chash, "eval_sha256": ehash},
        "base_eval_nll": base_eval, "base_calib_nll": base_calib,
        "A1_proj_dNLL_eval_int4": proj_dnll,
        "A1_block_dNLL_eval_int4": block_dnll4,
        "A1_interaction_block_minus_sumproj": interaction_block,
        "A2_adjacent_pair_excess": pair_excess,
        "B_blocks": blocks,
        "C_allocations": allocations,
        "C_uniform_refs": refs,
        "peak_vram_bytes": torch.cuda.max_memory_allocated(),
        "wall_seconds": round(time.time() - t0, 1),
    }
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print("SAVED", os.path.abspath(args.out))


if __name__ == "__main__":
    main()
