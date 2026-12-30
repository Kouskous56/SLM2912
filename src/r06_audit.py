import argparse, gc, hashlib, json, os, time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

PROJS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
SEQ = 256
AUDIT_BLOCKS = [0, 2, 3, 21, 23]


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


def hvp_block(model, batch, Ws, v_list):
    out = model(input_ids=batch, labels=batch, use_cache=False)
    g = torch.autograd.grad(out.loss, Ws, create_graph=True, retain_graph=True)
    gv = sum((gi.reshape(-1).float() * v.to(device=gi.device, dtype=torch.float32)).sum() for gi, v in zip(g, v_list))
    hv = torch.autograd.grad(gv, Ws, retain_graph=False)
    return [h.detach().float().reshape(-1).cpu() for h in hv], [gi.detach().float().reshape(-1).cpu() for gi in g]


def flat(Ws):
    return sum(w.numel() for w in Ws)


def lanczos(hvp_flat_fn, n, iters=30, seed=0, device="cuda"):
    # hvp_flat_fn(v_flat_cpu_float) -> Hv cpu float ; implement with full reorthogonalization in cpu float32 vectors but HVP on gpu via closure
    g = torch.Generator().manual_seed(seed)
    q = torch.randn(n, generator=g)
    q = q / q.norm()
    Q = []
    alphas, betas = [], []
    q_prev = torch.zeros(n)
    beta_prev = 0.0
    for j in range(iters):
        Q.append(q.clone())
        w = hvp_flat_fn(q.to(device))
        alpha = float((q * w.cpu()).sum())
        alphas.append(alpha)
        w = w.cpu() - alpha * q - beta_prev * q_prev
        # full reorthogonalization
        for qq in Q:
            w = w - float((qq * w).sum()) * qq
        beta = float(w.norm())
        if beta < 1e-10 or j == iters - 1:
            break
        betas.append(beta)
        q_prev = q
        q = w / beta
        beta_prev = beta
    m = len(alphas)
    T = torch.diag(torch.tensor(alphas))
    if m > 1:
        off = torch.tensor(betas[:m - 1])
        T = T + torch.diag(off, 1) + torch.diag(off, -1)
    eigs = torch.linalg.eigvalsh(T)
    return {"lambda_min_est": float(eigs[0]), "lambda_max_est": float(eigs[-1]), "lanczos_dim": m}


def hutchinson(model, batch, Ws, n_probes, seed):
    gen = torch.Generator(device=batch.device).manual_seed(seed)
    dots = []
    for _ in range(n_probes):
        vs = [torch.randint(0, 2, (w.numel(),), generator=gen, device=batch.device, dtype=torch.float32) * 2 - 1 for w in Ws]
        hv, _ = hvp_block(model, batch, Ws, vs)
        dots.append(float(sum(float((v.cpu() * h).sum()) for v, h in zip(vs, hv))))
        del vs, hv
    dt = torch.tensor(dots)
    return float(dt.mean()), float(dt.std(unbiased=False) / len(dots) ** 0.5)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    device = args.device
    t0 = time.time()
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    torch.backends.cuda.enable_flash_sdp(False); torch.backends.cuda.enable_mem_efficient_sdp(False); torch.backends.cuda.enable_math_sdp(True)

    from huggingface_hub import HfApi
    ds_rev = HfApi().dataset_info("Salesforce/wikitext").sha
    print("dataset revision:", ds_rev, flush=True)

    tok = AutoTokenizer.from_pretrained(args.model_path, local_files_only=True, use_fast=True)
    calib, chash = get_chunks(tok, "validation", 0, 8, ds_rev)
    evalc, ehash = get_chunks(tok, "test", 0, 32, ds_rev)
    holdout, hhash = get_chunks(tok, "test", 32, 64, ds_rev)

    out = {"status": "OK", "protocol": "spec/R06_PROTOCOL_FROZEN.md",
           "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
           "dataset_revision_pinned": ds_rev, "hashes": {"calib": chash, "eval32": ehash, "holdout64": hhash}}

    # ============ BF16 phase ============
    model = AutoModelForCausalLM.from_pretrained(args.model_path, local_files_only=True, dtype=torch.bfloat16, attn_implementation="eager").to(device)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    torch.cuda.reset_peak_memory_stats()
    base_eval = eval_nll(model, evalc, device)
    base_hold = eval_nll(model, holdout, device)
    out["base_eval32"] = base_eval; out["base_holdout32_64"] = base_hold
    print(f"base_eval={base_eval:.4f} base_holdout={base_hold:.4f}", flush=True)

    # --- R06-E uniform completion {4,6,8} on eval32 ---
    uniforms = {}
    with torch.no_grad():
        for bits in (4, 6, 8):
            origs = {}
            for li in range(24):
                for pn, m in block_modules(model, li).items():
                    origs[(li, pn)] = m.weight.data.clone()
                    m.weight.data.copy_(quantize_weight(origs[(li, pn)], bits))
            uniforms[f"uniform{bits}"] = float(eval_nll(model, evalc, device) - base_eval)
            for (li, pn), o in origs.items():
                block_modules(model, li)[pn].weight.data.copy_(o)
            print(f"uniform{bits} eval32 = {uniforms[f'uniform{bits}']:+.4f}", flush=True)
    out["R06E_uniform_eval32"] = uniforms

    # --- R06-G fresh holdout ΔNLL INT4 per block ---
    hold_dnll = {}
    with torch.no_grad():
        for li in range(24):
            mods = block_modules(model, li)
            origs = {pn: m.weight.data.clone() for pn, m in mods.items()}
            for pn, m in mods.items():
                m.weight.data.copy_(quantize_weight(origs[pn], 4))
            hold_dnll[li] = float(eval_nll(model, holdout, device) - base_hold)
            for pn, m in mods.items():
                m.weight.data.copy_(origs[pn])
    out["R06G_holdout_dNLL_b4"] = hold_dnll
    print("holdout dnll:", {k: round(v, 4) for k, v in hold_dnll.items()}, flush=True)

    # --- R06-D diagonal Fisher (per-chunk grads, 8 calib chunks) ---
    dW4 = {}
    for li in range(24):
        for pn, m in block_modules(model, li).items():
            dW4[(li, pn)] = (quantize_weight(m.weight.data, 4).float() - m.weight.data.float()).cpu()
    diag_fisher = {li: 0.0 for li in range(24)}
    bw = [(li, pn, m.weight) for li in range(24) for pn, m in block_modules(model, li).items()]
    for _, _, p in bw:
        p.requires_grad_(True)
    plist = [p for _, _, p in bw]
    for ci in range(8):
        batch = calib[ci:ci+1].to(device)
        o = model(input_ids=batch, labels=batch, use_cache=False)
        grads = torch.autograd.grad(o.loss, plist, retain_graph=False)
        for (li, pn, _), g in zip(bw, grads):
            gt = g.detach().float().cpu()
            diag_fisher[li] += float(((dW4[(li, pn)] ** 2) * (gt ** 2)).sum())
        del o, grads
    for li in range(24):
        diag_fisher[li] /= 8
    for _, _, p in bw:
        p.requires_grad_(False)
    out["R06D_diag_fisher_b4"] = diag_fisher
    print("R06D done", flush=True)
    del dW4
    gc.collect(); torch.cuda.empty_cache()

    # --- R06-A Hessian with larger calib batch: probe batch8 memory on block0, fallback batch4 ---
    calib2 = calib[:2].to(device)
    calib4 = calib[:4].to(device)
    calib8 = calib.to(device)
    def try_hvp(batch, Ws, v):
        hv, _ = hvp_block(model, batch, Ws, v)
        return hv
    chosen_batch, chosen_name = calib4, "batch4_1024tok"
    # memory probe: one HVP with batch8
    try:
        mods0 = block_modules(model, 0)
        Ws0 = [m.weight for m in mods0.values()]
        for w in Ws0:
            w.requires_grad_(True)
        vs0 = [torch.ones(w.numel(), device=device) for w in Ws0]
        _ = try_hvp(calib8, Ws0, vs0)
        for w in Ws0:
            w.requires_grad_(False)
        peak8 = torch.cuda.max_memory_allocated()
        print(f"batch8 HVP probe OK peak={peak8/1048576:.0f}MB", flush=True)
        if peak8 < 5_500_000_000:
            chosen_batch, chosen_name = calib8, "batch8_2048tok"
        del vs0
    except RuntimeError as e:
        print(f"batch8 HVP probe failed ({str(e)[:120]}); using batch4", flush=True)
        for w in Ws0:
            w.requires_grad_(False)
    gc.collect(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    out["R06A_hessian_batch"] = chosen_name
    print("R06A batch =", chosen_name, flush=True)

    hess_big = {}
    for li in range(24):
        mods = block_modules(model, li)
        Ws = [m.weight for m in mods.values()]
        for w in Ws:
            w.requires_grad_(True)
        trace, sem = hutchinson(model, chosen_batch, Ws, 25, seed=31000 + li)
        vlist = [(quantize_weight(w.data, 4).float() - w.data.float()).reshape(-1).cpu() for w in Ws]
        hv, gflat = hvp_block(model, chosen_batch, Ws, vlist)
        dirv = float(sum(float((v * h).sum()) for v, h in zip(vlist, hv)))
        gd = float(sum(float((v * g).sum()) for v, g in zip(vlist, gflat)))
        n = flat(Ws)
        s0 = float(sum(float((v * v).sum()) for v in vlist))
        hess_big[li] = {"trace_raw": trace, "trace_sem": sem, "S6_b4": dirv, "S7_b4": gd + 0.5 * dirv,
                        "absgrad_b4": abs(gd), "S5_b4": (trace / n) * s0, "S0_b4": s0}
        for w in Ws:
            w.requires_grad_(False)
        print(f"R06A block{li} trace={trace:.4g}±{sem:.3g} S6={dirv:.4g}", flush=True)
        gc.collect(); torch.cuda.empty_cache()
        del vlist, hv, gflat
    out["R06A_hessian_bigbatch"] = hess_big

    # --- R06-C Lanczos (bf16, calib2) on audit blocks ---
    lanc = {}
    for li in AUDIT_BLOCKS:
        mods = block_modules(model, li)
        Ws = [m.weight for m in mods.values()]
        for w in Ws:
            w.requires_grad_(True)
        v_shapes = [w.shape for w in Ws]
        def hvp_flat(vflat_cpu):
            vlist, off = [], 0
            for sh in v_shapes:
                num = int(torch.tensor(sh).prod())
                vlist.append(vflat_cpu[off:off+num].clone()); off += num
            hv, _ = hvp_block(model, calib2, Ws, vlist)
            return torch.cat(hv)
        res = lanczos(hvp_flat, flat(Ws), iters=30, seed=42)
        lanc[f"block{li}"] = res
        for w in Ws:
            w.requires_grad_(False)
        print(f"Lanczos block{li}: {res}", flush=True)
        gc.collect(); torch.cuda.empty_cache()
    out["R06C_lanczos_bf16_calib2"] = lanc
    out["bf16_phase_peak_bytes"] = torch.cuda.max_memory_allocated()

    # free bf16 model before fp32
    del model
    gc.collect(); torch.cuda.empty_cache()

    # ============ FP32 phase (R06-B) ============
    model32 = AutoModelForCausalLM.from_pretrained(args.model_path, local_files_only=True, dtype=torch.float32, attn_implementation="eager").to(device)
    model32.eval()
    for p in model32.parameters():
        p.requires_grad_(False)
    torch.cuda.reset_peak_memory_stats()
    calib2_32 = calib[:2].to(device)
    audit32 = {}
    for li in AUDIT_BLOCKS:
        mods = block_modules(model32, li)
        Ws = [m.weight for m in mods.values()]
        for w in Ws:
            w.requires_grad_(True)
        try:
            trace, sem = hutchinson(model32, calib2_32, Ws, 30, seed=555000 + li)
            audit32[f"block{li}"] = {"trace_fp32": trace, "sem": sem, "status": "OK"}
        except RuntimeError as e:
            audit32[f"block{li}"] = {"status": "ERROR", "error": str(e)[:400]}
        for w in Ws:
            w.requires_grad_(False)
        print(f"FP32 audit block{li}: {audit32[f'block{li}']}", flush=True)
        gc.collect(); torch.cuda.empty_cache()
    out["R06B_fp32_trace_audit"] = audit32
    out["fp32_peak_bytes"] = torch.cuda.max_memory_allocated()
    del model32
    gc.collect(); torch.cuda.empty_cache()

    out["wall_seconds"] = round(time.time() - t0, 1)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print("SAVED", os.path.abspath(args.out))


if __name__ == "__main__":
    main()
