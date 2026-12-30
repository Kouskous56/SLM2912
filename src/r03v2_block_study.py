import argparse, gc, hashlib, json, os, time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

PROJS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
SEQ = 256
TRACE_PROBES = 50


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
    return [h.detach().float().reshape(-1).cpu() for h in hv], [gi.detach().float().reshape(-1).cpu() for gi in g]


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
    calib, chash = get_chunks(tok, "validation", 0, 8)
    devc, _ = get_chunks(tok, "validation", 8, 16)
    evalc, ehash = get_chunks(tok, "test", 0, 32)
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
    base_dev = eval_nll(model, devc, device)
    base_calib = eval_nll(model, calib, device)
    print(f"base_eval={base_eval:.4f} base_dev={base_dev:.4f} base_calib={base_calib:.4f}", flush=True)

    # ---- precompute ΔW4/ΔW8 per block (cpu float) ----
    dW_all = {4: {}, 8: {}}
    for li in range(24):
        for pn, m in block_modules(model, li).items():
            for bits in (4, 8):
                dW_all[bits][f"L{li}.{pn}"] = (quantize_weight(m.weight.data, bits).float() - m.weight.data.float()).cpu()

    # ---- activation S1/S2: single calib pass, hooks accumulate diag+Cx (cpu) ----
    act = {}  # name -> diag, Cx, count
    handles = []
    def make_hook(name):
        def hook(module, inp, out):
            x = inp[0].detach().float().reshape(-1, inp[0].shape[-1])
            s = act.setdefault(name, {"diag": torch.zeros(x.shape[1]), "Cx": torch.zeros(x.shape[1], x.shape[1]), "count": 0})
            s["diag"] += (x * x).sum(dim=0).cpu()
            s["Cx"] += (x.T @ x).cpu()
            s["count"] += x.shape[0]
        return hook
    for li in range(24):
        for pn, m in block_modules(model, li).items():
            handles.append(m.register_forward_hook(make_hook(f"L{li}.{pn}")))
    with torch.no_grad():
        for i in range(0, len(calib), 2):
            _ = model(input_ids=calib[i:i+2].to(device), labels=calib[i:i+2].to(device), use_cache=False)
    for h in handles:
        h.remove()
    for s in act.values():
        s["diag"] /= s["count"]; s["Cx"] /= s["count"]

    # ---- per-chunk gradients -> Fisher directional + grad accumulators ----
    # Fisher: E_c[(g_c . dW)^2] per block/bit ; also mean grad for absgrad cross-check
    fisher = {bits: {li: 0.0 for li in range(24)} for bits in (4, 8)}
    fisher_trace_num = {li: 0.0 for li in range(24)}  # mean_c ||g_c,block||^2
    grad_done = False
    # enable grad on all block weights
    block_weights = []  # (li, pn, param)
    for li in range(24):
        for pn, m in block_modules(model, li).items():
            m.weight.requires_grad_(True)
            block_weights.append((li, pn, m.weight))
    params_list = [p for _, _, p in block_weights]
    for ci in range(len(calib)):
        batch = calib[ci:ci+1].to(device)
        out = model(input_ids=batch, labels=batch, use_cache=False)
        grads = torch.autograd.grad(out.loss, params_list, retain_graph=False)
        gmap = {(li, pn): g.detach().float().cpu().reshape(-1) for (li, pn, _), g in zip(block_weights, grads)}
        for li in range(24):
            gnorm2 = 0.0
            for bits in (4, 8):
                dot = 0.0
                for pn in PROJS:
                    dot += float((gmap[(li, pn)] * dW_all[bits][f"L{li}.{pn}"].reshape(-1)).sum())
                    if bits == 4:
                        gnorm2 += float((gmap[(li, pn)] ** 2).sum())
                fisher[bits][li] += dot * dot
            fisher_trace_num[li] += gnorm2
        del out, grads, gmap
        print(f"Fisher chunk {ci+1}/8 done", flush=True)
    for _, _, p in block_weights:
        p.requires_grad_(False)
    for bits in (4, 8):
        for li in range(24):
            fisher[bits][li] /= len(calib)
    for li in range(24):
        fisher_trace_num[li] /= len(calib)

    # ---- per-block records ----
    calib2 = calib[:2].to(device)
    blocks = []
    for li in range(24):
        mods = block_modules(model, li)
        rec = {"layer": li, "n_params": int(sum(m.weight.numel() for m in mods.values()))}
        tb = time.time()
        try:
            for bits in (4, 8):
                rec[f"S0_b{bits}"] = float(sum(float((dW_all[bits][f"L{li}.{pn}"] ** 2).sum()) for pn in PROJS))
                s1 = s2 = 0.0
                for pn in PROJS:
                    dW = dW_all[bits][f"L{li}.{pn}"]; st = act[f"L{li}.{pn}"]
                    s1 += float(((dW * dW).sum(dim=0) * st["diag"]).sum())
                    s2 += float(torch.trace(dW @ st["Cx"] @ dW.T))
                rec[f"S1_b{bits}"] = s1; rec[f"S2_b{bits}"] = s2
                rec[f"S9_fisher_b{bits}"] = float(fisher[bits][li])
                rec[f"S9trace_b{bits}"] = float((fisher_trace_num[li] / rec["n_params"]) * rec[f"S0_b{bits}"])
            # S3 + targets via quantized forwards
            with torch.no_grad():
                origs = {pn: m.weight.data.clone() for pn, m in mods.items()}
                for bits in (4, 8):
                    for pn, m in mods.items():
                        m.weight.data.copy_(quantize_weight(origs[pn], bits))
                    rec[f"S3_b{bits}"] = float(eval_nll(model, calib, device) - base_calib)
                    rec[f"dNLL_eval_b{bits}"] = float(eval_nll(model, evalc, device) - base_eval)
                    if bits == 4:
                        rec["dNLL_dev_b4"] = float(eval_nll(model, devc, device) - base_dev)
                for pn, m in mods.items():
                    m.weight.data.copy_(origs[pn])
                del origs
            # Hessian trace 50 probes + directional per bit (calib2 graph)
            Ws = [m.weight for m in mods.values()]
            for w in Ws:
                w.requires_grad_(True)
            gen = torch.Generator(device=device).manual_seed(9000 + li)
            dots = []
            for _ in range(TRACE_PROBES):
                vs = [torch.randint(0, 2, (w.numel(),), generator=gen, device=device, dtype=torch.float32) * 2 - 1 for w in Ws]
                hv, _ = hvp_block(model, calib2, Ws, vs)
                dots.append(float(sum(float((v.cpu() * h).sum()) for v, h in zip(vs, hv))))
                del vs, hv
            trace = sum(dots) / len(dots)
            rec["trace_raw"] = float(trace)
            rec["trace_sem"] = float(torch.tensor(dots).std(unbiased=False).item() / len(dots) ** 0.5)
            for bits in (4, 8):
                vlist = [dW_all[bits][f"L{li}.{pn}"].reshape(-1) for pn in PROJS]
                hv, gflat = hvp_block(model, calib2, Ws, vlist)
                dirv = float(sum(float((v * h).sum()) for v, h in zip(vlist, hv)))
                gd = float(sum(float((v * g).sum()) for v, g in zip(vlist, gflat)))
                rec[f"S6_b{bits}"] = dirv
                rec[f"S7_b{bits}"] = gd + 0.5 * dirv
                rec[f"absgrad_b{bits}"] = abs(gd)
                rec[f"S5_b{bits}"] = (trace / rec["n_params"]) * rec[f"S0_b{bits}"]
                del vlist, hv, gflat
            for w in Ws:
                w.requires_grad_(False)
            rec["status"] = "OK"
        except RuntimeError as e:
            rec["status"] = "ERROR"; rec["error"] = str(e)[:800]
            for m in mods.values():
                m.weight.requires_grad_(False)
            gc.collect(); torch.cuda.empty_cache()
        rec["t_block_s"] = round(time.time() - tb, 1)
        blocks.append(rec)
        print(f"block {li} {rec['status']} dNLL_eval4={rec.get('dNLL_eval_b4')} trace={rec.get('trace_raw')} t={rec['t_block_s']}s", flush=True)

    out = {
        "status": "OK", "protocol": "spec/R03v2_PROTOCOL_FROZEN.md",
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "dataset": {"revision": ds_rev, "calib_sha256": chash, "eval_sha256": ehash,
                    "calib": "validation[0:8]x256", "dev": "validation[8:16]x256", "eval": "test[0:32]x256"},
        "base_eval_nll": base_eval, "base_dev_nll": base_dev, "base_calib_nll": base_calib,
        "trace_probes": TRACE_PROBES,
        "peak_vram_bytes": torch.cuda.max_memory_allocated(),
        "wall_seconds": round(time.time() - t0, 1),
        "blocks": blocks,
    }
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print("SAVED", os.path.abspath(args.out), "ok=", sum(b["status"] == "OK" for b in blocks), "/24")


if __name__ == "__main__":
    main()
