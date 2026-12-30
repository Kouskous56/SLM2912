import argparse, gc, hashlib, json, os, time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

LAYERS = [0, 5, 11, 17, 23]
PROJS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
SEQ = 256
N_CALIB = 2
N_EVAL = 8
TRACE_PROBES = 25
POWER_ITERS = 20


def gpu_mem():
    if not torch.cuda.is_available():
        return None
    torch.cuda.synchronize()
    return {"max_allocated_bytes": torch.cuda.max_memory_allocated()}


def quantize_weight(W, bits, group=128):
    # W: 2D float tensor (on GPU). per-row groups along dim1, symmetric.
    qmax = 2 ** (bits - 1) - 1
    out, inn = W.shape
    pad = (group - inn % group) % group
    Wp = torch.nn.functional.pad(W.float(), (0, pad)) if pad else W.float()
    g = Wp.view(out, -1, group)
    scale = g.abs().amax(dim=2) / qmax
    scale = torch.where(scale == 0, torch.ones_like(scale), scale)
    q = torch.clamp(torch.round(g / scale.unsqueeze(2)), -qmax - 1, qmax)
    dq = (q * scale.unsqueeze(2)).view(out, -1)[:, :inn]
    return dq.to(W.dtype)


def get_chunks(tokenizer, split_name, n_chunks):
    from datasets import load_dataset
    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split=split_name)
    texts = [t for t in ds["text"]]
    full = "\n".join(texts)
    ids = tokenizer(full, add_special_tokens=False)["input_ids"]
    chunks = [ids[i:i + SEQ] for i in range(0, len(ids) - SEQ + 1, SEQ)][:n_chunks]
    digest = hashlib.sha256(full.encode("utf-8")).hexdigest()
    return torch.tensor(chunks, dtype=torch.long), digest, len(ids)


@torch.no_grad()
def eval_nll(model, chunks, device, bs=2):
    model.eval()
    total_loss, total_tok = 0.0, 0
    for i in range(0, len(chunks), bs):
        batch = chunks[i:i + bs].to(device)
        out = model(input_ids=batch, labels=batch, use_cache=False)
        ntok = batch.numel() - batch.shape[0]  # shifted labels
        total_loss += float(out.loss.item()) * ntok
        total_tok += ntok
    return total_loss / total_tok


def calib_loss(model, calib, device):
    batch = calib.to(device)
    out = model(input_ids=batch, labels=batch, use_cache=False)
    return out.loss


def hvp_unit(model, calib, device, W, v_flat):
    """H * v for restricted Hessian wrt W (2D). Fresh forward each call."""
    out = model(input_ids=calib.to(device), labels=calib.to(device), use_cache=False)
    loss = out.loss
    g = torch.autograd.grad(loss, [W], create_graph=True, retain_graph=True)[0]
    gv = (g.reshape(-1).float() * v_flat.to(device=g.device, dtype=torch.float32)).sum()
    hv = torch.autograd.grad(gv, [W], retain_graph=False)[0]
    return hv.detach().float().reshape(-1), g.detach().float().reshape(-1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--dtype", default="bfloat16")
    args = ap.parse_args()
    device, dtype = args.device, getattr(torch, args.dtype)
    t_start = time.time()
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)

    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_math_sdp(True)

    tok = AutoTokenizer.from_pretrained(args.model_path, local_files_only=True, use_fast=True)
    calib, calib_hash, calib_ntok = get_chunks(tok, "validation", N_CALIB)
    evalc, eval_hash, eval_ntok = get_chunks(tok, "test", N_EVAL)
    try:
        from huggingface_hub import HfApi
        ds_rev = HfApi().dataset_info("Salesforce/wikitext").sha
    except Exception as e:
        ds_rev = f"unknown ({e})"

    model = AutoModelForCausalLM.from_pretrained(
        args.model_path, local_files_only=True, dtype=dtype,
        attn_implementation="eager").to(device)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    # module map for units
    units = []
    for li in LAYERS:
        blk = model.model.layers[li]
        for pn in PROJS:
            if pn in ("q_proj", "k_proj", "v_proj", "o_proj"):
                mod = getattr(blk.self_attn, pn)
            else:
                mod = getattr(blk.mlp, pn)
            units.append({"layer": li, "proj": pn, "module": mod, "W": mod.weight,
                          "name": f"L{li}.{pn}"})

    # ---- activation second moments via hooks on calib forward ----
    stats = {}  # name -> dict diag (in,), Cx (in,in) cpu float, count
    handles = []
    def make_hook(name, mod):
        def hook(module, inp, out):
            x = inp[0].detach().float().reshape(-1, inp[0].shape[-1])
            s = stats.setdefault(name, {"diag": torch.zeros(x.shape[1]), "Cx": torch.zeros(x.shape[1], x.shape[1]), "count": 0})
            s["diag"] += (x * x).sum(dim=0).cpu()
            s["Cx"] += (x.T @ x).cpu()
            s["count"] += x.shape[0]
        return hook
    for u in units:
        handles.append(u["module"].register_forward_hook(make_hook(u["name"], u["module"])))
    with torch.no_grad():
        _ = model(input_ids=calib.to(device), labels=calib.to(device), use_cache=False)
    for h in handles:
        h.remove()
    for name, s in stats.items():
        s["diag"] /= s["count"]
        s["Cx"] /= s["count"]

    # ---- baselines ----
    torch.cuda.reset_peak_memory_stats()
    base_eval = eval_nll(model, evalc, device)
    base_calib = eval_nll(model, calib, device)

    results = []
    for idx, u in enumerate(units):
        W = u["W"]
        W.requires_grad_(True)
        rec = {"unit": u["name"], "layer": u["layer"], "proj": u["proj"],
               "n_params": int(W.numel()), "shape": list(W.shape)}
        t_unit = time.time()
        try:
            # per-bit estimators that need ΔW
            for bits, tag in [(4, "int4"), (8, "int8")]:
                with torch.no_grad():
                    Wq = quantize_weight(W.data, bits)
                    dW = (Wq.float() - W.data.float())
                rec[f"S0_{tag}"] = float((dW * dW).sum().item())
                st = stats[u["name"]]
                dW_cpu = dW.cpu()
                diag = st["diag"]
                rec[f"S1_{tag}"] = float(((dW_cpu * dW_cpu).sum(dim=0) * diag).sum().item())
                rec[f"S2_{tag}"] = float(torch.trace(dW_cpu @ st["Cx"] @ dW_cpu.T).item())
                # forward ΔNLL eval + calib
                with torch.no_grad():
                    orig = W.data.clone()
                    W.data.copy_(Wq)
                    rec[f"dNLL_eval_{tag}"] = float(eval_nll(model, evalc, device) - base_eval)
                    rec[f"dNLL_calib_{tag}"] = float(eval_nll(model, calib, device) - base_calib)
                    W.data.copy_(orig)
                    del orig
                del Wq, dW, dW_cpu

            # Hessian-based (calibration), independent of bits except through ||ΔW|| / direction
            n = W.numel()
            gen = torch.Generator(device=device).manual_seed(1000 + idx)
            # directional + grad (one HVP call also returns grad)
            with torch.no_grad():
                dW4 = (quantize_weight(W.data, 4).float() - W.data.float()).reshape(-1)
                dW8 = (quantize_weight(W.data, 8).float() - W.data.float()).reshape(-1)
            hv_dir4, g_flat = hvp_unit(model, calib, device, W, dW4)
            dir4 = float((dW4.cpu() * hv_dir4.cpu()).sum().item())
            gtd4 = float((g_flat.cpu() * dW4.cpu()).sum().item())
            rec["S6_int4"] = dir4
            rec["S7_int4"] = gtd4 + 0.5 * dir4
            rec["grad_dot_dW_int4"] = gtd4
            # S6/S7 int8: directional along ΔW8 (reuse grad from calib? recompute HVP)
            hv_dir8, _ = hvp_unit(model, calib, device, W, dW8)
            dir8 = float((dW8.cpu() * hv_dir8.cpu()).sum().item())
            gtd8 = float((g_flat.cpu() * dW8.cpu()).sum().item())
            rec["S6_int8"] = dir8
            rec["S7_int8"] = gtd8 + 0.5 * dir8
            rec["grad_dot_dW_int8"] = gtd8

            # Hutchinson trace (25 probes)
            dots = []
            th = time.time()
            for _ in range(TRACE_PROBES):
                v = torch.randint(0, 2, (n,), generator=gen, device=device, dtype=torch.float32) * 2 - 1
                hv, _ = hvp_unit(model, calib, device, W, v)
                dots.append(float((v.cpu() * hv.cpu()).sum().item()))
            trace = sum(dots) / len(dots)
            rec["trace_raw"] = trace
            rec["trace_sem"] = float(torch.tensor(dots).std(unbiased=False).item() / (len(dots) ** 0.5))
            rec["t_trace_s"] = time.time() - th
            rec["S5_int4"] = (trace / n) * rec["S0_int4"]
            rec["S5_int8"] = (trace / n) * rec["S0_int8"]
            rec["S5raw_int4"] = trace * rec["S0_int4"]

            # power iteration (dominant eigenvalue, Rayleigh quotient)
            tp = time.time()
            v = torch.randn(n, generator=gen, device=device, dtype=torch.float32)
            v = v / v.norm()
            lam = 0.0
            for _ in range(POWER_ITERS):
                hv, _ = hvp_unit(model, calib, device, W, v)
                lam = float((v.cpu() * hv.cpu()).sum().item())
                nv = hv.norm()
                if float(nv.item()) == 0:
                    break
                v = hv / nv
            rec["lambda_dom"] = lam
            rec["t_power_s"] = time.time() - tp
            rec["S4_int4"] = lam * rec["S0_int4"]
            rec["S4_int8"] = lam * rec["S0_int8"]
            rec["status"] = "OK"
        except RuntimeError as e:
            rec["status"] = "ERROR"
            rec["error"] = str(e)[:800]
            # restore weight just in case
            W.requires_grad_(False)
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            print(f"[{idx+1}/35] {u['name']} ERROR {str(e)[:200]}", flush=True)
            results.append(rec)
            continue
        W.requires_grad_(False)
        rec["t_unit_s"] = time.time() - t_unit
        results.append(rec)
        print(f"[{idx+1}/35] {u['name']} status={rec['status']} dNLL4={rec.get('dNLL_eval_int4'):.4f} "
              f"trace={rec['trace_raw']:.3g}±{rec['trace_sem']:.3g} lam={rec['lambda_dom']:.4g} "
              f"t={rec['t_unit_s']:.1f}s peakMB={gpu_mem()['max_allocated_bytes']//1048576}", flush=True)
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    out = {
        "status": "OK",
        "protocol": "spec/R03_PROTOCOL_FROZEN.md",
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "model_path": os.path.abspath(args.model_path),
        "dataset": {"id": "Salesforce/wikitext", "config": "wikitext-2-raw-v1",
                    "revision": ds_rev, "calib_sha256": calib_hash, "eval_sha256": eval_hash,
                    "calib_ntokens": calib_ntok, "eval_ntokens": eval_ntok,
                    "seq": SEQ, "n_calib_chunks": N_CALIB, "n_eval_chunks": N_EVAL},
        "base_eval_nll": base_eval, "base_calib_nll": base_calib,
        "trace_probes": TRACE_PROBES, "power_iters": POWER_ITERS,
        "peak_vram_bytes": gpu_mem()["max_allocated_bytes"] if gpu_mem() else None,
        "wall_seconds": round(time.time() - t_start, 1),
        "units": results,
    }
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print("SAVED", os.path.abspath(args.out), "ok=", sum(r["status"] == "OK" for r in results), "/", len(results))


if __name__ == "__main__":
    main()
