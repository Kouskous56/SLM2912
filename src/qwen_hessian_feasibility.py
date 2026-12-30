import argparse
import gc
import json
import os
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


CALIB_TEXTS = [
    "The capital of France is Paris. The city is known for art, fashion, and science.",
    "Large language models can be compressed with quantization to reduce memory usage.",
]


def gpu_mem():
    if not torch.cuda.is_available():
        return None
    torch.cuda.synchronize()
    return {
        "allocated_bytes": torch.cuda.memory_allocated(),
        "reserved_bytes": torch.cuda.memory_reserved(),
        "max_allocated_bytes": torch.cuda.max_memory_allocated(),
    }


def reset_mem():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()


def select_params(model, layer_indices=None, proj_names=None):
    selected = []
    for name, p in model.named_parameters():
        if not name.startswith("model.layers."):
            continue
        parts = name.split(".")
        try:
            li = int(parts[2])
        except Exception:
            continue
        if layer_indices is not None and li not in layer_indices:
            continue
        if proj_names is not None and not any(f".{pn}." in name or name.endswith(f".{pn}.weight") for pn in proj_names):
            continue
        selected.append((name, p))
    return selected


def _offsets(params):
    offs = []
    o = 0
    for p in params:
        offs.append(o)
        o += p.numel()
    return offs


def run_probe(model, tokenizer, device, layer_indices, proj_names, num_hvp_probes=3, seed=0):
    reset_mem()
    selected = select_params(model, layer_indices=layer_indices, proj_names=proj_names)
    names = [n for n, _ in selected]
    params = [p for _, p in selected]
    n_params = sum(p.numel() for p in params)
    if n_params == 0:
        return {"error": "no params selected", "names": []}

    # freeze all then unfreeze selected
    for p in model.parameters():
        p.requires_grad_(False)
    for p in params:
        p.requires_grad_(True)

    enc = tokenizer(CALIB_TEXTS, return_tensors="pt", padding=True, truncation=True, max_length=128)
    input_ids = enc["input_ids"].to(device)
    attention_mask = enc["attention_mask"].to(device)

    # forward + first-order grad (no graph kept) for baseline loss/grad norm
    t0 = time.time()
    out = model(input_ids=input_ids, attention_mask=attention_mask, labels=input_ids, use_cache=False)
    loss = out.loss
    loss_val = float(loss.item())
    t_fwd = time.time() - t0

    t0 = time.time()
    grads_plain = torch.autograd.grad(loss, params, create_graph=False, retain_graph=False, allow_unused=True)
    t_grad = time.time() - t0
    grads_plain = [g if g is not None else torch.zeros_like(p) for g, p in zip(grads_plain, params)]
    grad_norm = float(torch.cat([g.reshape(-1) for g in grads_plain]).norm().item())
    del out, loss, grads_plain

    # HVP probes: each probe does its own fresh forward+backward to avoid graph reuse bugs
    ggen = torch.Generator(device=device)
    ggen.manual_seed(seed)
    hvp_times = []
    dots = []
    for i in range(num_hvp_probes):
        v = torch.randint(0, 2, (n_params,), generator=ggen, device=device, dtype=torch.float32) * 2 - 1
        # cast v to param dtype per-tensor on the fly
        t0 = time.time()
        out_i = model(input_ids=input_ids, attention_mask=attention_mask, labels=input_ids, use_cache=False)
        loss_i = out_i.loss
        # retain_graph=True REQUIRED on Qwen/HF graph: retain_graph=False frees saved
        # tensors needed for double backward (verified 2026-12-30 debug_hvp2).
        grads_i = torch.autograd.grad(loss_i, params, create_graph=True, retain_graph=True, allow_unused=True)
        grads_i = [g if g is not None else torch.zeros_like(p) for g, p in zip(grads_i, params)]
        gv = torch.zeros((), device=device, dtype=grads_i[0].dtype)
        off = 0
        for g, p in zip(grads_i, params):
            n = p.numel()
            gv = gv + (g.reshape(-1) * v[off:off+n].to(device=device, dtype=g.dtype)).sum()
            off += n
        hv = torch.autograd.grad(gv, params, retain_graph=False, allow_unused=True)
        hv = [h if h is not None else torch.zeros_like(p) for h, p in zip(hv, params)]
        hv_flat = torch.cat([h.reshape(-1).float() for h in hv]).detach()
        if device.startswith("cuda"):
            torch.cuda.synchronize()
        hvp_times.append(time.time() - t0)
        dots.append(float((v * hv_flat).sum().item()))
        del out_i, loss_i, grads_i, gv, hv, hv_flat
        reset_mem()

    trace_est = sum(dots) / len(dots) if dots else None

    # directional curvature on grad direction (proxy) - one fresh HVP
    dir_curv = None
    # compute grad direction fresh
    out_g = model(input_ids=input_ids, attention_mask=attention_mask, labels=input_ids, use_cache=False)
    loss_g = out_g.loss
    grads_g = torch.autograd.grad(loss_g, params, create_graph=True, retain_graph=True, allow_unused=True)
    grads_g = [g if g is not None else torch.zeros_like(p) for g, p in zip(grads_g, params)]
    grad_flat = torch.cat([g.reshape(-1).float() for g in grads_g]).detach()
    gnorm = grad_flat.norm()
    if float(gnorm.item()) > 0:
        v_dir = (grad_flat / (gnorm + 1e-12)).to(device)
        gv2 = torch.zeros((), device=device, dtype=grads_g[0].dtype)
        off = 0
        for g, p in zip(grads_g, params):
            n = p.numel()
            gv2 = gv2 + (g.reshape(-1) * v_dir[off:off+n].to(dtype=g.dtype)).sum()
            off += n
        hv2 = torch.autograd.grad(gv2, params, retain_graph=False, allow_unused=True)
        hv2 = [h if h is not None else torch.zeros_like(p) for h, p in zip(hv2, params)]
        hv2_flat = torch.cat([h.reshape(-1).float() for h in hv2]).detach()
        dir_curv = float((v_dir.cpu() * hv2_flat.cpu()).sum().item())
        del gv2, hv2, hv2_flat, v_dir
    del out_g, loss_g, grads_g, grad_flat
    reset_mem()

    mem = gpu_mem()
    for p in model.parameters():
        p.requires_grad_(False)
    reset_mem()

    return {
        "layer_indices": list(layer_indices) if layer_indices is not None else None,
        "proj_names": list(proj_names) if proj_names is not None else "ALL_IN_LAYERS",
        "n_selected_params": n_params,
        "n_tensors": len(params),
        "sample_param_names": names[:5],
        "loss": loss_val,
        "grad_norm": grad_norm,
        "trace_estimate_mean": trace_est,
        "trace_probe_dots": dots,
        "directional_curvature_proxy_grad_dir": dir_curv,
        "t_fwd_s": t_fwd,
        "t_grad_s": t_grad,
        "t_hvp_s_mean": sum(hvp_times) / len(hvp_times) if hvp_times else None,
        "t_hvp_s_total": sum(hvp_times),
        "gpu_mem_peak_bytes": (mem or {}).get("max_allocated_bytes"),
        "gpu_mem_after_cleanup": gpu_mem(),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--dtype", default="bfloat16")
    args = ap.parse_args()

    device = args.device
    dtype = getattr(torch, args.dtype)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)

    # needed for second-order grads (HVP); efficient SDPA backward lacks second derivative
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_math_sdp(True)

    tok = AutoTokenizer.from_pretrained(args.model_path, local_files_only=True, use_fast=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        local_files_only=True,
        dtype=dtype,
        device_map=None,
        attn_implementation="eager",
    )
    model.to(device)
    model.eval()

    probes = []
    plan = [
        ("1proj_k_layer0", [0], ["k_proj"]),
        ("1proj_gate_layer0", [0], ["gate_proj"]),
        ("1block_layer0_allproj", [0], ["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"]),
        ("3blocks_0_1_2_allproj", [0,1,2], ["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"]),
        ("all24blocks_allproj", list(range(24)), ["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"]),
    ]

    for name, layers, projs in plan:
        print(f"=== PROBE {name} ===", flush=True)
        try:
            r = run_probe(model, tok, device, layers, projs, num_hvp_probes=3, seed=0)
            r["name"] = name
            r["status"] = "OK"
        except RuntimeError as e:
            msg = str(e)
            r = {"name": name, "status": "ERROR", "error": msg[:1500], "gpu_mem": gpu_mem()}
            reset_mem()
        probes.append(r)
        print(json.dumps({"name": name, "status": r.get("status"), "n_selected_params": r.get("n_selected_params"), "trace_estimate_mean": r.get("trace_estimate_mean"), "t_hvp_s_mean": r.get("t_hvp_s_mean"), "gpu_mem_peak_bytes": r.get("gpu_mem_peak_bytes")}, ensure_ascii=False), flush=True)
        if r.get("status") == "ERROR" and "out of memory" in msg.lower():
            print("OOM encountered; stopping further probes.", flush=True)
            break

    result = {
        "status": "OK",
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "model_path": os.path.abspath(args.model_path),
        "env": {
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        },
        "probes": probes,
    }
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    print("SAVED", os.path.abspath(args.out))


if __name__ == "__main__":
    main()
