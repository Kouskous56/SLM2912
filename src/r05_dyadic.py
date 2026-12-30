import argparse, json, os, time
import torch
from safetensors.torch import load_file


def dyadic_approx(r):
    # find b/2^c minimizing relative error, c in 0..30, |b| < 2^31
    best = None
    for c in range(0, 31):
        b = int(round(r * (2 ** c)))
        if abs(b) >= 2 ** 31:
            continue
        approx = b / (2 ** c)
        err = abs(approx - r) / (abs(r) + 1e-30)
        if best is None or err < best[2]:
            best = (b, c, err)
    return best  # b, c, relerr


def quantize_symmetric(x, bits):
    qmax = 2 ** (bits - 1) - 1
    scale = x.abs().max() / qmax
    scale = torch.where(scale == 0, torch.ones_like(scale), scale)
    q = torch.clamp(torch.round(x / scale), -qmax - 1, qmax)
    return q, float(scale.item())


def run_one(W, X, wbits, abits, seed=0):
    # W: (out,in) float32 cpu; X: (batch,in) float activations
    torch.manual_seed(seed)
    qw, Sw = quantize_symmetric(W, wbits)
    qa, Sa = quantize_symmetric(X, abits)
    # per-row weight scales are used in real kernels; here scalar per-matrix for operator study (documented)
    # reference FP dequant matmul
    ref = (qw * Sw) @ (qa * Sa).T  # (out,batch)
    # integer accumulate int32 (via int64 then check range)
    acc64 = qw.to(torch.int64) @ qa.to(torch.int64).T
    max_acc = int(acc64.abs().max().item())
    overflow_int32 = max_acc >= 2 ** 31
    # FP rescale
    fp_rescale = acc64.float() * (Sw * Sa)
    fp_err = float((fp_rescale - ref).abs().max().item())
    # dyadic requantize to output activation scale So (=Sa here): q_out = DN(Sw*Sa/So) applied as (acc*b)>>c, dequant *So
    So = Sa
    r = Sw * Sa / So
    b, c, rerr = dyadic_approx(r)
    prod64 = acc64 * b
    prod_overflow = int(prod64.abs().max().item()) >= 2 ** 63
    dyadic_out = (prod64 >> c).float() * So
    dyadic_err = float((dyadic_out - ref).abs().max().item())
    ref_scale = float(ref.abs().max().item()) + 1e-30
    return {
        "wbits": wbits, "abits": abits,
        "Sw": Sw, "Sa": Sa, "ratio": r,
        "dyadic_b": b, "dyadic_c": c, "dyadic_ratio_rel_err": rerr,
        "max_abs_acc": max_acc, "int32_acc_overflow": overflow_int32,
        "int64_prod_overflow": prod_overflow,
        "fp_rescale_max_abs_err": fp_err,
        "dyadic_max_abs_err": dyadic_err,
        "fp_rel_err_vs_refmax": fp_err / ref_scale,
        "dyadic_rel_err_vs_refmax": dyadic_err / ref_scale,
        "shape_W": list(W.shape), "batch": int(X.shape[0]),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True, help="path to model.safetensors")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    sd = load_file(args.weights)
    keys = {
        "L0.k_proj": "model.layers.0.self_attn.k_proj.weight",
        "L0.gate_proj": "model.layers.0.mlp.gate_proj.weight",
        "L0.down_proj": "model.layers.0.mlp.down_proj.weight",
        "L11.gate_proj": "model.layers.11.mlp.gate_proj.weight",
        "L23.down_proj": "model.layers.23.mlp.down_proj.weight",
        "embed_tokens": "model.embed_tokens.weight",
    }
    results = []
    for name, k in keys.items():
        if k not in sd:
            results.append({"name": name, "status": "MISSING", "key": k})
            continue
        W = sd[k].float()
        g = torch.Generator().manual_seed(7)
        # synthetic activations matched to bf16 weight scale (operator-level study, documented)
        X = torch.randn(32, W.shape[1], generator=g) * 0.5
        for wb, ab in [(4, 8), (8, 8), (4, 4)]:
            r = run_one(W, X, wb, ab)
            r["name"] = name; r["status"] = "OK"
            results.append(r)
            print(f"{name} W{wb}A{ab}: dyadic_rel={r['dyadic_rel_err_vs_refmax']:.2e} fp_rel={r['fp_rel_err_vs_refmax']:.2e} "
                  f"maxacc={r['max_abs_acc']} overflow32={r['int32_acc_overflow']} b={r['dyadic_b']} c={r['dyadic_c']}", flush=True)
    out = {"status": "OK", "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
           "note": "Operator-level CPU study. Scalar per-matrix scales (simplified vs per-group kernel). No integer-only runtime claimed.",
           "results": results}
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print("SAVED", os.path.abspath(args.out))


if __name__ == "__main__":
    main()
