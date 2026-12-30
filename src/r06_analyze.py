import argparse, json
import numpy as np
from scipy.stats import rankdata


def spearman(x, y):
    x = np.asarray(x, float); y = np.asarray(y, float)
    rx, ry = rankdata(x), rankdata(y)
    if rx.std() == 0 or ry.std() == 0:
        return float("nan")
    return float(np.corrcoef(rx, ry)[0, 1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--r06", required=True)
    ap.add_argument("--p2", required=True)
    ap.add_argument("--r03v2", required=True)
    ap.add_argument("--r04v2", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--reps", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=20261230)
    args = ap.parse_args()

    r06 = json.load(open(args.r06, encoding="utf-8"))
    p2 = json.load(open(args.p2, encoding="utf-8"))
    r3 = json.load(open(args.r03v2, encoding="utf-8"))
    blocks = sorted(r3["blocks"], key=lambda b: b["layer"])
    rng = np.random.default_rng(args.seed)
    n = len(blocks)
    idx = rng.integers(0, n, size=(args.reps, n))

    def rho_ci(x, y):
        x = np.array(x, float); y = np.array(y, float)
        r = spearman(x, y)
        boots = [spearman(x[i], y[i]) for i in idx] if np.isfinite(r) else []
        lo, hi = (np.nanpercentile(boots, [2.5, 97.5]) if boots else (float("nan"), float("nan")))
        return {"rho": r, "ci_lo": float(lo), "ci_hi": float(hi)}

    y_eval4 = [b["dNLL_eval_b4"] for b in blocks]
    y_eval8 = [b["dNLL_eval_b8"] for b in blocks]
    hold = r06["R06G_holdout_dNLL_b4"]
    y_hold = [hold[str(i)] if str(i) in hold else hold[i] for i in range(24)]

    out = {}
    # R03v2 estimators vs fresh holdout
    out["vs_holdout_b4"] = {}
    for k in ["S0_b4", "S1_b4", "S2_b4", "S3_b4", "S5_b4", "S6_b4", "S7_b4", "absgrad_b4", "S9_fisher_b4", "S9trace_b4"]:
        out["vs_holdout_b4"][k] = rho_ci([b[k] for b in blocks], y_hold)
    # R06A big-batch Hessian vs eval4
    hb = r06["R06A_hessian_bigbatch"]
    out["R06A_batch_" + r06["R06A_hessian_batch"] + "_vs_eval4"] = {}
    for k in ["trace_raw", "S5_b4", "S6_b4", "S7_b4", "absgrad_b4"]:
        out["R06A_batch_" + r06["R06A_hessian_batch"] + "_vs_eval4"][k] = rho_ci([hb[str(i)][k] for i in range(24)], y_eval4)
    # R06D diag Fisher
    out["R06D_diagFisher"] = {
        "vs_eval4": rho_ci([r06["R06D_diag_fisher_b4"][str(i)] for i in range(24)], y_eval4),
        "vs_holdout": rho_ci([r06["R06D_diag_fisher_b4"][str(i)] for i in range(24)], y_hold),
    }
    # P2 KL / GGN
    kg = p2["S12KL_S11GGN_per_block"]
    out["P2_KL_GGN"] = {}
    for k in ["S12_KL_b4", "S11_GGN_b4"]:
        out["P2_KL_GGN"][k + "_vs_eval4"] = rho_ci([kg[str(i)][k] for i in range(24)], y_eval4)
        out["P2_KL_GGN"][k + "_vs_holdout"] = rho_ci([kg[str(i)][k] for i in range(24)], y_hold)
    for k in ["S12_KL_b8", "S11_GGN_b8"]:
        out["P2_KL_GGN"][k + "_vs_eval8"] = rho_ci([kg[str(i)][k] for i in range(24)], y_eval8)

    # frontier (eval32): R06 uniforms 4/6/8 + R04v2 uniforms 5/7 (same base_eval 3.2158 both)
    frontier = dict(r06["R06E_uniform_eval32"])
    if args.r04v2:
        r4 = json.load(open(args.r04v2, encoding="utf-8"))
        frontier.update(r4["uniform_frontier_eval32"])
        out["frontier_base_check"] = {"r06_base": r06["base_eval32"], "r04v2_base": r4["base_eval_nll_32chunk"]}
    out["frontier_uniform_eval32"] = frontier

    # packed accounting: block weights only
    N = sum(b["n_params"] for b in blocks)
    scale_bytes = (N // 128) * 2  # fp16 scale per group of 128
    packed = {}
    for name, bits in [("uniform4", 4), ("uniform5", 5), ("uniform6", 6), ("uniform7", 7), ("uniform8", 8)]:
        packed[name] = {"weight_bytes": N * bits // 8, "scale_bytes": scale_bytes,
                        "total_bytes": N * bits // 8 + scale_bytes}
    out["packed_accounting_blockweights"] = {"N_params": N, "configs": packed,
                                              "note": "theoretical packed bits + fp16 group scales; embeddings/biases/norms excluded (constant across configs)"}

    out["P2_allocations_realized"] = {a: {k: v["realized"] for k, v in allocs.items()} for a, allocs in p2["allocations"].items()}
    out["lanczos_bf16"] = r06.get("R06C_lanczos_bf16_calib2")
    out["fp32_trace_audit"] = r06.get("R06B_fp32_trace_audit")
    out["meta"] = {"r06_batch": r06.get("R06A_hessian_batch"), "dataset_revision": r06.get("dataset_revision_pinned"),
                   "base_eval32_r06": r06.get("base_eval32"), "base_eval_p2": p2.get("base_eval")}

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)

    def show(title, d):
        print(f"=== {title} ===")
        for k, v in d.items():
            if isinstance(v, dict) and "rho" in v:
                print(f"  {k:22s} rho={v['rho']:+.3f} CI[{v['ci_lo']:+.3f},{v['ci_hi']:+.3f}]")
    show("R03v2 estimators vs FRESH HOLDOUT (test[32:64)) b4", out["vs_holdout_b4"])
    show("R06A big-batch Hessian vs eval4", out["R06A_batch_" + r06["R06A_hessian_batch"] + "_vs_eval4"])
    show("P2 KL/GGN", out["P2_KL_GGN"])
    print("diagFisher vs_eval4", out["R06D_diagFisher"]["vs_eval4"], "vs_holdout", out["R06D_diagFisher"]["vs_holdout"])
    print("frontier uniform eval32:", frontier)
    print("Lanczos:", json.dumps(out["lanczos_bf16"], ensure_ascii=False)[:600])
    print("FP32 trace audit:", json.dumps(out["fp32_trace_audit"], ensure_ascii=False)[:600])
    print("P2 allocations realized:", json.dumps(out["P2_allocations_realized"], ensure_ascii=False)[:800])
    print("SAVED", args.out)


if __name__ == "__main__":
    main()
