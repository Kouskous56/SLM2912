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
    ap.add_argument("--raw", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--reps", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=20261230)
    args = ap.parse_args()

    d = json.load(open(args.raw, encoding="utf-8"))
    units = [b for b in d["blocks"] if b.get("status") == "OK"]
    n = len(units)
    rng = np.random.default_rng(args.seed)
    idx_boot = rng.integers(0, n, size=(args.reps, n)) if n > 1 else None

    est_by_tag = {
        "b4": ["S0_b4", "S1_b4", "S2_b4", "S3_b4", "S4none", "S5_b4", "S6_b4", "S7_b4", "absgrad_b4", "S9_fisher_b4", "S9trace_b4"],
        "b8": ["S0_b8", "S1_b8", "S2_b8", "S3_b8", "S5_b8", "S6_b8", "S7_b8", "absgrad_b8", "S9_fisher_b8", "S9trace_b8"],
    }
    est_by_tag["b4"] = [e for e in est_by_tag["b4"] if e != "S4none"]
    tgt = {"b4": "dNLL_eval_b4", "b8": "dNLL_eval_b8"}

    out = {"n_blocks_ok": n, "results": {}}
    for tag, ests in est_by_tag.items():
        y = np.array([u[tgt[tag]] for u in units], float)
        block = {"target": tgt[tag], "estimators": {}}
        rhos = {}
        for e in ests:
            x = np.array([u[e] for u in units], float)
            rho = spearman(x, y); rhos[e] = rho
            if idx_boot is not None and np.isfinite(rho):
                boots = [spearman(x[idx], y[idx]) for idx in idx_boot]
                lo, hi = np.nanpercentile(boots, [2.5, 97.5])
            else:
                lo = hi = float("nan")
            block["estimators"][e] = {"rho": rho, "ci_lo": float(lo), "ci_hi": float(hi)}
        base = f"S3_{tag}"
        xb = np.array([u[base] for u in units], float)
        diffs = {}
        for e in ests:
            if e == base:
                continue
            x = np.array([u[e] for u in units], float)
            if idx_boot is not None:
                boots = [spearman(x[idx], y[idx]) - spearman(xb[idx], y[idx]) for idx in idx_boot]
                lo, hi = np.nanpercentile(boots, [2.5, 97.5])
                frac = float(np.mean(np.array(boots) > 0))
            else:
                lo = hi = frac = float("nan")
            diffs[e] = {"delta_rho": rhos[e] - rhos[base], "ci_lo": float(lo), "ci_hi": float(hi), "frac_pos": frac}
        block[f"paired_diff_vs_{base}"] = diffs
        out["results"][tag] = block

    # ---- hybrid dev-fit (exploratory) ----
    def hybrid(feat_keys, name):
        X = np.array([[u[k] for k in feat_keys] for u in units], float)
        mu, sd = X.mean(axis=0), X.std(axis=0)
        sd[sd == 0] = 1.0
        Z = (X - mu) / sd
        ydev = np.array([u["dNLL_dev_b4"] for u in units], float)
        A = np.column_stack([Z, np.ones(n)])
        coef, *_ = np.linalg.lstsq(A, ydev, rcond=None)
        pred = A @ coef
        yeval = np.array([u["dNLL_eval_b4"] for u in units], float)
        # bootstrap CI for hybrid rho on eval (coef refit per bootstrap on dev resample? keep coef fixed, resample units for rho CI)
        rho = spearman(pred, yeval)
        if idx_boot is not None:
            boots = [spearman(pred[idx], yeval[idx]) for idx in idx_boot]
            lo, hi = np.nanpercentile(boots, [2.5, 97.5])
        else:
            lo = hi = float("nan")
        return {"features": feat_keys, "coef_z": coef[:-1].tolist(), "intercept": float(coef[-1]),
                "rho_dev_in_sample": spearman(pred, ydev), "rho_eval": rho,
                "rho_eval_ci": [float(lo), float(hi)]}

    out["hybrid_exploratory"] = {
        "H_S6_A_S2_F_S3": hybrid(["S6_b4", "S2_b4", "S3_b4"], "h1"),
        "Fisher_S9_A_S2_F_S3": hybrid(["S9_fisher_b4", "S2_b4", "S3_b4"], "h2"),
        "A_S2_F_S3": hybrid(["S2_b4", "S3_b4"], "h3"),
    }
    out["meta"] = {k: d.get(k) for k in ["base_eval_nll", "base_dev_nll", "base_calib_nll", "peak_vram_bytes", "wall_seconds", "dataset"]}
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)

    for tag, block in out["results"].items():
        print(f"=== {tag} target={block['target']} n={n} ===")
        for e, v in block["estimators"].items():
            print(f"  {e:16s} rho={v['rho']:+.3f} CI[{v['ci_lo']:+.3f},{v['ci_hi']:+.3f}]")
        for e, v in block[f"paired_diff_vs_S3_{tag}"].items():
            print(f"  diff {e:16s}-S3: {v['delta_rho']:+.3f} CI[{v['ci_lo']:+.3f},{v['ci_hi']:+.3f}] P(>0)={v['frac_pos']:.3f}")
    print("=== HYBRID (exploratory, dev-fit) ===")
    for k, v in out["hybrid_exploratory"].items():
        print(f"  {k}: rho_eval={v['rho_eval']:+.3f} CI[{v['rho_eval_ci'][0]:+.3f},{v['rho_eval_ci'][1]:+.3f}] coef={np.round(v['coef_z'],3)}")
    print("SAVED", args.out)


if __name__ == "__main__":
    main()
