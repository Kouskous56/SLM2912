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
    units = [u for u in d["units"] if u.get("status") == "OK"]
    n = len(units)
    rng = np.random.default_rng(args.seed)

    # derived LLM-MQ-style first-order magnitude
    for u in units:
        u["absgrad_int4"] = abs(u["grad_dot_dW_int4"])
        u["absgrad_int8"] = abs(u["grad_dot_dW_int8"])

    est_by_tag = {
        "int4": ["S0_int4", "S1_int4", "S2_int4", "dNLL_calib_int4", "S4_int4", "S5_int4", "S5raw_int4", "S6_int4", "S7_int4", "absgrad_int4"],
        "int8": ["S0_int8", "S1_int8", "S2_int8", "dNLL_calib_int8", "S4_int8", "S5_int8", "S6_int8", "S7_int8", "absgrad_int8"],
    }
    tgt_by_tag = {"int4": "dNLL_eval_int4", "int8": "dNLL_eval_int8"}

    out = {"n_units_ok": n, "units_total": len(d["units"]), "results": {}}
    # unit indices bootstrap (paired across estimators)
    idx_boot = rng.integers(0, n, size=(args.reps, n)) if n > 1 else None

    for tag, ests in est_by_tag.items():
        y = np.array([u[tgt_by_tag[tag]] for u in units], float)
        block = {"target": tgt_by_tag[tag], "estimators": {}}
        rhos = {}
        for e in ests:
            x = np.array([u[e] for u in units], float)
            rho = spearman(x, y)
            rhos[e] = rho
            # bootstrap CI for rho
            if idx_boot is not None and np.isfinite(rho):
                boots = [spearman(x[idx], y[idx]) for idx in idx_boot]
                lo, hi = np.nanpercentile(boots, [2.5, 97.5])
            else:
                lo = hi = float("nan")
            block["estimators"][e] = {"rho": rho, "ci_lo": float(lo), "ci_hi": float(hi)}
        # paired diffs vs forward-NLL-calib baseline (S3)
        base = "dNLL_calib_" + tag
        xb = np.array([u[base] for u in units], float)
        diffs = {}
        for e in ests:
            if e == base:
                continue
            x = np.array([u[e] for u in units], float)
            if idx_boot is not None:
                boots = [spearman(x[idx], y[idx]) - spearman(xb[idx], y[idx]) for idx in idx_boot]
                lo, hi = np.nanpercentile(boots, [2.5, 97.5])
                frac_pos = float(np.mean(np.array(boots) > 0))
            else:
                lo = hi = frac_pos = float("nan")
            diffs[e] = {"delta_rho": rhos[e] - rhos[base], "ci_lo": float(lo), "ci_hi": float(hi), "frac_boot_pos": frac_pos}
        block["paired_diff_vs_" + base] = diffs
        out["results"][tag] = block

    out["meta"] = {"base_eval_nll": d.get("base_eval_nll"), "base_calib_nll": d.get("base_calib_nll"),
                   "dataset": d.get("dataset"), "peak_vram_bytes": d.get("peak_vram_bytes"),
                   "wall_seconds": d.get("wall_seconds")}
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)

    for tag, block in out["results"].items():
        print(f"=== {tag.upper()} target={block['target']} n={n} ===")
        for e, v in block["estimators"].items():
            print(f"  {e:18s} rho={v['rho']:+.3f}  CI[{v['ci_lo']:+.3f},{v['ci_hi']:+.3f}]")
        for e, v in block["paired_diff_vs_" + ("dNLL_calib_" + tag)].items():
            print(f"  diff {e:18s} - S3: {v['delta_rho']:+.3f} CI[{v['ci_lo']:+.3f},{v['ci_hi']:+.3f}] P(>0)={v['frac_boot_pos']:.3f}")
    print("SAVED", args.out)


if __name__ == "__main__":
    main()
