# R06 Protocol (FROZEN 2026-12-30, in response to independent review)

Review source: independent code audit (see runs/R06_CHECKPOINT_REPORT.md §1 for point-by-point response).

## Tracks
- **R06-A (calibration fairness):** Hessian trace (25 probes) + directional (INT4) recomputed with calibration batch = 8 chunks if memory allows (probe on block 0 first; fallback batch=4 recorded). Compare ρ vs eval target (R03v2 dNLL_eval_b4, same 32-chunk eval).
- **R06-B (precision audit):** blocks {0,2,3,21,23}: Hutchinson trace 30 probes in FP32 (model reloaded fp32) vs existing BF16 traces.
- **R06-C (Lanczos):** same 5 blocks, Lanczos 30 iters (full reorth) in BF16 calib-batch2: report λmin, λmax estimates. Indefinite claimed only if λmin < −tol and λmax > tol.
- **R06-D (diagonal Fisher):** from per-chunk grads (8 calib chunks): S9diag = Σ_i Δw_i²·mean_c(g_ci²) per block/bit; compare ρ vs existing S9 directional (from R03v2 raw).
- **R06-E (frontier completion):** uniform bits {4,6,8} on eval32 (same chunks as R03v2) to complete {4,5,6,7,8} frontier on ONE eval set.
- **R06-G (fresh holdout):** ΔNLL on test chunks [32,64) per block INT4; Spearman of all R03v2 estimators vs this untouched target.
- **R06-F:** packed-bytes accounting (analytic, in report): theoretical bits vs packed bytes for INT5/INT7 (cross-row packing), no runtime claim.

## Dataset pinning (fixed)
Resolve `Salesforce/wikitext` revision sha via HfApi first, pass `revision=<sha>` to load_dataset, record sha in output.

## Rules
No eval-informed changes after freeze. Per-track failures recorded. FP32 model run serialized after BF16 (one resident model at a time).
