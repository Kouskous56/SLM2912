# SLM2912 — R03 Checkpoint Report (2026-12-30)

Protocol: `spec/R03_PROTOCOL_FROZEN.md` (frozen before run). Artifacts: `runs/R03_sensitivity_raw.json`, `runs/R03_analysis.json`, `runs/R03_sensitivity.stdout.txt`. Script: `src/r03_sensitivity.py`, `src/r03_analyze.py`.
Dataset recorded in raw JSON (Salesforce/wikitext wikitext-2-raw-v1; calib=validation first 2×256-token chunks; eval=test first 8×256 chunks). 35/35 units OK, 0 errors. Wall reported in raw JSON; peak VRAM 4,862 MB (cumulative max).

## Results (Spearman ρ vs held-out ΔNLL_eval, paired bootstrap 2000 reps)

### INT4 (primary)
| Estimator | ρ | 95% CI | Δρ vs S3 [CI] |
|---|---:|---|---|
| S0 weight-err | 0.370 | [0.020, 0.674] | −0.051 [−0.473, 0.384] |
| S1 act-diag | 0.432 | [0.128, 0.658] | +0.012 [−0.290, 0.333] |
| S2 act-full | 0.426 | [0.124, 0.653] | +0.005 [−0.301, 0.323] |
| S3 fwd-NLL-calib | 0.421 | [0.079, 0.681] | — |
| S4 top-eig | 0.338 | [−0.035, 0.657] | −0.082 [−0.385, 0.259] |
| S5 mean-trace | 0.363 | [0.020, 0.659] | −0.057 [−0.397, 0.271] |
| S5raw raw-trace | 0.459 | [0.133, 0.733] | +0.038 [−0.311, 0.392] |
| S6 directional | 0.469 | [0.163, 0.709] | +0.048 [−0.235, 0.340] |
| S7 Taylor | 0.426 | [0.067, 0.701] | +0.005 [−0.195, 0.201] |
| absgrad (LLM-MQ style) | 0.400 | [0.077, 0.649] | −0.021 [−0.364, 0.318] |

### INT8 (secondary)
All ρ CIs include 0 (S1/S2/S7 ≈ 0.31, CI lo ≈ −0.03; others ≈ 0). No paired diff vs S3 excludes 0. Single-projection INT8 ΔNLL is at noise floor.

## Interpretation (MD02 separated claims)
- **Predictivity (INT4):** supported at point-estimate level for most estimators (ρ≈0.34–0.47, directional best). Hessian-family predictivity is real but not unique — activation (S1/S2) and forward-NLL (S3) are equally predictive here.
- **Superiority:** NOT supported for any estimator over S3 at INT4 or INT8 (all paired CIs contain 0). Per MD02 gating, R04 continues but no Hessian-superiority claim is made.
- **Efficiency:** not yet adjudicated (per-estimator times in raw JSON; Hessian estimators cost ~25–46 HVPs/unit vs S3 = 1 calib eval/unit — Hessian is far more expensive for no measured gain in v1). Formal efficiency table in R04 report.
- **Caveats:** (1) target ΔNLL for single INT4 projection is tiny (range −0.0035…+0.0364, many negative) → low SNR; L23.down_proj (+0.0364) is an influential unit. (2) Calibration only 2 chunks → Hessian/activation estimates noisy (trace SEM logged per unit). (3) n=35 units, 5 layers. R04 uses block-level units (larger effects) to improve SNR.

## Hypothesis deltas
- H1 (mean-trace predicts): predictivity yes (INT4), superiority no.
- H3 (directional > trace): point estimate favors S6 over S5 (0.469 vs 0.363) but paired CI not computed vs S6–S5 directly in v1 analysis; treat as suggestive only.
- H6 (projection-type differences): not yet formally tested; needs size-controlled analysis (R04).
