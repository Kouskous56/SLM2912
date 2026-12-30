# R03-v2 Protocol (FROZEN 2026-12-30 before run)

Motivation: R03-v1 target noise (8 eval chunks, single-projection ΔNLL ~0.003) and 2-chunk calibration. V2 = block-level units, larger calib/eval, Fisher-directional PSD surrogate, hybrid fit on dev only.

## Units / quantizer / model
- 24 transformer blocks (all projections' weights quantized together per block; biases excluded from ΔW but quantized? NO — weight matrices only, consistent with R03/R04).
- Quantizer: R03 group128 symmetric. Primary bits=4; secondary bits=8.
- Model pinned revision, bf16, eager, math-SDP (same as R03).

## Corpus (WikiText-2 raw v1, revision recorded in output)
- Token-chunk 256 tokens, sequential, deterministic.
- Calibration: validation chunks [0,8). Dev target: validation chunks [8,16). Eval (held-out): test chunks [0,32).
- Fisher/activation/S3/grad use calibration chunks only.

## Estimators per block (calibration)
- S0 ||ΔW||²; S1 activation-diag; S2 activation-full (R03 definitions, aggregated over block projections).
- S3 ΔNLL_calib(bits).
- S5 mean-trace: Hutchinson 50 probes/block on calib batch (first 2 chunks), S5=(Tr/n)·S0 (bits), raw trace + SEM logged.
- S6 directional ΔWᵀHΔW (1 HVP/block/bit on calib batch2).
- S7 Taylor gᵀΔW + ½S6; absgrad |gᵀΔW| (g = mean calibration grad over 8 chunks... operationalized: grad of calib-batch2 loss for S7/absgrad consistency with S6 graph; Fisher uses per-chunk grads separately).
- **S9 Fisher-directional (NEW):** `E_c[(g_c·ΔW)²]` over 8 calibration chunks (per-chunk loss gradients wrt block weights). PSD by construction. Also `S9trace`: `(mean_c||g_c||²/n)·||ΔW||²` (mean-eigenvalue Fisher surrogate).
- S10 Fisher+Taylor hybrid-ish exploratory components logged (Fisher-directional + |grad·ΔW|) — exploratory only.

## Hybrid (S8, exploratory, dev-fit)
- Features: S6 (H), S2 (A), S3 (F) at INT4; z-scored using dev-unit statistics (24 blocks, dev target = ΔNLL_dev_INT4).
- Fit: least squares (with intercept) on dev; coefficients frozen, then applied to eval units; report Spearman on eval. Also fit variant with S9 replacing S6. NOT confirmatory.

## Metrics (pre-registered)
- Target: ΔNLL_eval_INT4 (primary), ΔNLL_eval_INT8 (secondary) per block.
- Spearman ρ per estimator + paired bootstrap (2000 reps, seed 20261230) CIs and diffs vs S3 (MD02 rules).
- Efficiency: wall time + counts per estimator family logged.

## Rules
- No eval-informed choices. Dev used only for hybrid fit + its own predictivity report.
- Raw JSON preserved; failures recorded per block.
