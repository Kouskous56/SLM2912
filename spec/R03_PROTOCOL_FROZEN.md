# R03 Protocol (FROZEN 2026-12-30, before confirmatory run)

Status: **FROZEN for R03-v1 run** (changes after this = new version, recorded).
Decision basis: Master Decision 04 §3-4 (estimators S0–S8; freeze before confirmatory; separate predictivity/superiority/efficiency).

## Model / quantizer
- Model: `Qwen/Qwen2.5-0.5B` rev `060db6499f32faf8b98477b0a26969ef7d8b9987`, local snapshot, bf16, eager attention, math-SDP only.
- Quantizer (weight-only simulation): per-output-row, group=128 along input dim, symmetric, `scale=max|w_group|/7`, `q=clamp(round(w/scale),-8,7)`, `ŵ=q*scale`, `ΔW=ŵ−W`. Primary bits=4; secondary bits=8 (same formula, range ±127... use q clamp [-8,7] scaled: for b bits levels=2^b, qmax=2^(b-1)−1).
- Units: weight tensors only (bias excluded). Layers {0,5,11,17,23} × projections {q,k,v,o,gate,up,down} = **35 units**.

## Corpus (deterministic, pinned at runtime by dataset revision + hash in output)
- Dataset: `Salesforce/wikitext`, config `wikitext-2-raw-v1`. Validation split → calibration; test split → evaluation (held-out).
- Tokenize concatenated split text (tokenizer of model), chunk into non-overlapping 256-token blocks.
- Calibration: first 2 validation chunks (batch=2, seq=256) for Hessian/activation/grad estimators.
- Evaluation target: first 8 test chunks (batch=2, seq=256), fixed.

## Estimators (all computed on CALIBRATION unless stated)
- S0 weight error: `||ΔW||_F²`.
- S1 activation-diag: `Σ_j E[x_j²] · Σ_i ΔW_ij²`.
- S2 activation-full: `Tr(ΔW·Cx·ΔWᵀ)`, `Cx=E[xxᵀ]` from calibration inputs to that projection.
- S3 forward-NLL (MegaTok-style predictor): `ΔNLL_calib` = NLL with only unit quantized − baseline NLL, on calibration chunks.
- S4 top-eig: power iteration (20 iters, seed fixed/unit) on restricted Hessian `H_unit`; `S4 = λ_dom · ||ΔW||²`, λ_dom = Rayleigh quotient (sign preserved; dominant-magnitude operationalization — limitation recorded).
- S5 mean-eig: Hutchinson trace (25 Rademacher probes, seed fixed) `Tr(H_unit)`; `S5 = (Tr/n)·||ΔW||²`; raw trace also logged.
- S6 directional: `ΔWᵀ H ΔW` (1 HVP along ΔW).
- S7 Taylor: `gᵀΔW + ½·ΔWᵀHΔW` (g = calibration grad wrt unit).
- S8 hybrid: exploratory only, NOT in v1 confirmatory claim set.

HVP implementation: fresh forward per HVP; `create_graph=True, retain_graph=True` on first grad (required, R02 finding); `use_cache=False`.

## Target & metrics (pre-registered)
- Target: `ΔNLL_eval_INT4` (primary), `ΔNLL_eval_INT8` (secondary), per unit on evaluation chunks.
- Primary metric: Spearman ρ(estimator, target) across 35 units.
- Uncertainty: paired bootstrap over units (2000 reps, seed 20261230), percentile 95% CI for ρ and for paired differences `ρ_A − ρ_B`.
- Superiority claim requires CI of paired difference excludes 0 in favor (MD02). CI-overlap of separate ρs is NOT used.
- Efficiency: per-estimator wall time, #HVP/#forward counts, peak VRAM logged.
- Allocation quality: deferred to R04 (needs solver); not claimed here.

## Rules
- No holdout tuning. Estimator hyperparams (probes=25, power=20, seeds) fixed above.
- Failed/OOM units recorded, not dropped silently (report n).
- Raw JSON preserved in `runs/`. Negative results preserved.
