# SLM2912 — R03-v2 Checkpoint Report (2026-12-30)

Protocol frozen: `spec/R03v2_PROTOCOL_FROZEN.md`. Artifacts: `runs/R03v2_raw.json` (24/24 blocks OK), `runs/R03v2_analysis.json`. Scripts: `src/r03v2_block_study.py`, `src/r03v2_analyze.py`. Peak VRAM + wall in raw JSON.

Changes vs v1: block-level units (24), calibration 8 chunks (was 2), eval target 32 chunks (was 8), trace 50 probes, NEW S9 chunk-level directional empirical Fisher (NOT diagonal) (PSD, per-chunk grads), hybrid dev-fit (exploratory).

## INT4 (primary target ΔNLL_eval, 24 blocks)
| Estimator | ρ | 95% CI | Δρ vs S3 [CI] | Verdict vs S3 |
|---|---:|---|---|---|
| S0 weight-err | 0.134 | [−0.306, 0.566] | −0.669 [−1.147, −0.131] | significantly worse |
| S1 act-diag | 0.618 | [0.257, 0.832] | −0.184 [−0.575, 0.134] | indistinguishable |
| S2 act-full | 0.617 | [0.257, 0.830] | −0.185 [−0.577, 0.130] | indistinguishable |
| **S3 fwd-NLL** | **0.803** | [0.575, 0.924] | — | reference best |
| S5 mean-trace | 0.131 | [−0.367, 0.627] | −0.671 [−1.181, −0.088] | significantly worse |
| S6 directional | 0.293 | [−0.201, 0.708] | −0.510 [−1.017, −0.020] | significantly worse |
| S7 Taylor | 0.197 | [−0.307, 0.635] | −0.606 [−1.098, −0.136] | significantly worse |
| absgrad | 0.500 | [0.087, 0.782] | −0.303 [−0.741, 0.082] | indistinguishable |
| S9 chunk-dir empirical Fisher (NOT diag) | 0.488 | [0.115, 0.763] | −0.315 [−0.661, −0.026] | significantly worse |
| S9trace | 0.396 | [−0.040, 0.704] | −0.407 [−0.779, −0.111] | significantly worse |

## INT8 (secondary)
S3 ρ=0.482 [0.061, 0.800] is the only estimator whose CI excludes 0. Hessian S5/S6 ρ negative (−0.26/−0.31); paired diffs vs S3 significantly negative. Activation S1/S2 ρ≈0.21 (ns).

## Hybrid (exploratory, fit on dev ΔNLL_b4, evaluated on eval)
- Ridge-free OLS on z-scored [S6,S2,S3]: ρ_eval = 0.843; [S9,S2,S3]: 0.833; [S2,S3]: 0.834 — vs S3 alone 0.803. Coefficients dominated by S3 (0.009–0.010 vs ≤0.003 others). Marginal gain, CIs overlap S3's; **no hybrid claim** (exploratory, n=24).

## Key observations
1. **Negative Hessian traces are reproducible**: blocks 2 (−6,564), 3 (−4,830), 21 (−15,257) negative at 50 probes in v2; block 21 also −17,387±5,848 (15 probes) in R04. Indefiniteness is structural for those blocks, not probe noise — consistent with LLM-MQ's non-PSD report.
2. **S3's advantage grows with better measurement** (v1 proj-level ρ=0.42 with noisy target → v2 block-level ρ=0.80 with 32-chunk eval). Part of v1's "all equal" was target noise floor.
3. **S1≈S2 everywhere** (ρ 0.618 vs 0.617; identical R04 allocations): full Cx adds nothing over diagonal on this model/corpus — cross-channel covariance contribution negligible at block level.
4. **Efficiency:** S3 = forward evals only; Hessian S5/S6 = 50 probes + HVP per block for worse predictions. S3 wins predictivity + efficiency in v2 (formal wall-times in raw JSON).
5. INT8 block ΔNLL remains near noise floor; only S3 retains signal.

## Claim status (MD02)
- Hessian **superiority**: REFUTED at block level to confirmatory standard (paired CIs exclude 0 against S5/S6/S7, INT4 and INT8). Branch locked.
- Hessian **predictivity**: weak-positive for Fisher/absgrad (CIs exclude 0 at INT4), absent for raw trace/directional Taylor at block level.
- Forward-NLL (S3) remains the strongest practical sensitivity signal measured; activation-weighted (S1/S2) is the best cheap proxy (ρ≈0.62 INT4, indistinguishable from... no—indistinguishable diff CI includes 0 vs S3, i.e., cannot rule out parity, point estimate lower).
- Hybrid: exploratory only; dominated by S3.

## Next (proposed)
- R04-v2 allocation using S3/S1 (skip Hessian allocators except as negative control), including uniform-bitwidth frontier (uniform6 finding) with finer bit grid {5,6,7,8} uniform vs mixed at matched bytes.
- Independent verification rerun of trace sign for blocks 2/3/21 with different seeds/probe counts (small GPU check).
- Final synthesis report (Step 7) after R04-v2.
