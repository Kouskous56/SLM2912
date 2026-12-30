# SLM2912 — R04 + R05 Checkpoint Report (2026-12-30)

Artifacts: `runs/R04_raw.json`, `runs/R04.stdout.txt`, `runs/R05_dyadic_raw.json`. Protocols frozen before runs: `spec/R04_PROTOCOL_FROZEN.md`; R05 operator study `src/r05_dyadic.py`.

## R04 Part A — Interaction / non-additivity (INT4, eval ΔNLL)
- Σ over 24 block ΔNLL = **0.3379**; realized uniform-INT4 whole model = **0.3292** → cross-block interaction nets ≈ −0.009 (small).
- Within-block interaction (block − Σ projections): mean **+0.0023**, median +0.0022, positive in **20/24 blocks** → projections inside a block interact super-additively (small but systematic).
- Adjacent block-pair excess: mean +0.0004, range [−0.0033, +0.0119] (largest blocks 2–3). Pairwise cross-block interaction is mostly negligible except that pair.
- Interpretation: additive proxy error is dominated by **within-block** interaction (~+0.0023/block ≈ +0.055 total if summed naively vs Σproj), not adjacent-block pairs. Still small vs total 0.33.

## R04 Part C — Allocation (DP exact, bits {4,8,16}, realized ΔNLL_eval)
| Budget | S0 | S1/S2 | S3 fwd | S5 trace | S6 direc | absgrad | uniform ref |
|---|---:|---:|---:|---:|---:|---:|---:|
| avg5 | 0.280 | 0.203 | **0.183** | 0.191 | 0.223 | 0.216 | uniform4=0.329 (avg4) |
| avg6 | 0.205 | **0.098** | 0.101 | 0.130 | 0.189 | 0.151 | **uniform6=0.008** |
| avg7 | 0.089 | **0.030** | 0.042 | 0.088 | 0.132 | 0.110 | uniform8=−0.004 (avg8) |

Findings:
1. **Uniform-6 dominates every mixed 4/8 allocation at avg6 by ~12×** (0.008 vs ≥0.098). Mixed precision with INT4 blocks is harmful here because INT4 damage is super-linear and estimators cannot identify safe blocks reliably enough.
2. Among estimators at matched bytes: activation (S1=S2 rankings identical in this run) and forward-NLL (S3) allocations are best; **Hessian estimators are worst** (S6 last at all budgets; S5 mid). Root cause visible in raw data: block 21 trace = −17,387 ± 5,848 (indefinite/negative trace estimate) while its S3_b4 = +0.0361 (second-most sensitive block) → S5 misallocates block 21 to 4-bit. This mirrors LLM-MQ's non-PSD warning quantitatively.
3. n=3 budgets only → descriptive, no CI claim (per frozen protocol).

## R05 — Dyadic operator study (CPU, corrected requantization to S_out=S_a)
- Dyadic ratio approximation itself: max rel err **9.5e-08** (b/2^c, c≤30) — negligible.
- End-to-end dyadic vs FP-rescale output: A8 rel err 0.12–0.99% of ref max; dominated by **output requantization rounding**, not dyadic ratio. A4-output err up to ~17% (coarse output grid) — same cause.
- No INT32 accumulator overflow in study ranges (max|acc| ≤ ~99k for tested shapes/batch32 synthetic activations).
- **Not claimed:** integer-only runtime, RMSNorm/SwiGLU/RoPE integer path, real-kernel latency. R05 remains operator-level.

## Hypothesis updates (evidence-tagged)
- H1 predictivity INT4: supported (R03 ρ≈0.36–0.47); superiority over S3: **not supported** (R03 paired CIs; R04 allocation S5/S6 worse). Branch locked per MD02; predictivity branch retained.
- H4 interaction: supported modestly — within-block super-additivity systematic (20/24 positive, mean +0.0023); adjacent-block excess mostly ~0.
- H5 allocation quality: Hessian-based allocation does **not** improve realized ΔNLL at matched bytes in v1; activation/forward allocations better; uniform-6 best at avg6.
- H7 dyadic: dyadic ratio error negligible; requantization rounding controllable and measurable; no runtime claim.
