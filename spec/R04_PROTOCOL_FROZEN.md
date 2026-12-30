# R04 Protocol (FROZEN 2026-12-30 before run)

Unit: transformer block (24). Weight-only quantization per R03 quantizer (group128 symmetric), bits {4,8,16}.
Corpus: same WikiText-2 split rule as R03 (calib validation 2×256; eval test 8×256), recorded in output JSON.

## Part A — Interaction (non-additivity)
- A1: per-projection ΔNLL_eval_INT4 for all 168 projections; block ΔNLL_eval_INT4 (all 7 proj quantized) for 24 blocks. Interaction residual per block: Δ_block − Σ_proj Δ_proj.
- A2: adjacent block pairs (i,i+1), i=0..22: excess = Δ_{i,i+1} − Δ_i − Δ_{i+1} (INT4, eval).

## Part B — Per-block sensitivities (calibration)
For b∈{4,8,16}: S0=Σ||ΔW||², S1=Σ activation-diag, S2=Σ activation-full, S3=ΔNLL_calib(b).
Hessian: S5 mean-trace (Hutchinson 15 probes/block, raw trace logged; S5(b)=(Tr/n)·S0(b)), S6 directional per bit (1 HVP/block/bit along concatenated ΔW).
S4/S7 omitted in R04-v1 (S4≈S5 family in R03; S7 first-order part reported via grad·ΔW per block/bit from directional HVP call).

## Part C — Allocation (DP knapsack, exact)
All blocks equal weight count ⇒ budget = Σ bits_i ≤ avg_bits×24, avg_bits ∈ {5,6,7}, bits_i∈{4,8,16}.
Minimize Σ S_i(b_i) separately for each estimator ∈ {S0,S1,S2,S3,S5,S6,absgrad}. Realized ΔNLL_eval of each allocated config measured. Uniform-6 reference at avg=6. Uniform-4 reference (avg 4).
Superiority across estimators judged on realized ΔNLL_eval at matched bytes (paired by budget; n=3 budgets — descriptive, no CI claim).
