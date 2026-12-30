# R06 Phase-2 Protocol (FROZEN 2026-12-30, per Master Decision 05)

Objective: forward-only/PSD sensitivity (KL, GGN, diag-Fisher already in R06 phase-1) + full bitwidth distortion frontier. No Hessian-superiority rescue attempt.

## Estimators added
- **S12 KL:** mean over calib chunks/tokens of KL(p_base || p_quant-block) in FP32 (log_softmax fp32), per block, bits {4,8}. Forward-only, no ground truth.
- **S11 directional GGN:** ΔθᵀGΔθ approximated by finite-difference Jacobian-vector product: v = z(θ+ΔW) − z(θ) per token (actual ΔW step, forward difference); score = Σ_tokens vᵀ(diag(p)−ppᵀ)v / tokens, p = baseline softmax (fp32). PSD by construction (up to FD approx).
- Both computed in the same perturbed-forward loop per block/bit/chunk (bits {4,8}).

## Distortion matrix D(i,b)
- Per block i, bits b∈{4,5,6,7,8}: ΔNLL_eval32(i,b) (target/cost-oracle) and ΔNLL_calib8(i,b) (S3-style predictor costs). 24×5 configs.

## Allocations (avg bits ∈ {5,6,7}, bits ∈ {4,5,6,7,8}, equal block sizes ⇒ Σb ≤ avg×24)
- Uniform-b reference: realized whole-model ΔNLL_eval32 for b=avg.
- MCKP-oracle: DP minimizing Σ D(i,b_i) (uses eval — labeled ORACLE upper bound, not a method).
- MCKP-S3: DP minimizing Σ ΔNLL_calib(i,b_i).
- Random control: 3 seeded random allocations per budget (uniform over compositions meeting budget), realized eval.
- Realized ΔNLL_eval32 measured for every config. Packed-bytes accounting analytic (bits + group128 fp16 scales).

## Rules
Same corpus pinning (revision sha recorded, load with revision=). No holdout tuning (holdout chunks test[32:64) reserved for final check of best allocator only if needed; not used here).
