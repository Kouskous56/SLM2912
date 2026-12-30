# R07 Protocol (FROZEN 2026-12-30) — KL/GGN as allocators

Objective (MD05 follow-up): test whether forward/PSD proxies that ranked well (S12 KL, S11 directional GGN) convert into better *deployable* mixed-precision allocations than S3-calib, under matched packed bytes.

## Fixed inputs
- Model: `models/hf/qwen2.5-0.5b` rev `060db6499f32faf8b98477b0a26969ef7d8b9987` (local snapshot).
- Dataset: Salesforce/wikitext wikitext-2-raw-v1, revision `b08601e04326c79dfdd32d625aee71d232d685c3`.
- Chunks: calib = validation[0:8]x256, eval = test[0:32]x256, holdout = test[32:64]x256 (holdout NOT used for allocation choice/tuning).
- Quantizer: weight-only symmetric per-group, group=128, bits {4,5,6,7,8}, 24 blocks x 7 projections.

## Measurements
1. **Cost matrices (calib8):** per block i, bit b in {4..8}
   - `C_KL(i,b)` = mean token KL(p_base || p_{q_{i,b}}) (fp32 logits)
   - `C_GGN(i,b)` = mean token directional GGN FD: v^T(diag(p)-pp^T)v, v=z_q-z_base (fp32), PSD by construction
   - `C_S3(i,b)` = dNLL_calib(i,b) (recomputed for consistency)
2. **Target matrix:** `D_eval(i,b)` = dNLL_eval32(i,b) (realized per-block on eval32). Also keep D_calib.
3. **Allocations (avg {5,6,7}, budget sum b_i <= avg*24):** MCKP-minimizing each cost matrix (`mckp_kl`, `mckp_ggn`, `mckp_s3calib`) + `oracle` (min D_eval, eval-leak UPPER BOUND) + `uniform` + 3 seeded random controls. Realized deltaNLL measured on eval32 for all.
4. **Holdout confirmation (pre-registered, no tuning):** realize on holdout test[32:64) only for {uniform, mckp_s3calib, mckp_kl, mckp_ggn, oracle} per avg budget (not random, not used to select).

## Reporting
- Primary: realized eval32 deltaNLL at matched packed bytes (avg-bit == packed bytes given identical block sizes). Also report packed-bytes table.
- Secondary: holdout confirmation; Spearman of KL/GGN/S3 costs vs D_eval and vs holdout per-bit where applicable.
- No claim of runtime integer-only. Oracle labeled upper bound (eval leakage).

## Integrity
- One resident model at a time. Restore weights after each perturbation. Record hashes/revision/base NLLs. Preserve raw JSON.
