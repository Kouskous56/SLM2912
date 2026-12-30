# SLM2912 — R06 Checkpoint Report (MD05 P0-P3)

> Status: RUNTIME_CONFIRMED for saved JSON artifacts (`runs/R06_raw.json`, `runs/R06P2_raw.json`, `runs/R06_analysis.json`).
> Scope: Qwen/Qwen2.5-0.5B rev `060db6499f32faf8b98477b0a26969ef7d8b9987`, WikiText-2 rev `b08601e04326c79dfdd32d625aee71d232d685c3`, weight-only symmetric group=128, 24 blocks x 7 projections. Single model/corpus/quantizer family.

## 0) Execution summary

| Part | Status | Artifact |
|---|---|---|
| R06-P2 S12/S11/D-matrix/allocations | DONE | `runs/R06P2_raw.json` |
| R06-A Hessian batch-large (batch4 fallback; batch8 OOM on 6GB) | DONE | `runs/R06_raw.json` |
| R06-B FP32 trace audit (blocks 0,2,3,21,23) | DONE | `runs/R06_raw.json` |
| R06-C Lanczos 30-iter full reorth (blocks 0,2,3,21,23) | DONE | `runs/R06_raw.json` |
| R06-D diagonal empirical Fisher (true diag-F) | DONE | `runs/R06_raw.json` |
| R06-E uniform {4,6,8} eval32 + R06-G holdout test[32:64) b4 | DONE | `runs/R06_raw.json` |
| Analysis | DONE | `runs/R06_analysis.json` |

Notes: first R06-A rerun crashed (device mismatch vlist CUDA vs hv CPU) before save; fixed (`vlist` moved to CPU) and rerun completed. Batch8 HVP OOM on RTX 4050 6GB -> fallback `batch4_1024tok` (designed).

## 1) P0 — Calibration/precision/integrity

- Dataset pin: `load_dataset(..., revision="b08601e04326c79dfdd32d625aee71d232d685c3")` confirmed in both scripts/artifacts; hashes recorded.
- Base eval32 NLL: 3.2158148736 (matches R03v2/R04v2). Base holdout32_64: 2.7863797545. Base calib8: 2.6596214771.
- Weight restoration: quantize-then-restore pattern used per block (clone before, copy back after). No in-place corruption reported; consistency supported by matching bases/frontiers across runs.
- S9 naming (MD05): R03v2 `S9_fisher_b4` = **chunk-level directional empirical Fisher** `E_c[(g_c·dW)^2]` (NOT diagonal). R06 `R06D_diag_fisher_b4` = **diagonal empirical Fisher** `sum_j dW_j^2 E_c[g_{c,j}^2]` (true diag-F, PSD).

## 2) P0/P3 — Calibration-fair Hessian (R06A batch4) + FP32/Lanczos audit

### 2.1 R06A (BF16, calib batch4=1024 tok, 25 Hutchinson probes) vs R03v2 and holdout

| Block | R03v2 trace (2-chunk calib, 50 probes) | R06A trace (batch4) +/-SEM | R06A S6 (dir b4) | R03v2 dNLL eval32 b4 | R06G holdout dNLL b4 | Note |
|---:|---:|---:|---:|---:|---:|---|
| 0 | 6039.8 | 5492.1 +/- 315.9 | 0.01712 | 0.00763 | 0.00629 | control |
| 1 | 2944.7 | 3042.4 +/- 191.7 | 0.01850 | 0.01032 | 0.01351 |  |
| 2 | -6563.9 | -2108.5 +/- 2975.5 | -0.09441 | 0.04275 | 0.03567 | negative-trace focus |
| 3 | -4829.8 | -2781.5 +/- 2272.6 | -0.14498 | 0.03204 | 0.03657 | negative-trace focus |
| 4 | 3014.9 | 2681.8 +/- 208.8 | 0.02609 | 0.01182 | 0.01385 |  |
| 5 | 2329.0 | 2812.0 +/- 179.7 | 0.01931 | 0.00105 | 0.00461 |  |
| 6 | 2278.9 | 2633.1 +/- 194.9 | 0.01362 | 0.00811 | 0.00962 |  |
| 7 | 2021.3 | 2164.1 +/- 132.3 | 0.01449 | 0.01375 | 0.01336 |  |
| 8 | 1741.3 | 1734.5 +/- 129.0 | 0.01049 | 0.00378 | 0.01499 |  |
| 9 | 1935.6 | 2137.8 +/- 107.3 | 0.01489 | 0.00813 | 0.00236 |  |
| 10 | 2133.7 | 2387.3 +/- 110.4 | 0.01387 | 0.00509 | 0.00554 |  |
| 11 | 2514.2 | 2930.2 +/- 106.0 | 0.01873 | 0.00279 | 0.00406 |  |
| 12 | 2140.1 | 2213.1 +/- 69.1 | 0.01526 | 0.00565 | 0.00851 |  |
| 13 | 2038.0 | 2077.4 +/- 71.1 | 0.00974 | 0.00356 | 0.00426 |  |
| 14 | 2312.5 | 2565.8 +/- 60.9 | 0.01625 | 0.00739 | 0.00500 |  |
| 15 | 2245.4 | 2527.5 +/- 81.0 | 0.01938 | 0.01123 | 0.01092 |  |
| 16 | 4040.3 | 4735.1 +/- 102.1 | 0.03002 | 0.01351 | 0.01707 |  |
| 17 | 2501.8 | 2547.5 +/- 65.8 | 0.02007 | 0.01605 | 0.00890 |  |
| 18 | 1921.9 | 1936.5 +/- 53.7 | 0.01175 | 0.00709 | 0.00417 |  |
| 19 | 2339.3 | 2323.9 +/- 61.5 | 0.01535 | 0.00836 | 0.01040 |  |
| 20 | 2923.6 | 2969.8 +/- 49.1 | 0.02578 | 0.01556 | 0.01461 |  |
| 21 | -15257.2 | -8159.7 +/- 4675.5 | -0.09918 | 0.03881 | 0.03562 | negative-trace focus |
| 22 | 2697.0 | 2704.7 +/- 39.8 | 0.02327 | 0.01246 | 0.01244 |  |
| 23 | 11270.0 | 11553.2 +/- 325.0 | 0.05881 | 0.05256 | 0.03362 | control |

**Read:** B2/B3/B21 remain negative under larger calibration batch (batch4) and retain negative directional S6. Controls B0/B23 remain strongly positive. Calibration mismatch does not explain away the negative-trace blocks.

### 2.2 FP32 trace audit (R06B, 30 probes, calib2) and Lanczos (R06C, 30 iters, full reorth, BF16 calib2)

| Block | BF16 R06A trace +/-SEM | FP32 trace +/-SEM | FP32 sign | Lanczos lambda_min | Lanczos lambda_max | Indefinite by endpoints? |
|---:|---:|---:|:---:|---:|---:|:---:|
| 0 | 5492.1 +/- 315.9 | 4989.1 +/- 384.1 | + | -439.72 | 980.29 | YES |
| 2 | -2108.5 +/- 2975.5 | -1211.9 +/- 2675.6 | - | -2893.20 | 3114.77 | YES |
| 3 | -2781.5 +/- 2272.6 | 799.4 +/- 2006.5 | + | -3201.80 | 1854.53 | YES |
| 21 | -8159.7 +/- 4675.5 | -11240.9 +/- 4675.0 | - | -3661.94 | 3941.49 | YES |
| 23 | 11553.2 +/- 325.0 | 10928.6 +/- 153.4 | + | -23.18 | 921.89 | YES |

**P3 interpretation (safe):**
- B21: negative trace persists in BF16 batch4 and in FP32 (-11241 +/- 4675; same sign, wide SEM) and Lanczos endpoints are strongly two-sided (-3662, +3941). => negative-trace evidence is robust; endpoint evidence consistent with indefiniteness (not BF16-only artifact).
- B2: BF16 batch4 negative (-2109 +/- 2975) but FP32 is -1212 +/- 2676 (CI crosses 0). Lanczos endpoints strongly two-sided (-2893, +3115). => curvature is mixed/indefinite by endpoints; trace sign unstable under FP32/low-probe noise.
- B3: BF16 batch4 negative (-2781 +/- 2274) but FP32 flips to +799 +/- 2007 (CI crosses 0). Lanczos endpoints two-sided (-3202, +1855). => indefinite by endpoints but trace sign not robust across dtype/probe setting; negative BF16 trace alone was not reliable for this block.
- B0: BF16/FP32 trace strongly positive (+5492 / +4989), but Lanczos gives a small negative endpoint (-440) with larger positive (+980). Not claimed indefinite in harmful sense; small negative tail possible.
- B23: positive trace BF16/FP32, Lanczos lambda_min only -23.18 (near-zero) and lambda_max +921.9. Effectively PSD-side / near-PSD by this probe.
- Overall: "indefinite" is supported for B2/B3/B21 by Lanczos endpoints; "negative trace" is robust for B21, ambiguous for B2/B3 under FP32 audit. No single scalar (trace alone) is sufficient.

## 3) P1 — Estimator ranking (eval32 + fresh holdout)

### 3.1 R03v2 estimators vs fresh holdout (test[32:64), INT4)

| Estimator | rho vs holdout dNLL b4 | 95% CI |
|---|---:|---:|
| S0_b4 | +0.052 | [-0.390, +0.513] |
| S1_b4 | +0.430 | [+0.050, +0.683] |
| S2_b4 | +0.428 | [+0.050, +0.683] |
| S3_b4 | +0.672 | [+0.336, +0.873] |
| S5_b4 | +0.023 | [-0.444, +0.593] |
| S6_b4 | +0.254 | [-0.236, +0.755] |
| S7_b4 | +0.107 | [-0.365, +0.614] |
| absgrad_b4 | +0.380 | [-0.091, +0.710] |
| S9 chunk-dir Fisher (NOT diag) | +0.617 | [+0.269, +0.829] |
| S9trace mean-eigen surrogate | +0.562 | [+0.177, +0.820] |

### 3.2 R06A batch4 Hessian vs eval32 dNLL b4

| Estimator | rho vs eval32 dNLL b4 | 95% CI |
|---|---:|---:|
| R06A trace_raw | -0.026 | [-0.490, +0.458] |
| R06A S5_b4 | +0.035 | [-0.450, +0.518] |
| R06A S6_b4 | +0.150 | [-0.339, +0.652] |
| R06A S7_b4 | +0.054 | [-0.425, +0.548] |
| R06A absgrad_b4 | +0.340 | [-0.111, +0.672] |

### 3.3 P2 forward-only/PSD proxies (S12 KL, S11 GGN) and R06D diagonal Fisher

| Estimator | rho vs eval32 b4 | CI | rho vs holdout b4 | CI |
|---|---:|---:|---:|---:|
| S12_KL_b4 | +0.790 | [+0.556,+0.913] | +0.790 | [+0.493,+0.945] |
| S11_GGN_b4 | +0.809 | [+0.602,+0.911] | +0.802 | [+0.510,+0.949] |
| R06D diagonal Fisher (true diag-F) | +0.486 | [+0.071,+0.758] | +0.643 | [+0.290,+0.847] |

INT8 note: S12_KL_b8/S11_GGN_b8 vs eval8 rho = -0.233 (CI crosses 0) -- consistent with INT8 noise floor; not used for claims.

**P1 reading (safe):** S11 GGN and S12 KL (forward-only/PSD) rank best (rho ~0.79-0.81 eval, ~0.79-0.80 holdout), comparable to S3 (holdout rho=0.672; eval 0.803 in R03v2). Diagonal Fisher (true diag-F) is moderate (0.486 eval / 0.643 holdout). Chunk-dir Fisher S9 is moderate (0.617 holdout). Raw Hessian remains near-zero/unstable even with fairer calib batch. Supports: forward/PSD proxies are fair/effective comparators; raw Hessian is not a reliable predictor here.

## 4) P2 — Distortion frontier + allocations + packed-bytes

### 4.1 Uniform frontier (eval32)

| bits | deltaNLL eval32 | source |
|---:|---:|---|
| 4 | +0.340938 | R06E |
| 5 | +0.113100 | R04v2 |
| 6 | +0.009051 | R06E |
| 7 | +0.001994 | R04v2 |
| 8 | -0.000979 | R06E |

### 4.2 Allocations (realized eval32 deltaNLL; lower better)

| avg bits | packed total (MiB) | oracle (eval-leak UB) | MCKP-S3(calib) | uniform | random0 | random1 | random2 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 5 | 218.613 | +0.069311 | +0.082289 | +0.113100 | +0.182201 | +0.144157 | +0.190738 |
| 6 | 261.27 | -0.001414 | +0.013119 | +0.009051 | +0.094612 | +0.141423 | +0.057524 |
| 7 | 303.926 | -0.010064 | +0.002288 | +0.001994 | +0.116349 | +0.062700 | +0.089420 |

### 4.3 Packed-bytes accounting (analytic; no runtime claim)

- N weight params (24 blocks, 7 linears): 357826560
- Scale overhead: 5,591,040 B (fp16, group=128), constant (0.125 bit/weight). Excludes embeddings/norms/biases.

| bits | weight bytes | +scale total bytes | MiB |
|---:|---:|---:|---:|
| 4 | 178913280 | 184504320 | 175.957 |
| 5 | 223641600 | 229232640 | 218.613 |
| 6 | 268369920 | 273960960 | 261.270 |
| 7 | 313098240 | 318689280 | 303.926 |
| 8 | 357826560 | 363417600 | 346.582 |

Matched avg-bit == matched packed bytes here because per-block weight counts are identical.

**P2 reading (safe):** Oracle (eval-leak upper bound) shows headroom vs uniform at avg5-7. Deployable S3-calib MCKP does not stably beat uniform (better avg5, worse avg6, ~same avg7). Random is much worse. Structure exists, but S3-calib does not reliably convert it into realized gain over uniform; uniform remains a strong baseline. Small negative oracle/uniform8 deltas are near-noise; do not claim better-than-BF16.

## 5) Claim boundaries / negative results

- Raw Hessian superiority: **refuted** (R03v2) and not rescued by fairer-calib R06A (trace/S6/S7 near-zero predictivity).
- Negative trace B21 is robust across BF16/FP32/Lanczos endpoints; B2/B3 are endpoint-indefinite but trace sign is FP32-sensitive -> report as mixed/indefinite evidence, not a single scalar.
- Forward/PSD proxies (KL/GGN, Fisher variants) are useful comparators; KL/GGN strong in this setup but single-model/single-corpus scope.
- Oracle allocation is upper-bound only (eval leakage). No runtime integer-only claim beyond operator-level R05.
- No generalization beyond Qwen2.5-0.5B / WikiText-2 / weight-only group128 symmetric / block-level.

## 6) Artifacts

- `runs/R06_raw.json`, `runs/R06P2_raw.json`, `runs/R06_analysis.json`, `runs/R06.stdout.txt`
- `spec/R06_PROTOCOL_FROZEN.md`, `spec/R06P2_PROTOCOL_FROZEN.md`
- `src/r06_audit.py`, `src/r06_phase2.py`, `src/r06_analyze.py`