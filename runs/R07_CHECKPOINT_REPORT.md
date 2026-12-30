# SLM2912 — R07 Checkpoint Report (KL/GGN as allocators)

> Status: RUNTIME_CONFIRMED (`runs/R07_raw.json`, `runs/R07.stdout.txt`).
> Protocol: `spec/R07_PROTOCOL_FROZEN.md` (frozen). Same setup as R06 (Qwen2.5-0.5B rev 060db6…, WikiText-2 rev b08601e…, group128 sym weight-only, 24 blocks, calib8/eval32/holdout32-64).

## Question
Do forward/PSD proxies that rank well (S12 KL, S11 directional GGN) convert into better deployable mixed-precision allocations than S3-calib, at matched packed bytes?

## Setup
- Costs computed per block x bit {4,5,6,7,8} on calib8: `C_KL` (mean token KL(p_base||p_q), fp32), `C_GGN` (directional FD GGN v^T(diag(p)-pp^T)v, PSD), `C_S3calib` (dNLL_calib).
- Target: `D_eval(i,b)` dNLL on eval32; holdout test[32:64) used only for pre-registered confirmation (uniform, mckp_s3, mckp_kl, mckp_ggn, oracle).
- Allocations: MCKP min-cost (budget sum b_i <= avg*24) for KL/GGN/S3 + oracle(eval-leak UB, uses D_eval) + uniform + 3 seeded randoms. Realized deltaNLL measured on eval32 (all) and holdout (pre-registered only).
- Packed bytes (identical block sizes => avg-bit == packed bytes): avg5=218.61 MiB, avg6=261.27 MiB, avg7=303.93 MiB (weights+fp16 group128 scales; excludes embed/norm/bias).

## Per-bit predictivity (Spearman rho vs dNLL_eval, 24 blocks)

| bit | KL | GGN | S3calib |
|---:|---:|---:|---:|
| 4 | 0.790 | 0.809 | 0.803 |
| 5 | 0.640 | 0.642 | 0.694 |
| 6 | 0.401 | 0.401 | 0.520 |
| 7 | 0.088 | 0.088 | 0.562 |
| 8 | -0.233 | -0.233 | 0.482 |

KL/GGN are strong at high-distortion bits (4-5) but lose signal as quantization noise shrinks (7-8); S3 degrades more gracefully.

## Allocation results (realized deltaNLL; lower better)

### Eval32 (primary)
| avg | oracle (eval-leak UB) | mckp_s3calib | mckp_kl | mckp_ggn | uniform | random0 | random1 | random2 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 5 | +0.069311 | +0.082289 | +0.096718 | +0.096718 | +0.113100 | +0.133907 | +0.239231 | +0.180043 |
| 6 | -0.001414 | +0.013119 | +0.008668 | +0.008305 | +0.009051 | +0.089972 | +0.129397 | +0.072929 |
| 7 | -0.010064 | +0.002288 | +0.000751 | +0.000751 | +0.001994 | +0.107335 | +0.135499 | +0.105660 |

### Holdout test[32:64) (pre-registered confirmation)
| avg | oracle (UB) | mckp_s3calib | mckp_kl | mckp_ggn | uniform |
|---:|---:|---:|---:|---:|---:|
| 5 | +0.081780 | +0.092543 | +0.074511 | +0.074511 | +0.093922 |
| 6 | +0.001228 | +0.008263 | -0.002514 | -0.001381 | +0.006471 |
| 7 | -0.006409 | -0.004119 | +0.003985 | +0.003985 | +0.000513 |

## Reading (safe)
- **Deployable proxies do not stably beat uniform.** avg5: S3 best among deployable (0.0823) > KL/GGN (0.0967) > uniform (0.1131). avg6: KL/GGN slightly better than uniform (0.0083-0.0087 vs 0.0091) but S3 worse (0.0131). avg7: KL/GGN ~0.00075 vs uniform 0.00199 vs S3 0.00229 (all near noise). No consistent winner over uniform.
- **KL/GGN vs S3:** mixed. KL/GGN beat S3 at avg6/7 on eval but lose at avg5; holdout flips some rankings (KL/GGN best at avg5/6 holdout, S3 best at avg7 holdout). Differences are small and budget-sensitive.
- **Oracle headroom exists** (eval-leak UB) at all budgets, confirming allocation structure; but no deployable proxy tested converts it into a stable gain over uniform.
- **Random is consistently much worse**, confirming the problem is structured (not arbitrary).
- Negative small deltas (oracle/holdout) are near-noise; do not claim better-than-BF16.
- Scope: single model/corpus/quantizer family.

## Artifacts
- `runs/R07_raw.json`, `runs/R07.stdout.txt`, `spec/R07_PROTOCOL_FROZEN.md`, `src/r07_klggn_allocator.py`
