# SLM2912 — R06 Checkpoint Report (DRAFT)

> **Status:** DRAFT. P2 canonical from `runs/R06P2_raw.json`. P0/P1/P3 phase-1 audit (`runs/R06_raw.json`) pending (rerun after device-mismatch fix in `src/r06_audit.py`).
> **Rule:** numbers below are included only when backed by a saved JSON artifact. stdout-only observations are labeled PRE-CANONICAL.

## 0) Scope / evidence

- Project: SLM2912 (independent). Model: Qwen/Qwen2.5-0.5B rev `060db6499f32faf8b98477b0a26969ef7d8b9987`.
- Quantization: weight-only symmetric group=128 (7 linear projections per block, 24 blocks). No activation quant, no GPTQ error compensation.
- Dataset: Salesforce/wikitext wikitext-2-raw-v1, pinned revision `b08601e04326c79dfdd32d625aee71d232d685c3`.
- Eval: test[0:32] chunks x 256 tokens (eval32). Calib: validation[0:8]. Holdout: test[32:64) (R06-G, reserved for final sanity; not used for tuning).
- Evidence level: RUNTIME_CONFIRMED for saved JSON artifacts; PRE-CANONICAL for stdout-only.

## 1) Execution status

| Part | Status | Artifact |
|---|---|---|
| R06-P2 (S12/S11/D-matrix/allocations) | DONE (saved) | `runs/R06P2_raw.json` |
| R06-E/G/D (from first audit run) | PRE-CANONICAL stdout only (no JSON saved due to later crash) | `runs/R06.stdout.txt` |
| R06-A calib-fair Hessian | RERUNNING (fixed CPU/CUDA mismatch) | pending `runs/R06_raw.json` |
| R06-B FP32 trace audit | PENDING (blocked by earlier crash; rerun) | pending |
| R06-C Lanczos | PENDING (rerun) | pending |
| R06 analysis | PENDING (needs R06_raw + R06P2) | pending `runs/R06_analysis.json` |

## 2) P0 — Calibration/precision/integrity (PENDING canonical R06_raw)

**What P0 asks (MD05):** Hessian rerun with larger calib (batch8 probe, fallback batch4 on 6GB OOM), FP32 trace audit blocks {0,2,3,21,23}, Lanczos lambda_min/max, dataset pin, weight-restoration integrity.

- Dataset pin: CONFIRMED in code+P2 JSON (`revision=b08601e...`).
- Integrity/weight restoration: {{pending R06_raw confirmation}}.
- R06-A batch used: {{pending}} (expected batch4_1024tok fallback; batch8 OOM observed in stdout).
- R06-B FP32: {{pending}}.
- R06-C Lanczos: {{pending}}.
- Preliminary stdout (PRE-CANONICAL): batch8 OOM fallback to batch4; earlier run crashed at R06-A with device mismatch (fixed).

**Conclusion P0:** BLOCKED pending rerun artifact.

## 3) P1 — PSD/forward estimators (PARTIAL)

**S12 KL (forward-only, FP32) and S11 directional GGN (FD, PSD by construction), calib8, bits {4,8} — canonical P2:**

| Block | S12 KL b4 | S11 GGN b4 | S12 KL b8 | S11 GGN b8 |
|---:|---:|---:|---:|---:|
| 0 | 0.019350 | 0.038307 | 0.002474 | 0.004926 |
| 2 | 0.059638 | 0.109257 | 0.001590 | 0.003211 |
| 3 | 0.052829 | 0.083890 | 0.001584 | 0.003179 |
| 21 | 0.048284 | 0.083214 | 0.001533 | 0.003043 |
| 23 | 0.033792 | 0.065987 | 0.000686 | 0.001375 |

(Full 24-block values in `runs/R06P2_raw.json`.)

**Observation (bounded):** KL/GGN are positive for all blocks and rank harmful blocks (2,3,21,23) highly, unlike raw trace sign. This is consistent with "forward/PSD proxies track quantization harm better than raw signed curvature" but ranking-vs-eval/holdout needs `R06_analysis.json`.
**S10 diagonal empirical Fisher (R06D):** {{pending R06_raw}}.

## 4) P2 — Distortion frontier + allocations (CANONICAL)

### 4.1 Uniform frontier (eval32 deltaNLL)

| bits | deltaNLL eval32 | source |
|---:|---:|---|
| 4 | +0.3409 | R06 stdout PRE-CANONICAL (R06E) |
| 5 | +0.113100 | R06P2_raw / R04v2 match |
| 6 | +0.009051 | R06P2_raw (also stdout +0.0091 PRE-CANONICAL) |
| 7 | +0.001994 | R06P2_raw / R04v2 match |
| 8 | -0.0010 | R06 stdout PRE-CANONICAL (near noise; do not claim improvement) |

### 4.2 D(i,b) selected rows (eval/calib deltaNLL)

| Block | b4 eval/calib | b5 eval/calib | b6 eval/calib | b7 eval/calib | b8 eval/calib |
|---:|---:|---:|---:|---:|---:|
| 0 | +0.007634 / +0.018511 | +0.000999 / +0.001229 | +0.001542 / +0.002840 | -0.002010 / -0.004099 | -0.002311 / -0.002945 |
| 2 | +0.042746 / +0.034760 | +0.019948 / +0.015687 | -0.000490 / +0.002374 | +0.001375 / +0.002377 | -0.001011 / -0.000847 |
| 3 | +0.032039 / +0.033377 | +0.012706 / +0.020618 | +0.003128 / -0.000495 | -0.002180 / -0.003861 | -0.000294 / -0.000724 |
| 21 | +0.038814 / +0.035429 | +0.011776 / +0.013831 | +0.004465 / +0.000458 | +0.000821 / -0.000132 | +0.000529 / -0.000580 |
| 23 | +0.052558 / +0.035831 | +0.006619 / +0.004912 | +0.002842 / +0.000992 | -0.000317 / -0.000201 | +0.000245 / -0.001134 |

Full matrix: `runs/R06P2_raw.json:D_matrix_block_bit`.

### 4.3 Allocations (realized eval32 deltaNLL)

| avg bits | packed total | oracle (eval-leak UB) | MCKP-S3(calib) | uniform | random0 | random1 | random2 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 5 | 229,232,640 B (218.61 MiB) | +0.069311 | +0.082289 | +0.113100 | +0.182201 | +0.144157 | +0.190738 |
| 6 | 273,960,960 B (261.27 MiB) | -0.001414 | +0.013119 | +0.009051 | +0.094612 | +0.141423 | +0.057524 |
| 7 | 318,689,280 B (303.93 MiB) | -0.010064 | +0.002288 | +0.001994 | +0.116349 | +0.062700 | +0.089420 |

**P2 reading (safe):** Oracle (eval-leak upper bound) shows headroom vs uniform at avg5-7. Deployable S3-calib MCKP does not stably beat uniform (better avg5, worse avg6, ~same avg7). Random is much worse. Therefore: allocation structure exists, but S3-calib does not reliably harvest it over uniform in this setup; uniform remains strong baseline.

### 4.4 Packed-bytes accounting (analytic)

- Weight params in 24 blocks: 357,826,560. Scale overhead: 5,591,040 B (fp16, group=128), constant.
- Total packed (weights+scales; excludes embed/norm/bias): 4-bit 184,504,320 B (175.957 MiB), 5-bit 229,232,640 B (218.613 MiB), 6-bit 273,960,960 B (261.270 MiB), 7-bit 318,689,280 B (303.926 MiB), 8-bit 363,417,600 B (346.582 MiB).
- Matched avg-bit == matched packed bytes here because block sizes are equal. INT5/INT7 packing/runtime not claimed.

## 5) P3 — Lanczos / FP32 / indefiniteness (PENDING)

- R06-C Lanczos (30 iters, full reorth, BF16 calib2) for {0,2,3,21,23}: {{pending}}
- R06-B FP32 trace audit for {0,2,3,21,23}: {{pending}}
- Rule (MD05): claim "indefinite" only if lambda_min < -tol and lambda_max > tol. Negative trace alone is not proof.

## 6) Claim boundaries (carry-forward)

- Do NOT claim Hessian superiority (refuted R03v2). Do NOT claim generality beyond this setup.
- Oracle is upper bound (eval leakage), not deployable.
- Negative deltas near zero (e.g. uniform8/oracle avg6/7) are noise-range; no "better than BF16" claim.
- R05 dyadic remains operator-level; no integer-only runtime claim.
- S9 naming: chunk-level directional empirical Fisher (NOT diagonal). R06D is diagonal empirical Fisher.

## 7) Next steps

1. Confirm `runs/R06_raw.json` from rerun.
2. Run analyzer -> `runs/R06_analysis.json`.
3. Fill P0/P1/P3 with canonical numbers; add CIs/rankings.
4. Promote this draft to `runs/R06_CHECKPOINT_REPORT.md`.
5. Update registry and commit/push.
