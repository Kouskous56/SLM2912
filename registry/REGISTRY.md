# SLM2912 Registry — Hypotheses, Gates, Frozen Parameters

Project: SLM2912 · Status: **DESIGN — NOT EXECUTED** · Schema: `slm2912/registry/v1`

---

## 1. Registry schema

Mirrors MEOW-MegaTok's claim format but **độc lập registry**.

| Field | Value |
|---|---|
| schema | `slm2912/registry/v1` |
| created | 2026-12-29 |
| updated | 2026-12-29 |
| model_id | `qwen2.5-0.5b` |
| model_revision | `060db6499f32faf8b98477b0a26969ef7d8b9987` |

## 2. Hypotheses (H1-H7, DRAFT — not frozen)

| ID | Hypothesis | Source | Falsification criteria | Evidence level |
|---|---|---|---|---|
| **H1** | Mean-Hessian-eigenvalue sensitivity (HAWQ-V2/HAWQ-V3 form, `Tr(H)/n`) predicts held-out ΔNLL better than MegaTok forward-NLL sensitivity | HAWQ-V2 abstract+Eq.2.11 / HAWQ-V3 §3.4 | Paired difference in predictivity metric favors forward-NLL or is indistinguishable (see §3) | UNVERIFIED |
| **H2** | Curvature-based sensitivity generalizes better across bit-widths (e.g. INT4 vs INT8) than empirical forward-NLL measured at one setting | HAWQ-V3 mixed-precision motivation | No cross-bit-width generalization advantage on held-out folds | UNVERIFIED |
| **H3** | Directional HVP (Δw^T H Δw) predicts ΔNLL better than normalized average trace | Inter-layer dependency / second-order direction | Paired difference shows no gain or worse prediction vs trace | UNVERIFIED |
| **H4** | Inter-block interactions explain part of additive prediction error | MegaTok observation (Σ individual ΔNLL 0.7673 vs full 0.6097) | No significant block-pair interaction term on dev data | UNVERIFIED |
| **H5** | Curvature-based allocation improves NLL at same memory and profiling budget | HAWQ-V3 ILP claim (vision) | Hessian+allocation ΔNLL >= baseline+allocation at matched budget | UNVERIFIED |
| **H6** | Sensitivity differs systematically across projection types (q/k/v/o/up/gate/down) | MegaTok R05 observation | No significant difference by projection type after controlling for size | UNVERIFIED |
| **H7** | Dyadic requantization creates measurable but controllable error vs FP rescale | HAWQ-V3 / I-BERT | Dyadic error is uncontrolled or dominates quality loss under preregistered bound | UNVERIFIED |

**Critical correction (Master Decision 02):** additive sensitivity is **ADDITIVE_PROXY**, NOT a lower bound. MegaTok evidence: Σ individual ΔNLL = 0.7673 vs full ΔNLL = 0.6097 (additive > actual). Do NOT claim lower bound without proof.

**Hybrid sensitivity (tracked direction, NOT a hypothesis):** `S_i^hybrid = α*S_i^H + β*S_i^A + γ*S_i^F` may be explored after H1–H4 signals are measured. Normalize/fit α,β,γ on development data only; never on holdout. Report ablations. No acceptance claim is frozen for hybrid.

## 3. Statistical acceptance criteria (Master Decision 02 — separated)

**Do NOT use overlap of two separate CIs as a superiority test.** Use paired comparisons on the same folds/items.

| Claim | Criterion (preregister before G5) |
|---|---|
| **Predictivity** | Hessian-based metric has predictive capacity: Spearman ρ (or preregistered metric) between predicted and held-out ΔNLL is > 0 and paired bootstrap 95% CI excludes 0. |
| **Superiority** | Hessian-based metric beats forward-NLL: paired bootstrap 95% CI of (metric_H − metric_F) excludes 0 in favor of H (same folds, same budget). p < 0.05 as secondary. |
| **Efficiency** | At matched profiling budget, curvature-based method achieves >= predictivity or >= allocation quality vs forward-NLL; report budget (GPU-min, forward passes, HVP count). |

**Gating rule (Master Decision 02):** If Hessian does not beat forward-NLL, **do not lock the whole R04**; lock only the branch that claims Hessian superiority. Predictivity/Efficiency claims may still be evaluated independently if preregistered.

## 4. Gates

| Gate | Criteria | Status |
|---|---|---|
| **G1** | Literatures confirmed (HAWQ-V2/V3 + APTQ + inter-layer deps 2306.04879 + SliM-LLM + I-BERT + LLM-MQ) | IN PROGRESS — APTQ/inter-layer-deps/SliM-LLM/I-BERT/HAWQ-V2 abstract deep-read done (R01 doc). LLM-MQ PDF unread; APTQ/2306.04879 still need full PDF equation-level confirmation for normalization/budget details. |
| **G2** | Qwen2.5-0.5B model card + revision pin confirmed | IN PROGRESS — R00 snapshot verified; card fields need SOURCE_CONFIRMED pass |
| **G3** | ILP objective function spec confirmed (HAWQ-V3 paper-accurate) | IN PROGRESS — corrected in DESIGN.md; needs owner ack |
| **G4** | Integer-only inference spec confirmed (design-level; no FP32/no division) | IN PROGRESS — design-level only |
| **G5** | Pilot execution | **APPROVED (Master Decision 04)** — R02 qualification executed & RUNTIME_CONFIRMED; confirmatory freeze pending per experiment |

## 5. Frozen parameters (v0.1 — DRAFT, verify before G5)

| Parameter | Value | Source | Verified? |
|---|---|---|---|
| `model_id` | `qwen2.5-0.5b` | CHARTER.md | yes (local) |
| `model_revision` | `060db6499f32faf8b98477b0a26969ef7d8b9987` | CHARTER.md | yes |
| `bit_choices` | {4, 8, 16} | DESIGN.md | draft |
| `group_size` | 64 | MegaTok convention | **NO** — verify for Qwen2.5 |
| `eval_corpus` | 27 docs A/B (disjoint folds) | MegaTok R47 protocol | **NO** — must redefine for SLM2912 |
| `eval_window` | 512 tokens | MegaTok R47 protocol | **NO** |
| `bootstrap_reps` | 200 | MegaTok R47 protocol | draft |
| `seed` | 20261229 | CHARTER.md | draft |
| `bootstrap_method` | paired deltas on same folds/items | Master Decision 02 | draft |
| `bootstrap_CI` | percentile [2.5, 97.5] of paired difference | Master Decision 02 | draft |
| `latency_method` | L3 full-model graph (not L2 segments) | MegaTok R47 (reference) | **NO** |
| `bytes_method` | resident (packed + scales + sidecar + norms) | MegaTok R47 (reference) | **NO** |
| `solver` | DP (discretized) vs ILP (PULP) — factorial | DESIGN.md | draft |

## 5b. R02–R05 evidence status (2026-12-30, RUNTIME_CONFIRMED artifacts in runs/)

| Item | Status | Artifact |
|---|---|---|
| R02 baseline qualification | PASS (494,032,768 params; tied; NLL reproducible bitwise; peak ~988MB) | runs/R02_baseline_qualification.json |
| R02 math verification (toy) | PASS (trace rel-err 0.7%; HVP vs explicit ~1e-07) | runs/R02_math_verification.json |
| R02 Hessian feasibility Qwen | PASS feasibility (24 blocks HVP 3.18s, 2.46GB peak) | runs/R02_qwen_hessian_feasibility.json |
| R03 predictivity INT4 | All estimators ρ 0.34–0.47 (S6 best point 0.469) | runs/R03_analysis.json |
| R03 superiority vs S3 | **NOT SUPPORTED** (all paired CI ⊃ 0, INT4+INT8) | runs/R03_analysis.json |
| R04 within-block interaction | Mean +0.0023, 20/24 positive (super-additive, small) | runs/R04_raw.json |
| R04 allocation | Hessian allocs worst; activation/S3 best; uniform6 (0.008) ≫ mixed @avg6 | runs/R04_raw.json |
| R05 dyadic ratio | Rel err ≤9.5e-08; no INT32 overflow in study; no runtime claim | runs/R05_dyadic_raw.json |
| R03v2 block-level (24 blocks, calib8/eval32) | S3 ρ=0.803 INT4 best; S5 ρ=0.131, S6 ρ=0.293 — paired diffs vs S3 significantly negative (superiority refuted); S1/S2 ρ≈0.62; Fisher (S9=chunk-level directional empirical Fisher, NOT diagonal) rho=0.488; hybrid exploratory ρ=0.843 dev-fit (S3-dominated) | runs/R03v2_analysis.json + runs/R03v2_CHECKPOINT_REPORT.md |
| R04v2 frontier + verification | Negative traces blocks 2/3/21 reproduced (100 probes, new seed); uniform5/7 eval32 = 0.113/0.0020 dominate mixed allocs at matched bytes; S3 best mixed allocator, S6 worst | runs/R04v2_raw.json |
| FINAL synthesis | Q1 Hessian superiority refuted; H5 refuted; H4 small within-block interaction; H7 operator-level supported. See report. | runs/FINAL_SYNTHESIS_REPORT.md |
| R06 MD05 audit+frontier (calib-fair/FP32/Lanczos/KL/GGN/diagFisher/D-matrix) | Raw Hessian still non-predictive on fair batch + holdout; B21 negative-trace robust (FP32+Lanczos), B2/B3 endpoint-indefinite but trace sign FP32-sensitive. KL/GGN best rho~0.79-0.81; S3 strong; diagFisher moderate. Oracle headroom exists but S3-calib MCKP does not stably beat uniform; random worst. | runs/R06_CHECKPOINT_REPORT.md + runs/R06_analysis.json |
| R07 KL/GGN-as-allocator (MD05 follow-up) | Per-bit rho vs dNLL_eval: b4 KL/GGN/S3 ~0.79-0.81; degrades at higher bits (KL/GGN near 0 by b7, S3 more stable). Deployable allocators do not stably beat uniform: avg5 S3>KL/GGN>uniform; avg6 KL/GGN~uniform>S3; avg7 all ~uniform/noise. Oracle headroom exists but not captured stably. Random worst. | runs/R07_CHECKPOINT_REPORT.md + runs/R07_raw.json |


## 5c. Master Decision 05 (2026-12-30) + R06 status

- **MD05 (Independent Research Note 01):** ACTIVE. No Hessian-superiority rescue. P0: calibration-fair Hessian rerun; BF16 HVP FP32 audit (blocks 2,3,21 + controls); dataset revision pinned; weight-restoration integrity. P1: diagonal empirical Fisher (true diag-F, PSD) + KL-sensitivity S12. P2: distortion matrix D(i,b), b in {4..8} + frontier; MCKP vs uniform/random under matched theoretical bits & packed bytes. P3: if trace stays negative after FP32 audit, Lanczos top/bottom eigen + GGN-directional baseline; report lambda_min/lambda_max.
- **Terminology (MD05):** R03v2 `S9_fisher_b4` = **chunk-level directional empirical Fisher** E_c[(g_c*dW)^2] (PSD, per-chunk grad along quant direction) -- NOT diagonal Fisher. `S9trace_b4` = mean-eigen Fisher surrogate. R06 adds `R06D_diag_fisher_b4` = **diagonal empirical Fisher** sum_j dW_j^2 * E_c[g_{c,j}^2] (true diag-F, PSD).
- **R06 (DONE, RUNTIME_CONFIRMED):** P0 calib-fair Hessian rerun (batch4 fallback) still shows B2/B3/B21 negative trace; FP32 audit keeps B21 negative (-11241+/-4675) but B2/B3 trace sign becomes inconclusive (CI crosses 0) while Lanczos endpoints are two-sided for B2/B3/B21 (indefinite by endpoints). B23 near-PSD (lambda_min -23). P1: S11 GGN / S12 KL best (rho~0.79-0.81 eval & holdout), S3 strong (0.672 holdout), diag-Fisher moderate (0.486/0.643), raw Hessian near-zero. P2: oracle (eval-leak UB) shows headroom but S3-calib MCKP does not stably beat uniform; random much worse. Artifacts: `runs/R06_raw.json`, `runs/R06P2_raw.json`, `runs/R06_analysis.json`, `runs/R06_CHECKPOINT_REPORT.md`.

## 6. Evidence rules

- Evidence Level: `DOCUMENTED < SOURCE_CONFIRMED < RUNTIME_CONFIRMED`
- No claim promoted without artifact.
- Failing/negative runs preserved.
- MegaTok numbers used only as **reference context**, not as SLM2912 evidence.

