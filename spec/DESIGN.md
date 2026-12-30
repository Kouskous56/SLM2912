# SLM2912 Design — HAWQ-V3 + LLM quantization research

Project: SLM2912 · Status: **DESIGN — NOT EXECUTED** · Source: paper + HAWQ repo + public references

---

## 1. Overall architecture (amended, interim review)

Three layers, mirroring HAWQ-V3's design:

```
Layer 1: Integer-only inference (dyadic rescaling, no FP32, no division)
Layer 2: Hessian-based sensitivity — FOUR candidates (distinguish):
  - Normalized average trace tr(H_i)/n_i (HAWQ-V2/HAWQ-V3 actual metric)
  - Top eigenvalue λ_max(H_i) (HAWQ v1, ICCV 2019 — different metric)
  - Directional Hessian-vector product (HVP) along quant error direction Δw_i
  - Forward-NLL-delta (MegaTok-style block-wise delta-NLL)
Layer 3: Constraint-satisfaction allocation (ILP vs MCKP — factorial design)
```

## 2. Four sensitivity methods (distinguish; corrected per HAWQ-V3 paper)

| Method | Formula / definition | Source / note |
|---|---|---|
| **Mean Hessian eigenvalue / "average trace"** | `Ω_i = \overline{Tr}(H_i) * ||Q(W_i)-W_i||_2^2`, where `\overline{Tr}(H_i) = (1/n_i) * Tr(H_i)` is the **average of all Hessian eigenvalues** (mean eigenvalue). HAWQ-V2 abstract states this explicitly; HAWQ-V3 cites HAWQ-V2 Eq. 2.11. | HAWQ-V2 (Dong et al., arXiv:1911.03852, abstract + §2.3 Eq. 2.11); adopted by HAWQ-V3 (arXiv:2011.10680, §3.4). **Normalization by `n_i` is required** for cross-projection comparability (Qwen2.5 k_proj 114k vs gate_proj 4.36M params). |
| **Top eigenvalue** | `Ω_i^top ≈ 1/2 * λ_max(H_i) * ||ΔW_i||_2^2` (upper-bound style) | HAWQ v1 (ICCV 2019) used top Hessian eigenvalue. NOT the same as HAWQ-V3's trace metric. |
| **Directional HVP** | `Ω_i^hvp = Δw_i^T H_i Δw_i` (exact directional curvature; computed via HVP, no explicit H) | Inter-layer dependency / second-order literature direction; curvature is exact along `Δw_i`, but Taylor loss prediction remains an approximation. |
| **Forward-NLL delta** | `S_i = mean over folds of [NLL(quantized whole block) − NLL(FP32 baseline)]` | MegaTok R47 protocol (block-wise, forward-only). |

**Critical correction (Master Decision 02 / interim review):** top eigenvalue and normalized trace are NOT equivalent. Exact identities/bounds:

```
Δw^T H Δw <= λ_max(H) * ||Δw||^2                                  (top-eigenvalue upper bound)
Δw^T H Δw = (Tr(H)/n) * ||Δw||^2  only when Δw is uniformly spread across eigenspaces
```

Three curvature approximations + forward-NLL must be implemented as **independent estimators** and compared. Do not conflate "Hessian" with a single metric.

**HAWQ-V3 actual ILP (paper-accurate, for reference):**
- Objective: `min_{b_i} Σ_{i=1}^{L} Ω_i^(b_i)` (Eq. 8)
- Constraints (choose per application): `Σ M_i^(b_i) <= SizeLimit` (Eq. 9), `Σ G_i^(b_i) <= BOPSLimit` (Eq. 10), `Σ Q_i^(b_i) <= LatencyLimit` (Eq. 11)
- `G_i^(b_i) = b_{w_i} * b_{a_i} * MAC_i` (BOPS; `b_w` and `b_a` same in HAWQ-V3)
- `Q_i^(b_i)` is **directly measured latency** per layer/bit on target hardware (not simulated)
- Solver: PULP (Roy & Mitchell, 2020), < 1s given precomputed sensitivities (paper §3.4/Appendix H)
- Tractability assumption (footnote 4): per-layer perturbations treated as independent, `Ω = Σ_i Ω_i^(b_i)` (same as HAWQ-V2); inter-layer interactions are a known limitation / research question (H4).

## 2b. Hybrid sensitivity direction (NOT a frozen hypothesis)

Owner-proposed exploration (Master Decision 02):

`S_i^hybrid = α*S_i^H + β*S_i^A + γ*S_i^F`

- `S_i^H`: Hessian curvature (one of the 3 variants above; must be named explicitly per experiment)
- `S_i^A`: Activation-aware signal (e.g. AWQ-style activation magnitude/variance or activation-weighted quantization error) — definition must be preregistered before use
- `S_i^F`: Forward-NLL degradation (MegaTok-style block-wise delta-NLL)

Rules:
- Normalize each component on **development data only** (z-score or rank; preregister choice).
- Fit `α,β,γ` on **development data only**; never tune on holdout.
- Report ablations (H-only, A-only, F-only, H+A, H+F, A+F, H+A+F).
- This is a skeleton direction for R04/R05 exploration, **not** a frozen hypothesis and not a claim.

## 3. 2x2 factorial design (sensitivity × solver)

Do NOT compare "ILP + Hessian" vs "MCKP + forward-NLL" as a single confounded contrast. Use factorial:

|  | **MCKP/DP (MegaTok-style, discretized)** | **ILP (canonical, PULP-style)** |
|---|---|---|
| **Forward-NLL (MegaTok)** | A | B |
| **Hessian (named variant)** | C | D |

- A ↔ C: sensitivity effect (same solver)
- A ↔ B: solver effect (same sensitivity)
- If both solvers solve the same objective correctly, they should not differ much; differences reveal discretization/approximation/constraint-formulation effects.

## 4. Distinguish weight-only quantization vs integer-only inference

| Aspect | Weight-only (MegaTok/GPTQ/AWQ) | Integer-only (HAWQ-V3) |
|---|---|---|
| Weights | Quantized (e.g. INT4) | Quantized (INT4/INT8) |
| Activation | FP16 (W4A16 style) | Quantized integer (INT8/INT32 accum) |
| Rescale | Dequantize → FP16 matmul | Dyadic: `DN(S_w*S_h/S_a)=b/2^c`, INT32 mul + bit-shift, no div |
| BN | FP32 (vision fold context differs) | BN stats frozen then folded; folded params quantized integer-only |
| Residual | FP16 | INT32 dyadic add (avoids >90% mismatch from FP add-then-quantize) |
| Softmax / non-linear | FP16/FP32 | Integer approximation (I-BERT direction; out of v0.1 scope) |

SLM2912 v0.1 focuses on **sensitivity-level comparison and allocation design** (not production integer-only kernel). The dyadic integer-only kernel remains a separate phase (R05), gated by G5.

## 5. SLM-specific risks (must track)

- **RMSNorm / RoPE / SwiGLU / GQA / tied embeddings**: transformer-specific; HAWQ-V3 validated on ResNet/Inception (vision). No direct evidence of transfer.
- **Tied embeddings (`lm_head` ↔ `embed_tokens`)**: quantizing one constrains the other; must be handled as a coupled constraint.
- **RoPE**: positional encoding applied in FP in standard impl; integer-only RoPE is non-trivial (flag as design risk, not solved in v0.1).
- **SwiGLU gating**: activation quantization range is sensitive; needs calibration policy.
- **GQA (14Q/2KV)**: KV heads shared across Q groups; per-head vs per-group sensitivity granularity matters.

## 6. Evidence rules

- Evidence Level: `DOCUMENTED < SOURCE_CONFIRMED < RUNTIME_CONFIRMED`
- Frozen parameters: verify against actual model card / local snapshot before G5.
- Any numeric claim must carry source (paper equation/table/section, or measured artifact path).

## 7. Non-goals (v0.1)

- Không triển khai TVM.
- Không dùng 7B models.
- Không tạo harness mới / không modify MEOW projects.
- Không chạy pilot/inference khi G5 chưa được duyệt.

## 8. Next gates

- G1: Literatures confirmed
- G2: Qwen2.5-0.5B model card + revision pin confirmed (R00 done; card details pending)
- G3: ILP objective function spec confirmed (Hessian-based, paper-accurate)
- G4: Integer-only inference spec confirmed (design-level)
- G5: Pilot execution (**NOT APPROVED**)
