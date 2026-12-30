# SLM2912 Harness Skeleton — Design Only, NOT EXECUTED

Project: SLM2912 · Status: **DESIGN — NOT EXECUTED** · Source: paper + HAWQ repo + public references

---

## 1. Overall architecture (amended, interim review)

```
Layer 1: Integer-only inference (dyadic rescaling, no FP32, no division)
Layer 2: FOUR sensitivity estimators (distinguish):
  - Top eigenvalue λ_max(H_i) — max curvature along one direction
  - Normalized average trace: tr(H_i)/n_i
  - Directional Hessian-vector product (HVP) along quant error direction Δw_i
  - Forward-NLL-delta (MegaTok-style block-wise delta-NLL)
Layer 3: Constraint-satisfaction allocation (ILP vs MCKP — factorial design)
```

## 2. Components

### 2.1 Integer-only inference

- Dyadic rescaling (power-of-two multiplication + bit shifting)
- BN/RMSNorm fold into preceding linear (or keep in INT32)
- Residual connection in INT32
- Attention softmax in FP16 (not dyadic in v0.1)
- Tied embeddings at FP16 in v0.1

### 2.2 Four sensitivity estimators

| Method | Formula | Source |
|---|---|---|
| **Top eigenvalue** | ΔL_i ≈ 1/2 · λ_max(H_i) · ‖Δw_i‖² | HAWQ-V2/HAWQ-V3 theory |
| **Normalized trace** | ΔL_i ≈ 1/2 · (tr(H_i)/n_i) · ‖Δw_i‖² | HAWQ-V2 refinement |
| **Directional HVP** | ΔL_i ≈ 1/2 · Δw_iᵀ H_i Δw_i (exact, direction-specific) | Inter-layer dependencies paper |
| **Forward-NLL delta** | S_i = mean over folds of [NLL(quantized whole block) − NLL(FP32 baseline)] | MegaTok R47 protocol |

### 2.3 ILP vs MCKP — factorial 2x2 design

```
          | MCKP (MegaTok-style DP, emulating ILP) | ILP (canonical)
Forward-NLL | A                          | B
Hessian (any of 3 variants) | C                    | D
```

- A ↔ C: sensitivity effect (same solver)
- A ↔ B: solver effect (same sensitivity)

### 2.4 Eval harness (design-only)

- Forward pass on 27 docs (disjoint folds A/B) — verify
- Window = 512 tokens — verify
- Bytes method: resident (packed + scales + fp16 w_deq sidecar + norms) — verify
- Latency method: L3 full-model graph (not L2 segments) — verify
- Solver: DP over discretized latency buckets (emulating ILP) — verify

## 3. Deliverables per phase

- **P0**: CHARTER, AGENTS, README, MODELS.json, MODELS.js, REGISTRY.md
- **P1**: RESEARCH_MAP, spec/DESIGN, registry/REGISTRY.md, MODELS.json
- **P2**: Hessian-based sensitivity code, ILP solver spec
- **P3**: Pilot runs + results (if owner approves)
- **P4**: Final report + verdict

## 4. Constraints

- One resident local model at a time on RTX 4050/6GB
- No paid API benches. Không unreviewed remote install scripts.
- Frozen parameters: verify against actual model card before G5.

## 5. Evidence rules

- Evidence Level: `DOCUMENTED < SOURCE_CONFIRMED < RUNTIME_CONFIRMED`
- Frozen parameters: verify against actual model card before G5.
- Registry Claims: mirror MEOW-MegaTok's claim format but **独立 registry**.
- Claims carry evidence tag; `UNVERIFIED` và `UNSUPPORTED` là câu trả lời hợp lệ.
- Hidden verifier (nếu có) không đọc được bởi evaluated agent.
- Failing runs + negative findings được preserve; timeouts, unsupported features, infra errors ghi riêng.
