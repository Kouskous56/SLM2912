# Hessian Sensitivity for Bit Allocation — Background

Project: SLM2912 research document · Status: **DOCUMENTED (needs deeper per-paper extraction)**

---

## 1. Why Hessian

Uniform low-bit quantization ignores per-layer sensitivity. Second-order curvature estimates how much quantization perturbation increases loss.

## 2. Metrics (must distinguish)

For layer `i` with Hessian `H_i` and quantization error `ΔW_i`:

- **HAWQ-V2/HAWQ-V3 (average trace):** `Ω_i = Tr(H̄_i) * ||Q(W_i)-W_i||_2^2`, where `Tr(H̄_i)` is average Hessian trace (mean eigenvalue) (HAWQ-V2 Eq. 2.11; used by HAWQ-V3 §3.4).
- **HAWQ v1 (top eigenvalue):** sensitivity proportional to `λ_max(H_i)` (top eigenvalue). Different metric.
- **Directional curvature (exact along perturbation):** `Δw_i^T H_i Δw_i` (HVP). Exact curvature in direction `Δw_i`; Taylor loss prediction still approximate.
- **Forward-NLL delta (MegaTok baseline):** empirical block-wise NLL delta; no curvature.

Bounds/identity:
```
Δw^T H Δw <= λ_max(H) * ||Δw||^2
Δw^T H Δw = (Tr(H)/n) * ||Δw||^2  only when Δw is uniformly spread across eigenspaces
```

## 3. Tractability

- Hutchinson trace estimator: `Tr(H) ≈ (1/m) Σ z_i^T H z_i`, `z_i~N(0,1)` (Rademacher also used).
- Top eigenvalue via power iteration / Lanczos.
- Directional HVP via autograd Hessian-vector products (no explicit H).
- HAWQ-V3 reports ~30 min for all ResNet50 layers (PyHessian, 4× RTX 6000). SLM feasibility on RTX 4050 6GB is an open question (R02).

## 4. SLM2912 implications

- Core question Q1: does curvature-based sensitivity predict held-out NLL degradation better than MegaTok forward-NLL?
- H4 risk: layer-wise independent Hessian may be insufficient; inter-layer dependencies (Schaefer et al., arXiv:2306.04879) augment Hessian for PTQ.
- APTQ (arXiv:2402.14866) already uses Hessian trace for mixed-precision LLM PTQ — novelty constraint.

## 5. References

- Dong et al., HAWQ-V2, arXiv:1911.03852.
- Yao et al., HAWQ-V3, arXiv:2011.10680.
- Guan et al., APTQ, arXiv:2402.14866.
- Schaefer et al., arXiv:2306.04879.
