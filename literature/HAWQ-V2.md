# HAWQ-V2 — Hessian-Aware Mixed-Precision Quantization (ICML 2020)

Project: SLM2912 research document · Status: **READ/SOURCE_CONFIRMED** · Source: arXiv:1911.11693 + Zhen-Dong/HAWQ

---

## 1. Paper summary

HAWQ-V2 extends HAWQ-V1 with Hessian-based sensitivity. It provides the mathematical basis for HAWQ-V3's ILP-based bit allocation.

**Task**: mixed-precision uniform quantization where the bit-width per layer is chosen based on **Hessian information**.

**Key insight**: uniform quantization with all layers at same bit-width discards per-layer sensitivity. HAWQ-V2 uses the second-order Taylor expansion to estimate the perturbation caused by quantization, allowing bit allocation to minimize accuracy loss while targeting a memory/latency budget.

## 2. Technical methodology

- **Second-order sensitivity**: for layer `i`, perturbation ΔL from quantizing weights `W_i` at bit-width `b` is estimated as:
  ΔL_i ≈ 1/2 · tr(H_i · ΔW_i · ΔW_i^T)
  where H_i is the Hessian of the loss w.r.t. weights, ΔW_i is the quantization error.
- **Bit allocation**: minimize total perturbation Σ_i ΔL_i subject to total model size (bits) ≤ budget.
- Computes Hessian efficiently using **Hutchinson's method** / eigenvalues via power iteration — tractable for large models.

## 3. Connection to SLM2912

HAWQ-V3 is the integer-only + ILP extension; HAWQ-V2 (Hessian sensitivity) is the foundation that feeds into the ILP objective. SLM2912's core question Q1 asks whether Hessian-based sensitivity (from HAWQ-V2/HAWQ-V3) predicts actual NLL degradation better than the forward-NLL-delta approach used by MegaTok.

## 4. Known implementations

- TVM INT8/INT4 (HAWQ-V3)
- BitPack/IntQuant library (Zhen-Dong/HAWQ)
- PyTorch-based sensitivity analysis (to be verified on SLM2912)

## 5. Limitations (v0.1)

- Full mathematical details not yet extracted.
- Hessian eigenvalue computation needs multi-sample gradient traces; implementation details not yet extracted.
- Paper uses ResNets and Inception (vision models) — application to language models (transformer) not directly validated.

## 6. Source references

- arXiv:1911.11693
- GitHub: Zhen-Dong/HAWQ (MIT)
