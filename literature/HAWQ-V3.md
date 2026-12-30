# HAWQ-V3 — Dyadic Neural Network Quantization (ICML 2021)

Project: SLM2912 research document · Status: **READ/SOURCE_CONFIRMED (arXiv HTML+PDF extraction via subagent)** · Source: arXiv:2011.10680, PMLR 139, Zhen-Dong/HAWQ (MIT)

**Authors:** Yao, Dong, Zheng, Gholami, Yu, Tan, Wang, Huang, Wang, Mahoney, Keutzer.

---

## 1. Paper summary

**Task:** mixed-precision integer-only quantization for deep nets (vision: ResNet18/50, InceptionV3).

**Key contributions:**
- **(i) Integer-only inference**: entire computational graph in integer multiplication, addition and bit shifting — no floating point, **no integer division**. Includes BN and residual connections (typically kept FP32 in prior work).
- **(ii) ILP bit allocation**: per-layer bit precision chosen by solving an ILP that balances model perturbation vs constraints (model size, BOPS, latency). Constraints are hardware-aware and can use directly measured per-layer latency.
- **(iii) Direct hardware deployment**: INT4/INT8 uniform + mixed-precision in TVM (extended to support INT4). Measured on NVIDIA T4 (Turing Tensor Cores), TVM/CUDA 10.2.
- **(iv) No retraining required for quantization flow?** (paper reports PTQ-style with distillation variant; training details in appendix: 8-bit first/last layers, LR 1e-4, wd 1e-4, batch 128, momentum 0.99, ResNet101 teacher for distillation, BN folded after several epochs.)

**Headline results (Table 1/2):**
- ResNet50 INT8: 77.58% (vs 77.72 FP32, vs 74.90% prior integer-only [30])
- ResNet50 mixed INT4/8 (BOPS-medium, +dist): 76.73%, 18.7 MB, 154 BOPS, 1.23x speedup vs INT8
- ResNet50 mixed INT4/8 (latency-medium): 23% latency reduction vs INT8 with 76.39% (+dist)
- ResNet18 mixed INT4/8 (latency-low): 1.35x speedup, 69.72% (+dist)
- Uniform INT4 speedup 1.45–1.48x over uniform INT8 (T4)

---

## 2. Hessian sensitivity (CORRECTED)

HAWQ-V3 **uses average Hessian trace** (HAWQ-V2 metric), not top eigenvalue.

- Source formula: HAWQ-V2 (Dong et al., arXiv:1911.03852, §2.3, Eq. 2.11):
  `Ω = Σ_i Ω_i = Σ_i Tr(H_i) * ||Q(W_i) − W_i||_2^2`, where `Tr(H_i)` is the **average Hessian trace** (mean eigenvalue) for layer `i`.
- HAWQ-V3 §3.4 cites [14, Eq. 2.11] and uses this perturbation as ILP objective term.
- Derivation (HAWQ-V2): second-order Taylor; with perturbation direction assumption, layer selection by smallest `(1/n_i) * Tr(∇^2_{W_i} L(W_i*))`.
- Hessian trace estimated via Hutchinson estimator: `Tr(H) ≈ (1/m) Σ_i z_i^T H z_i`, `z_i ~ N(0,1)` i.i.d. (or Rademacher), no explicit H formed.
- Implementation: PyHessian (Yao et al., 2019). ~30 min for all ResNet50/InceptionV3 layers on 4× RTX 6000 (Appendix H).

**Distinction:** HAWQ (ICCV 2019) used **top Hessian eigenvalue**; HAWQ-V2/V3 use **average trace**. Do not conflate.

---

## 3. ILP formulation (paper §3.4, Eq. 8–11)

Search space: `L` layers, `B` bit choices per layer (`B=2` for INT4/INT8) → `B^L` configs. Tractability assumption (footnote 4): per-layer perturbations treated independent, `Ω = Σ_i Ω_i^(b_i)` (same as [13,14]).

**Objective:**
```
min_{b_i}  Σ_{i=1}^{L} Ω_i^(b_i)                                  (Eq. 8)
```

**Constraints (application-dependent):**
```
Σ_{i=1}^{L} M_i^(b_i) <= Model Size Limit                        (Eq. 9)
Σ_{i=1}^{L} G_i^(b_i) <= BOPS Limit                               (Eq. 10)
Σ_{i=1}^{L} Q_i^(b_i) <= Latency Limit                            (Eq. 11)
```

- `M_i^(b_i)`: model size of layer i at bit-width `b_i`.
- `G_i^(b_i) = b_{w_i} * b_{a_i} * MAC_i` (BOPS; `b_w` and `b_a` always same in HAWQ-V3).
- `Q_i^(b_i)`: **directly measured** layer latency for bit `b_i` on target hardware.
- Solver: open-source **PULP** (Roy & Mitchell, 2020), Python. Solves in < 1 second given precomputed sensitivity (Appendix H: <1s on 15-inch MacBook Pro). Only `B*L` sensitivity evaluations needed.
- Contrast: RL-based AutoQ/HAQ takes 10s of hours (10–50h on 4× RTX 6000).

---

## 4. Dyadic arithmetic (paper §3.1, Eq. 3–5; Appendix B)

- Fake/simulated quant: `Q(r)=Int(r/S)−Z`, `S=(r_max-r_min)/(2^b-1)`.
- Quantized MAC: `a = S_w S_h (q_w * q_h)` (Eq. 3); low-precision integer multiply, accumulate in **INT32**.
- Requantize: `q_a = Int(a/S_a) = Int(S_w*S_h/S_a * (q_w * q_h))` (Eq. 4).
- **Dyadic constraint:** `DN(S_w*S_h/S_a) = b/2^c` (Eq. 5), nearest dyadic; scaling becomes `(b * x) >> c` — **INT32 multiply + bit-shift only, no FP, no integer division**.
- INT4 values packed 8×4-bit into one INT32 for storage/communication.

---

## 5. BN folding and residual (paper §3.2–3.3)

**BN folding (§3.2, Appendix D):**
- `BN(a) = β(a − μ_B)/σ_B + γ` (Eq. 6) folded into conv: `W̄ = βW/σ`, `b̄ = γ − βμ/σ` (Eq. 16).
- BN stats are **kept updating, then frozen, then folded** (avoids double-pass of [30]).
- Folded conv weights quantized at target bit-width; bias `b̄` quantized to **INT32** with `S_b̄ = S_h * S_W̄` (Eq. 17) so integer components can be directly added.
- Unlike prior work that keeps BN params in FP32.

**Residual connection (§3.3, Appendix F):**
- FP32 residual accumulation causes mismatch: quantization is non-linear (`Int(4.4+2.4)=7` vs `Int(4.4)+Int(2.4)=6`), >90–95% normalized difference observed by last layers (ResNet50 INT4, Fig. G.1).
- HAWQ-V3 uses **INT32 for residual branch** with dyadic scaling: `q_a = DN(S_m/S_a)*q_m + DN(S_r/S_a)*q_r` (Eq. 7). Only dyadic scaling + INT32 add.
- Transition/downsampling: quantize input once to INT4, reuse for both 1×1 convs.
- Concatenation (Appendix E): pooling kept in **INT32**; `q_a = Σ DN(S_i/S_a)*q_i + DN(S_p/S_a)*q_p`.

---

## 6. Deployment / measurement

- Hardware: **NVIDIA T4 GPU** (Turing Tensor Cores), GCP VM, TVM, CUDA 10.2.
- TVM extended to support INT4; 4/8-bit direct conv schedules inspired by CUTLASS; autotuner searches thread/block/loop ordering.
- Latency = **direct hardware measurement**, average of multiple runs. Accuracy verified identical to PyTorch at hardware level (layer-by-layer, machine precision) before latency measurement.
- Paper explicitly rejects model size/FLOPs as latency proxies.

---

## 7. Connection to SLM2912

- MegaTok uses **forward-NLL-delta only** (no Hessian/curvature). HAWQ-V3 uses **average Hessian trace** as perturbation for ILP. SLM2912 asks whether curvature-based sensitivity predicts NLL degradation better than forward-NLL on an SLM.
- HAWQ-V3 is validated on **vision CNNs** (ResNet/Inception). Transfer to transformer SLM (RoPE/SwiGLU/RMSNorm/GQA/tied embeddings) is **unverified** (open research question).
- Integer-only dyadic path is design-relevant but kernel implementation is out of v0.1 scope.

## 8. Limitations / cautions

- Per-layer independence assumption ignores cross-layer interactions (SLM2912 H4).
- Hessian trace is computed on a calibration set; calibration distribution choice matters.
- No transformer/LLM evidence in this paper.
- Paper uses distillation for some mixed-precision results (`+Dist`); must not compare distill vs no-distill unfairly.
- Internal text inconsistency: intro says InceptionV3 INT8 "78.50%" but Table 1 shows 78.76% (use table).

## 9. Source references

- Yao et al., *HAWQ-V3: Dyadic Neural Network Quantization*, arXiv:2011.10680 / ICML 2021 (PMLR 139).
- Dong et al., *HAWQ-V2: Hessian Aware trace-Weighted Quantization of Neural Networks*, arXiv:1911.03852 (NeurIPS 2020) — Eq. 2.11 sensitivity source.
- Yao et al., *PyHessian*, 2020 (trace computation).
- GitHub: `Zhen-Dong/HAWQ` (MIT).
