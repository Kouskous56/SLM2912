# Mixed-Precision Quantization — Background

Project: SLM2912 research document · Status: **DOCUMENTED (P0 abstracts verified; full reads pending)**

---

## 1. Why mixed precision

Uniform low-bit quantization (e.g., INT4 everywhere) can hurt sensitive layers. Mixed precision keeps sensitive layers at higher precision under a budget.

## 2. HAWQ-V3 allocation (paper-accurate)

- Objective: `min_{b_i} Σ Ω_i^(b_i)` (Hessian-trace perturbation).
- Constraints: model size / BOPS / measured latency (Eqs. 8–11, HAWQ-V3).
- Solver: ILP via PULP, <1s given precomputed sensitivities.
- Hardware-aware: uses directly measured per-layer latency on target hardware (T4/TVM in paper), not FLOPs proxy.

## 3. Relevant LLM/transformer prior art (P0)

- **APTQ (Guan et al., arXiv:2402.14866):** Hessian-trace + attention-aware mixed-precision PTQ for LLMs. Avg 4-bit, perplexity 5.22 on C4; strong prior art (novelty constraint).
- **Schaefer et al. (arXiv:2306.04879):** augments layer-wise Hessian with inter-layer dependencies; shows layer-wise Hessian can be insufficient. Evaluated on ResNet50/MobileNetV2/BERT.
- **SliM-LLM (Huang et al., arXiv:2405.14917):** salience-driven mixed-precision PTQ (group-wise), hardware-friendly; LLaMA-7B 2-bit results. Non-Hessian salience baseline family.
- **LLM-MQ (Tsinghua NICS PDF):** P0 listed, **not yet extracted/read**.

## 4. Connection to SLM2912

SLM2912 asks: on Qwen2.5-0.5B, does curvature-based allocation (with explicit estimator choice) beat forward-NLL allocation at matched memory/latency/profiling budget? Must compare under factorial design (sensitivity × solver), not confounded.

## 5. Limitations / risks

- HAWQ-V3 evidence is vision-only. Transformer/LLM transfer unverified.
- APTQ already occupies nearby LLM Hessian-mixed-precision space.
- MegaTok MCKP is a discretized DP baseline; solver parity with ILP must be demonstrated, not assumed.
