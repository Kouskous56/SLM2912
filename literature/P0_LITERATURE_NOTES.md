# P0 Literature Notes (abstract-level, verified 2026-12-29)

Project: SLM2912 · Status: **DOCUMENTED (arXiv metadata/abstract verified)** · Not full-paper deep reads except where noted.

Purpose: close the P0 gap from Master Decision 02 and anchor novelty/gap claims.

---

## 1. APTQ (directly relevant — novelty constraint)

- **Title:** APTQ: Attention-aware Post-Training Mixed-Precision Quantization for Large Language Models
- **Authors:** Ziyi Guan, Hantao Huang, Yupeng Su, Hong Huang, Ngai Wong, Hao Yu
- **Date:** 2024-02-21 (arXiv:2402.14866)
- **Source:** https://arxiv.org/abs/2402.14866
- **Abstract (verified):** proposes APTQ for LLMs, considering second-order information of each layer's weights and (claimed first time) nonlinear effect of attention outputs on the entire model. Uses **Hessian trace** as sensitivity metric for mixed-precision quantization. Reports avg 4-bit width with 5.22 perplexity nearly equivalent to full precision on C4; zero-shot 68.24% / 70.48% at avg bitwidth 3.8 on LLaMA-7B/13B.
- **Why it matters for SLM2912:** Direct prior art for "Hessian/second-order + mixed-precision PTQ on LLMs". This **blocks any "first to apply HAWQ to LLM" claim**. SLM2912 must position as controlled comparison (curvature estimators vs forward-NLL vs activation-aware; SLM scale; explicit budget/profiling-cost accounting), not first-application novelty.
- **What we still need (full read):** exact Hessian formulation (trace of which Hessian? per-layer? per-block? normalized by `n_i` or raw trace?), how attention-output nonlinearity is modeled, budget constraint form (ILP/MCKP/heuristic?), calibration data, whether integer-only or weight-only, code availability.
- **R01 note:** extracted method states "average Hessian trace" for ranking + ratio `R` allocation (`avg_bits=4R+2(1-R)`), not ILP size/latency/BOPS. Weight-only PTQ. No explicit `/n_i` normalization shown in extracted HTML sections.

## 2. Inter-layer dependencies (directly relevant to H4)

- **Title:** Augmenting Hessians with Inter-Layer Dependencies for Mixed-Precision Post-Training Quantization
- **Authors:** Clemens JS Schaefer, Navid Lambert-Shirzad, Xiaofan Zhang, Chiachen Chou, Tom Jablin, Jian Li, Elfie Guo, Caitlin Stanton, Siddharth Joshi, Yu Emma Wang
- **Date:** 2023-06-08 (arXiv:2306.04879)
- **Source:** https://arxiv.org/abs/2306.04879
- **Abstract (verified):** PTQ mixed-precision method assigning precisions by sensitivity; argues layer-wise Hessian is typically insufficient for ordering sensitivities and augments estimated Hessian with inter-layer dependency information. Combines second-order info + inter-layer dependencies to guide bisection search, within user-configurable accuracy degradation range. Evaluated on ResNet50, MobileNetV2, BERT; latency reductions 25.48%/21.69%/33.28% vs 16-bit baseline while maintaining 99.99% of baseline accuracy.
- **Why it matters for SLM2912:** Direct evidence that **layer-wise independent Hessian can be insufficient** (supports H4 / interaction risk). Also shows BERT transformer case (closer to SLM than ResNet). Challenges SLM2912's HAWQ-V2/V3 independence assumption.
- **What we still need (full read):** how inter-layer dependency is computed, whether it captures cross-block NLL interaction like MegaTok's additive-vs-actual gap, solver/search method, overhead.
- **R01 note:** uses raw trace `E[tr(∂^2L/∂w_i^2)]` (Hutchinson) + pairwise excess degradation; combined `E_aug = E_hessian + β*E_interlayer`, `β=E[E_hessian]/E[E_interlayer]`. Bisection search `O(b log N)`. Includes BERT (SQuAD) — transformer evidence exists.

## 3. SliM-LLM (mixed-precision LLM PTQ, salience-driven)

- **Title:** SliM-LLM: Salience-Driven Mixed-Precision Quantization for Large Language Models
- **Authors:** Wei Huang, Haotong Qin, Yangdong Liu, Yawei Li, Qinshuo Liu, Xianglong Liu, Luca Benini, Michele Magno, Shiming Zhang, Xiaojuan Qi
- **Date:** 2024-05-23 (arXiv:2405.14917)
- **Source:** https://arxiv.org/abs/2405.14917
- **Abstract (verified):** salience-driven mixed-precision PTQ allocating bit-widths group-wise. (1) Salience-Determined Bit Allocation (SBA) adaptively assigns bit-widths to groups by salience. (2) Salience-Weighted Quantizer Calibration (SQC) optimizes quantizer params with element-level salience. Structured partitioning, hardware-friendly. 2-bit LLaMA-7B: ~6x memory reduction vs FP, perplexity down 48% vs SOTA gradient-free PTQ; maintains GPU inference speed. SliM-LLM+ (gradient-based) further -35.1% perplexity. Code: https://github.com/Aaronhuang-778/SliM-LLM.
- **Why it matters for SLM2912:** Strong mixed-precision LLM PTQ baseline family (salience/activation/weight-importance driven, not Hessian-trace ILP in the HAWQ sense). Useful as `S_i^A`/salience reference for hybrid direction and as competitor baseline.
- **What we still need:** salience definition (weight magnitude? activation-weighted?), group granularity, calibration cost, relation to AWQ/GPTQ.

## 4. I-BERT (integer-only transformer inference)

- **Title:** I-BERT: Integer-only BERT Quantization
- **Authors:** Sehoon Kim, Amir Gholami, Zhewei Yao, Michael W. Mahoney, Kurt Keutzer
- **Date:** 2021-01-05 (arXiv:2101.01321)
- **Source:** https://arxiv.org/abs/2101.01321
- **Abstract (verified):** integer-only quantization scheme for Transformer models; quantizes entire inference with integer-only arithmetic. Lightweight integer-only approximations for nonlinear ops (GELU, Softmax, LayerNorm). End-to-end integer-only BERT inference without any floating point calculation. Evaluated on GLUE with RoBERTa-Base/Large; similar/slightly higher accuracy vs FP baseline. Preliminary INT8 inference speedup 2.4–4.0x on T4 vs FP32. PyTorch, open-sourced.
- **Why it matters for SLM2912:** Direct evidence that **integer-only transformer inference** is feasible (BERT/RoBERTa). Provides the nonlinear-op approximation precedent (GELU/Softmax/LayerNorm) that HAWQ-V3 (vision CNN) does not cover. Critical for R05 integer-only scope/risk.
- **What we still need:** how LayerNorm/GELU/Softmax approximations work; whether dyadic scaling matches HAWQ-V3; applicability to RoPE/SwiGLU/RMSNorm (Qwen2.5 differs from BERT).

## 5. LLM-MQ (P0 — READ 2026-12-30)

- **Title:** LLM-MQ: Mixed-precision Quantization for Efficient LLM Deployment
- **Authors:** Shiyao Li, Xuefei Ning, Ke Hong, Tengxuan Liu, Luning Wang, Xiuhong Li, Kai Zhong, Guohao Dai, Huazhong Yang, Yu Wang (Tsinghua / Infinigence-AI)
- **Venue/year:** 2023 (7-page PDF; NeurIPS'23 Efficient ML workshop lineage)
- **Source:** owner PDF (Tsinghua NICS, HTTP 403 on direct fetch) + identical copy `raw.githubusercontent.com/wln20/wln20.github.io/master/files/LLM_MQ.pdf` (downloaded, 341,502 bytes, text-extracted with pypdf).
- **Method (Eq. 1–5, §2.2):**
  - Sensitivity from **first-order Taylor**: `s_{i,b} = |g_iᵀ(W_i − Q_b(W_i))|` (Eq. 2). Explicit rationale: in LLMs ~15% of layers' Hessians are **not positive semi-definite** (not converged to a local minimum), so second-order information "struggles to show the change of loss accurately" — they deliberately use first-order only.
  - Allocation as **integer programming** (Eq. 3–5): `min Σ_{i,b} c_{i,b}·s_{i,b}` s.t. one bit-width per layer, weight-memory `Σ c·M(Q_b(W_i)) ≤ B`, bits {2,3,4}. Generic IP solver, seconds.
  - Plus: sparse outlier protection (keep 0.5% outliers FP16, quantize rest), fused dequant+GEMV CUDA-core kernels; up to 1.6× end-to-end speedup vs PyTorch FP16 on T4.
- **Scope:** weight-only mixed precision under **weight-memory budget** (no latency/BOPS constraint in formulation; no integer-only activation path).
- **Why it matters for SLM2912 (high):**
  1. It is a direct **counter-hypothesis** to Hessian superiority: first-order Taylor can be preferred precisely because LLM Hessians are often indefinite. Our R02 feasibility probes saw negative directional curvatures — consistent.
  2. Its `s_{i,b}` is exactly our **S7 first-order component** (`|gᵀΔW|`); R03 must report S7 (and its first-order part) as a named competitor, not only Hessian variants.
  3. ILP-under-memory-budget (Eq. 3–5) is a clean R04 allocation reference, simpler than HAWQ-V3's size/BOPS/latency triple constraint.
- **Evidence level:** SOURCE_CONFIRMED (full PDF text extracted; equations in §2.2).

---

## Gap summary (evidence-aware)

1. **Novelty constraint (strong):** APTQ already uses Hessian trace for mixed-precision LLM PTQ. SLM2912 cannot claim "first Hessian for LLM quantization".
2. **Independence assumption is weak:** 2306.04879 argues layer-wise Hessian insufficient and augments with inter-layer dependencies; this aligns with MegaTok additive-proxy mismatch and SLM2912 H4.
3. **Transformer integer-only exists:** I-BERT shows integer-only BERT is feasible, but Qwen2.5 components (RoPE, SwiGLU, RMSNorm, GQA, tied embeddings) differ from BERT/RoBERTa.
4. **Salience/activation baselines exist:** SliM-LLM/AWQ-family represent strong non-Hessian mixed-precision baselines; hybrid S_i^A component must be defined carefully to avoid vague "activation-aware" claim.
5. **LLM-MQ now read (§5).** Remaining G1 depth: PDF-level equation confirmation for APTQ normalization (`/n_i`) and 2306.04879 appendix details.
6. **Indefiniteness is a first-class risk (NEW):** LLM-MQ reports ~15% non-PSD layer Hessians in LLMs; SLM2912 R02 probes also produced negative directional curvatures. H1/H3 interpretation must consider Gauss-Newton/Fisher PSD surrogates and first-order Taylor (S7) as strong competitors.
