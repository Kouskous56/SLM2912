# R01 — Literature Evidence Matrix, Mathematical Reconstruction, Gaps

Project: SLM2912 · Status: **R01 IN PROGRESS (research-only)** · Date: 2026-12-29  
Owner decision: Master Decision 03 (approve R01; sequential fetch; no pilot; no prereg freeze)

---

## 0. Scope and evidence discipline

- This document synthesizes R00/R01 findings only. No inference/GPU pilot was run.
- Evidence levels: `DOCUMENTED` (paper/abstract/source read) < `SOURCE_CONFIRMED` (equation/section/table extracted) < `RUNTIME_CONFIRMED` (measured here). Most items below are DOCUMENTED/SOURCE_CONFIRMED from papers; none are RUNTIME_CONFIRMED for SLM2912.
- MegaTok numbers are **reference context only**, not SLM2912 evidence.

---

## 1. Evidence matrix (P0/P1)

| ID | Source | Year | What it actually does | Sensitivity signal | Allocation/budget | Integer-only? | Transformer/LLM? | Relevance to SLM2912 | Evidence |
|---|---|---:|---|---|---|---|---|---|---|
| L1 | HAWQ-V2 (Dong et al., arXiv:1911.03852) | 2020 | Trace-weighted mixed-precision PTQ for vision CNNs | **Average Hessian trace** (mean eigenvalue) × quantization perturbation; Hutchinson trace | Manual/ Pareto-like bit assignment under size | No (simulated) | No (ResNet/Inception) | Source of `Ω_i = Tr̄(H_i)||Q(W_i)-W_i||^2` (Eq.2.11, per subagent A extraction) | SOURCE_CONFIRMED (secondary extraction) |
| L2 | HAWQ-V3 (Yao et al., arXiv:2011.10680) | 2021 | Integer-only mixed-precision PTQ/QAT-ish calibration; TVM deploy | Average Hessian trace (from HAWQ-V2) | **ILP** (PULP), constraints: size/BOPS/latency; direct latency measure on T4 | **Yes** (dyadic, no FP/div, INT32 residual) | No (vision CNNs) | Math/spec anchor for R03/R05 | SOURCE_CONFIRMED (subagent A, paper sections/Eqs) |
| L3 | APTQ (Guan et al., arXiv:2402.14866) | 2024 | Attention-aware PTQ mixed precision for LLMs | **Hessian trace** (layer/weight-matrix ranking) + attention-aware Hessian-gradient update (OBQ/GPTQ lineage) | Rank by trace + 4/2-bit ratio `R` (`avg_bits=4R+2(1-R)`), not explicit ILP latency/BOPS | No (weight-only PTQ) | **Yes (LLaMA-7B/13B)** | **Direct novelty constraint**: Hessian-trace mixed-precision LLM PTQ already exists | SOURCE_CONFIRMED (arXiv HTML read) |
| L4 | Schaefer et al., arXiv:2306.04879 | 2023 | Augments Hessian with inter-layer dependencies for PTQ mixed precision | Hessian trace + **pairwise inter-layer excess degradation**; `E_aug = E_hessian + β*E_interlayer` | Bisection search over sensitivity-ordered list, O(b log N) | No stated integer-only kernel | **Yes (BERT/SQuAD) + ResNet/MobileNet** | Direct support for H4; challenges layer-wise independence | SOURCE_CONFIRMED (arXiv HTML read) |
| L5 | SliM-LLM (Huang et al., arXiv:2405.14917) | 2024 | Salience-driven mixed-precision PTQ for LLMs | **Salience** (weight importance; activation/Hessian-diag related per paper framing) + group-wise SBA/SQC | Group-wise bit allocation by salience ranking (KL objective) | No (weight-only; deployment-friendly) | **Yes (LLaMA/LLaMA2/OPT)** | Baseline for activation/salience component `S_i^A` and hybrid | SOURCE_CONFIRMED (abstract + HTML sections) |
| L6 | I-BERT (Kim et al., arXiv:2101.01321) | 2021 | Integer-only Transformer quantization | Not a mixed-precision sensitivity paper; focuses on integer kernels | Fixed INT8 path | **Yes** (integer-only GELU/Softmax/LayerNorm, polynomial/sqrt approximations) | **Yes (RoBERTa/BERT, GLUE)** | Integer-only feasibility precedent for Transformer; gap vs Qwen2.5 ops | SOURCE_CONFIRMED (abstract + HTML sections) |
| L7 | LLM-MQ (Li et al., Tsinghua, 2023) | 2023 | First-order Taylor sensitivity + ILP memory-budget allocation + outlier protection + GEMV kernels | `s_{i,b}=|g_iᵀ(W_i−Q_b(W_i))|` (Eq.2); explicitly rejects 2nd-order because ~15% layer Hessians non-PSD | ILP min Σc·s s.t. weight-memory ≤ B, bits {2,3,4} (Eq.3–5) | No (weight-only) | Yes (LLMs) | Counter-hypothesis to Hessian superiority; S7/absgrad competitor; R04 allocation reference | SOURCE_CONFIRMED (full PDF read 2026-12-30) |

---

## 2. P0.1 — APTQ deep-read (key facts)

Source: arXiv:2402.14866v2 HTML.

- **Problem:** LLM PTQ mixed precision under edge memory constraints.
- **Sensitivity:** "Hessian trace" used as sensitivity metric for mixed-precision quantization (Sec 3.3, Alg. 1 Step 2). Algorithm computes average Hessian trace per layer in block and ranks layers by trace values (desc) to assign 2/4-bit. Also uses attention-aware Hessian-gradient for quantization updates (Sec 3.2, Eq. 9-17) — explicitly models attention output/gradient structure (K/Q/V/O).
- **Allocation:** ratio `R` of 4-bit weights; `average bits = 4*R + 2*(1-R)` (Eq. 18). This is a **ranking + ratio** scheme, not HAWQ-V3's ILP over explicit size/latency/BOPS constraints.
- **Numerical form of trace:** paper text says "average Hessian trace"/"average trace of the Hessian matrix" for layer ranking (Sec 3.3). It does **not** show the HAWQ-V2-style explicit `Tr(H_i)/n_i * ||ΔW_i||^2` normalization equation in the extracted sections; it references HAWQ-V2 (Dong et al., 2020) for Hessian trace sensitivity assessment.
- **Scope:** weight-only PTQ (GPTQ/OBQ lineage). Calibration: 128 segments × 2048 tokens from C4; group size 128. Models: LLaMA family.
- **Not provided:** integer-only runtime, dyadic graph, latency-constrained ILP, RoPE/SwiGLU/RMSNorm/GQA-specific treatment, tied-embedding treatment.

**Implication for SLM2912:** APTQ is close prior art. SLM2912 novelty cannot be "Hessian trace for LLM mixed precision". Remaining space: controlled comparison of *estimators* (trace vs top-eig vs directional HVP vs forward-NLL vs activation-weighted), explicit profiling-budget parity, SLM architecture specifics (GQA/SwiGLU/RMSNorm/tied embeddings), and (later) integer-only/dyadic path.

## 3. P0.2 — Inter-layer dependencies (key facts)

Source: arXiv:2306.04879v1 HTML.

- **Core claim:** layer-wise Hessian is often insufficient to order layer sensitivities; inter-layer dependencies matter.
- **Metric:** `E_i^Hessian = E[tr(∂^2 L / ∂w_i^2)]` (Hutchinson). Pairwise excess degradation: `E_i^InterLayer = Σ_{j!=i} max(L(q_{ij},W_{-ij}) - L(q_i,W_{-i}) - L(q_j,W_{-j}) + L(W), 0)` (as extracted; captures non-additive loss when quantizing pairs). Combined: `E_i^AugHessian = E_i^Hessian + β * E_i^InterLayer`, with `β = E[E_i^Hessian] / E[E_i^InterLayer]`.
- **Search:** bisection over sensitivity-ordered list, `O(b log N)` model evaluations. Not ILP.
- **Finding:** Hessian-guided bisection underperforms progressive search; augmented metric improves. Early/late CNN layers and boundary transformer layers show higher inter-layer excess degradation (Fig. 3).
- **Evaluated:** ResNet50, MobileNetV2, BERT (SQuAD/ImageNet). Includes transformer.
- **No integer-only runtime.** PTQ only.

**Implication for SLM2912:** Directly supports H4 and weakens the HAWQ-V3 independence assumption (`Ω = Σ Ω_i`). Also gives a concrete form of "interaction term" to test against MegaTok additive-proxy error.

## 4. P0.3 — HAWQ-V2/V3 mathematical audit (normalized trace)

### What we can support

- **HAWQ-V2 Eq. 2.11 (per subagent A extraction, SOURCE_CONFIRMED in-session):** `Ω_i = Tr(H_i) * ||Q(W_i)-W_i||_2^2` and text states `Tr(H_i)` is the **average Hessian trace** (mean eigenvalue) for layer `i`. This means the quantity used is normalized by parameter dimension `n_i` (i.e., `Tr(H_i)/n_i` in common notation), not raw unnormalized trace sum.
- **HAWQ-V3 §3.4** uses the HAWQ-V2 perturbation metric (cites [14], Eq. 2.11) and calls it "average Hessian trace".
- **APTQ** also uses "average Hessian trace" for ranking, but does not show the explicit `/n_i` normalization in extracted sections.

### Audit conclusion (practical)

For SLM2912, we must **not assume** raw trace and average trace are interchangeable. For Qwen2.5-0.5B:

| Projection | Shape (out×in) | Params | Ratio vs k_proj |
|---|---:|---:|---:|
| q_proj | 896×896 | 802,816 | 7.0x |
| k_proj | 128×896 | 114,688 | 1.0x |
| v_proj | 128×896 | 114,688 | 1.0x |
| o_proj | 896×896 | 802,816 | 7.0x |
| gate_proj | 4864×896 | 4,358,144 | 38.0x |
| up_proj | 4864×896 | 4,358,144 | 38.0x |
| down_proj | 896×4864 | 4,358,144 | 38.0x |

(Per layer; 24 layers; head_dim=64; GQA 14Q/2KV; tied embed 136,134,656 params separate.)

Therefore R02/R03 must log **both**: raw trace sum, average trace `Tr(H_i)/n_i`, and optionally top eigenvalue / HVP. The prereg should name the primary metric explicitly. Default proposal: use **average trace** as primary (matching HAWQ-V2/3), report raw trace as sensitivity check.

## 5. P1.1 — SliM-LLM (activation/salience baseline)

Source: arXiv:2405.14917v2 HTML.

- **SBA (Salience-Determined Bit Allocation):** group-wise mixed precision. Uses group salience ranking; optimizes KL divergence of outputs under bit allocation constraint (`|G_{N-1}|=|G_{N+1}|`, average N-bit). Structured (group-wise), deployment-friendly.
- **SQC (Salience-Weighted Quantizer Calibration):** weights calibration by element-level salience.
- **Salience definition (from paper):** salience proportional to weight magnitude and trace of Hessian diagonal approximated by activation product (`H ~ 1/P Σ x_k^T x_k`, diagonal related to squared activations). Theorem links outlier activation channels to salience clustering. This is closer to **activation/weight salience** than to full Hessian trace spectrum.
- **Not** ILP latency/size constrained in HAWQ-V3 sense; not integer-only.

**Implication:** provides concrete `S_i^A` family candidate. But we must distinguish "activation magnitude" from "activation-weighted quantization error" (owner's preference).

## 6. P1.2 — I-BERT (integer-only Transformer)

Source: arXiv:2101.01321v3 HTML.

- Integer-only end-to-end for BERT/RoBERTa: MatMul/Embedding integer; GELU/Softmax/LayerNorm approximated by integer-only polynomial/algorithm.
- **GELU:** polynomial approximation (i-GELU) evaluated with integer arithmetic (Eq. 7-9, Alg. 2).
- **Softmax:** integer-only exponential approximation (i-exp) + max-shift.
- **LayerNorm:** integer sqrt via iterative algorithm (integer arithmetic).
- Uses scaling factors / requantization (integer pipeline). Reports 2.4–4.0x INT8 speedup on T4 vs FP32; accuracy similar/slightly higher than FP baseline on GLUE.
- **No** RoPE, no SwiGLU, no RMSNorm, no GQA, no tied-embedding-specific quantization analysis.

**Implication for SLM2912:** proves integer-only transformer path is feasible, but Qwen2.5 component gap is real (RMSNorm instead of LayerNorm; SwiGLU instead of GELU; RoPE not present in BERT; GQA/tied embeddings). R05 must treat these as design risks, not solved by I-BERT.

## 7. P1.3 — LLM-MQ

- Status: **UNREAD**. PDF URL provided by owner (`nicsefc.ee.tsinghua.edu.cn/...pdf`) not extracted in this pass.
- Action: fetch/read next (after this checkpoint) if still within rate-limit comfort; otherwise mark as remaining P0 gap.

## 8. Mathematical reconstruction (R01 draft)

### 8.1 Curvature-based sensitivity candidates

Let `W_i` be a layer/block weight tensor, `ΔW_i = Q(W_i)-W_i` quantization perturbation.

1. **Average Hessian-trace sensitivity (HAWQ-V2/V3 primary):**
   `Ω_i^trace = (Tr(H_i)/n_i) * ||ΔW_i||_2^2`  (mean-eigenvalue form; confirm exact notation against paper PDF when available)
2. **Top-eigenvalue upper bound (HAWQ v1 style):**
   `Ω_i^top = 1/2 * λ_max(H_i) * ||ΔW_i||_2^2` (upper bound)
3. **Directional HVP (exact directional curvature):**
   `Ω_i^hvp = ΔW_i^T H_i ΔW_i` (exact along ΔW_i; Taylor loss prediction still 2nd-order approximation)
4. **Forward-NLL delta (MegaTok baseline):**
   `S_i^nll = E_{x~D_eval}[NLL(model with Q(W_i), x) - NLL(model_fp, x)]`

Identity/bounds:
`Δw^T H Δw <= λ_max(H)||Δw||^2`; equality to average-trace form only under isotropic alignment assumption.

### 8.2 Activation-weighted quantization error (owner-requested)

Baseline form (preferred over magnitude-only):

`S_i^A = E_x[ ||ΔW_i x||_2^2 ] = Tr(ΔW_i E_x[x x^T] ΔW_i^T) = Tr(ΔW_i C_x ΔW_i^T)`, where `C_x = E[x x^T]`.

Levels to study (R02/R03 prep):
- **A0 magnitude-only:** `||ΔW_i||_F^2` (no activation) — weak baseline.
- **A1 diagonal second moment:** use diag(`C_x`) only (cheap; captures per-channel activation scale; AWQ-adjacent intuition).
- **A2 full second-moment:** use full `C_x` (captures cross-channel covariance; costlier).
- **A3 Hessian-weighted / Fisher proxy:** where valid, connect `C_x` to Gauss-Newton/Fisher approximation (only with explicit assumptions).

This gives a mathematical bridge: A2 is a local reconstruction objective; curvature methods (trace/HVP) weight perturbation by loss Hessian. They coincide only under strong assumptions.

### 8.3 ILP / allocation (HAWQ-V3 reference)

`min_{b_i in B} Σ Ω_i^(b_i)` s.t. `Σ M_i^(b_i) <= M`, `Σ G_i^(b_i) <= G`, `Σ Q_i^(b_i) <= T` (HAWQ-V3 Eqs 8-11). BOPS `G_i=b_w*b_a*MAC_i`; latency measured.

SLM2912 factorial keeps solver as independent variable (DP/MCKP vs ILP) to avoid confound.

### 8.4 Normalization audit decision (resolved for definition; not frozen)

- **HAWQ-V2 abstract (verified):** "a better sensitivity metric is to compute the average of all of the Hessian eigenvalues" (not top eigenvalue only). This is mean eigenvalue = `Tr(H_i)/n_i`.
- **HAWQ-V2 title/notation ambiguity:** paper name includes "trace-Weighted" but metric is average/mean eigenvalue. In SLM2912 docs we use **mean Hessian eigenvalue** = `\overline{Tr}(H_i)=Tr(H_i)/n_i` to avoid ambiguity.
- **APTQ:** says "average Hessian trace per layer" but extracted sections do not show explicit `/n_i`; must confirm in full PDF/equations before claiming identical normalization.
- **Inter-layer deps (2306.04879):** uses `E[tr(∂^2L/∂w_i^2)]` (raw trace expectation) — no visible per-parameter normalization in extracted equation.
- **Decision (draft):** primary metric = `\overline{Tr}(H_i)/n_i * ||ΔW_i||_2^2`; also log raw trace, top eigenvalue, HVP. Mandatory because Qwen2.5 projection sizes differ 38x (k_proj 114,688 vs gate_proj 4,358,144).
- **Status:** definition clarified; prereg choice still NOT FROZEN.

---

## 9. Research gaps (R01 answer draft)

### G-RQ1 Scientific gap
- Prior work (APTQ) already applies Hessian-trace mixed precision to LLM PTQ, but does not provide a controlled, budget-matched comparison of *which sensitivity estimator* (avg trace vs top eig vs directional HVP vs forward-NLL vs activation-weighted) best predicts held-out NLL degradation on an SLM.
- Inter-layer dependency work shows layer-wise Hessian can be insufficient, but evidence is mostly vision + BERT and not framed as NLL-prediction calibration under SLM memory/latency budgets.
- No evidence here yet for Qwen2.5-0.5B (GQA+SwiGLU+RMSNorm+RoPE+tied embeddings).

### G-RQ2 Methodological gap
- Forward-NLL (MegaTok) is empirical but expensive per configuration and may miss curvature structure.
- Hessian trace is cheap-ish but assumes local quadratic approximation and (in HAWQ-V3) layer independence.
- APTQ mixes trace ranking with attention-aware update but uses ratio allocation, not explicit hardware-latency ILP.
- Activation salience (SliM-LLM/AWQ family) captures input distribution but not loss curvature.
- Missing: a unified protocol comparing all signals on same model/corpus/budget with paired statistics.

### G-RQ3 Resource/cost gap
- HAWQ-V3 reports ~30 min for all ResNet50 layers on 4×RTX6000 (PyHessian) — not representative of RTX 4050 6GB laptop.
- SLM2912 must measure profiling budget: forward-pass count, HVP count, peak VRAM, wall-clock, and whether trace/HVP is feasible for 24-layer Qwen2.5-0.5B.
- No RUNTIME_CONFIRMED cost data yet.

### G-RQ4 Architectural gap
- Qwen2.5-0.5B specifics: GQA (14Q/2KV), SwiGLU (`gate_proj/up_proj/down_proj`), RMSNorm (eps 1e-6), RoPE (theta 1e6), tied embeddings (lm_head tied), large vocab (151936), BF16 weights.
- Risks: tied embedding couples input/output quantization; GQA makes k/v projections small (normalization matters); SwiGLU gate/up interaction; RMSNorm/RoPE integerization differs from I-BERT's LayerNorm/GELU/absolute-position BERT path.

---

## 10. H1–H7 draft refinement (still DRAFT)

| H | Draft status after R01 | Refinement |
|---|---|---|
| H1 | Keep, sharpen | Primary metric = average trace `Tr(H)/n` (proposed); report raw trace/top-eig/HVP. Compare by paired delta metric, not CI overlap. |
| H2 | Keep | Cross-bit-width generalization must be tested on same blocks/corpus; APTQ is LLM precedent but not same protocol. |
| H3 | Keep | Directional HVP may beat trace when perturbation aligns with sharp directions; 2306.04879 suggests simple layer-wise Hessian can be insufficient. |
| H4 | Strengthen motivation | MegaTok additive-proxy mismatch + 2306.04879 inter-layer excess degradation provide concrete interaction mechanism. Test pairwise/block-pair terms. |
| H5 | Keep but de-risk | "Allocation improves" only under matched budget + same solver family comparison; do not attribute solver gains to sensitivity. |
| H6 | Keep | Must control for parameter count (normalization) before claiming projection-type sensitivity difference. |
| H7 | Keep, narrow scope | Dyadic error measurable in design/math; runtime claim blocked until R05/G5-approved pilot. |

Hybrid (`S_i^hybrid = α*S_i^H + β*S_i^A + γ*S_i^F`) remains **tracked direction only**.

---

## 11. R02/R03 protocol preparation (PREP ONLY — not frozen)

### R02 (Hessian feasibility / numerical stability) — proposed protocol

- **Goal:** determine which curvature estimator is computable/reliable on RTX 4050 6GB for Qwen2.5-0.5B.
- **Estimators:** Hutchinson trace (avg/raw), top eigenvalue (power iteration), directional HVP (Δw from quantization perturbation).
- **Measurements:** VRAM peak, wall-clock, HVP/forward/backward counts, numerical stability (NaN/Inf), variance across seeds.
- **Block units:** per projection (q/k/v/o/gate/up/down) and/or per transformer block; record `n_i`.
- **Calibration/dev data:** small dev slice only (to be defined); no holdout tuning.
- **Stop condition:** if trace/HVP infeasible within budget, record UNSUPPORTED/INFEASIBLE and fall back to forward-NLL + activation baselines.

### R03 (sensitivity comparative study) — proposed factorial

- Factors: Sensitivity {trace, top-eig, HVP, forward-NLL, activation-A2} × Solver {DP/MCKP, ILP}.
- Fixed: model/revision, corpus folds, quant grid, budget metric, bootstrap method.
- Paired evaluation: same folds/items; report `Δmetric = metric_H - metric_F` bootstrap CI.
- Budgets reported: profiling GPU-min, #model forwards, #HVPs, #calibration tokens.

### Profiling budget draft (to preregister)

| Budget item | How counted | Cap (draft) |
|---|---|---|
| Forward passes | count per NLL eval | TBD after R02 smoke |
| HVPs / trace probes | count per estimator | TBD |
| GPU wall-clock | seconds, RTX 4050 | TBD |
| Peak VRAM | MB | <= 6GB resident |
| Calibration tokens | tokens | TBD |

## 12. G2 static audit (no runtime)

Source: local `models/hf/qwen2.5-0.5b/config.json` (read-only).

| Field | Value | Sensitivity implication |
|---|---|---|
| architectures | Qwen2ForCausalLM | decoder-only transformer |
| hidden_size | 896 | baseline width |
| intermediate_size | 4864 | MLP large (38x params vs k/v proj) |
| num_hidden_layers | 24 | block count for allocation |
| num_attention_heads / KV heads | 14 / 2 (GQA) | k/v_proj tiny (114,688) vs q/o (802,816); normalization critical |
| head_dim | 64 (implicit) | RoPE dimension sensitivity |
| rms_norm_eps | 1e-6 | RMSNorm integerization risk (I-BERT covered LayerNorm only) |
| rope_theta | 1,000,000 | RoPE scaling; integer/quant handling risk |
| hidden_act | silu (SwiGLU) | gate/up nonlinearity differs from GELU; activation outliers possible |
| tie_word_embeddings | true | lm_head/embed coupling constraint |
| vocab_size | 151,936 | large embedding/lm_head footprint |
| max_position_embeddings | 32,768 | calibration window must be chosen carefully |
| torch_dtype | bfloat16 | baseline numeric format |

**G2 verdict:** static audit PASS for "model is identified and architecturally characterized". Runtime behavior still UNVERIFIED.

## 13. Next actions (proposed, pending owner ack)

1. Full-read APTQ + 2306.04879 (methods/equations/appendix) — extract exact trace normalization notation and inter-layer formula details.
2. Read LLM-MQ PDF (controlled fetch) and add to matrix.
3. Read I-BERT + SliM-LLM method sections deeper for activation proxy definition and integer-op mapping to RMSNorm/SwiGLU/RoPE.
4. Draft prereg protocol fields (no freeze): metric definitions, normalization, budgets, paired bootstrap, dev/holdout split rule.
5. Prepare R02 smoke plan (no execution).

No G5. No inference/pilot. No MegaTok edits.  
