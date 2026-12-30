# SLM2912 — HAWQ-V3 + LLM quantization research

Project: SLM2912 (independent research project)  
Owner: Khoa  
Status: **ACTIVE RESEARCH COMPLETE (R00-R05, Master Decision 04)** — see `runs/FINAL_SYNTHESIS_REPORT.md`

---

## 1. Mission

Nghiên cứu (và chuẩn bị thực thi) HAWQ-V3 — mixed-precision integer-only quantization — cho small language models (SLM):

- **(a)** Bằng chứng lưới (ILP + Hessian) có dự đoán mức suy giảm NLL tốt hơn phương pháp sensitivity hiện tại của MegaTok không?
- **(b)** Integer-only inference: toàn bộ graph chỉ int-mul/add/bit-shift (không FP32, không integer division), trên SLM, trên RTX 4050/6GB.

Dự án **tách biệt hoàn toàn** với MEOW-MegaTok: không nối harness, không nối registry, không share evidence/code. Chỉ dùng cùng **hardware** (RTX 4050, 6 GB, 16GB RAM, WSL2 Ubuntu 26.04) và cùng **principles** (evidence levels DOCUMENTED < SOURCE_CONFIRMED < RUNTIME_CONFIRMED, preregistration, registry, no fabrication).

**Novelty (corrected, NOT "first HAWQ on LLM"):** APTQ (Guan et al., 2024, arXiv:2402.14866) và các hướng liên quan đã áp dụng tư tưởng Hessian/second-order cho mixed-precision PTQ trên LLM. Novelty thực sự của SLM2912 là **đối chứng có kiểm soát** giữa curvature-based sensitivity (normalized average Hessian trace / top eigenvalue / directional HVP) và activation-based / forward-NLL sensitivity, trên SLM (Qwen2.5-0.5B), dưới cùng ngân sách bộ nhớ và chi phí profiling.

## 2. Target model (independent)

| Field | Value |
|---|---|
| **ID** | `qwen2.5-0.5b` |
| **HF ID** | `Qwen/Qwen2.5-0.5B` |
| **Revision** | `060db6499f32faf8b98477b0a26969ef7d8b9987` |
| **Params** | 0.49B (0.36B non-embedding) |
| **Architecture** | transformers with RoPE, SwiGLU, RMSNorm (eps 1e-6), attention QKV bias, tied word embeddings |
| **Layers** | 24 |
| **Attention** | GQA 14 Q heads / 2 KV heads (head_dim 64) |
| **Context** | 32,768 tokens (base; gen 8K) |
| **Family** | Qwen2.5 (base) — **KHÁC** SmolLM2 của MegaTok |
| **License** | Apache 2.0 |
| **Local snapshot** | `D:\uit\SLM2912\models\hf\qwen2.5-0.5b` (R00 recovered, sha256 verified) |

**R00 (2026-12-29):** snapshot tải độc lập, verify sha256 `88C14255...` (988097824 bytes). Manifest: `evidence/R00_SNAPSHOT_RECOVERY_MANIFEST.json`. Không chạy pilot/inference; không sửa MegaTok.

## 3. Deliverables

- **Literature**: `literature/` (HAWQ-V2/V3, integer-only, mixed-precision, hessian-sensitivity, P0 notes)
- **Design**: `spec/DESIGN.md` (estimators, factorial, hybrid direction, SLM risks)
- **Registry**: `registry/REGISTRY.md` (H1–H7 DRAFT, gates, frozen params)
- **Models**: `registry/MODELS.json` (revision-pinned)
- **Docs**: `CHARTER.md`, `RESEARCH_MAP.md`, `AGENTS.md`, `harness/spec/HARNESS_SKELETON.md`

## 4. Constraints (local, hardware)

- 1 resident local model at a time trên 6 GB RTX 4050.
- No paid API benches. Không unreviewed remote install scripts.
- One writer per file. Keep Pi/OpenCode configs isolated.
- No model-in-flight sharing with concurrent MegaTok/Harness-Lab runner.
- Không modify MEOW-MegaTok/MEOW-Harness-Lab.

## 5. Evidence rules

- Evidence Level: `DOCUMENTED < SOURCE_CONFIRMED < RUNTIME_CONFIRMED`. Never promote a claim across levels without evidence.
- Registry claims: độc lập, có evidence tag. `UNVERIFIED`/`UNSUPPORTED` là câu trả lời hợp lệ.
- Failing/negative findings được preserve.

## 6. Non-goals (v0.1)

- Không triển khai TVM.
- Không dùng 7B models.
- Không tạo HCMARO/MEOW Research Harness mới.
- Không modify MEOW projects.
- Không ghi nhầm additive sensitivity thành lower bound (additive = ADDITIVE_PROXY).

## 7. Next gates

- G1: Literatures confirmed (P0 abstracts verified; LLM-MQ PDF + full reads pending)
- G2: Qwen2.5-0.5B model card + revision pin confirmed (R00 done; card fields pending)
- G3: ILP objective spec confirmed (paper-accurate draft in DESIGN.md)
- G4: Integer-only inference spec confirmed (design-level)
- G5: Pilot execution (**NOT APPROVED**)

## 8. Status (interim review)

| Dimension | Status |
|---|---|
| Model selection | Keep Qwen2.5-0.5B @ revision 060db6499f32faf8b98477b0a26969ef7d8b9987 |
| Snapshot integrity | **RECOVERED (R00, 2026-12-29)** — sha256 88C14255... verified; manifest written |
| Literature coverage | IN PROGRESS — R01 matrix/gaps drafted (`spec/R01_LITERATURE_MATRIX_AND_GAPS.md`); APTQ+inter-layer-deps+SliM-LLM+I-BERT HTML deep-read done; LLM-MQ PDF still unread |
| Mathematical formulation | IN PROGRESS — corrected: HAWQ-V3 uses average Hessian trace (HAWQ-V2 Eq. 2.11), ILP Eqs 8–11, dyadic INT32+shift |
| Hypotheses | DRAFT — H1–H7; hybrid tracked as direction only |
| Preregistration | NOT FROZEN |
| G5 execution | **NOT APPROVED** |
