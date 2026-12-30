# SLM2912 — Charter v0.3 (2026-12-29)

Project: **HAWQ-V3 + LLM quantization research** (independent research project)  
Owner: Khoa  
Status: **ACTIVE EXPERIMENTAL RESEARCH (Master Decision 04, 2026-12-29)** — R02 baseline/math/feasibility RUNTIME_CONFIRMED (`runs/R02_CHECKPOINT_REPORT.md`); R03 next.

---

## 1. Mission

Nghiên cứu (và chuẩn bị thực thi) HAWQ-V3 — mixed-precision integer-only quantization — cho small language models (SLM):

- **(a)** Bằng chứng lưới (ILP + Hessian) có dự đoán mức suy giảm NLL tốt hơn phương pháp sensitivity hiện tại của MegaTok không?
- **(b)** Integer-only inference: toàn bộ graph chỉ int-mul/add/bit-shift (không FP32, không integer division), trên SLM, trên RTX 4050/6GB.

Dự án **tách biệt hoàn toàn** với MEOW-MegaTok: không nối harness, không nối registry, không share evidence/code. Chỉ dùng cùng **hardware** (RTX 4050, 6 GB, 16GB RAM, WSL2 Ubuntu 26.04) và cùng **principles** (evidence levels DOCUMENTED < SOURCE_CONFIRMED < RUNTIME_CONFIRMED, preregistration, registry, no fabrication).

## 2. Research Questions (amended, interim review)

| ID | Question |
|---|---|
| **Q1** | Hessian-based sensitivity dự đoán mức suy giảm NLL tốt hơn phương pháp sensitivity hiện tại của MegaTok (block-wise delta-NLL) không? |
| **Q2** | Integer-only quantization (dyadic scaling, no division) trên SLM cho cùng mức quality/latency/bytes, hay tile dyadic scale/quantization có adverse effect? |
| **Q3** | Mixed-precision ILP allocation (minimize perturbation dưới constraints bộ nhớ/latency) tạo trade-off tốt hơn uniform 4-bit hoặc simple sensitivity ranking không? |
| **Q4** | Kill list: có đường quant residual/BN INT32 capture — ảnh hưởng NLL ra sao? |

**Novelty (corrected, NOT "first HAWQ on LLM"):** APTQ (Guan et al., 2024, arXiv:2402.14866) và các hướng liên quan đã định hướng áp dụng tư tưởng Hessian/second-order cho mixed-precision PTQ trên LLM. Novelty thực sự của SLM2912 là **đối chứng có kiểm soát** giữa curvature-based sensitivity (normalized average Hessian trace / top eigenvalue / directional HVP) và activation-based / forward-NLL sensitivity, trên SLM (Qwen2.5-0.5B), dưới cùng ngân sách bộ nhớ và chi phí profiling. Không tuyên bố "đầu tiên".

## 3. Target model (different SLM, independent)

| Field | Value |
|---|---|
| **ID** | `qwen2.5-0.5b` |
| **HF ID** | `Qwen/Qwen2.5-0.5B` |
| **Revision** | `060db6499f32faf8b98477b0a26969ef7d8b9987` (pinned) |
| **Params** | 0.49B (0.36B non-embedding) |
| **Architecture** | transformers with RoPE, SwiGLU, RMSNorm (eps 1e-6), attention QKV bias, tied word embeddings |
| **Layers** | 24 |
| **Attention** | GQA 14 Q heads / 2 KV heads (head_dim 64) |
| **Context** | 32,768 tokens (base; gen 8K) |
| **Family** | Qwen2.5 (base) — **KHÁC** SmolLM2 của MegaTok |
| **License** | Apache 2.0 |
| **Local snapshot (SLM2912, R00 recovered)** | `D:\uit\SLM2912\models\hf\qwen2.5-0.5b` (verified sha256 `88C142557820CCAD55BB59756BFCFCF891DE9CC6202816BD346445188A0ED342`, 988097824 bytes) |
| **R00 manifest** | `D:\uit\SLM2912\evidence\R00_SNAPSHOT_RECOVERY_MANIFEST.json` |

**Nghiêm cấm:** dùng SmolLM2-135M (model của MegaTok) cho bất kỳ R01+ nào ở dự án này.

**Snapshot note (R00, 2026-12-29):** MegaTok local snapshot blob cho revision này từng là 0 bytes (corrupted) — đã xác nhận, KHÔNG sửa MegaTok. SLM2912 đã tải snapshot độc lập và verify sha256. **KHÔNG đổi model** (không chuyển Qwen3). **KHÔNG chạy pilot/inference** cho đến khi owner duyệt G5.

## 4. Constraints (local, hardware)

- 1 resident local model at a time trên 6 GB RTX 4050.
- No paid API benches. Không unreviewed remote install scripts.
- One writer per file. Keep Pi/OpenCode configs isolated.
- No model-in-flight sharing with concurrent MegaTok/Harness-Lab runner.
- License: Apache 2.0 model + MIT HAWQ-V3 (Zhen-Dong/HAWQ) — compatible for local research.

## 5. Evidence rules

- Evidence Level: `DOCUMENTED < SOURCE_CONFIRMED < RUNTIME_CONFIRMED`. Never promote a claim across levels without evidence.
- Registry Claims: mirror MEOW-MegaTok's claim format but **độc lập registry**.
- Claims carry evidence tag; `UNVERIFIED` và `UNSUPPORTED` là câu trả lời hợp lệ.
- Hidden verifier (nếu có) không đọc được bởi evaluated agent.
- Failing runs + negative findings được preserve; timeouts, unsupported features, infra errors ghi riêng.

## 6. Non-goals (v0.1)

- Không triển khai TVM (v0.1 chỉ học + thiết kế + pilot nếu được duyệt).
- Không dùng 7B models (out of 6GB VRAM).
- Không tạo HCMARO/MEOW Research Harness mới (đó là dự án riêng).
- Không modify MEOW-MegaTok/MEOW-Harness-Lab/any existing MEOW project.
- Không ghi nhầm additive sensitivity thành lower bound (xem §4 interim review / REGISTRY).

## 7. Next gates

- G1: Literatures confirmed (P0 abstracts verified: APTQ 2402.14866, inter-layer deps 2306.04879, SliM-LLM 2405.14917, I-BERT 2101.01321; LLM-MQ PDF chưa đọc sâu)
- G2: Qwen2.5-0.5B model card + revision pin confirmed (R00 done; model-card details cần SOURCE_CONFIRMED)
- G3: ILP objective function spec confirmed (Hessian-based; corrected per HAWQ-V3)
- G4: Integer-only inference spec confirmed (no FP32, no division) — design-level only for v0.1
- G5: Pilot execution (**APPROVED per Master Decision 04**; confirmatory runs still require per-experiment frozen protocol)

## 8. Status (interim review, 2026-12-29)

| Dimension | Status |
|---|---|
| Model selection | Keep Qwen2.5-0.5B @ revision 060db6499f32faf8b98477b0a26969ef7d8b9987 |
| Snapshot integrity | **RECOVERED (R00)** — fresh download to SLM2912; sha256 verified; manifest written. MegaTok corrupted blob untouched. |
| Literature coverage | IN PROGRESS — HAWQ-V2/V3/MegaTok deep-read done; P0 abstracts verified (APTQ 2402.14866, inter-layer deps 2306.04879, SliM-LLM 2405.14917, I-BERT 2101.01321). LLM-MQ PDF not fully extracted yet. |
| Mathematical formulation | IN PROGRESS — HAWQ-V3 corrected: uses average Hessian trace (HAWQ-V2 Eq. 2.11), not top eigenvalue; ILP/Dyadic/BN details captured. |
| Hypotheses | DRAFT — H1–H7; not frozen. |
| Preregistration | NOT FROZEN |
| G5 execution | **APPROVED (MD04)** — exploratory/qualification executed (R02); confirmatory protocol freeze still pending per experiment |

## 9. Master Decision 02 (owner, 2026-12-29) — binding

- Approve R00: khôi phục snapshot + verify integrity + ghi manifest. **Không** chạy inference/pilot. **Không** làm thay đổi MegaTok.
- H1–H7 giữ DRAFT. Preregistration chuẩn bị nhưng chưa freeze. G5 chưa phê duyệt.
- Sửa 3 điểm khoa học: (1) tách Predictivity / Superiority / Efficiency; dùng paired CI của hiệu số (không dùng overlap 2 CI riêng). (2) Không khóa toàn bộ R04 nếu Hessian không vượt forward-NLL; chỉ khóa nhánh tuyên bố vượt trội. (3) Directional HVP là curvature chính xác theo hướng perturbation, nhưng Taylor loss prediction vẫn là xấp xỉ.
- Khảo sát thêm hướng Hybrid Sensitivity (`S_i^hybrid = α*S_i^H + β*S_i^A + γ*S_i^F`, normalize + fit α/β/γ chỉ trên development data, không dùng holdout tuning). Hybrid là hướng bổ sung, không phải giả thuyết đóng băng.
- P0 literature cần bổ sung: APTQ, inter-layer dependencies (`arXiv:2306.04879`), SliM-LLM (`arXiv:2405.14917`), I-BERT (`arXiv:2101.01321`), LLM-MQ (PDF).
