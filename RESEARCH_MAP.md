# SLM2912 Research Map (amended, interim review)

Project: SLM2912 · Status: **DESIGN — NOT EXECUTED**

---

## 1. Tracks (R00–R05)

| Track | Question | Method | Gate / Precondition |
|---|---|---|---|
| **R00** | Snapshot integrity recovery | Re-download Qwen/Qwen2.5-0.5B @ pinned revision; verify sha256; write manifest | Owner approved recovery (no pilot). **DONE 2026-12-29** |
| **R01** | Literature & mathematical reconstruction | HAWQ-V2/V3 + APTQ + inter-layer deps (2306.04879) + SliM-LLM + I-BERT + LLM-MQ; extract equations, assumptions, constraints | G1 |
| **R02** | Hessian feasibility (numerical stability) | power iteration, Lanczos, Hutchinson trace, directional HVP; compare estimators; handle tied-embedding block | R01 + G2 |
| **R03** | Sensitivity comparative study (factorial 2x2) | matched corpus, matched quantization, matched solver; record profiling cost; paired bootstrap on deltas | G3 + prereg frozen for this track |
| **R04** | Interaction & allocation | non-additivity (block-pair terms); ILP vs MCKP same-budget quality; hybrid sensitivity exploration (dev-only fit) | R03 evidence |
| **R05** | Dyadic arithmetic study | operator-level integer reference implementation; no division; RMSNorm/RoPE/SwiGLU risk audit | Owner approves (G5 scope) |

**Master Decision 02 gating rule:** Do NOT lock the whole R04 on Hessian superiority. If Hessian does not beat forward-NLL on held-out evaluation, lock only the superiority-claim branch and document "no evidence for superiority" (negative result preserved). Predictivity/Efficiency may still be evaluated per prereg.

## 2. Phases

| Phase | Step | Status |
|---|---|---|
| **P0** | Literature & model pin | **IN PROGRESS** (R00 done; P0 lit abstracts verified, full reads pending) |
| **P1** | Design spec & preregistration | **IN PROGRESS** (drafts exist; not frozen) |
| **P2** | ILP + Hessian spec | **NOT STARTED** |
| **P3** | Pilot execution (if owner approves) | **NOT STARTED — G5 NOT APPROVED** |
| **P4** | Evaluation & reporting | **NOT STARTED** |

## 3. Deliverables per phase

| Phase | Deliverable |
|---|---|
| **P0** | CHARTER, AGENTS, README, MODELS.json, REGISTRY, R00 manifest, literature notes |
| **P1** | RESEARCH_MAP, spec/DESIGN, frozen prereg draft (not frozen until owner approves) |
| **P2** | Hessian-based sensitivity spec/code plan, ILP solver spec |
| **P3** | Pilot runs + results (only if G5 approved) |
| **P4** | Final report + verdict |

## 4. Constraints

- RTX 4050/6GB VRAM. 1 resident model at a time.
- No paid API benches. No unreviewed remote install scripts.
- Frozen parameters: verify against actual model card before G5.
- No MegaTok/Harness-Lab modification.
