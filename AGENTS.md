# AGENTS.md - SLM2912

Project: SLM2912 (HAWQ-V3 quantization research) · Status: PREPARATION

Rules every contributor or coding agent must follow.

1. Evidence levels: DOCUMENTED < SOURCE_CONFIRMED < RUNTIME_CONFIRMED. Never promote a claim across levels without evidence.
2. Never fabricate results, token counts, source references or test outcomes. UNSUPPORTED / NOT_RUN / BLOCKED are valid answers.
3. Pin upstream harnesses, models, dependencies and configurations by exact revision before experiments.
4. Keep SLM2912 configs, credentials, sessions, workspaces and writable dirs isolated. Keep Pi/OpenCode configs isolated.
5. Do not modify existing MEOW projects (MegaTok, Harness-Lab, SLM-Lab, Triage-Lab, RCAI, AI4RTLHLS, others).
6. No paid API experiments without an approved budget. No unreviewed remote install scripts.
7. One resident local model at a time on this machine.
8. Hidden verifiers (if any) must never be readable by the evaluated agent.
9. Preserve failed runs and negative findings; report timeouts, unsupported features and infra errors separately.
10. Each agent writes only inside its assigned scope; one writer per file.
11. Do not claim a framework comparison from a single benchmark or a single model (v0.1 is single model — do not claim general).
12. Project is **INDEPENDENT** from MEOW-MegaTok: no shared harness, no shared registry, no shared bench. Reusing the same weights is allowed and read-only. Do not modify MegaTok registry/evidence/code.
13. The SLM model must be Qwen2.5-0.5B. Do NOT use SmolLM2-135M (MegaTok's model) for any R01+ experiment. Do not add any other model without owner approval.
14. Evidence must reference exact file paths and revision SHAs.

## Constraints

- RTX 4050/6GB VRAM. 1 model at a time.
- Frozen parameters: verify against actual model card before G5.
