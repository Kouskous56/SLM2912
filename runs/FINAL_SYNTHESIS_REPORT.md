# SLM2912 — Final Synthesis Report (2026-12-30)

Master Decision 04 execution. Model: Qwen2.5-0.5B pinned revision. All numbers RUNTIME_CONFIRMED in `runs/` artifacts cited. Single model, single quantizer family (group128 symmetric weight-only), WikiText-2 — no generality claim beyond this setup (AGENTS rule 11).

## Artifact index
| Stage | Artifact |
|---|---|
| R00 snapshot | evidence/R00_SNAPSHOT_RECOVERY_MANIFEST.json |
| R01 literature/matrix/gaps | spec/R01_LITERATURE_MATRIX_AND_GAPS.md, literature/P0_LITERATURE_NOTES.md |
| R02 baseline/math/feasibility | runs/R02_CHECKPOINT_REPORT.md (+3 JSONs) |
| R03 sensitivity v1 (proj-level) | runs/R03_CHECKPOINT_REPORT.md, runs/R03_analysis.json |
| R03v2 sensitivity (block-level) | runs/R03v2_CHECKPOINT_REPORT.md, runs/R03v2_analysis.json |
| R04 interaction/allocation v1 | runs/R04_R05_CHECKPOINT_REPORT.md, runs/R04_raw.json |
| R04v2 frontier + trace verification | runs/R04v2_raw.json |
| R05 dyadic operators | runs/R05_dyadic_raw.json |

## Answers to research questions
**Q1 — Does Hessian sensitivity predict ΔNLL degradation better than MegaTok forward-NLL? NO (in this setup).**
- Projection-level v1 (INT4): all estimators ρ≈0.34–0.47, no superiority (target-noise limited).
- Block-level v2 (INT4, calib 8×256, eval 32×256): S3 forward-NLL ρ=0.803 dominates; S5 mean-trace ρ=0.131, S6 directional ρ=0.293, S7 ρ=0.197 — paired bootstrap CIs of (ρ_est − ρ_S3) exclude 0 in S3's favor. INT8: only S3 retains signal (ρ=0.482).
- Mechanism: block Hessians are frequently indefinite — traces negative for blocks 2/3/21 in three independent measurements (R04 15 probes, R03v2 50 probes, verification 100 probes different seed: −6,564 / −4,830 / −15,257 in v2; −8,163±1,749 / −6,491±1,126 / −12,577±2,292 in verification). Raw Hessian trace/directional curvature therefore misranks exactly the most sensitive blocks. This quantitatively confirms LLM-MQ's non-PSD objection on Qwen2.5-0.5B.
- PSD surrogate (S9 chunk-level directional empirical Fisher (NOT diagonal), ρ=0.488) beats raw Hessian but still significantly below S3. Activation-weighted S1/S2 (ρ≈0.62) is the best cheap proxy; full-Cx adds nothing over diagonal here.

**Q2 — Integer-only/dyadic:** dyadic ratio approximation error ≤9.5e-08; output error dominated by requantization rounding (A8 ≤1%); no INT32 overflow in study. No integer-only runtime built or claimed; RMSNorm/SwiGLU/RoPE integer path remains open (R05 operator-level only).

**Q3 — Mixed-precision allocation:** At matched bytes, allocations guided by S3 > activation > Fisher > Hessian (S6 worst at every budget in both R04 v1 and v2). Decisively, **uniform bit-width dominates all mixed 4/8 allocations**: eval32 ΔNLL uniform5=0.113 vs best mixed avg5=0.175 (S3); uniform7=0.0020 vs best mixed avg7=0.033 (S3); (R04 eval8: uniform6=0.008 vs best mixed avg6=0.098). INT4 damage is too super-linear for estimator-guided skipping to pay off with this quantizer.

**Q4 — Interaction:** within-block super-additivity mean +0.0023 ΔNLL (20/24 blocks positive); adjacent-block pair excess ≈0 (mean +0.0004, max +0.0119 blocks 2–3); whole-model ≈ Σblocks (0.329 vs 0.338). Additive proxy error is small at block granularity in this setup.

## Hypothesis verdicts
- H1 predictivity: weak/mixed (Fisher & absgrad predict INT4; raw trace does not at block level). Superiority: **refuted** (locked per MD02).
- H2 cross-bitwidth: not supported (INT8 signal collapses for all but S3).
- H3 directional > trace: point estimates favor directional in v1, but both ≪ S3 in v2 — moot.
- H4 interaction: supported (small, within-block).
- H5 Hessian allocation improves: **refuted** (worst allocations; uniform frontier dominates).
- H6 projection-type differences: confounded by size/normalization; not formally adjudicated (block-level design superseded it).
- H7 dyadic controllable: supported at operator level.
- Hybrid: exploratory; dev-fit ρ_eval 0.843 vs S3 0.803, coefficient-dominated by S3 — no claim.

## Limitations (must accompany any external claim)
Single SLM (Qwen2.5-0.5B), WikiText-2 only, calib ≤8 chunks for Hessian/activation, weight-only symmetric group128 quantization (no GPTQ-style error compensation, no activation quantization), block-level allocation grid {4,8} in v2 ({4,8,16} v1), scalar-scale dyadic study. Hessian tooling used eager attention + retain_graph double-backward (feasible: 24-block HVP 3.18s @2.46GB peak, but ~50 probes/block).

## Practical takeaway for this hardware/model
Use forward-NLL sensitivity (or activation-diagonal as cheap proxy) for mixed-precision decisions; do not spend HVP budget on raw Hessian trace/direction for Qwen2.5-0.5B block ranking. If a single bit-width fits the budget, uniform quantization beat every mixed allocation we tried.
