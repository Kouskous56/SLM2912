# R06 Interim Notes (P2 canonical + research synthesis)

Status: INTERIM (phase-1 R06 audit rerun still running; R06_raw.json not yet available). 
Evidence: `runs/R06P2_raw.json` (RUNTIME_CONFIRMED artifact, saved), `runs/R06.stdout.txt` (log), R03v2/R04v2 prior artifacts. Subagent syntheses used as guidance only (not evidence).

## 1) Confirmed R06-P2 (canonical JSON)

- Script: `src/r06_phase2.py` (`spec/R06P2_PROTOCOL_FROZEN.md`)
- Dataset pin: Salesforce/wikitext revision `b08601e04326c79dfdd32d625aee71d232d685c3`
- Base: eval32 NLL 3.2158148735761642 (matches R03v2/R04v2), calib8 NLL 2.659621477127075
- D(i,b): 24 blocks x b in {4,5,6,7,8}, fields dNLL_eval and dNLL_calib (per-block quantization, realized on eval32/calib8)
- S12 KL / S11 GGN (FP32 logits, FD GGN, PSD by construction): bits {4,8}, calib8

### 1.1 Allocation / frontier (realized eval32 deltaNLL; lower is better)

| avg bits | packed total (block weights+fp16 group128 scales) | oracle (eval-leak UB) | MCKP-S3(calib) | uniform | random0 | random1 | random2 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 5 | 229,232,640 B (218.61 MiB) | +0.069311 | +0.082289 | +0.113100 | +0.182201 | +0.144157 | +0.190738 |
| 6 | 273,960,960 B (261.27 MiB) | -0.001414 | +0.013119 | +0.009051 | +0.094612 | +0.141423 | +0.057524 |
| 7 | 318,689,280 B (303.93 MiB) | -0.010064 | +0.002288 | +0.001994 | +0.116349 | +0.062700 | +0.089420 |

Cross-check: uniform5/7 match R04v2 (0.1130999 / 0.00199367).

### 1.2 Safe reading (P2)
- Oracle uses D_eval (eval32) as DP cost => **upper bound with target leakage**, not a deployable method. Report realized values.
- Deployable S3-calib MCKP: better than uniform at avg5 (+0.0823 vs +0.1131), worse at avg6 (+0.0131 vs +0.00905), ~same at avg7 (+0.00229 vs +0.00199). => no stable win over uniform.
- Random allocations are much worse => allocation has structure; but S3-calib does not reliably convert that structure into realized gain over uniform.
- Small negative deltas (oracle avg6/7) are near noise / small eval-slice effects; do NOT claim quantized-better-than-bf16.
- Scope: 1 model (Qwen2.5-0.5B), WikiText-2, weight-only symmetric group128, block-level, 32 eval chunks.

### 1.3 Packed-bytes accounting (analytic)
- N = 357,826,560 weight params in 24 blocks (7 linear projections/block), n_i identical.
- Scale overhead (fp16, group=128): 2,795,520 groups * 2 B = 5,591,040 B constant (0.125 bit/weight).
- Payload bytes = N*b/8. Total = payload + scale. Same avg-bit => same total packed bytes here (block sizes equal).
- Excludes embeddings/norms/biases and runtime/kernel packing constraints (INT5/INT7 kernels not claimed).

## 2) P1/P3 signals available so far (pre-canonical where noted)

### 2.1 S12 KL / S11 GGN (canonical in P2 JSON, b4/b8)
Selected blocks (KL4, GGN4, KL8, GGN8): 
- B0 (control): 0.01935, 0.03831, 0.00247, 0.00493
- B2 (neg-trace): 0.05964, 0.10926, 0.00159, 0.00321
- B3 (neg-trace): 0.05283, 0.08389, 0.00158, 0.00318
- B21 (neg-trace, high S3): 0.04828, 0.08321, 0.00153, 0.00304
- B23 (high S3, positive control): 0.03379, 0.06599, 0.00069, 0.00138
Observation: KL/GGN are PSD/forward-only and positive for all; they track harmful blocks (B2/B3/21/23 high) unlike raw negative trace sign. Full ranking vs eval/holdout awaits R06_analysis.json.

### 2.2 R06 phase-1 status
- Prior audit run: E/G/D completed (stdout) but R06-A crashed on device mismatch (vlist CUDA vs hv CPU) before JSON save; B/C not reached. Fixed in `src/r06_audit.py` (vlist moved to CPU). Rerun in progress.
- stdout-observed (pre-canonical): uniform4=+0.3409, uniform6=+0.0091, uniform8=-0.0010 on eval32; holdout b4 per-block recorded (B2=0.0357, B3=0.0366, B21=0.0356, B23=0.0336, B0=0.0063).
- Need canonical R06_raw.json for: R06A batch-Hessian, R06C Lanczos lambda_min/max, R06B FP32 trace audit, R06D diagonal Fisher values.

## 3) Research synthesis (from subagents; label = synthesis, not new evidence)

- Negative trace (B2/B3/B21) is strong negative-trace evidence but not proof of indefiniteness without lambda_min < -tol < tol < lambda_max (Lanczos endpoint needed). FP32 audit controls BF16 numeric noise but not data/objective dependence.
- GGN/Fisher are PSD by construction; they cannot represent negative curvature. Disagreement with raw Hessian is expected when non-PSD residual dominates.
- HAWQ assumes curvature signal meaningful for bit allocation; LLM-MQ reports ~15% non-PSD layers in LLMs and uses first-order/Taylor sensitivity; APTQ/2306.04879 show Hessian can be used but with caveats/dependencies. SLM2912 evidence is consistent with "raw Hessian unstable/misranks under this setup" but not a universal claim.
- Report must separate: theoretical bits vs packed bytes vs scale overhead; oracle (eval-leak UB) vs deployable allocator; realized vs predicted additive cost.

## 4) Next actions when R06_raw.json arrives
1. Validate R06_raw.json (keys: R06A_hessian_bigbatch, R06C_lanczos_bf16_calib2, R06B_fp32_trace_audit, R06D_diag_fisher_b4, R06G_holdout_dNLL_b4, R06E_uniform_eval32).
2. Run `python -I src/r06_analyze.py --r06 runs/R06_raw.json --p2 runs/R06P2_raw.json --r03v2 runs/R03v2_raw.json --r04v2 runs/R04v2_raw.json --out runs/R06_analysis.json`.
3. Fill R06 checkpoint report (P0-P3, tables A-E) with canonical numbers only.
4. Update `registry/REGISTRY.md` (R06 status/evidence) and naming.
5. Commit + push evidence/docs.
