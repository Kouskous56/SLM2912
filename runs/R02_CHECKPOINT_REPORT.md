# SLM2912 — R02 Checkpoint Report (2026-12-30)

Decision: Master Decision 04 (EXECUTION APPROVED, G5 APPROVED).
Evidence level: RUNTIME_CONFIRMED for items with artifact paths below. No hypothesis accepted/rejected yet.

## 1. Baseline qualification — PASS
Artifact: `runs/R02_baseline_qualification.json` (+ `.stdout.txt`)
- Model: Qwen2.5-0.5B pinned revision, loaded `local_files_only=True`, bf16, CUDA.
- Total params 494,032,768; non-embedding est. 357,898,112; tied embeddings detected (same storage lm_head/embed).
- Inventory by module: embed 136,134,656; gate/up/down 104,595,456 each; q 19,289,088; o 19,267,584; k/v 2,755,584 each.
- Mean NLL on 4 fixed sanity texts: 2.4126771273820298; run1==run2 bitwise (max_abs_diff 0.0).
- Peak GPU alloc 1,035,969,536 bytes (~988 MB). Wall 16.7s.

Note: inventory `by_module_pattern` for q_proj (19,289,088) exceeds o_proj (19,267,584) by 21,504 = 24 layers × 896 (q_proj bias). k/v include bias similarly. Recorded as-is.

## 2. Mathematical verification (toy, analytic ground truth) — PASS
Artifact: `runs/R02_math_verification.json`
- Quadratic PSD (n=20): trace rel-err 0.0070 (500 Hutchinson probes), top-eig rel-err 1.3e-07, directional curvature exact (err 0.0), autograd HVP vs explicit max err 2.4e-07.
- Small MLP MSE (32 params): HVP vs explicit Hessian max err 1.19e-07; symmetry err 6e-08; trace rel-err 0.0157; top-eig rel-err 3.6e-07.
- Activation identity: empirical E||ΔWx||² = Tr(ΔW Cx ΔWᵀ) exactly (rel-err 0.0); diagonal-Cx approx rel-err 0.0035 on isotropic Gaussian toy.

## 3. Qwen Hessian feasibility (progressive) — PASS (feasibility), reliability NOT yet established
Artifact: `runs/R02_qwen_hessian_feasibility.json` (+ `.stdout.txt`)
Fixes required (documented, reproducible):
1. `attn_implementation="eager"` + math-SDP only (efficient/flash SDPA backward lacks 2nd derivative) — first error.
2. `retain_graph=True` on first-order grad with `create_graph=True` (Qwen/HF graph frees saved tensors otherwise) — verified in minimal debug.
3. `use_cache=False` on all feasibility forwards.
Calibration: 2 fixed texts, padded, max_len 128, bf16, loss 4.3409 (calibration slice, not eval).

| Probe | n_params | HVP mean (s) | Peak VRAM | Trace est (3 probes) |
|---|---:|---:|---:|---:|
| 1proj k layer0 | 114,816 | 0.570 | 968 MB | −17.98 |
| 1proj gate layer0 | 4,358,144 | 0.379 | 992 MB | 1,553.13 |
| 1 block (7 proj) | 14,910,592 | 0.288 | 1,033 MB | 12,091.18 |
| 3 blocks | 44,731,776 | 0.308 | 1,146 MB | 410,985.37 |
| 24 blocks | 357,854,208 | 3.177 | 2,342 MB | 611,718.42 |

### Scientific cautions (must carry into R03)
- Only **3 Hutchinson probes**: trace estimates are high-variance (k_proj negative; directional curvature on grad direction negative for gate/block probes: −76.3, −1,381.6). CE Hessian is indefinite; trace/top-eig semantics differ from PSD toy.
- Grad norms grow large when many blocks unfrozen (206.0 all-24) — calibration slice tiny (2 texts); do not interpret magnitudes yet.
- Feasibility PASS means HVP/trace is *computable* within 6GB at all scales. Estimator *reliability* (probe count, SEM, seed stability, PSD/Gauss-Newton variant) is an R03 protocol item, not proven here.

## 4. Gate state
- R02 baseline + math + feasibility: DONE (exploratory/qualification).
- R03 sensitivity comparative study: NEXT. Must freeze protocol before confirmatory run: estimator set S0–S7 (MD04), probe budget, corpus folds (dev/holdout), quantizer (INT4/INT8, group size), paired bootstrap on delta-metric.
- R04/R05: approved, gated on R03 technical gate.
- LLM-MQ full read: still pending (R01 parallel track).

## 5. Reproduction commands
```
python -I src/baseline_qualification.py --model-path models/hf/qwen2.5-0.5b --out runs/R02_baseline_qualification.json
python -I src/math_verification.py --out runs/R02_math_verification.json
python -I src/qwen_hessian_feasibility.py --model-path models/hf/qwen2.5-0.5b --out runs/R02_qwen_hessian_feasibility.json
```
Env: Python 3.11.9, torch 2.9.1+cu126, transformers 5.17.0, RTX 4050 Laptop GPU.
