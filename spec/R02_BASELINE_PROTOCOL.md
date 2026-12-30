# R02-0 Baseline Qualification Protocol (Exploratory/Qualification)

Status: **ACTIVE (qualification pilot, not confirmatory)**  
Date: 2026-12-29  
Model: `Qwen/Qwen2.5-0.5B` revision `060db6499f32faf8b98477b0a26969ef7d8b9987`  
Snapshot: `D:\uit\SLM2912\models\hf\qwen2.5-0.5b` (sha256 verified in R00)

## Purpose
Establish that the pinned model loads correctly, architecture/parameter inventory matches expectations, tied embeddings behave as expected, and a tiny deterministic NLL/reproducibility check runs on RTX 4050 6GB.

## Not a confirmatory experiment
- No hypothesis claim is accepted/rejected from this run.
- No sealed holdout is used/consumed.
- Data is a small fixed sanity corpus embedded in script (deterministic).

## Acceptance checks (qualification)
- Model/config/tokenizer load from local snapshot with `local_files_only=True`.
- `tie_word_embeddings==True` and `lm_head.weight` shares storage with `model.embed_tokens.weight` (or equivalent).
- Parameter inventory reported (total, non-embedding, per projection type).
- Forward loss/NLL computed on fixed text batch; two repeated runs produce identical loss (bitwise/torch-equal on same device/dtype).
- GPU peak memory recorded; no OOM.
- Evidence saved as JSON + stdout log.

## Command
`python -I src/baseline_qualification.py --model-path models/hf/qwen2.5-0.5b --out runs/R02_baseline_qualification.json`
