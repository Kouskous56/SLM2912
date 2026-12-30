# Integer-Only Quantization — Background

Project: SLM2912 research document · Status: **DOCUMENTED (P0 abstracts verified; full reads pending)**

---

## 1. Why integer-only matters

Simulated quantization (quantize-store, dequantize-compute in FP) hides conversion/arithmetic cost. Integer-only inference keeps the graph in integer arithmetic.

## 2. Dyadic rescaling (HAWQ-V3)

- Requantization: `q_a = Int(S_w*S_h/S_a * (q_w * q_h))` (Eq. 4).
- Dyadic constraint: `DN(S_w*S_h/S_a)=b/2^c` (Eq. 5) => `(b*x) >> c` (INT32 mul + bit-shift), no FP, no integer division.
- Residual: `q_a = DN(S_m/S_a)*q_m + DN(S_r/S_a)*q_r` (INT32). Avoids FP-residual mismatch (>90% normalized diff observed in HAWQ-V3 INT4 case).
- BN folding: freeze stats then fold; folded weights/bias quantized (bias INT32 with matched scale).

## 3. Transformer integer-only precedent

- **I-BERT (Kim et al., arXiv:2101.01321):** integer-only BERT inference; integer approximations for GELU/Softmax/LayerNorm; end-to-end no FP calculation. RoBERTa-Base/Large GLUE similar/slightly higher than FP baseline; 2.4–4.0x INT8 speedup on T4 vs FP32. Open-sourced (PyTorch).
- **Relevance gap:** Qwen2.5 uses RoPE, SwiGLU, RMSNorm, GQA, tied embeddings — different from BERT/RoBERTa (GELU/LayerNorm/absolute pos). Integer-only treatment of RoPE/SwiGLU/RMSNorm is a design risk.

## 4. Connection to SLM2912

R05 (design-level in v0.1): specify integer-only path and risk audit for Qwen2.5 components. No TVM/kernel implementation in v0.1; no claim of runtime speedup without measurement.

## 5. Limitations

- HAWQ-V3 evidence is vision CNNs; I-BERT is encoder BERT/RoBERTa.
- No measured SLM2912 integer-only kernel/runtime evidence.
- RoPE integerization and SwiGLU range behavior are unresolved design risks.
