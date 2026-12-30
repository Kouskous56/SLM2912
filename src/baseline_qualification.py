import argparse
import json
import os
import platform
import sys
import time
from collections import defaultdict

import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer


FIXED_TEXTS = [
    "The quick brown fox jumps over the lazy dog.",
    "In mathematics, a matrix is a rectangular array of numbers.",
    "Quantization reduces model size by using lower precision weights.",
    "The capital of France is Paris and it is known for the Eiffel Tower.",
]


def count_params(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    # non-embedding: exclude input embeddings; if tied, lm_head shares but is same tensor
    embed = model.get_input_embeddings()
    embed_n = sum(p.numel() for p in embed.parameters())
    # tied embeddings mean lm_head is not an independent parameter
    tied = False
    try:
        out = model.get_output_embeddings()
        if out is not None and embed is not None:
            tied = bool(out.weight.data_ptr() == embed.weight.data_ptr())
    except Exception:
        tied = False
    non_embedding = total - embed_n if tied else total
    by_prefix = defaultdict(int)
    for name, p in model.named_parameters():
        # group by projection/module type
        key = name
        for pat in ["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj","embed_tokens","lm_head","norm","rotary_emb"]:
            if pat in name:
                key = pat
                break
        by_prefix[key] += p.numel()
    return {
        "total_params": total,
        "trainable_params": trainable,
        "embedding_params": embed_n,
        "non_embedding_params_est": non_embedding,
        "tied_embeddings_detected": tied,
        "by_module_pattern": dict(sorted(by_prefix.items())),
    }


@torch.no_grad()
def eval_nll(model, tokenizer, texts, device):
    losses = []
    total_tokens = 0
    for text in texts:
        enc = tokenizer(text, return_tensors="pt")
        input_ids = enc["input_ids"].to(device)
        attn = enc.get("attention_mask")
        if attn is not None:
            attn = attn.to(device)
        out = model(input_ids=input_ids, attention_mask=attn, labels=input_ids)
        # loss is mean over tokens
        n_tokens = int((input_ids != tokenizer.pad_token_id).sum().item()) if tokenizer.pad_token_id is not None else input_ids.numel()
        # HF causal LM loss uses shifted labels internally; count approx = seq_len-1
        seq_len = input_ids.shape[1]
        tok_count = max(seq_len - 1, 1)
        losses.append({"text": text, "loss": float(out.loss.item()), "seq_len": seq_len, "tok_count": tok_count})
        total_tokens += tok_count
    mean_loss = sum(x["loss"] * x["tok_count"] for x in losses) / max(total_tokens, 1)
    return {"per_text": losses, "mean_nll": float(mean_loss), "total_tokens": total_tokens}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--dtype", default="bfloat16")
    args = ap.parse_args()

    t0 = time.time()
    model_path = os.path.abspath(args.model_path)
    out_path = os.path.abspath(args.out)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    dtype = getattr(torch, args.dtype)
    device = args.device

    env = {
        "python": sys.version,
        "platform": platform.platform(),
        "torch": torch.__version__,
        "transformers": __import__("transformers").__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "device": device,
        "dtype": args.dtype,
    }

    if device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.empty_cache()

    cfg = AutoConfig.from_pretrained(model_path, local_files_only=True)
    tok = AutoTokenizer.from_pretrained(model_path, local_files_only=True, use_fast=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        local_files_only=True,
        dtype=dtype,
        device_map=None,
    )
    model.eval()
    model.to(device)

    mem_after_load = None
    if device.startswith("cuda"):
        torch.cuda.synchronize()
        mem_after_load = {
            "allocated_bytes": torch.cuda.memory_allocated(),
            "reserved_bytes": torch.cuda.memory_reserved(),
            "max_allocated_bytes": torch.cuda.max_memory_allocated(),
        }

    inv = count_params(model)

    nll1 = eval_nll(model, tok, FIXED_TEXTS, device)
    nll2 = eval_nll(model, tok, FIXED_TEXTS, device)

    if device.startswith("cuda"):
        torch.cuda.synchronize()
    mem_after_eval = None
    if device.startswith("cuda"):
        mem_after_eval = {
            "allocated_bytes": torch.cuda.memory_allocated(),
            "reserved_bytes": torch.cuda.memory_reserved(),
            "max_allocated_bytes": torch.cuda.max_memory_allocated(),
        }

    # reproducibility
    per_text_equal = [a["loss"] == b["loss"] for a, b in zip(nll1["per_text"], nll2["per_text"])]
    repro = {
        "all_per_text_loss_equal": all(per_text_equal),
        "mean_nll_equal": nll1["mean_nll"] == nll2["mean_nll"],
        "max_abs_diff": max(abs(a["loss"] - b["loss"]) for a, b in zip(nll1["per_text"], nll2["per_text"])),
    }

    result = {
        "status": "OK",
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "model_path": model_path,
        "config": {
            "architectures": cfg.architectures,
            "model_type": cfg.model_type,
            "hidden_size": cfg.hidden_size,
            "intermediate_size": cfg.intermediate_size,
            "num_hidden_layers": cfg.num_hidden_layers,
            "num_attention_heads": cfg.num_attention_heads,
            "num_key_value_heads": cfg.num_key_value_heads,
            "head_dim": getattr(cfg, "head_dim", None),
            "rms_norm_eps": cfg.rms_norm_eps,
            "rope_theta": getattr(cfg, "rope_theta", None),
            "tie_word_embeddings": cfg.tie_word_embeddings,
            "vocab_size": cfg.vocab_size,
            "max_position_embeddings": cfg.max_position_embeddings,
            "hidden_act": cfg.hidden_act,
            "torch_dtype": str(cfg.torch_dtype),
        },
        "inventory": inv,
        "nll_run1": nll1,
        "nll_run2": nll2,
        "reproducibility": repro,
        "memory_after_load": mem_after_load,
        "memory_after_eval": mem_after_eval,
        "env": env,
        "wall_seconds": round(time.time() - t0, 3),
    }

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    print(json.dumps({
        "status": "OK",
        "out": out_path,
        "total_params": inv["total_params"],
        "non_embedding_params_est": inv["non_embedding_params_est"],
        "tied_embeddings_detected": inv["tied_embeddings_detected"],
        "mean_nll": nll1["mean_nll"],
        "repro_all_equal": repro["all_per_text_loss_equal"],
        "max_abs_diff": repro["max_abs_diff"],
        "max_allocated_bytes": (mem_after_eval or {}).get("max_allocated_bytes"),
        "wall_seconds": result["wall_seconds"],
    }, indent=2))


if __name__ == "__main__":
    main()
