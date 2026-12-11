"""Experimental MindSpeed-LLM arguments derived from the Top32 HF config.

This does not install or change image libraries. Model construction and training
must be verified separately. MTP is disabled for the actor/rollout comparison.
"""
import json
from pathlib import Path


def training_args(model_path, tensor_parallel=8, seq_length=128):
    hf = json.loads((Path(model_path) / "config.json").read_text())
    if hf["model_type"] != "deepseek_v4":
        raise ValueError("Expected DeepSeek V4")
    rope = hf["rope_scaling"]
    values = {
        "transformer-impl": "transformer_engine",
        "num-layers": hf["num_hidden_layers"], "hidden-size": hf["hidden_size"],
        "num-attention-heads": hf["num_attention_heads"],
        "ffn-hidden-size": hf["hidden_size"],
        "moe-ffn-hidden-size": hf["moe_intermediate_size"],
        "num-experts": hf["n_routed_experts"],
        "moe-router-topk": hf["num_experts_per_tok"],
        "moe-router-score-function": hf["scoring_func"],
        "moe-router-topk-scaling-factor": hf["routed_scaling_factor"],
        "moe-router-load-balancing-type": "none",
        "moe-router-dtype": "fp32",
        "moe-shared-expert-intermediate-size": hf["moe_intermediate_size"] * hf["n_shared_experts"],
        "moe-token-dispatcher-type": "alltoall",
        "first-k-dense-replace": -1, "moe-layer-freq": 1,
        "n-hash-layers": hf["num_hash_layers"],
        "tensor-model-parallel-size": tensor_parallel,
        "pipeline-model-parallel-size": 1, "expert-model-parallel-size": 1,
        "expert-tensor-parallel-size": tensor_parallel,
        "position-embedding-type": "deepseek4",
        "qk-head-dim": hf["head_dim"], "qk-pos-emb-head-dim": hf["qk_rope_head_dim"],
        "q-lora-rank": hf["q_lora_rank"], "o-lora-rank": hf["o_lora_rank"],
        "kv-lora-rank": hf["head_dim"], "o-groups": hf["o_groups"],
        "index-n-heads": hf["index_n_heads"], "index-head-dim": hf["index_head_dim"],
        "index-topk": hf["index_topk"],
        "sliding-window-size": hf["sliding_window"],
        "hc-mult": hf["hc_mult"], "swiglu-limit": hf["swiglu_limit"],
        "norm-epsilon": hf["rms_norm_eps"], "normalization": "RMSNorm",
        "rotary-base": hf["rope_theta"], "rope-factor": rope["factor"],
        "compress-rope-theta": hf["compress_rope_theta"],
        "original-seq-len": rope["original_max_position_embeddings"],
        "rope-scaling-original-max-position-embeddings": rope["original_max_position_embeddings"],
        "beta-fast": int(rope["beta_fast"]), "beta-slow": int(rope["beta_slow"]),
        "seq-length": seq_length, "max-position-embeddings": hf["max_position_embeddings"],
        "vocab-size": hf["vocab_size"], "padded-vocab-size": hf["vocab_size"],
        "micro-batch-size": 1, "global-batch-size": 1,
        "attention-dropout": 0, "hidden-dropout": 0,
    }
    flags = ["enable-mhc", "kv-compress", "enable-dsa-indexer", "multi-latent-attention",
             "use-mcore-models", "moe-grouped-gemm", "qk-layernorm", "use-flash-attn",
             "bf16", "sequence-parallel", "swiglu", "disable-bias-linear",
             "untie-embeddings-and-output-weights", "no-gradient-accumulation-fusion",
             "no-masked-softmax-fusion", "moe-router-enable-expert-bias"]
    result = ["--" + f for f in flags]
    result.extend(["--spec", "mindspeed_llm.tasks.models.spec.deepseek4_spec", "layer_spec"])
    for key, value in values.items():
        result.extend(["--" + key, str(value)])
    result.extend(["--compress-ratios", *map(str, hf["compress_ratios"][:hf["num_hidden_layers"]])])
    return result
