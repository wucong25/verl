"""Eager attention, grouped-GEMM and compressor adapters used by the real update."""
from functools import wraps


def install_eager_attention_dtype():
    """Keep FP32 sink/softmax arithmetic, return the attention activation dtype."""
    from mindspeed_llm.tasks.models.transformer.deepseek4.csa import DeepSeek4SelfAttention
    original = DeepSeek4SelfAttention.eager_sparse_attn
    if getattr(original, "_top32_dtype_adapter", False):
        return

    @wraps(original)
    def eager(query_states, *args, **kwargs):
        return original(query_states, *args, **kwargs).to(query_states.dtype)

    eager._top32_dtype_adapter = True
    DeepSeek4SelfAttention.eager_sparse_attn = staticmethod(eager)


def install_grouped_gemm_list_limit():
    """Use native packed weights for >128 experts; preserve every expert."""
    import torch
    import transformer_engine.pytorch.module.grouped_linear as grouped_linear
    original = grouped_linear.general_grouped_gemm
    if getattr(original, "_top32_list_adapter", False):
        return

    @wraps(original)
    def grouped_gemm(weights, inputs, group_split, *args, **kwargs):
        if isinstance(weights, (list, tuple)) and len(weights) > 128:
            if any(w.shape != weights[0].shape or w.dtype != weights[0].dtype for w in weights):
                raise ValueError("Top32 packed experts require matching shapes and dtypes")
            weights = torch.stack(weights, dim=0)
        return original(weights, inputs, group_split, *args, **kwargs)

    grouped_gemm._top32_list_adapter = True
    grouped_linear.general_grouped_gemm = grouped_gemm


def prepare_compressor_precision(model):
    """Restore MindSpeed's FP32 compressor compute weights after HF loading.

    HF stores BF16; the reference FP16Module wrapper explicitly upcasts these
    weights. Direct construction must perform that same lossless upcast.
    """
    import torch
    from mindspeed_llm.tasks.models.transformer.deepseek4.compressor import Compressor
    changed = []
    for name, module in model.named_modules():
        if isinstance(module, Compressor):
            for field in ("wkv", "wgate"):
                parameter = getattr(module, field).weight
                if parameter.dtype != torch.float32:
                    parameter.data = parameter.data.float()
                    changed.append(f"{name}.{field}.weight")
    return changed
