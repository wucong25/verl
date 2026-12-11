"""Experimental PP1 construction adapter; forward/training still unverified."""
from contextlib import contextmanager
from copy import copy


@contextmanager
def per_layer_experts(args, counts):
    import mindspeed_llm.core.transformer.transformer_block as block
    if args.pipeline_model_parallel_size != 1 or args.expert_model_parallel_size != 1:
        raise ValueError("Top32 experimental builder supports PP1/EP1 only")
    counts = tuple(counts)
    if len(counts) != args.num_layers or any(type(n) is not int or n <= 0 for n in counts):
        raise ValueError("Invalid per-layer expert counts")
    original = block.build_module

    def build(spec, *pos, **kwargs):
        layer = kwargs.get("layer_number")
        if layer is None or "config" not in kwargs:
            return original(spec, *pos, **kwargs)
        if not 1 <= layer <= len(counts):
            raise ValueError(f"Invalid layer {layer}")
        config = copy(kwargs["config"])
        config.num_moe_experts = counts[layer - 1]
        config.num_experts = counts[layer - 1]
        kwargs["config"] = config
        previous = args.num_experts
        try:
            args.num_experts = counts[layer - 1]
            return original(spec, *pos, **kwargs)
        finally:
            args.num_experts = previous

    block.build_module = build
    try:
        yield
    finally:
        block.build_module = original
