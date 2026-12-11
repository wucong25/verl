"""Native TP checkpoint export, isolated DeepSeek V4 model adaptation."""
import torch
from .llm_mapping import checkpoint_sources

_DTYPES = {"BF16": torch.bfloat16, "F32": torch.float32,
           "F16": torch.float16, "I64": torch.int64, "I32": torch.int32}


def export_hf_shards(named_tensors, schema, tp_rank, tp_size, group):
    """Split fused gate/up and retain native TP axis, without dense gathers.

    Every rank emits identical names in identical order. Replicated tensors
    contribute only on TP rank zero. Runtime FP32 compressors are converted to
    their original checkpoint storage dtype before snapshots/differencing.
    """
    from verl.workers.engine.spec import BlockPlacement, ShardSpec
    if not 0 <= tp_rank < tp_size:
        raise ValueError("Invalid TP rank")
    seen = set()
    for local_name, tensor in named_tensors:
        mapping = checkpoint_sources(local_name)
        offset = 0
        for hf_name, axis in mapping:
            if hf_name in seen:
                raise ValueError(f"Duplicate HF export: {hf_name}")
            seen.add(hf_name)
            full_shape = tuple(schema[hf_name]["shape"])
            shape = list(full_shape)
            origin = [0] * len(shape)
            if axis is not None:
                if shape[axis] % tp_size:
                    raise ValueError(f"Nondivisible TP shape: {hf_name}")
                shape[axis] //= tp_size
                origin[axis] = tp_rank * shape[axis]
            if len(mapping) == 1:
                local = tensor
            else:
                local = tensor.narrow(0, offset, shape[0])
                offset += shape[0]
            if tuple(local.shape) != tuple(shape):
                raise ValueError(f"{hf_name}: expected {shape}, got {tuple(local.shape)}")
            local = local.detach().to(dtype=_DTYPES[schema[hf_name]["dtype"]]).contiguous()
            placement = 0 if axis is None else BlockPlacement(tuple(shape), tuple(origin), full_shape)
            yield hf_name, local, ShardSpec(full_shape=full_shape, place=placement,
                gather_group=group, contributes=axis is not None or tp_rank == 0)
        if len(mapping) > 1 and offset != tensor.shape[0]:
            raise ValueError(f"Unexported fused rows: {local_name}")
