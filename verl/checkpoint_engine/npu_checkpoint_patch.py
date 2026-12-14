# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""NPU checkpoint patch fast path for the pinned vLLM 0.30.0 loader contract."""

import torch
import triton
import triton.language as tl
from vllm.model_executor.model_loader.checkpoint_weight_patch import (
    CheckpointWeightPatch,
    _load_weight_chunk,
    _validate_patch_structure,
)
from vllm.model_executor.model_loader.checkpoint_weight_patch import (
    load_checkpoint_weight_patches as _native_load,
)


@triton.jit
def _check_one(Indices, Values, Tiles, N, Total, Row, Slots, BLOCK: tl.constexpr):
    tile = tl.program_id(0)
    x = tile * BLOCK + tl.arange(0, BLOCK)
    idx = tl.load(Indices + x, x < N, other=0)
    val = tl.load(Values + x, x < N, other=0)
    bad = tl.max(((x < N) & ((idx < 0) | (idx >= Total) | (val != val))).to(tl.int32), 0)
    tl.store(Tiles + Row * Slots + tile, bad)


@triton.jit
def _check_reduce(Tiles, Status, Slots, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    x = tl.arange(0, BLOCK)
    bad = tl.full((), 0, tl.int32)
    for start in range(0, Slots, BLOCK):
        flags = tl.load(Tiles + row * Slots + start + x, start + x < Slots, other=0)
        bad = tl.maximum(bad, tl.max(flags, 0))
    tl.store(Status + row, bad)


def _fast_validate(patches, numels):
    if not patches:
        return True
    device = patches[0].values.device
    if device.type != "npu" or any(
        p.values.device != device
        or p.indices.device != device
        or not p.values.is_contiguous()
        or not p.indices.is_contiguous()
        or p.values.dtype not in (torch.float16, torch.bfloat16, torch.float32)
        or p.indices.dtype not in (torch.int32, torch.int64)
        for p in patches
    ):
        return False
    slots = max(1, max(triton.cdiv(p.indices.numel(), 4096) for p in patches))
    tiles = torch.zeros((len(patches), slots), dtype=torch.int32, device=device)
    for row, (p, numel) in enumerate(zip(patches, numels, strict=True)):
        if p.indices.numel():
            _check_one[(triton.cdiv(p.indices.numel(), 4096),)](
                p.indices, p.values, tiles, p.indices.numel(), numel, row, slots, 4096
            )
    status = torch.empty(len(patches), dtype=torch.int32, device=device)
    _check_reduce[(len(patches),)](tiles, status, slots, min(4096, triton.next_power_of_2(slots)))
    if any(status.cpu().tolist()):
        raise ValueError("Sparse checkpoint patches contain NaN values or out-of-range indices")
    return True


@torch.no_grad()
def load_checkpoint_weight_patches(model, patches, *, max_chunk_bytes=512 << 20, validate_unique_indices=True):
    if max_chunk_bytes <= 0:
        raise ValueError("max_chunk_bytes must be positive")
    patches = list(patches)
    numels = [_validate_patch_structure(p) for p in patches]
    # Native loader retains dense, unsupported, and explicit uniqueness paths.
    if (
        validate_unique_indices
        or not patches
        or any(p.indices is None for p in patches)
        or not _fast_validate(patches, numels)
    ):
        return _native_load(
            model, patches, max_chunk_bytes=max_chunk_bytes, validate_unique_indices=validate_unique_indices
        )
    loaded, weights, names, size = set(), [], set(), 0
    for p, numel in zip(patches, numels, strict=True):
        nbytes = numel * torch.empty((), dtype=p.dtype).element_size()
        if weights and (size + nbytes > max_chunk_bytes or p.name in names):
            loaded.update(_load_weight_chunk(model, weights, sparse=True))
            weights, names, size = [], set(), 0
        flat = torch.full((numel,), float("nan"), dtype=p.dtype, device=p.values.device)
        if p.values.numel():
            indices = p.indices.to(device=flat.device, dtype=torch.long)
            values = p.values.to(dtype=p.dtype, device=flat.device)
            if flat.dtype in (torch.float16, torch.bfloat16, torch.float32):
                integer_dtype = torch.int16 if flat.element_size() == 2 else torch.int32
                flat.view(integer_dtype).index_put_(
                    (indices,), values.contiguous().view(integer_dtype), accumulate=False
                )
            else:
                flat.index_copy_(0, indices, values)
        weights.append((p.name, flat.view(p.shape)))
        names.add(p.name)
        size += nbytes
    loaded.update(_load_weight_chunk(model, weights, sparse=True))
    return loaded


__all__ = ["CheckpointWeightPatch", "load_checkpoint_weight_patches"]
