# SPDX-License-Identifier: Apache-2.0
"""Sparse expert updates in checkpoint coordinates for the unquantized Top32 model.

The native loader remains the fallback for other weights and unsupported layouts.
No inference parameter storage is replaced. The fast path proves unique indices using global ordering or ordered native
column bands; other orderings retain the generic loader's semantics.
"""

import re
from collections import Counter

import torch
import triton
import triton.language as tl


@triton.jit
def _validate_one(Indices, Values, Status, N, Total, ColsLog, Row, Slots, BLOCK: tl.constexpr):
    x = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    idx = tl.load(Indices + x, x < N, other=0)
    value = tl.load(Values + x, x < N, other=0)
    previous = tl.load(Indices + x - 1, (x > 0) & (x < N), other=-1)
    bad = tl.max(((x < N) & ((idx < 0) | (idx >= Total) | (value != value))).to(tl.int32), 0)
    order = tl.max(((x < N) & (x > 0) & (idx <= previous)).to(tl.int32), 0)
    cols = 1 << ColsLog
    lane = (idx & (cols - 1)) >> (ColsLog - 3)
    previous_lane = (previous & (cols - 1)) >> (ColsLog - 3)
    invalid_band_order = (lane < previous_lane) | ((lane == previous_lane) & (idx <= previous))
    band_order = tl.max(((x < N) & (x > 0) & invalid_band_order).to(tl.int32), 0)
    band_order = tl.where(cols % 8 == 0, band_order, 1)
    tile = tl.program_id(0)
    tl.store(Status + (Row * 3) * Slots + tile, bad)
    tl.store(Status + (Row * 3 + 1) * Slots + tile, order)
    tl.store(Status + (Row * 3 + 2) * Slots + tile, band_order)


@triton.jit
def _reduce_tile_status(Tiles, Status, Slots, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    x = tl.arange(0, BLOCK)
    flags = tl.load(Tiles + row * Slots + x, x < Slots, other=0)
    tl.store(Status + row, tl.max(flags, 0))


@triton.jit
def _map_one(Indices, Output, N, ColsLog, R0, RN, C0, CN, SR, SC, Base, BLOCK: tl.constexpr):
    x = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    idx = tl.load(Indices + x, x < N, other=0)
    row = idx >> ColsLog
    col = idx & ((1 << ColsLog) - 1)
    valid = (row >= R0) & (row < R0 + RN) & (col >= C0) & (col < C0 + CN)
    offset = (row - R0) * SR + (col - C0) * SC + Base
    tl.store(Output + x, tl.where(valid, offset, -1), x < N)


@triton.jit
def _checked_patch_bounds(Meta, Status, Output):
    p = tl.program_id(0)
    m = Meta + p * 15
    ip = tl.load(m + 0).to(tl.pointer_type(tl.int32))
    count = tl.load(m + 3).to(tl.int32)
    cols = tl.load(m + 5).to(tl.int32)
    cols_log = tl.load(m + 14).to(tl.int32)
    r0 = tl.load(m + 6).to(tl.int32)
    rn = tl.load(m + 7).to(tl.int32)
    c0 = tl.load(m + 8).to(tl.int32)
    cn = tl.load(m + 9).to(tl.int32)
    is_down = tl.load(m + 12)
    bad = tl.load(Status + p * 3)
    order = tl.load(Status + p * 3 + 1)
    band_order = tl.load(Status + p * 3 + 2)
    band = tl.maximum(cols // 8, 1)
    mode = tl.where((is_down == 0) & (order == 0), 1, 0)
    down_ok = (is_down != 0) & (band_order == 0) & (cols % 8 == 0) & (c0 % band == 0) & (cn % band == 0)
    mode = tl.where(down_ok, 2, mode)
    tl.store(Output + p * 6, bad)
    tl.store(Output + p * 6 + 1, order)
    tl.store(Output + p * 6 + 2, band_order)
    tl.store(Output + p * 6 + 3, mode)
    side = tl.arange(0, 2)
    lo = tl.where(side == 0, 0, count)
    if (mode != 0) & (bad == 0):
        target = tl.where(side == 0, r0 * cols, (r0 + rn) * cols)
        if mode == 2:
            target = tl.where(side == 0, c0 >> (cols_log - 3), (c0 + cn) >> (cols_log - 3))
        lo = tl.full((2,), 0, tl.int32)
        hi = tl.full((2,), count, tl.int32)
        while tl.sum((lo < hi).to(tl.int32), 0) > 0:
            mid = (lo + hi) // 2
            key = tl.load(ip + mid, mid < count, other=2147483647)
            if mode == 2:
                key = (key & (cols - 1)) >> (cols_log - 3)
            advance = key < target
            active = lo < hi
            lo = tl.where(active & advance, mid + 1, lo)
            hi = tl.where(active & ~advance, mid, hi)
    tl.store(Output + p * 6 + 4 + side, lo)


def apply_expert_patches(model, patches, *, validation_group=None):
    """Apply supported expert patches, returning patches for the native loader.

    If validation_group is supplied, all members must receive the same patch
    list and enter this call collectively. Validation is split across ranks;
    reduced error flags are checked before any parameter write.
    """
    from vllm.distributed.parallel_state import get_tensor_model_parallel_rank, get_tensor_model_parallel_world_size

    tp = get_tensor_model_parallel_world_size()
    rank = get_tensor_model_parallel_rank()
    names = Counter(p.name.removeprefix("model.") for p in patches)
    remaining, selected, metadata = [], [], []
    groups = {}
    for p in patches:
        match = re.fullmatch(r"(?:model\.)?layers\.(\d+)\.ffn\.experts\.(\d+)\.(w[123])\.weight", p.name)
        if (
            not match
            or names[p.name.removeprefix("model.")] != 1
            or p.dtype != torch.bfloat16
            or p.indices.dtype != torch.int32
        ):
            remaining.append(p)
            continue
        layer_idx, expert, projection = match.groups()
        layer = model.model.layers[int(layer_idx)].mlp.experts.routed_experts
        parallel = layer.moe_config.moe_parallel_config
        if parallel.tp_size != tp or getattr(parallel, "ep_size", 1) != 1:
            remaining.append(p)
            continue
        param = layer.w2_weight if projection == "w2" else layer.w13_weight
        if len(p.shape) != 2:
            remaining.append(p)
            continue
        rows, cols = p.shape
        if cols < 8 or cols & (cols - 1):
            remaining.append(p)
            continue
        if not param.is_contiguous() or param.dtype != p.dtype:
            remaining.append(p)
            continue
        if rows * cols >= 2**31 or param.numel() >= 2**31:
            remaining.append(p)
            continue
        expert = int(expert)
        if not 0 <= expert < param.shape[0]:
            raise ValueError(f"Invalid expert in {p.name}")
        if projection == "w2":
            if cols % tp or tuple(param.shape[1:]) != (cols // tp, rows):
                remaining.append(p)
                continue
            r0, rn, c0, cn = 0, rows, rank * (cols // tp), cols // tp
            extra = 0
        else:
            if rows % tp or tuple(param.shape[1:]) != (cols, 2 * (rows // tp)):
                remaining.append(p)
                continue
            r0, rn, c0, cn = rank * (rows // tp), rows // tp, 0, cols
            extra = rows // tp if projection == "w3" else 0
        if p.indices.ndim != 1 or p.values.ndim != 1 or p.indices.numel() != p.values.numel():
            raise ValueError(f"Invalid sparse payload for {p.name}")
        if p.values.dtype != p.dtype or p.indices.device != param.device or p.values.device != param.device:
            raise ValueError(f"Sparse payload dtype/device mismatch for {p.name}")
        if not p.indices.is_contiguous() or not p.values.is_contiguous():
            remaining.append(p)
            continue
        ptr = param.data_ptr() + (expert * param.stride(0) + extra) * param.element_size()
        metadata.append(
            [
                p.indices.data_ptr(),
                p.values.data_ptr(),
                ptr,
                p.indices.numel(),
                rows,
                cols,
                r0,
                rn,
                c0,
                cn,
                param.stride(2),
                param.stride(1),
                int(projection == "w2"),
                expert * param.stride(0) + extra,
                cols.bit_length() - 1,
            ]
        )
        group = groups.setdefault(id(param), {"parameter": param, "patches": [], "rows": []})
        group["patches"].append(p)
        group["rows"].append(len(metadata) - 1)
        selected.append(p)
    if not selected:
        return remaining
    meta = torch.tensor(metadata, dtype=torch.int64, device=selected[0].values.device)
    block = 4096
    if not any(p.indices.numel() for p in selected):
        return remaining
    slots = max(triton.cdiv(p.indices.numel(), block) for p in selected)
    tile_status = torch.zeros((len(selected), 3, slots), dtype=torch.int32, device=meta.device)
    if validation_group is None:
        validation_rank, validation_world = 0, 1
    else:
        import torch.distributed as dist

        validation_rank = dist.get_rank(validation_group)
        validation_world = dist.get_world_size(validation_group)
    for row in range(validation_rank, len(selected), validation_world):
        patch = selected[row]
        if patch.indices.numel():
            m = metadata[row]
            _validate_one[(triton.cdiv(patch.indices.numel(), block),)](
                patch.indices, patch.values, tile_status, patch.indices.numel(), m[4] * m[5], m[14], row, slots, block
            )
    status = torch.empty((len(selected), 3), dtype=torch.int32, device=meta.device)
    _reduce_tile_status[(len(selected) * 3,)](tile_status, status, slots, triton.next_power_of_2(slots))
    if validation_group is not None:
        dist.all_reduce(status, op=dist.ReduceOp.MAX, group=validation_group)
    checked_bounds = torch.empty((len(selected), 6), dtype=torch.int32, device=meta.device)
    _checked_patch_bounds[(len(selected),)](meta, status, checked_bounds)
    checks = checked_bounds.tolist()
    if any(row[0] for row in checks):
        raise ValueError("Sparse expert patches contain NaN values or out-of-range indices")
    if any(row[1] and row[2] for row in checks):
        return patches
    cropped = all(row[3] for row in checks)
    if cropped:
        cuts = [row[4:6] for row in checks]
        selected = [
            p._replace(indices=p.indices[lo:hi], values=p.values[lo:hi])
            for p, (lo, hi) in zip(selected, cuts, strict=True)
        ]
        for m, p in zip(metadata, selected, strict=True):
            m[0], m[1], m[3] = p.indices.data_ptr(), p.values.data_ptr(), p.indices.numel()
        for group in groups.values():
            group["patches"] = [selected[row] for row in group["rows"]]
    for group in groups.values():
        full_original = group["parameter"]
        expert_ids = [metadata[row][13] // full_original.stride(0) for row in group["rows"]]
        expert_ids = sorted(set(expert_ids))
        expert_slot = {expert: slot for slot, expert in enumerate(expert_ids)}
        original = full_original
        group["expert_ids"] = expert_ids
        # Ordered checkpoint-space writes followed by
        # dense transpose/merge, avoiding transposed random destination writes.
        stage = torch.full(
            (len(expert_ids), original.shape[2], original.shape[1]),
            float("nan"),
            dtype=original.dtype,
            device=original.device,
        )
        group["original"] = original
        group["parameter"] = stage
        for row in group["rows"]:
            expert, extra = divmod(metadata[row][13], original.stride(0))
            metadata[row][10], metadata[row][11] = stage.stride(1), stage.stride(2)
            metadata[row][13] = expert_slot[expert] * stage.stride(0) + extra * stage.stride(1)
        group["index_parts"] = []
        for row, patch in zip(group["rows"], group["patches"], strict=True):
            output = torch.empty(patch.indices.numel(), dtype=torch.int32, device=patch.indices.device)
            group["index_parts"].append(output)
            if patch.indices.numel():
                m = metadata[row]
                _map_one[(triton.cdiv(patch.indices.numel(), block),)](
                    patch.indices,
                    output,
                    patch.indices.numel(),
                    m[14],
                    m[6],
                    m[7],
                    m[8],
                    m[9],
                    m[10],
                    m[11],
                    m[13],
                    block,
                )
    for group in groups.values():
        indices = torch.cat(group["index_parts"]).to(torch.int64)
        if not indices.numel():
            continue
        values = torch.cat([patch.values for patch in group["patches"]])
        if cropped:
            group["parameter"].data.view(torch.int16).view(-1).index_put_(
                (indices,), values.view(torch.int16), accumulate=False
            )
        else:
            valid = (indices >= 0).nonzero().view(-1)
            group["parameter"].data.view(torch.int16).view(-1).index_put_(
                (indices[valid],), values[valid].view(torch.int16), accumulate=False
            )
    for group in groups.values():
        staged = group["parameter"].transpose(1, 2)
        original = group["original"].data
        for slot, expert in enumerate(group["expert_ids"]):
            torch.where(torch.isnan(staged[slot]), original[expert], staged[slot], out=original[expert])
    return remaining
