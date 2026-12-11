# SPDX-License-Identifier: Apache-2.0
"""Bounded two-pass NPU uniqueness proof for sparse checkpoint patches."""

import torch
import triton
import triton.language as tl


@triton.jit
def _order_one(Indices, Tiles, N, LogCols, Row, Slots, BLOCK: tl.constexpr):
    tile = tl.program_id(0)
    x = tile * BLOCK + tl.arange(0, BLOCK)
    idx = tl.load(Indices + x, x < N, other=0)
    previous = tl.load(Indices + x - 1, (x > 0) & (x < N), other=-1)
    active = (x > 0) & (x < N)
    bad = tl.max((active & (idx <= previous)).to(tl.int32), 0)
    shift = tl.maximum(LogCols - 3, 0)
    lane = (idx >> shift) & 7
    previous_lane = (previous >> shift) & 7
    band_bad = tl.max(
        (active & ((lane < previous_lane) | ((lane == previous_lane) & (idx <= previous)))).to(tl.int32), 0
    )
    band_bad = tl.where(LogCols < 3, 1, band_bad)
    tl.store(Tiles + (Row * 2) * Slots + tile, bad)
    tl.store(Tiles + (Row * 2 + 1) * Slots + tile, band_bad)


@triton.jit
def _reduce(Tiles, Status, Slots, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    x = tl.arange(0, BLOCK)
    result = tl.full((), 0, tl.int32)
    for start in range(0, Slots, BLOCK):
        flags = tl.load(Tiles + row * Slots + start + x, start + x < Slots, other=0)
        result = tl.maximum(result, tl.max(flags, 0))
    tl.store(Status + row, result)


def indices_have_proven_order(patches):
    patches = [p for p in patches if p.indices.numel() > 1]
    if not patches:
        return True
    if any(p.indices.dtype != torch.int32 or not p.indices.is_contiguous() for p in patches):
        return False
    device = patches[0].indices.device
    if any(p.indices.device != device for p in patches):
        return False
    slots = max(triton.cdiv(p.indices.numel(), 4096) for p in patches)
    tiles = torch.zeros((len(patches), 2, slots), dtype=torch.int32, device=device)
    for row, p in enumerate(patches):
        cols = p.shape[1] if len(p.shape) == 2 else 0
        log_cols = cols.bit_length() - 1 if cols >= 8 and not cols & (cols - 1) else -1
        _order_one[(triton.cdiv(p.indices.numel(), 4096),)](
            p.indices, tiles, p.indices.numel(), log_cols, row, slots, 4096
        )
    status = torch.empty((len(patches), 2), dtype=torch.int32, device=device)
    _reduce[(len(patches) * 2,)](tiles, status, slots, min(4096, triton.next_power_of_2(slots)))
    return not any(global_bad and band_bad for global_bad, band_bad in status.tolist())
