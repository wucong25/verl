# SPDX-License-Identifier: Apache-2.0
"""Batched proof of unique indices in global or TP column-band order."""

import numpy as np
import torch
import triton
import triton.language as tl


@triton.jit
def _order(Meta, Work, Flags, BLOCK: tl.constexpr):
    tile = tl.program_id(0)
    row = tl.load(Work + tile * 2)
    part = tl.load(Work + tile * 2 + 1)
    m = Meta + row * 6
    indices = tl.load(m).to(tl.pointer_type(tl.int32))
    n = tl.load(m + 1)
    cols = tl.load(m + 2).to(tl.int32)
    log_cols = tl.load(m + 5).to(tl.int32)
    x = part * BLOCK + tl.arange(0, BLOCK)
    idx = tl.load(indices + x, x < n, other=0)
    prev = tl.load(indices + tl.maximum(x - 1, 0), (x > 0) & (x < n), other=0)
    active = (x > 0) & (x < n)
    bad = tl.max((active & (idx <= prev)).to(tl.int32), 0)
    tl.store(Flags + tile * 5, bad)
    for k in tl.static_range(1, 5):
        bands = 1 << k
        width = tl.maximum(cols // bands, 1)
        if log_cols >= 0:
            shift = tl.maximum(log_cols - k, 0)
            lane = (idx >> shift) & (bands - 1)
            prev_lane = (prev >> shift) & (bands - 1)
        else:
            lane = (idx % cols) // width
            prev_lane = (prev % cols) // width
        bad = tl.max((active & ((lane < prev_lane) | ((lane == prev_lane) & (idx <= prev)))).to(tl.int32), 0)
        bad = tl.maximum(bad, (cols % bands != 0).to(tl.int32))
        tl.store(Flags + tile * 5 + k, bad)


@triton.jit
def _reduce(Meta, Flags, Status, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    start = tl.load(Meta + row * 6 + 3)
    count = tl.load(Meta + row * 6 + 4)
    x = tl.arange(0, BLOCK)
    unproven = tl.full((), 1, tl.int32)
    for field in tl.static_range(5):
        bad = tl.full((), 0, tl.int32)
        for offset in range(0, count, BLOCK):
            flags = tl.load(Flags + (start + offset + x) * 5 + field, offset + x < count, other=0)
            bad = tl.maximum(bad, tl.max(flags, 0))
        unproven = unproven & bad
    tl.store(Status + row, unproven)


def _build_order_schedule(metadata, total):
    """Build the same tile map without one Python tuple per device tile."""
    counts = np.fromiter((entry[4] for entry in metadata), dtype=np.int64, count=len(metadata))
    starts = np.cumsum(counts, dtype=np.int64) - counts
    schedule = np.empty((total, 2), dtype=np.int32)
    schedule[:, 0] = np.repeat(np.arange(len(metadata), dtype=np.int32), counts)
    schedule[:, 1] = np.arange(total, dtype=np.int64) - np.repeat(starts, counts)
    return torch.from_numpy(schedule)


def indices_have_proven_order(patches):
    patches = [p for p in patches if p.indices.numel() > 1]
    if not patches:
        return True
    device = patches[0].indices.device
    if device.type != "npu" or any(
        p.indices.dtype != torch.int32 or not p.indices.is_contiguous() or p.indices.device != device for p in patches
    ):
        return False
    metadata = np.empty((len(patches), 6), dtype=np.int64)
    total = 0
    for row, p in enumerate(patches):
        count = triton.cdiv(p.indices.numel(), 4096)
        cols = p.shape[1] if len(p.shape) == 2 and p.shape[1] > 0 else 1
        if cols >= 2**31:
            return False
        metadata[row] = (
            p.indices.data_ptr(),
            p.indices.numel(),
            cols,
            total,
            count,
            cols.bit_length() - 1 if cols & (cols - 1) == 0 else -1,
        )
        total += count
    meta = torch.from_numpy(metadata).to(device)
    schedule = _build_order_schedule(metadata, total).to(device)
    flags = torch.empty((total, 5), dtype=torch.int32, device=device)
    status = torch.empty(len(patches), dtype=torch.int32, device=device)
    _order[(total,)](meta, schedule, flags, 4096)
    _reduce[(len(patches),)](meta, flags, status, 256)
    return not any(status.cpu().tolist())
