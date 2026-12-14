# SPDX-License-Identifier: Apache-2.0
"""Validated sparse writes to unquantized Ascend expert storage, owned by verl."""

import re

import numpy as np
import torch
import triton
import triton.language as tl

from .npu_checkpoint_patch import _validate_patch_structure

_FIELDS = 15
_BLOCK = 4096


@triton.jit
def _validate(Meta, Work, Flags, BLOCK: tl.constexpr):
    tile = tl.program_id(0)
    row = tl.load(Work + tile * 2)
    part = tl.load(Work + tile * 2 + 1)
    m = Meta + row * 15
    ip = tl.load(m).to(tl.pointer_type(tl.int32))
    vp = tl.load(m + 1).to(tl.pointer_type(tl.bfloat16))
    n = tl.load(m + 3)
    total = tl.load(m + 4)
    cols = tl.load(m + 5).to(tl.int32)
    log_cols = tl.load(m + 14).to(tl.int32)
    x = part * BLOCK + tl.arange(0, BLOCK)
    idx = tl.load(ip + x, x < n, other=0)
    prev = tl.load(ip + tl.maximum(x - 1, 0), (x > 0) & (x < n), other=0)
    val = tl.load(vp + x, x < n, other=0)
    bad = tl.max(((x < n) & ((idx < 0) | (idx >= total) | (val != val))).to(tl.int32), 0)
    tl.store(Flags + tile * 6, bad)
    active = (x > 0) & (x < n)
    bad_order = tl.max((active & (idx <= prev)).to(tl.int32), 0)
    tl.store(Flags + tile * 6 + 1, bad_order)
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
        order_bad = tl.max((active & ((lane < prev_lane) | ((lane == prev_lane) & (idx <= prev)))).to(tl.int32), 0)
        order_bad = tl.maximum(order_bad, (cols % bands != 0).to(tl.int32))
        tl.store(Flags + tile * 6 + k + 1, order_bad)


@triton.jit
def _reduce_flags(Meta, Flags, Status, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    start = tl.load(Meta + row * 15 + 12)
    count = tl.load(Meta + row * 15 + 13)
    x = tl.arange(0, BLOCK)
    bad = tl.full((), 0, tl.int32)
    all_bad = tl.full((), 1, tl.int32)
    for field in tl.static_range(6):
        result = tl.full((), 0, tl.int32)
        for offset in range(0, count, BLOCK):
            flags = tl.load(Flags + (start + offset + x) * 6 + field, offset + x < count, other=0)
            result = tl.maximum(result, tl.max(flags, 0))
        if field == 0:
            bad = result
        else:
            all_bad = all_bad & result
    tl.store(Status + row * 2, bad)
    tl.store(Status + row * 2 + 1, all_bad)


@triton.jit
def _pack_scatter(Meta, Work, Offsets, OutIndices, OutValues, BLOCK: tl.constexpr, NARROW: tl.constexpr):
    tile = tl.program_id(0)
    row = tl.load(Work + tile * 2)
    part = tl.load(Work + tile * 2 + 1)
    m = Meta + row * 15
    ip = tl.load(m).to(tl.pointer_type(tl.int32))
    vp = tl.load(m + 1).to(tl.pointer_type(tl.int16))
    n = tl.load(m + 3)
    cols = tl.load(m + 5).to(tl.int32)
    s0 = tl.load(m + 6)
    s1 = tl.load(m + 7)
    dim = tl.load(m + 8)
    begin = tl.load(m + 9)
    end = tl.load(m + 10)
    shift = tl.load(m + 11)
    log_cols = tl.load(m + 14).to(tl.int32)
    storage_offset = tl.load(Offsets + row * 2)
    out = tl.load(Offsets + row * 2 + 1)
    if NARROW:
        s0 = s0.to(tl.int32)
        s1 = s1.to(tl.int32)
        dim = dim.to(tl.int32)
        begin = begin.to(tl.int32)
        end = end.to(tl.int32)
        shift = shift.to(tl.int32)
        storage_offset = storage_offset.to(tl.int32)
    x = part * BLOCK + tl.arange(0, BLOCK)
    idx = tl.load(ip + x, x < n, other=0)
    if log_cols >= 0:
        r = idx >> log_cols
        c = idx & (cols - 1)
    else:
        r = idx // cols
        c = idx % cols
    shard = tl.where(dim == 0, r, c)
    valid = (shard >= begin) & (shard < end)
    r = tl.where(dim == 0, r - begin + shift, r)
    c = tl.where(dim == 1, c - begin, c)
    address = storage_offset + r * s0 + c * s1
    value = tl.load(vp + x, x < n, other=0)
    tl.store(OutIndices + out + x, tl.where(valid, address, -1), x < n)
    tl.store(OutValues + out + x, value, x < n)


def _grouped_scatter(entries, meta, schedule, work_size, device):
    # Use one native scatter per backing storage, preserving transposed views,
    # expert offsets and gate/up slices. Never write invalid TP lanes.
    groups = {}
    for row, (patch, destination, *_rest) in enumerate(entries):
        storage = destination.untyped_storage()
        key = (storage.data_ptr(), storage.nbytes())
        groups.setdefault(key, []).append((row, patch, destination))
    offsets = [None] * len(entries)
    ranges = []
    total = 0
    for members in groups.values():
        start = total
        for row, patch, destination in members:
            offsets[row] = (destination.storage_offset(), total)
            total += patch.indices.numel()
        destination = members[0][2]
        flat = destination.as_strided(
            (destination.untyped_storage().nbytes() // destination.element_size(),),
            (1,),
            storage_offset=0,
        ).view(torch.int16)
        ranges.append((start, total, flat))
    # Avoid wide address arithmetic and halve the packed index buffer when all
    # valid storage addresses and shard coordinates fit signed int32. Logical
    # shard boundaries can exceed storage size, so check them independently.
    use_i32 = (
        all(flat.numel() < 2**31 for _, _, flat in ranges)
        and all(0 <= stride < 2**31 for _, destination, *_ in entries for stride in destination.stride())
        and all(0 <= value < 2**31 for _, _, _, begin, end, shift in entries for value in (begin, end, shift))
    )
    packed_indices = torch.empty(total, device=device, dtype=torch.int32 if use_i32 else torch.int64)
    packed_values = torch.empty(total, device=device, dtype=torch.int16)
    offset_tensor = torch.tensor(offsets, dtype=torch.int64, device="cpu").to(device)
    _pack_scatter[(work_size,)](meta, schedule, offset_tensor, packed_indices, packed_values, _BLOCK, use_i32)
    for start, end, flat in ranges:
        indices = packed_indices[start:end]
        positions = (indices >= 0).nonzero(as_tuple=False).reshape(-1)
        if positions.numel():
            flat.view(torch.bfloat16).index_put_(
                (indices.index_select(0, positions),),
                packed_values[start:end].index_select(0, positions).view(torch.bfloat16),
                accumulate=False,
            )


def _build_scatter_schedule(metadata, total):
    """Build the tile map without allocating one Python tuple per tile."""
    counts = np.fromiter((entry[13] for entry in metadata), dtype=np.int64, count=len(metadata))
    starts = np.cumsum(counts, dtype=np.int64) - counts
    schedule = np.empty((total, 2), dtype=np.int32)
    schedule[:, 0] = np.repeat(np.arange(len(metadata), dtype=np.int32), counts)
    schedule[:, 1] = np.arange(total, dtype=np.int64) - np.repeat(starts, counts)
    return torch.from_numpy(schedule)


@torch.no_grad()
def apply_entries(entries):
    """Validate the entire batch before any stores. False means native fallback."""
    if not entries:
        return True
    metadata = np.empty((len(entries), 15), dtype=np.int64)
    work_size = 0
    device = entries[0][0].values.device
    names = set()
    for row, (p, destination, dim, begin, end, shift) in enumerate(entries):
        total = _validate_patch_structure(p)
        if (
            p.name in names
            or p.indices is None
            or p.dtype != torch.bfloat16
            or p.values.dtype != torch.bfloat16
            or p.indices.dtype != torch.int32
            or p.values.device != device
            or p.indices.device != device
            or destination.device != device
            or destination.dtype != torch.bfloat16
            or not p.values.is_contiguous()
            or not p.indices.is_contiguous()
            or len(p.shape) != 2
            or destination.ndim != 2
            or device.type != "npu"
        ):
            return False
        if p.shape[1] >= 2**31:
            return False
        names.add(p.name)
        if dim not in (0, 1) or not (0 <= begin < end <= p.shape[dim]):
            return False
        expected = list(p.shape)
        expected[dim] = end - begin
        if destination.shape[1] != expected[1] or destination.shape[0] < expected[0] + shift:
            return False
        count = triton.cdiv(p.indices.numel(), _BLOCK)
        metadata[row] = (
            p.indices.data_ptr(),
            p.values.data_ptr(),
            destination.data_ptr(),
            p.indices.numel(),
            total,
            p.shape[1],
            *destination.stride(),
            dim,
            begin,
            end,
            shift,
            work_size,
            count,
            p.shape[1].bit_length() - 1 if p.shape[1] & (p.shape[1] - 1) == 0 else -1,
        )
        work_size += count
    if not work_size:
        return True
    meta = torch.from_numpy(metadata).to(device)
    schedule = _build_scatter_schedule(metadata, work_size).to(device)
    flags = torch.empty((work_size, 6), dtype=torch.int32, device=device)
    status = torch.empty((len(entries), 2), dtype=torch.int32, device=device)
    _validate[(work_size,)](meta, schedule, flags, _BLOCK)
    _reduce_flags[(len(entries),)](meta, flags, status, 256)
    checks = status.cpu().tolist()
    if any(bad for bad, _ in checks):
        raise ValueError("Sparse expert patches contain NaN or out-of-range indices")
    if any(unproven for _, unproven in checks):
        return False
    _grouped_scatter(entries, meta, schedule, work_size, device)
    return True


_PATTERN = re.compile(r"^(.*\.experts)\.(\d+)\.(gate_proj|up_proj|down_proj)\.weight$")


class _ExpertStorage:
    """Per-call metadata for one parameter; never retained across model sleep."""

    def __init__(self, param):
        self.tensor = param.detach()
        self.shape = self.tensor.shape
        self.strides = self.tensor.stride()
        self.offset = self.tensor.storage_offset()
        self.storage = self.tensor.untyped_storage()
        self.pointer = self.storage.data_ptr()
        self.dtype = self.tensor.dtype
        self.device = self.tensor.device
        self.element_bytes = self.tensor.element_size()


class _ExpertView:
    """Describe param[local].T without dispatching tensor view operators."""

    __slots__ = ("base", "shape", "dtype", "device", "ndim", "offset", "strides")

    def __init__(self, base, local):
        if len(base.shape) != 3 or not 0 <= local < base.shape[0]:
            raise ValueError("Invalid expert storage layout")
        self.base = base
        self.shape = (base.shape[2], base.shape[1])
        self.strides = (base.strides[2], base.strides[1])
        self.offset = base.offset + local * base.strides[0]
        self.dtype = base.dtype
        self.device = base.device
        self.ndim = 2

    def stride(self):
        return self.strides

    def storage_offset(self):
        return self.offset

    def element_size(self):
        return self.base.element_bytes

    def data_ptr(self):
        return self.base.pointer + self.offset * self.base.element_bytes

    def untyped_storage(self):
        return self.base.storage

    def as_strided(self, *args, **kwargs):
        return self.base.tensor.as_strided(*args, **kwargs)

    def as_tensor(self):
        return self.base.tensor.as_strided(self.shape, self.strides, storage_offset=self.offset)


@torch.no_grad()
def apply_expert_patches(model, patches):
    """Return unsupported patches for the native loader; no external monkey patch."""
    from .sparse_hccl_engine import _validate_checkpoint_weight_loader_view

    modules = dict(model.named_modules())
    entries, pending = [], []
    validated_layers = set()
    storage_cache = {}
    for p in patches:
        match = _PATTERN.match(p.name)
        if not match or p.indices is None or p.indices.numel() >= p.shape[0] * p.shape[1] // 2:
            pending.append(p)
            continue
        prefix, expert, projection = match.groups()
        layer = modules.get(prefix + ".routed_experts", modules.get(prefix))
        if (
            layer is None
            or getattr(layer, "quant_config", None) is not None
            or getattr(model, "num_redundant_experts", 0) != 0
        ):
            pending.append(p)
            continue
        if id(layer) not in validated_layers:
            _validate_checkpoint_weight_loader_view(layer)
            validated_layers.add(id(layer))
        local = layer._map_global_expert_id_to_local_expert_id(int(expert))
        if local < 0:
            pending.append(p)
            continue
        rank, tp = layer.moe_config.tp_rank, layer.moe_config.tp_size
        down = projection == "down_proj"
        param = layer.w2_weight if down else layer.w13_weight
        key = id(param)
        if key not in storage_cache:
            storage_cache[key] = _ExpertStorage(param)
        destination = _ExpertView(storage_cache[key], local)
        dim = 1 if down else 0
        width = p.shape[dim] // tp
        if p.shape[dim] % tp:
            pending.append(p)
            continue
        shift = width if projection == "up_proj" else 0
        entries.append((p, destination, dim, rank * width, (rank + 1) * width, shift))
    # Optional integration oracle: compare actual expert storage against the
    # pinned native checkpoint loader. Never enable this during timing runs.
    import os

    verify = os.environ.get("VERL_SPARSE_VERIFY_NATIVE") == "1"
    oracle_views = [entry[1].as_tensor() for entry in entries] if verify else []
    before = [view.clone() for view in oracle_views]
    if not apply_entries(entries):
        print(f"SPARSE_DIRECT_FALLBACK patches={len(entries)}", flush=True)
        return patches
    if verify and entries:
        from vllm.model_executor.model_loader.checkpoint_weight_patch import (
            load_checkpoint_weight_patches as native_load,
        )

        from .sparse_hccl_engine import checkpoint_loader_views

        expected = [view.clone() for view in oracle_views]
        for view, saved in zip(oracle_views, before, strict=True):
            view.copy_(saved)
        with checkpoint_loader_views(model):
            native_load(model, [entry[0] for entry in entries], validate_unique_indices=True)
        for entry, view, target in zip(entries, oracle_views, expected, strict=True):
            if not torch.equal(view.contiguous().view(torch.int16), target.contiguous().view(torch.int16)):
                raise AssertionError(f"Direct sparse/native weight mismatch: {entry[0].name}")
        print(f"SPARSE_NATIVE_BITWISE_OK patches={len(entries)}", flush=True)
    if entries:
        print(f"SPARSE_DIRECT_APPLIED patches={len(entries)} pending={len(pending)}", flush=True)
    return pending
