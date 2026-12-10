# Copyright 2026 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Sparse-coordinate adapters for exact Megatron-Bridge mapping layouts.

Model names and HF parameter naming conventions are deliberately irrelevant.
Only known mapping implementations with validated output geometry qualify;
custom mappings, permutations and unsupported layouts keep the probe fallback.
Both per-parameter and grouped export consume the same segment description.
"""

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class SparseSegment:
    offset: int
    numel: int
    width: int
    stride: int
    base: int


def expert_segments(rec, slots):
    """Return HF slot -> local slice/coordinate transform, or None to fall back."""
    from megatron.bridge.models.conversion.param_mapping import AutoMapping, GatedMLPMapping, RowParallelMapping

    if rec.param is None or rec.param.ndim != 2 or not slots:
        return None
    mapping = rec.probe
    if not getattr(mapping, "is_expert", False) or getattr(mapping, "is_adapter", False):
        return None
    rows, cols = rec.param.shape
    shapes = dict(slots)
    if type(mapping) is GatedMLPMapping and rows % 2 == 0:
        half = rows // 2
        n = half * cols
        names = [str(mapping.hf_param[key]) for key in ("gate", "up")]
        if len(set(names)) != 2 or any(shapes.get(name) != (half * mapping.tp_size, cols) for name in names):
            return None
        return {
            name: SparseSegment(part * n, n, cols, cols, mapping.tp_rank * n)
            for part, name in enumerate(names)
        }
    if type(mapping) is AutoMapping:
        # AutoMapping applies this permutation AFTER its delegate's conversion.
        if mapping.permute_dims is not None:
            return None
        mapping = mapping._mapping
    if type(mapping) is RowParallelMapping:
        name = str(mapping.hf_param)
        stride = cols * mapping.tp_size
        if shapes.get(name) == (rows, stride):
            return {name: SparseSegment(0, rows * cols, cols, stride, mapping.tp_rank * cols)}
    return None


def expert_delta(rec, slots, dtype, idx, values):
    """Translate sorted shard indices without constructing dense HF tensors."""
    segments = expert_segments(rec, slots)
    if segments is None:
        return None
    pieces = {}
    for name, segment in segments.items():
        start = int(torch.searchsorted(idx, segment.offset).item()) if segment.offset else 0
        end = (
            int(torch.searchsorted(idx, segment.offset + segment.numel).item())
            if segment.offset + segment.numel < rec.param.numel()
            else idx.numel()
        )
        local = idx[start:end] - segment.offset
        if segment.width == segment.stride:
            hf_idx = local + segment.base
        else:
            row = torch.div(local, segment.width, rounding_mode="floor")
            hf_idx = row * segment.stride + local.remainder(segment.width) + segment.base
        pieces[name] = (hf_idx, values[start:end])
    in_order = [pieces.get(name) for name, _ in slots]
    counts = torch.tensor([pair[0].numel() if pair is not None else 0 for pair in in_order], dtype=torch.int64)
    nonempty = [pair for pair in in_order if pair is not None and pair[0].numel()]
    if not nonempty:
        return slots, dtype, counts, idx[:0].to(torch.int32), values[:0]
    indices, vals = zip(*nonempty, strict=True)
    hf_idx = (indices[0] if len(indices) == 1 else torch.cat(indices)).to(torch.int32)
    hf_val = vals[0] if len(vals) == 1 else torch.cat(vals)
    return slots, dtype, counts, hf_idx, hf_val
