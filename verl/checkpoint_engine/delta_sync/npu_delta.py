# Copyright 2025 Bytedance Ltd. and/or its affiliates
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
"""Exact NPU bytewise deltas and shard-coordinate translation.

Imported only for supported contiguous NPU tensors; integer views preserve
NaN payloads and signed zeros. Paired loads still emit one mask bit per value.
"""

import torch
import triton
import triton.language as tl


@triton.jit
def mask_pairs(New, Old, Mask, N, BLOCK: tl.constexpr):
    pair = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    delta = tl.load(New + pair, pair < N, other=0) ^ tl.load(Old + pair, pair < N, other=0)
    low = (delta & 65535) != 0
    high = (delta >> 16) != 0
    values = tl.interleave(low, high)
    out = tl.program_id(0) * (2 * BLOCK) + tl.arange(0, 2 * BLOCK)
    tl.store(Mask + out, values, out < 2 * N)


@triton.jit
def _mask(New, Old, Mask, N, BLOCK: tl.constexpr):
    x = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    a = tl.load(New + x, x < N, other=0)
    b = tl.load(Old + x, x < N, other=0)
    tl.store(Mask + x, a != b, x < N)


def shard_delta_indices(local_new, local_snap, offset, before_gather=None):
    dtype = {1: torch.uint8, 2: torch.int16, 4: torch.int32, 8: torch.int64}[local_new.element_size()]
    new = local_new.view(dtype).view(-1)
    old = local_snap.view(dtype).view(-1)
    mask = torch.empty(new.numel(), dtype=torch.bool, device=new.device)
    if new.numel():
        if (
            dtype == torch.int16
            and new.numel() % 2 == 0
            and new.storage_offset() % 2 == 0
            and old.storage_offset() % 2 == 0
        ):
            pairs = new.numel() // 2
            mask_pairs[(triton.cdiv(pairs, 4096),)](new.view(torch.int32), old.view(torch.int32), mask, pairs, 4096)
        else:
            _mask[(triton.cdiv(new.numel(), 4096),)](new, old, mask, new.numel(), 4096)
    idx = mask.nonzero().view(-1)
    if before_gather is not None:
        before_gather(idx)
    values = new.index_select(0, idx).view(local_new.dtype)
    return (idx + offset if offset else idx), values


@triton.jit
def _translate(Index, Out, N, LS: tl.constexpr, OFF: tl.constexpr, FS: tl.constexpr, BLOCK: tl.constexpr):
    x = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    rem = tl.load(Index + x, x < N, other=0).to(tl.int32)
    out = tl.full((BLOCK,), 0, tl.int32)
    for dim in tl.static_range(len(LS)):
        coord = rem // LS[dim]
        rem = rem - coord * LS[dim]
        out = out + (coord + OFF[dim]) * FS[dim]
    tl.store(Out + x, out, x < N)


def translate_indices(indices, place):
    out = torch.empty(indices.numel(), dtype=torch.int32, device=indices.device)
    if indices.numel():
        _translate[(triton.cdiv(indices.numel(), 1024),)](
            indices,
            out,
            indices.numel(),
            tuple(place.local_strides),
            tuple(place.global_offset),
            tuple(place.full_strides),
            1024,
        )
    return out
