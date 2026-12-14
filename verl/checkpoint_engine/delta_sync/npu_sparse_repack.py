"""Pack rank-major gathered sparse deltas into parameter-major buffers."""

import torch
import triton
import triton.language as tl


@triton.jit
def _repack(Indices, Values, OutIndices, OutValues, Schedule, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    source = tl.load(Schedule + row * 3)
    target = tl.load(Schedule + row * 3 + 1)
    count = tl.load(Schedule + row * 3 + 2)
    x = tl.arange(0, BLOCK)
    idx = tl.load(Indices + source + x, x < count, other=0)
    val = tl.load(Values + source + x, x < count, other=0)
    tl.store(OutIndices + target + x, idx, x < count)
    tl.store(OutValues + target + x, val, x < count)


def repack_gathered(idx_all, val_all, counts_cpu, max_n):
    world = len(counts_cpu)
    k = len(counts_cpu[0])
    source_offsets = [r * max_n for r in range(world)]
    ends = [0]
    schedule = []
    total = 0
    for slot in range(k):
        for rank in range(world):
            count = counts_cpu[rank][slot]
            for offset in range(0, count, 4096):
                schedule.append((source_offsets[rank] + offset, total + offset, min(4096, count - offset)))
            source_offsets[rank] += count
            total += count
        ends.append(total)
    out_idx = torch.empty(total, dtype=idx_all.dtype, device=idx_all.device)
    out_val = torch.empty(total, dtype=val_all.dtype, device=val_all.device)
    if schedule:
        work = torch.tensor(schedule, dtype=torch.int64, device="cpu").to(idx_all.device)
        bits = {2: torch.int16, 4: torch.int32, 8: torch.int64}[val_all.element_size()]
        _repack[(len(schedule),)](idx_all, val_all.view(bits), out_idx, out_val.view(bits), work, 4096)
    return [(out_idx[ends[i] : ends[i + 1]], out_val[ends[i] : ends[i + 1]]) for i in range(k)]
