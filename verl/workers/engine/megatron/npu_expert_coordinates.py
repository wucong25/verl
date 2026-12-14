"""Pack sparse expert coordinates with one batched NPU kernel."""

import torch
import triton
import triton.language as tl


@triton.jit
def _pack(
    Meta,
    Schedule,
    OutIdx,
    OutVal,
    Counts,
    Valid,
    IndexType: tl.constexpr,
    BitsType: tl.constexpr,
    EXP: tl.constexpr,
    MANT: tl.constexpr,
    BLOCK: tl.constexpr,
):
    tile = tl.program_id(0)
    row = tl.load(Schedule + tile * 2)
    block = tl.load(Schedule + tile * 2 + 1)
    meta = Meta + row * 10
    ip = tl.load(meta).to(tl.pointer_type(IndexType))
    vp = tl.load(meta + 1).to(tl.pointer_type(BitsType))
    n = tl.load(meta + 2).to(tl.int32)
    offset = tl.load(meta + 3).to(tl.int32)
    cols = tl.load(meta + 4).to(tl.int32)
    tp = tl.load(meta + 5).to(tl.int32)
    rank = tl.load(meta + 6).to(tl.int32)
    half = tl.load(meta + 7).to(tl.int32)
    gated = tl.load(meta + 9).to(tl.int32)
    x = block * BLOCK + tl.arange(0, BLOCK)
    idx = tl.load(ip + x, x < n, other=0).to(tl.int32)
    bits = tl.load(vp + x, x < n, other=0)
    upper = (gated != 0) & (idx >= half)
    gate_idx = idx - tl.where(upper, half, 0) + rank * half
    row_idx = (idx // cols) * (cols * tp) + rank * cols + idx % cols
    out = tl.where(gated != 0, gate_idx, row_idx)
    nan = ((bits & EXP) == EXP) & ((bits & MANT) != 0)
    tl.store(OutIdx + offset + x, out, x < n)
    tl.store(OutVal + offset + x, bits, x < n)
    good = (x < n) & (~nan)
    tl.store(Counts + tile * 3, tl.sum((good & (~upper)).to(tl.int32), 0))
    tl.store(Counts + tile * 3 + 1, tl.sum((good & upper).to(tl.int32), 0))
    tl.store(Counts + tile * 3 + 2, tl.sum(((x < n) & nan).to(tl.int32), 0))
    tl.store(Valid + offset + x, ~nan, x < n)


def pack_experts(group):
    """Group items are (ordinal, idx, val, slots, resolved mapping)."""
    device = group[0][1].device
    dtype = group[0][2].dtype
    metadata = []
    schedule = []
    offset = 0
    categories = 0
    for ordinal, idx, val, slots, info in group:
        mapping, gated, rows, cols, tp, rank = info
        row = len(metadata)
        n = idx.numel()
        metadata.append(
            [
                idx.data_ptr(),
                val.data_ptr(),
                n,
                offset,
                cols,
                tp,
                rank,
                rows // 2 * cols if gated else 0,
                categories,
                int(gated),
            ]
        )
        schedule.extend((row, tile) for tile in range(triton.cdiv(n, 4096)))
        offset += n
        categories += 2 if gated else 1
    index = torch.empty(offset, dtype=torch.int32, device=device)
    value = torch.empty(offset, dtype=dtype, device=device)
    counts = torch.empty((len(schedule), 3), dtype=torch.int32, device=device)
    valid = torch.empty(offset, dtype=torch.bool, device=device)
    bits = torch.int32 if dtype == torch.float32 else torch.int16
    if schedule:
        meta = torch.tensor(metadata, dtype=torch.int64).to(device)
        sched = torch.tensor(schedule, dtype=torch.int32).to(device)
        exponent, mantissa = {
            torch.bfloat16: (0x7F80, 0x7F),
            torch.float16: (0x7C00, 0x3FF),
            torch.float32: (0x7F800000, 0x7FFFFF),
        }[dtype]
        _pack[(len(schedule),)](
            meta,
            sched,
            index,
            value.view(bits),
            counts,
            valid,
            tl.int64 if group[0][1].dtype == torch.int64 else tl.int32,
            tl.int32 if bits == torch.int32 else tl.int16,
            exponent,
            mantissa,
            4096,
        )
    per_record = [[0, 0] for _ in group]
    nan_count = 0
    for (row, _), (lower, upper, nans) in zip(schedule, counts.cpu().tolist(), strict=True):
        per_record[row][0] += lower
        per_record[row][1] += upper
        nan_count += nans
    cuts = []
    end = 0
    for item, (lower, upper) in zip(group, per_record, strict=True):
        end += lower
        cuts.append(end)
        if item[4][1]:
            end += upper
            cuts.append(end)
    if nan_count == 0:
        return index, value, cuts
    positions = valid.nonzero(as_tuple=False).reshape(-1)
    return index[positions], value.view(bits)[positions].view(dtype), cuts
