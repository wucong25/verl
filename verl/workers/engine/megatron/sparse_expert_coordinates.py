"""Batched exact Bridge expert coordinate conversion."""

import torch


def _mapping(rec, slots):
    from megatron.bridge.models.conversion.param_mapping import (
        AutoMapping,
        GatedMLPMapping,
        RowParallelMapping,
        _module_uses_fsdp,
    )

    mapping = rec.probe
    if type(mapping) is AutoMapping:
        if mapping.permute_dims is not None:
            return None
        mapping = mapping._mapping
    if type(mapping) not in (GatedMLPMapping, RowParallelMapping):
        return None
    if not mapping.is_expert or mapping.is_adapter or _module_uses_fsdp(rec.module):
        return None
    if type(rec.param) not in (torch.Tensor, torch.nn.Parameter) or rec.param.ndim != 2 or slots is None:
        return None
    rows, cols = rec.param.shape
    tp, rank = mapping.tp_size, mapping.tp_rank
    if not (0 <= rank < tp) or rows <= 0 or cols <= 0:
        return None
    gated = type(mapping) is GatedMLPMapping
    if gated:
        if rows % 2:
            return None
        expected = {mapping.hf_param["gate"]: (rows // 2 * tp, cols), mapping.hf_param["up"]: (rows // 2 * tp, cols)}
    else:
        expected = {str(mapping.hf_param): (rows, cols * tp)}
    table = dict(slots)
    if any(table.get(name) != shape or shape[0] * shape[1] >= 2**31 for name, shape in expected.items()):
        return None
    return mapping, gated, rows, cols, tp, rank


def _torch_expert_entries(items):
    """Return entries or None fallbacks in input order; caller bounds batch size.

    Input positions must be sorted and unique, as provided by the shard diff.
    A concatenated sparse coordinate space lets all NaN filtering and gate/up
    split searches share two host synchronizations per device/dtype group.
    """
    outputs = [None] * len(items)
    groups = {}
    for ordinal, (rec, idx, val, slots) in enumerate(items):
        info = _mapping(rec, slots)
        if info is not None:
            groups.setdefault((idx.device, val.dtype), []).append((ordinal, idx, val, slots, info))
    for group in groups.values():
        shifted, values, bounds, starts = [], [], [], []
        offset = 0
        for ordinal, idx, val, slots, info in group:
            mapping, gated, rows, cols, tp, rank = info
            starts.append(offset)
            shifted.append(idx.to(torch.int64) + offset)
            values.append(val)
            if gated:
                bounds.append(offset + rows // 2 * cols)
            offset += rows * cols
            bounds.append(offset)
        all_idx = torch.cat(shifted)
        all_val = torch.cat(values)
        valid = (~torch.isnan(all_val)).nonzero(as_tuple=False).reshape(-1)
        idx = all_idx[valid]
        val = all_val[valid]
        cuts = torch.searchsorted(idx, torch.tensor(bounds, dtype=torch.int64, device=idx.device)).cpu().tolist()
        first = 0
        boundary = 0
        for (ordinal, _, _, slots, info), start in zip(group, starts, strict=True):
            mapping, gated, rows, cols, tp, rank = info
            result = {}
            if gated:
                middle, last = cuts[boundary : boundary + 2]
                boundary += 2
                half = rows // 2 * cols
                result[mapping.hf_param["gate"]] = (
                    (idx[first:middle] - start + rank * half).to(torch.int32),
                    val[first:middle],
                )
                result[mapping.hf_param["up"]] = (
                    (idx[middle:last] - start + (rank - 1) * half).to(torch.int32),
                    val[middle:last],
                )
            else:
                last = cuts[boundary]
                boundary += 1
                local = (idx[first:last] - start).to(torch.int32)
                result[str(mapping.hf_param)] = (
                    (local // cols) * (cols * tp) + rank * cols + local % cols,
                    val[first:last],
                )
            counts = torch.tensor(
                [result[name][0].numel() if name in result else 0 for name, _ in slots], dtype=torch.int64
            )
            indices = [result[name][0] for name, _ in slots if name in result]
            vals = [result[name][1] for name, _ in slots if name in result]
            outputs[ordinal] = (
                slots,
                str(val.dtype).replace("torch.", ""),
                counts,
                torch.cat(indices),
                torch.cat(vals),
            )
            first = last
    return outputs


def try_expert_entry(rec, lidx, lval, slots):
    return try_expert_entries([(rec, lidx, lval, slots)])[0]


def try_expert_entries(items):
    outputs = [None] * len(items)
    groups = {}
    for ordinal, (rec, idx, val, slots) in enumerate(items):
        info = _mapping(rec, slots)
        if info is not None:
            groups.setdefault((idx.device, idx.dtype, val.dtype), []).append((ordinal, idx, val, slots, info))
    for group in groups.values():
        supported = all(
            idx.device.type == "npu"
            and val.device == idx.device
            and idx.dtype in (torch.int32, torch.int64)
            and val.dtype in (torch.bfloat16, torch.float16, torch.float32)
            and idx.is_contiguous()
            and val.is_contiguous()
            for _, idx, val, _, _ in group
        )
        if not supported or sum(x[1].numel() for x in group) >= 2**31:
            fallback = _torch_expert_entries([items[x[0]] for x in group])
            for row, entry in zip(group, fallback, strict=True):
                outputs[row[0]] = entry
            continue
        from .npu_expert_coordinates import pack_experts

        idx, val, cuts = pack_experts(group)
        first = 0
        boundary = 0
        for ordinal, _, _, slots, info in group:
            mapping, gated, rows, cols, tp, rank = info
            if gated:
                middle, last = cuts[boundary : boundary + 2]
                boundary += 2
                names = [mapping.hf_param["gate"], mapping.hf_param["up"]]
                ranges = {names[0]: (first, middle), names[1]: (middle, last)}
            else:
                last = cuts[boundary]
                boundary += 1
                names = [str(mapping.hf_param)]
                ranges = {names[0]: (first, last)}
            counts = torch.tensor(
                [ranges[name][1] - ranges[name][0] if name in ranges else 0 for name, _ in slots], dtype=torch.int64
            )
            ordered = [name for name, _ in slots if name in ranges]
            if ordered == names:
                out_idx, out_val = idx[first:last], val[first:last]
            else:
                out_idx = torch.cat([idx[slice(*ranges[name])] for name in ordered])
                out_val = torch.cat([val[slice(*ranges[name])] for name in ordered])
            outputs[ordinal] = (slots, str(val.dtype).replace("torch.", ""), counts, out_idx, out_val)
            first = last
    return outputs
