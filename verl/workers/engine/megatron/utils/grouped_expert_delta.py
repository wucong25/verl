"""Batched sparse export in checkpoint slot order for Qwen3 experts."""

import torch
import torch.distributed as dist
from megatron.bridge.models.conversion.param_mapping import AutoMapping, GatedMLPMapping, RowParallelMapping


def segments(rec):
    if rec.spec.gather_group is not dist.group.WORLD:
        return None
    if not all(".mlp.experts." in name for name, _ in rec.slots):
        return None
    if rec.param is None or not rec.spec.contributes:
        return {}
    if rec.param.ndim != 2 or rec.param.dtype != torch.bfloat16 or not rec.param.is_contiguous():
        return None
    rows, cols = rec.param.shape
    m = rec.probe
    shapes = dict(rec.slots)
    if type(m) is GatedMLPMapping and m.is_expert and rows % 2 == 0:
        half = rows // 2
        n = half * cols
        result = {}
        for part, key in enumerate(("gate", "up")):
            name = str(m.hf_param[key])
            if not name.endswith(f".{key}_proj.weight") or shapes.get(name) != (half * m.tp_size, cols):
                return None
            result[name] = (rec.param, part * n, n, cols, cols, m.tp_rank * n)
        return result
    if type(m) is AutoMapping and type(m._mapping) is RowParallelMapping:
        m = m._mapping
        name = str(m.hf_param)
        if name.endswith(".down_proj.weight") and shapes.get(name) == (rows, cols * m.tp_size):
            return {name: (rec.param, 0, rows * cols, cols, cols * m.tp_size, m.tp_rank * cols)}
    return None


class ExpertBatch:
    def __init__(self, rows, device):
        self.slots = []
        self.slices = []
        self.group = rows[0][0].spec.gather_group
        self.device = device
        ends, metadata = [], []
        size = 0
        for rec, local in rows:
            for name, shape in rec.slots:
                self.slots.append((name, shape))
                source = local.get(name)
                width, stride, base = 1, 1, 0
                start = size
                if source is not None:
                    param, offset, n, width, stride, base = source
                    self.slices.append((param, offset, n))
                    size += n
                ends.append(size)
                metadata.append((start, width, stride, base))
        self.ends = torch.tensor(ends, dtype=torch.int32, device=device)
        self.metadata = torch.tensor(metadata, dtype=torch.int32, device=device)
        self.previous = self.read()

    def read(self):
        # Read through the parameter object after MindSpeed reloads its storage.
        if not self.slices:
            return torch.empty(0, dtype=torch.bfloat16, device=self.device)
        return torch.cat([p.detach().view(-1).narrow(0, offset, n) for p, offset, n in self.slices])

    def export(self):
        current = self.read()
        from verl.checkpoint_engine.delta_sync.sparse_gather import bytewise_changed_indices

        changed = bytewise_changed_indices(current, self.previous)
        self.previous = current
        if changed.numel():
            positions = changed.int()
            slot = torch.searchsorted(self.ends, positions, right=True)
            meta = self.metadata[slot]
            local = positions - meta[:, 0]
            row = torch.div(local, meta[:, 1], rounding_mode="floor")
            idx = row * meta[:, 2] + local.remainder(meta[:, 1]) + meta[:, 3]
            cuts = torch.searchsorted(positions, self.ends)
            counts = cuts - torch.cat((cuts.new_zeros(1), cuts[:-1]))
            values = current.index_select(0, changed)
        else:
            counts = self.ends.new_zeros(len(self.slots))
            idx, values = changed.int(), current[:0]
        return self.slots, "bfloat16", counts.long().cpu(), idx, values, self.group


def build_plan(index, device):
    local = [segments(rec) for rec in index]
    valid = torch.tensor([mapping is not None for mapping in local], dtype=torch.int32, device=device)
    # All ranks must form the same row batches, including PP placeholders.
    dist.all_reduce(valid, op=dist.ReduceOp.MIN)
    plan, rows = [], []
    for rec, mapping, grouped in zip(index, local, valid.cpu().tolist(), strict=True):
        if rows and (not grouped or len(rows) == 512):
            plan.append(ExpertBatch(rows, device))
            rows = []
        if grouped:
            rows.append((rec, mapping))
        else:
            plan.append(rec)
    if rows:
        plan.append(ExpertBatch(rows, device))
    return plan
