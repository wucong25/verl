from types import SimpleNamespace

import mindspeed.megatron_adaptor  # noqa: F401
import torch
import torch_npu  # noqa: F401
from megatron.bridge.models.conversion.param_mapping import AutoMapping, GatedMLPMapping, RowParallelMapping

from verl.workers.engine.megatron.delta_export import _native_mcore_hf_delta_entry, _ProbeGroup
from verl.workers.engine.megatron.sparse_expert_coordinates import try_expert_entries


def make_examples():
    g = torch.Generator().manual_seed(759)
    items = []
    expected = []
    for ordinal in range(96):
        tp = [1, 2, 3, 4, 8][ordinal % 5]
        rank = ordinal % tp
        gated = ordinal % 2 == 0
        cls = GatedMLPMapping if gated else RowParallelMapping
        m = object.__new__(cls)
        m.megatron_param = f"decoder.layers.0.mlp.experts.linear_fc1.weight{ordinal}"
        prefix = f"model.layers.0.mlp.experts.{ordinal}"
        m.hf_param = (
            {"gate": prefix + ".gate_proj.weight", "up": prefix + ".up_proj.weight"}
            if gated
            else prefix + ".down_proj.weight"
        )
        m._tp_group = m._etp_group = _ProbeGroup(tp, rank)
        m.pp_group = _ProbeGroup(1, 0)
        m.ep_group = _ProbeGroup(2, 0)

        def gather(t, tp=tp, rank=rank):
            out = [torch.full_like(t, float("nan")) for _ in range(tp)]
            out[rank] = t
            return out

        m.gather_from_tp_ranks = gather
        m.gather_from_ep_ranks = lambda t, module, name: {name: t}
        dtype = [torch.bfloat16, torch.float16, torch.float32][ordinal % 3]
        rows = 2 * (3 + ordinal % 7)
        cols = 5 + ordinal % 11
        param = torch.empty((rows, cols), dtype=dtype, device="npu")
        sample = m.megatron_to_hf(param, None)
        slots = [("unowned", (rows, cols))] + [(name, tuple(v.shape)) for name, v in reversed(list(sample.items()))]
        rec = SimpleNamespace(probe=m, param=param, module=None, slots=slots, megatron_name=m.megatron_param)
        if ordinal % 3 == 0:
            wrapped = object.__new__(AutoMapping)
            wrapped.megatron_param = m.megatron_param
            wrapped.hf_param = m.hf_param
            wrapped._mapping = m
            wrapped.permute_dims = None
            rec.probe = wrapped
        n = [0, 1, 7, rows * cols][ordinal % 4]
        idx = torch.randperm(rows * cols, generator=g)[:n].sort().values.to(device="npu", dtype=torch.int32)
        val = torch.randn(n, generator=g).to(device="npu", dtype=dtype)
        if n > 2:
            val[0] = -0.0
            val[1] = float("nan")
            val[2] = float("inf")
        if ordinal % 13 == 0:
            val.fill_(float("nan"))
        items.append((rec, idx, val, slots))
        expected.append(_native_mcore_hf_delta_entry(rec, None, idx, val, {}))

    return items, expected, g


def main():
    torch.npu.set_device(0)
    items, expected, g = make_examples()
    for order in (list(range(96)), list(reversed(range(96))), torch.randperm(96, generator=g).tolist()):
        for batchsize in (1, 7, 32, 96):
            for start in range(0, 96, batchsize):
                selected = order[start : start + batchsize]
                got = try_expert_entries([items[i] for i in selected])
                for i, actual in zip(selected, got, strict=True):
                    want = expected[i]
                    assert actual[:2] == want[:2]
                    assert torch.equal(actual[2], want[2]) and torch.equal(actual[3], want[3])
                    bits = torch.int32 if actual[4].dtype == torch.float32 else torch.int16
                    assert torch.equal(actual[4].view(bits), want[4].view(bits))
    print(
        "PASS 1152 mixed-batch native comparisons: batch1/7/32/96, reordered records, "
        "mixed dtype/TP/shapes, empty/all-NaN",
        flush=True,
    )


if __name__ == "__main__":
    main()
