from types import SimpleNamespace

import mindspeed.megatron_adaptor  # noqa: F401
import torch
import torch_npu  # noqa: F401
from megatron.bridge.models.conversion.param_mapping import GatedMLPMapping, RowParallelMapping

from verl.workers.engine.megatron.delta_export import _native_mcore_hf_delta_entry as mcore_hf_delta_entry
from verl.workers.engine.megatron.delta_export import _ProbeGroup
from verl.workers.engine.megatron.sparse_expert_coordinates import try_expert_entries


def main():
    torch.npu.set_device(0)
    g = torch.Generator().manual_seed(751)
    for cls, shape in [(GatedMLPMapping, (1024, 2048)), (RowParallelMapping, (2048, 512))]:
        m = object.__new__(cls)
        m.megatron_param = "decoder.layers.0.mlp.experts.linear_fc1.weight0"
        m.hf_param = (
            {
                "gate": "model.layers.0.mlp.experts.0.gate_proj.weight",
                "up": "model.layers.0.mlp.experts.0.up_proj.weight",
            }
            if cls is GatedMLPMapping
            else "model.layers.0.mlp.experts.0.down_proj.weight"
        )
        m._tp_group = m._etp_group = _ProbeGroup(4, 2)
        m.pp_group = _ProbeGroup(1, 0)
        m.ep_group = _ProbeGroup(2, 0)
        placeholder = torch.full(shape, float("nan"), dtype=torch.bfloat16, device="npu")

        def gather(t):
            out = [placeholder] * 4  # noqa: B023 - called synchronously after each dtype update
            out[2] = t
            return out

        m.gather_from_tp_ranks = gather
        m.gather_from_ep_ranks = lambda t, module, name: {name: t}
        param = torch.empty(shape, dtype=torch.bfloat16, device="npu")
        sample = m.megatron_to_hf(param, None)
        slots = [(n, tuple(t.shape)) for n, t in sample.items()]
        rec = SimpleNamespace(probe=m, param=param, module=None, slots=slots, megatron_name=m.megatron_param)
        for dtype in [torch.bfloat16, torch.float16, torch.float32]:
            placeholder = torch.full(shape, float("nan"), dtype=dtype, device="npu")
            rec.param = torch.empty(shape, dtype=dtype, device="npu")
            for ratio in [0.001, 0.01, 0.1]:
                idx = (
                    torch.randperm(rec.param.numel(), generator=g)[: int(rec.param.numel() * ratio)]
                    .sort()
                    .values.to("npu")
                )
                val = torch.randn(idx.numel(), generator=g).to(device="npu", dtype=dtype)
                positions = sorted(
                    set(x for x in [0, 1, 4095, 4096, 8191, 8192, idx.numel() // 2, idx.numel() - 1] if x < idx.numel())
                )
                val[positions] = float("nan")
                val[2] = -0.0
                val[3] = float("inf")
                for all_nan in [False, True]:
                    if all_nan:
                        val.fill_(float("nan"))
                    expected = mcore_hf_delta_entry(rec, None, idx, val, {})
                    actual = try_expert_entries([(rec, idx, val, slots)] * 8)
                    bits = torch.int32 if dtype == torch.float32 else torch.int16
                    for item in actual:
                        assert item[:2] == expected[:2]
                        assert all(torch.equal(a, b) for a, b in zip(expected[2:4], item[2:4], strict=True))
                        assert torch.equal(expected[4].view(bits), item[4].view(bits))
    print(
        "PASS 288 multi-tile NaN native comparisons: gate/down, BF16/FP16/FP32, "
        "tile edges4095/4096/8191/8192, allNaN, Inf, negativezero",
        flush=True,
    )


if __name__ == "__main__":
    main()
