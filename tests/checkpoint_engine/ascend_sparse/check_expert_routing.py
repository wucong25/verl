"""Synthetic model routing test; run only when the benchmark NPUs are idle."""

import os
from types import SimpleNamespace

import torch
import torch_npu  # noqa: F401 - register the NPU backend
import vllm_ascend.ascend_config as ascend_config
from vllm.model_executor.model_loader.checkpoint_weight_patch import CheckpointWeightPatch

from verl.checkpoint_engine import npu_sparse_direct as m

torch.npu.set_device(0)
os.environ.pop("VERL_SPARSE_VERIFY_NATIVE", None)
# This synthetic model has no vLLM engine configuration. Keep the production
# layout validator, supplying only the configuration flags it consumes.
ascend_config.get_ascend_config = lambda: SimpleNamespace(weight_nz_mode=False, enable_fused_mc2=False)
g = torch.Generator().manual_seed(751)
passed = 0
for modular in (False, True):
    for tp, rank, rows, cols in [(3, 1, 192, 96), (4, 2, 128, 256), (1, 0, 64, 32)]:
        width, experts = rows // tp, 5
        gate_host = torch.randn(experts * cols * width * 2 + 32, generator=g).bfloat16()
        down_host = torch.randn(experts * width * cols + 32, generator=g).bfloat16()
        gate, down = gate_host.to("npu"), down_host.to("npu")
        expected_gate, expected_down = gate_host.clone(), down_host.clone()
        eg = expected_gate[16:-16].view(experts, cols, width * 2)
        ed = expected_down[16:-16].view(experts, width, cols)
        layer = torch.nn.Module()
        layer.w13_weight = torch.nn.Parameter(gate[16:-16].view(experts, cols, width * 2), requires_grad=False)
        layer.w2_weight = torch.nn.Parameter(down[16:-16].view(experts, width, cols), requires_grad=False)
        layer.dynamic_eplb = False
        layer.moe_config = SimpleNamespace(tp_rank=rank, tp_size=tp)
        layer._map_global_expert_id_to_local_expert_id = lambda i: i - 7 if 7 <= i < 12 else -1
        model = torch.nn.Module()
        model.block = torch.nn.Module()
        model.block.experts = torch.nn.Module() if modular else layer
        if modular:
            model.block.experts.routed_experts = layer
        patches = []
        for expert in range(experts):
            for proj in ("gate", "up", "down"):
                shape = (cols, rows) if proj == "down" else (rows, cols)
                idx = torch.randperm(shape[0] * shape[1], generator=g)[:100].sort().values
                val = torch.randn(len(idx), generator=g).bfloat16()
                val[0] = -0.0
                r, c = idx // shape[1], idx % shape[1]
                lane = c if proj == "down" else r
                valid = (lane >= rank * width) & (lane < (rank + 1) * width)
                if proj == "down":
                    c = c - rank * width
                    target = ed[expert].T
                else:
                    r = r - rank * width + (width if proj == "up" else 0)
                    target = eg[expert].T
                target.view(torch.int16)[r[valid], c[valid]] = val.view(torch.int16)[valid]
                patches.append(
                    CheckpointWeightPatch(
                        name=f"block.experts.{expert + 7}.{proj}_proj.weight",
                        shape=shape,
                        dtype=torch.bfloat16,
                        indices=idx.to(device="npu", dtype=torch.int32),
                        values=val.to("npu"),
                    )
                )
        pending = [
            CheckpointWeightPatch(
                name=n,
                shape=(rows, cols),
                dtype=torch.bfloat16,
                indices=torch.tensor([0], device="npu", dtype=torch.int32),
                values=torch.tensor([1], device="npu", dtype=torch.bfloat16),
            )
            for n in ("block.experts.0.gate_proj.weight", "block.missing.7.gate_proj.weight", "block.nonexpert.weight")
        ]
        result = m.apply_expert_patches(model, patches + pending)
        assert len(result) == len(pending) and all(a is b for a, b in zip(result, pending, strict=True))
        torch.npu.synchronize()
        assert torch.equal(gate.cpu().view(torch.int16), expected_gate.view(torch.int16))
        assert torch.equal(down.cpu().view(torch.int16), expected_down.view(torch.int16))
        layer.quant_config = object()
        result = m.apply_expert_patches(model, patches)
        assert len(result) == len(patches) and all(a is b for a, b in zip(result, patches, strict=True))
        layer.quant_config = None
        model.num_redundant_experts = 1
        result = m.apply_expert_patches(model, patches)
        assert len(result) == len(patches)
        passed += 1
print(
    "PASS routing: legacy/modular, TP1/3/4, expert remapping, storage guards, unsupported pending:",
    passed,
    flush=True,
)
