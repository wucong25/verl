import torch
import torch_npu  # noqa: F401 - register the NPU backend
from vllm.model_executor.model_loader.checkpoint_weight_patch import CheckpointWeightPatch

from verl.checkpoint_engine import npu_sparse_direct as m

torch.npu.set_device(0)
g = torch.Generator().manual_seed(751)
passed = 0
for tp, rank, rows, cols in [(3, 1, 192, 96), (4, 2, 128, 256), (1, 0, 64, 32)]:
    width = rows // tp
    experts = 5
    # Guard regions share the storage but must remain bitwise unchanged.
    gate_host = torch.randn((experts * cols * width * 2 + 32,), generator=g).bfloat16()
    down_host = torch.randn((experts * width * cols + 32,), generator=g).bfloat16()
    gate = gate_host.to("npu")
    down = down_host.to("npu")
    gate_view = gate[16:-16].view(experts, cols, width * 2)
    down_view = down[16:-16].view(experts, width, cols)
    expected_gate = gate_host.clone()
    expected_down = down_host.clone()
    eg = expected_gate[16:-16].view(experts, cols, width * 2)
    ed = expected_down[16:-16].view(experts, width, cols)
    entries = []
    for expert in range(experts):
        for proj in ["gate", "up", "down"]:
            shape = (cols, rows) if proj == "down" else (rows, cols)
            dim = 1 if proj == "down" else 0
            shift = width if proj == "up" else 0
            indices = torch.randperm(shape[0] * shape[1], generator=g)[:1000].sort().values
            values = torch.randn(len(indices), generator=g).bfloat16()
            values[0] = -0.0
            r = indices // shape[1]
            c = indices % shape[1]
            lane = c if dim == 1 else r
            valid = (lane >= rank * width) & (lane < (rank + 1) * width)
            if dim == 0:
                r = r - rank * width + shift
            else:
                c = c - rank * width
            target = ed[expert].T if dim == 1 else eg[expert].T
            target.view(torch.int16)[r[valid], c[valid]] = values.view(torch.int16)[valid]
            patch = CheckpointWeightPatch(
                name=f"{expert}.{proj}",
                shape=shape,
                dtype=torch.bfloat16,
                indices=indices.to(device="npu", dtype=torch.int32),
                values=values.to("npu"),
            )
            dest = down_view[expert].T if dim == 1 else gate_view[expert].T
            entries.append((patch, dest, dim, rank * width, (rank + 1) * width, shift))
    assert m.apply_entries(entries)
    torch.npu.synchronize()
    assert torch.equal(gate.cpu().view(torch.int16), expected_gate.view(torch.int16))
    assert torch.equal(down.cpu().view(torch.int16), expected_down.view(torch.int16))
    # A bad final patch must not allow earlier entries to modify storage.
    saved_gate = gate.clone()
    saved_down = down.clone()
    entries[-1][0].indices[0] = -1
    try:
        m.apply_entries(entries)
    except ValueError:
        pass
    else:
        raise AssertionError("invalid batch accepted")
    assert torch.equal(gate.view(torch.int16), saved_gate.view(torch.int16))
    assert torch.equal(down.view(torch.int16), saved_down.view(torch.int16))
    passed += 1
print("PASS grouped gate/up/down layouts, TP1/3/4, full-storage guards and batch rejection", passed, flush=True)
