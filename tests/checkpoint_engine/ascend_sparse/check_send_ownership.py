import threading
from types import SimpleNamespace

import torch
import torch_npu  # noqa: F401 - register the NPU backend

from verl.checkpoint_engine import sparse_hccl_engine as m

torch.npu.set_device(0)


def engine():
    e = object.__new__(m.SparseHCCLTrainerWeightTransferEngine)
    e.model_update_group = SimpleNamespace(device=torch.device("npu:0"))
    e.enable_send_pipeline(2)
    return e


for dtype in [torch.bfloat16, torch.float32]:
    e = engine()
    got = []
    gate = threading.Event()

    def send(patches, gate=gate, got=got):
        assert gate.wait(10)
        got.extend((p.indices.cpu().clone(), p.values.cpu().clone()) for p in patches)

    e._broadcast_chunk_sync = send
    idx = torch.arange(8192, dtype=torch.int32, device="npu")
    val = torch.arange(8192, dtype=torch.float32, device="npu").to(dtype)
    expected = []
    for version in [0, 1]:
        view_i = idx[::2]
        view_v = val[::2]
        expected.append((view_i.cpu().clone(), view_v.cpu().clone()))
        e._broadcast_chunk([m.SparseWeightPatch("x", view_i, view_v, (8192,))])
        idx.add_(1)
        val.add_(16)
    idx.zero_()
    val.zero_()
    gate.set()
    e.drain_pending()
    assert len(got) == 2
    for (i, v), (ei, ev) in zip(got, expected, strict=True):
        assert torch.equal(i, ei)
        itype = torch.int16 if dtype == torch.bfloat16 else torch.int32
        assert torch.equal(v.view(itype), ev.view(itype))
    e._send_pool.shutdown(wait=True)
e = engine()


def fail(patches):
    raise ValueError("injected send failure")


e._broadcast_chunk_sync = fail
e._broadcast_chunk([m.SparseWeightPatch("x", idx, val, (8192,))])
try:
    e.drain_pending()
except ValueError as exc:
    assert str(exc) == "injected send failure"
else:
    raise AssertionError("send error not surfaced")
e._send_pool.shutdown(wait=True)
print("PASS async retained BF16/FP32 noncontiguous source views across reuse; send error surfaced", flush=True)
