"""Check packed send ownership and transport order on an idle Ascend device."""

import threading
from types import SimpleNamespace

import torch
import torch_npu  # noqa: F401 - register the NPU backend

from verl.checkpoint_engine import sparse_hccl_engine as m

torch.npu.set_device(0)


def engine(pipeline=True):
    obj = object.__new__(m.SparseHCCLTrainerWeightTransferEngine)
    obj.model_update_group = SimpleNamespace(device=torch.device("npu:0"))
    if pipeline:
        obj.enable_send_pipeline(2)
    return obj


def bits_equal(a, b):
    raw = {torch.float16: torch.int16, torch.bfloat16: torch.int16, torch.float32: torch.int32}
    dtype = raw.get(a.dtype, a.dtype)
    assert a.dtype == b.dtype and torch.equal(a.view(dtype), b.view(dtype))


def inputs():
    patches = []
    for i, dtype in enumerate((torch.bfloat16, torch.float32, torch.float16, torch.bfloat16)):
        idx = torch.arange(64, device="npu", dtype=torch.int64 if i % 2 else torch.int32)[::2]
        vals = torch.arange(64, device="npu", dtype=torch.float32).to(dtype)[::2]
        vals[:4] = torch.tensor([float("nan"), float("inf"), -float("inf"), -0.0], device="npu", dtype=dtype)
        patches.append(m.SparseWeightPatch(str(i), idx, vals, (128,)))
    patches.append(m.SparseWeightPatch("empty", patches[0].indices[:0], patches[0].values[:0], (128,)))
    return patches


def reference(patches):
    nonempty = [p for p in patches if p.indices.numel()]
    names = [p.name for p in nonempty]
    dtypes = [str(p.values.dtype).split(".")[-1] for p in nonempty]
    idx = torch.cat([p.indices.cpu().to(torch.int32) for p in nonempty])
    vals = {
        dt: torch.cat([p.values.cpu() for p in nonempty if str(p.values.dtype).split(".")[-1] == dt])
        for dt in sorted(set(dtypes))
    }
    return names, dtypes, idx, vals


obj = engine()
gate = threading.Event()
got = []


def receive(info, idx, vals):
    assert gate.wait(30)
    got.append((info, idx.cpu(), {k: v.cpu() for k, v in vals.items()}))


obj._broadcast_packed_chunk = receive
patches = inputs()
expected = []
for repeat in range(2):
    expected.append(reference(patches))
    obj._broadcast_chunk(patches)
    for patch in patches:
        patch.indices.add_(1)
        patch.values.add_(16)
for patch in patches:
    patch.indices.zero_()
    patch.values.zero_()
gate.set()
obj.drain_pending()
assert len(got) == 2
for (info, idx, vals), (names, dtypes, expected_idx, expected_vals) in zip(got, expected, strict=True):
    assert info.names == names and info.dtype_names == dtypes
    assert info.num_updates_list == [32] * 4 and info.shapes == [[128]] * 4 and info.packed
    bits_equal(idx, expected_idx)
    assert list(vals) == sorted(expected_vals)
    for key in vals:
        bits_equal(vals[key], expected_vals[key])
obj._send_pool.shutdown(wait=True)
print(
    "PASS asynchronous ownership: mixed dtypes, strided views, source reuse, NaN/Inf/negative zero, empty patches",
    flush=True,
)

obj = engine()


def fail(*args):
    raise ValueError("injected packed send failure")


obj._broadcast_packed_chunk = fail
obj._broadcast_chunk(inputs())
try:
    obj.drain_pending()
except ValueError as exc:
    assert str(exc) == "injected packed send failure"
else:
    raise AssertionError("missing send failure")
try:
    obj._broadcast_chunk(inputs())
except ValueError:
    pass
else:
    raise AssertionError("missing sticky send failure")
obj._send_pool.shutdown(wait=True)
print("PASS send failure propagation", flush=True)

obj = engine(False)
sent, updates = [], []
obj.model_update_group.broadcast = lambda tensor, src, stream: sent.append(tensor.cpu())
obj.client = SimpleNamespace(update_weights=lambda info: updates.append(info))
patches = inputs()
expected = reference(patches)
obj._broadcast_chunk(patches)
assert len(updates) == 1 and updates[0]["names"] == expected[0]
bits_equal(sent[0], expected[2])
for actual, dtype in zip(sent[1:], sorted(expected[3]), strict=True):
    bits_equal(actual, expected[3][dtype])
obj._broadcast_chunk([patches[-1]])
assert len(updates) == 1
print("PASS direct transport metadata, dtype broadcast order, empty no-op", flush=True)
