"""Check narrow scatter and int64 fallbacks against independent CPU storage.

Run on an idle Ascend NPU; the large-address case allocates slightly over 4 GiB.
"""

import torch
import torch_npu  # noqa: F401
from vllm.model_executor.model_loader.checkpoint_weight_patch import CheckpointWeightPatch

from verl.checkpoint_engine import npu_sparse_direct as m

torch.npu.set_device(0)
g = torch.Generator().manual_seed(9417)
passed = 0
for dim in (0, 1):
    rows, cols, tp, rank = 256, 256, 4, 1
    begin, end = 64, 128
    shape = (64, cols) if dim == 0 else (rows, 64)
    for mode in ("empty", "none", "all", "mixed", "band_order"):
        candidate = torch.randperm(rows * cols, generator=g)
        lane = candidate // cols if dim == 0 else candidate % cols
        if mode == "empty":
            indices = candidate[:0]
        elif mode == "none":
            indices = candidate[(lane < begin) | (lane >= end)][:12000]
        elif mode == "all":
            indices = candidate[(lane >= begin) & (lane < end)][:12000]
        else:
            indices = candidate[:12000]
        if mode == "band_order":
            indices = indices[((indices % cols) // 64 * (rows * cols) + indices).argsort()]
        else:
            indices = indices.sort().values
        values = torch.randn(len(indices), generator=g).bfloat16()
        if len(values):
            values[:3] = torch.tensor([-0.0, float("inf"), -float("inf")]).bfloat16()
        host = torch.randn(shape[0] * shape[1] + 32, generator=g).bfloat16()
        expected = host.clone()
        # A non-contiguous transposed destination inside guarded backing storage.
        target = expected[16:-16].view(shape[1], shape[0]).T
        r, c = indices // cols, indices % cols
        shard = r if dim == 0 else c
        valid = (shard >= begin) & (shard < end)
        if dim == 0:
            r = r - begin
        else:
            c = c - begin
        target.view(torch.int16)[r[valid], c[valid]] = values.view(torch.int16)[valid]
        device = host.to("npu")
        destination = device[16:-16].view(shape[1], shape[0]).T
        patch = CheckpointWeightPatch(
            name="edge.weight",
            shape=(rows, cols),
            dtype=torch.bfloat16,
            indices=indices.to(device="npu", dtype=torch.int32),
            values=values.to("npu"),
        )
        assert m.apply_entries([(patch, destination, dim, begin, end, 0)])
        torch.npu.synchronize()
        assert torch.equal(device.cpu().view(torch.int16), expected.view(torch.int16)), (dim, mode)
        passed += 1
print(
    "PASS scatter CPU reference: empty and TP lanes, multi-tile, band order, raw bits, full-storage guards",
    passed,
    flush=True,
)

# Address above signed int32 must take the unchanged int64 path. Count all
# nonzero raw words to verify the rest of the 4 GiB backing storage is untouched.
large = torch.zeros(2**31 + 64, dtype=torch.int16, device="npu")
dest = large[-32:-16].view(torch.bfloat16).reshape(4, 4)
p = CheckpointWeightPatch(
    name="large.weight",
    shape=(4, 4),
    dtype=torch.bfloat16,
    indices=torch.tensor([0, 7, 15], dtype=torch.int32, device="npu"),
    values=torch.tensor([1.0, -0.0, float("inf")], dtype=torch.bfloat16, device="npu"),
)
assert m.apply_entries([(p, dest, 0, 0, 4, 0)])
expected = torch.zeros(64, dtype=torch.int16)
expected[torch.tensor([32, 39, 47])] = torch.tensor([1.0, -0.0, float("inf")]).bfloat16().view(torch.int16)
assert torch.equal(large[-64:].cpu(), expected)
assert torch.count_nonzero(large).item() == 3
print("PASS >2**31 storage address int64 fallback and entire-storage nonzero guard", flush=True)
del large, dest, p
torch.npu.empty_cache()
# Small storage can still have a logical shard boundary outside signed int32.
dest = torch.zeros((1, 1), dtype=torch.bfloat16, device="npu")
p = CheckpointWeightPatch(
    name="large_boundary.weight",
    shape=(2**31, 1),
    dtype=torch.bfloat16,
    indices=torch.tensor([2**31 - 1], dtype=torch.int32, device="npu"),
    values=torch.tensor([-0.0], dtype=torch.bfloat16, device="npu"),
)
assert m.apply_entries([(p, dest, 0, 2**31 - 1, 2**31, 0)])
assert dest.cpu().view(torch.int16).item() == -32768
print("PASS >int32 logical shard boundary with small storage", flush=True)
