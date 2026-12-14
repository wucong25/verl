import os
import time

import torch

from verl.checkpoint_engine.npu_sparse_direct import _ExpertStorage as Storage
from verl.checkpoint_engine.npu_sparse_direct import _ExpertView as View

device = os.environ.get("TEST_DEVICE", "npu")
if device == "npu":
    import torch_npu  # noqa: F401 - register the NPU backend

    torch.npu.set_device(0)
passed = 0
for dtype in (torch.float32, torch.bfloat16):
    for permutation in ((0, 1, 2), (0, 2, 1), (2, 1, 0)):
        backing = torch.arange(24 * 16 * 32 + 64, dtype=torch.float32, device=device).to(dtype)
        param = backing[32:-32].view(24, 16, 32).permute(permutation)
        storage = Storage(param)
        for local in range(param.shape[0]):
            expected = param.data[local].transpose(0, 1)
            actual = View(storage, local)
            assert tuple(expected.shape) == actual.shape
            assert expected.stride() == actual.stride()
            assert expected.storage_offset() == actual.storage_offset()
            assert expected.data_ptr() == actual.data_ptr()
            assert expected.device == actual.device and expected.dtype == actual.dtype
            assert torch.equal(actual.as_tensor(), expected)
            assert actual.as_strided((backing.numel(),), (1,), storage_offset=0).data_ptr() == backing.data_ptr()
            passed += 1
        for local in (-1, param.shape[0]):
            try:
                View(storage, local)
            except ValueError:
                pass
            else:
                raise AssertionError("Invalid expert accepted")
param = torch.empty((128, 512, 2048), dtype=torch.bfloat16, device=device)
storage = Storage(param)
for name, fn in [("tensor", lambda i: param.data[i].transpose(0, 1)), ("metadata", lambda i: View(storage, i))]:
    for repeat in range(3):
        start = time.perf_counter()
        for i in range(10000):
            result = fn(i % 128)
        print(name, repeat, time.perf_counter() - start, flush=True)
print("PASS", passed, "expert metadata layouts, offsets, permutations, invalid local IDs", device, flush=True)
