import time
from types import SimpleNamespace

import torch
import torch_npu  # noqa: F401 - register the NPU backend

from verl.checkpoint_engine import npu_index_order as m

torch.npu.set_device(0)
g = torch.Generator().manual_seed(751)
passed = 0
valid = []


def patch(x, cols, dtype=torch.int32):
    return SimpleNamespace(indices=x.to(device="npu", dtype=dtype), shape=(128, cols))


def check(x, cols, expected=None):
    global passed
    p = patch(x, cols)
    v = m.indices_have_proven_order([p])
    if expected is not None:
        assert v == expected, (cols, len(x), v, expected)
    if v:
        assert len(torch.unique(x)) == len(x)
    passed += 1
    return p


for cols in [1, 3, 12, 16, 96, 128, 2048]:
    x = torch.arange(cols * 16, dtype=torch.int32)
    valid.append(check(x, cols, True))
    for bands in [2, 4, 8, 16]:
        if cols % bands:
            continue
        lane = (x % cols) // (cols // bands)
        y = x[torch.argsort(lane, stable=True)]
        valid.append(check(y, cols, True))
        if len(y) > 2:
            bad = y.clone()
            bad[-1] = bad[0]
            check(bad, cols, False)
for n in [2, 4095, 4096, 4097, 8193]:
    x = torch.arange(n, dtype=torch.int32)
    check(x, 128, True)
    x[-1] = x[0]
    check(x, 128, False)
for _ in range(50):
    x = torch.randint(0, 100, (80,), generator=g, dtype=torch.int32)
    check(x, 12, False)
assert m.indices_have_proven_order(valid)
bad = patch(torch.tensor([2, 2]), 128)
assert not m.indices_have_proven_order(valid + [bad])
assert not m.indices_have_proven_order([patch(torch.arange(10), 128, torch.int64)])
assert m.indices_have_proven_order([])
# Time only after compilation, including one host result transfer.
for _ in range(3):
    m.indices_have_proven_order(valid)
t0 = time.perf_counter()
for _ in range(20):
    assert m.indices_have_proven_order(valid)
print(
    "PASS cases", passed + 4, "batch_patches", len(valid), "batch_seconds", (time.perf_counter() - t0) / 20, flush=True
)
