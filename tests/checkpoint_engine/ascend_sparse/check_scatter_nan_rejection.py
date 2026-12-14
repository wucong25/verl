"""Check NaN payload rejection preserves the complete backing storage."""

import torch
import torch_npu  # noqa: F401
from vllm.model_executor.model_loader.checkpoint_weight_patch import CheckpointWeightPatch

from verl.checkpoint_engine import npu_sparse_direct as m

torch.npu.set_device(0)
words = torch.arange(65536, dtype=torch.int32)
values = words.to(torch.int16).view(torch.bfloat16)
shape = (512, 512)
host = torch.arange(512 * 512 + 32, dtype=torch.int32).to(torch.int16)
expected = host.clone()
idx = (torch.arange(len(values), dtype=torch.int32) * 3).sort().values
view = expected[16:-16].view(512, 512).T
view[idx.long() // 512, idx.long() % 512] = values.view(torch.int16)
dev = host.to("npu")
dest = dev[16:-16].view(torch.bfloat16).view(512, 512).T
p = CheckpointWeightPatch(
    name="bits.weight", shape=shape, dtype=torch.bfloat16, indices=idx.to("npu"), values=values.to("npu")
)
try:
    m.apply_entries([(p, dest, 0, 0, 512, 0)])
except ValueError as exc:
    assert "NaN or out-of-range indices" in str(exc)
else:
    raise AssertionError("NaN payload must be rejected before writes")
torch.npu.synchronize()
actual = dev.cpu()
assert torch.equal(actual, host), int((actual != host).sum())
print(
    "PASS NaN-containing all-word payload rejected before any write; entire backing storage unchanged",
    len(values),
    flush=True,
)
