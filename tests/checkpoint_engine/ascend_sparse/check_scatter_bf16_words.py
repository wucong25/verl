"""Check every non-NaN BF16 input word and preserve all untouched words."""

import torch
import torch_npu  # noqa: F401
from vllm.model_executor.model_loader.checkpoint_weight_patch import CheckpointWeightPatch

from verl.checkpoint_engine import npu_sparse_direct as m

torch.npu.set_device(0)
words = torch.arange(65536, dtype=torch.int32)
valid = ((words & 0x7F80) != 0x7F80) | ((words & 0x7F) == 0)
values = words[valid].to(torch.int16).view(torch.bfloat16)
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
assert m.apply_entries([(p, dest, 0, 0, 512, 0)])
torch.npu.synchronize()
actual = dev.cpu()
assert torch.equal(actual, expected), int((actual != expected).sum())
print(
    "PASS every non-NaN BF16 word including subnormals, signed zeros, infinities; untouched storage includes NaN words",
    len(values),
    flush=True,
)
