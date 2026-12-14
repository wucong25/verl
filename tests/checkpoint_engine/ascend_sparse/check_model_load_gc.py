"""Check real NPU model loads with optional explicit Python GC deferral."""

import gc
from types import SimpleNamespace
from unittest.mock import Mock, patch

import mindspeed.megatron_adaptor  # noqa: F401
import torch
import torch_npu  # noqa: F401

from verl.utils import megatron_utils


class DDPFixture:
    """Minimal DDP buffer layout backed by real CPU and NPU tensors."""


collector = Mock(wraps=gc.collect)
cache = Mock(wraps=torch.npu.empty_cache)
load = megatron_utils.load_megatron_model_to_gpu
with patch.multiple(
    megatron_utils,
    DDP=DDPFixture,
    gc=SimpleNamespace(collect=collector),
    get_torch_device=lambda: SimpleNamespace(empty_cache=cache),
    get_device_id=lambda: "npu:0",
):
    torch.npu.set_device(0)
    cases = 0
    for dtype in (torch.bfloat16, torch.float16, torch.float32):
        for collect in (True, False):
            for grad in (True, False):
                expected = torch.arange(64, dtype=torch.float32).to(dtype)
                parameter = expected.npu()
                parameter.cpu_data = expected.clone().pin_memory()
                parameter.untyped_storage().resize_(0)
                gradient = torch.empty(64, dtype=dtype, device="npu")
                gradient.untyped_storage().resize_(0)
                buffer = SimpleNamespace(
                    param_data=parameter, param_data_size=64, grad_data=gradient, grad_data_size=64
                )
                model = DDPFixture()
                model.buffers = [buffer]
                model.expert_parallel_buffers = []
                model.module = torch.nn.Linear(8, 8, bias=False, dtype=dtype)
                model.module.weight.requires_grad_(False)
                frozen = model.module.weight.detach().clone()
                for repeated in range(2):
                    collector.reset_mock()
                    cache.reset_mock()
                    load([model], load_grad=grad, collect_garbage=collect)
                    torch.npu.synchronize()
                    assert torch.equal(parameter.cpu().view(torch.uint8), expected.view(torch.uint8))
                    assert torch.equal(model.module.weight.cpu().view(torch.uint8), frozen.view(torch.uint8))
                    assert collector.call_count == int(collect)
                    assert cache.call_count == 1
                    if grad:
                        assert gradient.untyped_storage().nbytes() == 64 * gradient.element_size()
                        assert torch.count_nonzero(gradient).item() == 0
                    else:
                        assert gradient.untyped_storage().nbytes() == 0
                    cases += 1
            plain = torch.nn.Linear(8, 8, bias=False, dtype=dtype)
            plain.weight.grad = torch.ones_like(plain.weight)
            expected = plain.weight.detach().clone()
            collector.reset_mock()
            cache.reset_mock()
            load([plain], collect_garbage=collect)
            assert plain.weight.device.type == "npu"
            assert torch.equal(plain.weight.cpu().view(torch.uint8), expected.view(torch.uint8))
            assert torch.all(plain.weight.grad == 1).item()
            assert collector.call_count == int(collect) and cache.call_count == 1
            cases += 1
    collector.reset_mock()
    load([])
    assert collector.call_count == 1
    print(f"PASS {cases} NPU load cases: data, gradients, frozen weights, GC control and cache cleanup")
