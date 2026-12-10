# Copyright 2026 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Differential tests against Bridge's real converters with local gather stubs."""

from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist

from verl.workers.engine.megatron.utils.delta_export import _ProbeGroup, mcore_hf_delta_entry
from verl.workers.engine.megatron.utils.grouped_expert_delta import ExpertBatch, segments
from verl.workers.engine.megatron.utils.sparse_mapping import expert_segments


pm = pytest.importorskip("megatron.bridge.models.conversion.param_mapping")


def record(kind, tp, rank, names):
    # Construct the real classes without initializing a distributed runtime.
    # Only communication/dequantization are stubbed; conversion is Bridge code.
    cls = pm.GatedMLPMapping if kind == "gated" else pm.RowParallelMapping
    mapping = object.__new__(cls)
    mapping.megatron_param = "decoder.layers.0.mlp.shared_pool.experts.linear_fc1.weight0"
    mapping.hf_param = {"gate": names[0], "up": names[1]} if kind == "gated" else names[0]
    mapping._tp_group = mapping._etp_group = _ProbeGroup(tp, rank)
    mapping.broadcast_from_pp_rank = lambda tensor, **kw: tensor
    mapping.maybe_dequantize = lambda tensor: tensor
    mapping.gather_from_ep_ranks = lambda tensor, module, name: {str(name): tensor}

    def gather(tensor):
        parts = [torch.full_like(tensor, float("nan")) for _ in range(tp)]
        parts[rank] = tensor
        return parts

    mapping.gather_from_tp_ranks = gather
    param = torch.arange(24, dtype=torch.float32).reshape(6, 4).to(torch.bfloat16)
    outs = mapping.megatron_to_hf(param, None)
    # Include remote EP slot and reverse order to test union/order handling.
    slots = [(name, tuple(tensor.shape)) for name, tensor in reversed(list(outs.items()))]
    slots.insert(0, ("remote_expert.unowned", (6, 4)))
    return SimpleNamespace(
        param=param, probe=mapping, slots=slots, module=None, megatron_name=mapping.megatron_param,
        spec=SimpleNamespace(gather_group=dist.group.WORLD, contributes=True), shard_runs=None,
    )


def assert_entry_equal(actual, expected):
    assert actual[:2] == expected[:2]
    for lhs, rhs in zip(actual[2:5], expected[2:5], strict=True):
        if lhs.is_floating_point():
            lhs, rhs = lhs.view(torch.int16), rhs.view(torch.int16)
        assert torch.equal(lhs, rhs)


@pytest.mark.parametrize("names", [("block.experts.0.w1", "block.experts.0.w3"), ("arbitrary_A", "arbitrary_B")])
@pytest.mark.parametrize("tp,rank", [(1, 0), (2, 0), (2, 1), (4, 0), (4, 3)])
@pytest.mark.parametrize("kind", ["gated", "row", "auto_row"])
def test_sparse_and_grouped_match_real_bridge(kind, tp, rank, names):
    rec = record(kind, tp, rank, names)
    if kind == "auto_row":
        auto = object.__new__(pm.AutoMapping)
        auto.megatron_param, auto.hf_param = rec.probe.megatron_param, rec.probe.hf_param
        auto._mapping, auto.permute_dims = rec.probe, None
        rec.probe = auto
    batch = ExpertBatch([(rec, segments(rec))], "cpu")
    for changed in ([0, 3, 11, 12, 16, 23], [2, 17], []):
        idx = torch.tensor(changed, dtype=torch.int64)
        # Rebind storage, like MindSpeed parameter reload, rather than mutating
        # the snapshot's original storage in place.
        new = rec.param.clone()
        new.view(-1)[idx] += 1
        rec.param.data = new
        values = rec.param.view(-1)[idx]
        reference = mcore_hf_delta_entry(rec, 0, idx, values, {}, fast_experts=False)
        actual = mcore_hf_delta_entry(rec, 0, idx, values, {}, fast_experts=True)
        assert_entry_equal(actual, reference)
        assert_entry_equal(batch.export(), reference)


@pytest.mark.parametrize("reason", ["permutation", "custom", "shape", "dense", "adapter", "odd_rows"])
def test_unsupported_layout_falls_back(reason):
    rec = record("gated", 2, 1, ("a", "b"))
    if reason == "permutation":
        rec = record("row", 1, 0, ("a", "b"))
        auto = object.__new__(pm.AutoMapping)
        auto.megatron_param, auto.hf_param = rec.probe.megatron_param, rec.probe.hf_param
        auto._mapping, auto.permute_dims = rec.probe, (1, 0)
        rec.probe = auto
    elif reason == "custom":
        class CustomMapping(pm.GatedMLPMapping):
            pass

        rec.probe.__class__ = CustomMapping
    elif reason == "shape":
        rec.slots = [(name, (1, 1)) for name, _ in rec.slots]
    elif reason == "dense":
        rec.probe.megatron_param = "decoder.mlp.linear_fc1.weight"
    elif reason == "adapter":
        rec.probe.megatron_param += ".adapter.weight"
    else:
        rec.param = rec.param[:5]
    assert expert_segments(rec, rec.slots) is None
    assert segments(rec) is None


def test_pp_placeholder_has_empty_segments():
    rec = SimpleNamespace(param=None, spec=SimpleNamespace(gather_group=dist.group.WORLD, contributes=False))
    assert segments(rec) == {}
