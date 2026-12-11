# SPDX-License-Identifier: Apache-2.0
"""Regression: aggregation must preserve each checkpoint tensor dtype."""

import torch

from verl.checkpoint_engine.delta_sync import gather_queue as module


def test_mixed_dtype_batches_preserve_payload(monkeypatch):
    calls, output = [], []

    def gather(indices, values, counts, **kwargs):
        calls.append(values.dtype)
        offsets = [0] + counts.cumsum(0).tolist()
        return [(indices[a:b], values[a:b]) for a, b in zip(offsets[:-1], offsets[1:], strict=False)]

    monkeypatch.setattr(module, "gather_slot_entries_to_rank0", gather)
    queue = module._GatherQueue(2, 1024, True, lambda *args: output.append(args))
    group = object()
    expected = {}
    for i, dtype in enumerate([torch.bfloat16, torch.float32, torch.bfloat16, torch.float32, torch.bfloat16]):
        name = f"weight_{i}"
        values = torch.tensor([i + 0.125, -0.0], dtype=dtype)
        expected[name] = values
        queue.put(
            group, [(name, (4,))], str(dtype).removeprefix("torch."), torch.tensor([2]), torch.tensor([0, 3]), values
        )
    queue.flush_all()
    assert calls == [torch.bfloat16, torch.float32, torch.bfloat16]
    assert len(output) == len(expected)
    for name, dtype, shape, numel, indices, values in output:
        assert values.dtype == expected[name].dtype
        assert torch.equal(values.view(torch.uint8), expected[name].view(torch.uint8))
        assert indices.tolist() == [0, 3]
    assert sum(x[-1].numel() * x[-1].element_size() for x in output) == 28


def test_groups_and_empty_entries_keep_collective_order(monkeypatch):
    groups = [object(), object()]
    calls, output = [], []

    def gather(indices, values, counts, *, group, **kwargs):
        calls.append((groups.index(group), values.dtype, counts.tolist()))
        offsets = [0] + counts.cumsum(0).tolist()
        return [(indices[a:b], values[a:b]) for a, b in zip(offsets[:-1], offsets[1:], strict=False)]

    monkeypatch.setattr(module, "gather_slot_entries_to_rank0", gather)
    q = module._GatherQueue(2, 1024, True, lambda *args: output.append(args))
    for group_index, dtype, n, name in [
        (0, torch.bfloat16, 0, "a"),
        (1, torch.bfloat16, 1, "b"),
        (0, torch.float32, 1, "c"),
        (0, torch.bfloat16, 1, "d"),
    ]:
        q.put(
            groups[group_index],
            [(name, (3,))],
            str(dtype).removeprefix("torch."),
            torch.tensor([n]),
            torch.arange(n),
            torch.ones(n, dtype=dtype),
        )
    q.flush_all()
    assert calls == [(0, torch.bfloat16, [0, 1]), (1, torch.bfloat16, [1]), (0, torch.float32, [1])]
    assert [x[0] for x in output] == ["a", "d", "b", "c"]
    q.flush_all()
    assert len(calls) == 3


def test_unsharded_entries_do_not_gather(monkeypatch):
    def unexpected(*args, **kwargs):
        raise AssertionError("unsharded entries must not communicate")

    monkeypatch.setattr(module, "gather_slot_entries_to_rank0", unexpected)
    output = []
    q = module._GatherQueue(1, 1024, True, lambda *args: output.append(args))
    for dtype in [torch.bfloat16, torch.float32]:
        q.put(
            None,
            [(str(dtype), (2,))],
            str(dtype).removeprefix("torch."),
            torch.tensor([1]),
            torch.tensor([1]),
            torch.tensor([0.125], dtype=dtype),
        )
    q.flush_all()
    assert [x[-1].dtype for x in output] == [torch.bfloat16, torch.float32]
