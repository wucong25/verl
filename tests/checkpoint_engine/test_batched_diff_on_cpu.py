# SPDX-License-Identifier: Apache-2.0
import pytest
import torch

from verl.checkpoint_engine.delta_sync.batched_diff import iter_batched_shard_deltas
from verl.checkpoint_engine.delta_sync.sparse_gather import shard_delta_indices


@pytest.mark.parametrize("budget", [1, 16, 1024])
def test_reused_export_buffer_and_snapshots(budget):
    buffer = torch.empty(8)
    snapshots = [torch.zeros(8) for _ in range(5)]
    expected = []

    def records():
        for i in range(5):
            buffer.zero_()
            buffer[i] = i + 1
            expected.append(buffer.clone())
            yield i, buffer, snapshots[i], i != 3

    result = list(iter_batched_shard_deltas(records(), budget))
    for i, idx, val in result:
        assert torch.equal(snapshots[i], expected[i])
        assert idx.tolist() == ([] if i == 3 else [i])
        assert val.tolist() == ([] if i == 3 else [i + 1])


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
def test_bytewise_empty_and_mixed_dtype(dtype):
    current = torch.tensor([0.0, -0.0, float("nan"), 2.0], dtype=dtype)
    baseline = torch.tensor([0.0, 0.0, float("nan"), 1.0], dtype=dtype)
    ref_i, ref_v = shard_delta_indices(current, baseline, 0)
    records = [
        (0, current, baseline.clone(), True),
        (1, torch.empty(0, dtype=dtype), torch.empty(0, dtype=dtype), True),
        (2, torch.tensor([2], dtype=torch.int64), torch.tensor([1]), True),
    ]
    result = list(iter_batched_shard_deltas(records))
    assert torch.equal(result[0][1], ref_i)
    assert torch.equal(result[0][2], ref_v)
    assert result[1][1].numel() == 0
    assert result[2][1].tolist() == [0]
    assert result[2][2].tolist() == [2]
    assert torch.equal(records[0][2].view(torch.uint8), current.view(torch.uint8))


def test_empty_input_and_invalid_budget():
    assert list(iter_batched_shard_deltas([])) == []
    with pytest.raises(ValueError):
        list(iter_batched_shard_deltas([], 0))


@pytest.mark.parametrize("contributes", [True, False])
def test_sparse_snapshot_refresh_preserves_nan_payload_and_signed_zero(contributes):
    bits = torch.tensor([0, -32768, 0x7FC1, 0x7FC2], dtype=torch.int16)
    current = bits.view(torch.bfloat16)
    snapshot = torch.tensor([0, 0, 0x7FC2, 0x7FC2], dtype=torch.int16).view(torch.bfloat16)
    records = [(None, current, snapshot, contributes)]
    first = list(iter_batched_shard_deltas(records))
    assert torch.equal(snapshot.view(torch.int16), bits)
    assert first[0][1].tolist() == ([1, 2] if contributes else [])
    second = list(iter_batched_shard_deltas(records))
    assert second[0][1].numel() == second[0][2].numel() == 0


def test_interleaved_dtype_order_and_group_count():
    from verl.checkpoint_engine.delta_sync import batched_diff as module

    calls = []
    original = module.shard_delta_indices

    def counted(*args):
        calls.append(args[0].dtype)
        return original(*args)

    module.shard_delta_indices = counted
    records = []
    try:
        for i in range(24):
            dtype = torch.float32 if i % 2 else torch.bfloat16
            records.append((i, torch.full((3,), float(i + 1), dtype=dtype), torch.zeros(3, dtype=dtype), True))
        result = list(iter_batched_shard_deltas(records, 4096))
        assert [x[0] for x in result] == list(range(24))
        assert len(calls) == 2
        for i, idx, val in result:
            assert idx.tolist() == [0, 1, 2]
            assert val.tolist() == [float(i + 1)] * 3
            assert torch.equal(records[i][1], records[i][2])
    finally:
        module.shard_delta_indices = original
