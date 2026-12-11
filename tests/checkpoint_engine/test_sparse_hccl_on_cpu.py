from types import SimpleNamespace

import pytest
import torch

from verl.checkpoint_engine import vllm_weight_transfer as adapter


class Client:
    def __init__(self):
        self.started = self.finished = 0

    def start_weight_update(self):
        self.started += 1

    def finish_weight_update(self):
        self.finished += 1


class Trainer:
    def __init__(self):
        self.chunks = []

    def send_weight_chunk(self, patches):
        self.chunks.append(list(patches))


class Source:
    def __init__(self):
        self.weight = torch.arange(6, dtype=torch.bfloat16).reshape(2, 3)
        self.snapshot = None

    def get_per_tensor_param(self, **kwargs):
        return iter([("weight", self.weight), ("counter", torch.tensor([1]))]), None

    def prime_delta_snapshots(self):
        self.snapshot = self.weight.clone()

    def get_per_tensor_param_delta_shard(self):
        idx = torch.nonzero(self.weight.flatten() != self.snapshot.flatten()).flatten().to(torch.int32)
        val = self.weight.flatten()[idx.to(torch.int64)].clone()
        self.snapshot.copy_(self.weight)
        return iter([([("weight", (2, 3))], "bfloat16", torch.tensor([idx.numel()]), idx, val, None)]), None


@pytest.mark.parametrize("skip_seed", [False, True])
def test_seed_delta_and_empty_update(monkeypatch, skip_seed):
    monkeypatch.setattr(adapter, "_dist_rank_world", lambda: (0, 1))
    monkeypatch.setattr(adapter, "_SPARSE_MAX_ENTRY_ELEMS", 2)
    engine = adapter.VLLMWeightTransferCheckpointEngine(bucket_size=24, skip_seed=skip_seed)
    engine._client = client = Client()
    trainer, source = Trainer(), Source()
    initial = engine._send_sparse_weights(source, trainer)
    assert torch.equal(source.snapshot, source.weight)
    if skip_seed:
        assert initial is None and not trainer.chunks
    else:
        patches = [p for chunk in trainer.chunks for p in chunk]
        assert torch.equal(torch.cat([p.indices for p in patches]), torch.arange(6, dtype=torch.int32))
        assert torch.equal(torch.cat([p.values for p in patches]), source.weight.flatten())
        assert initial["checkpoint_engine/changed_elems"] == 6
    trainer.chunks.clear()
    source.weight[0, 1], source.weight[1, 2] = 19, -7
    result = engine._send_sparse_weights(source, trainer)
    patches = [p for chunk in trainer.chunks for p in chunk]
    assert torch.equal(torch.cat([p.indices for p in patches]), torch.tensor([1, 5], dtype=torch.int32))
    assert torch.equal(torch.cat([p.values for p in patches]), torch.tensor([19, -7], dtype=torch.bfloat16))
    assert result["checkpoint_engine/payload_mbytes"] == 12 / (1 << 20)
    assert client.started == client.finished
    started = client.started
    trainer.chunks.clear()
    result = engine._send_sparse_weights(source, trainer)
    assert result["checkpoint_engine/changed_ratio"] == 0
    assert not trainer.chunks and client.started == started


def test_non_sender_primes_without_transmitting(monkeypatch):
    monkeypatch.setattr(adapter, "_dist_rank_world", lambda: (1, 2))
    engine = adapter.VLLMWeightTransferCheckpointEngine(bucket_size=24)
    engine._client = Client()
    source, trainer = Source(), Trainer()
    assert engine._send_sparse_weights(source, trainer) is None
    source.weight[0, 0] = 8
    assert engine._send_sparse_weights(source, trainer) is None
    assert not trainer.chunks
    assert torch.equal(source.snapshot, source.weight)


def test_backend_configuration_conflict():
    assert adapter.resolve_vllm_weight_transfer_backend("vllm_sparse_hccl") == "sparse_hccl"
    with pytest.raises(ValueError):
        adapter.resolve_vllm_weight_transfer_backend(
            "vllm_sparse_hccl", {"weight_transfer_config": {"backend": "nccl"}}
        )


def test_packed_transport_preserves_mixed_dtypes_and_patch_order(monkeypatch):
    from contextlib import nullcontext
    from queue import Queue

    from verl.checkpoint_engine import sparse_hccl_engine as transport

    wire = Queue()
    sends = []
    received = []
    stream = SimpleNamespace(synchronize=lambda: None)
    monkeypatch.setattr(torch.accelerator, "device_index", lambda _: nullcontext())
    monkeypatch.setattr(torch.npu, "current_stream", lambda _: stream)
    monkeypatch.setattr(transport, "checkpoint_loader_views", lambda _: nullcontext())
    monkeypatch.setattr(
        transport, "load_checkpoint_weight_patches", lambda _, patches, **kwargs: received.extend(patches)
    )

    class SenderComm:
        device = torch.device("cpu")

        def broadcast(self, tensor, **kwargs):
            sends.append((tensor.dtype, tensor.numel()))
            wire.put(tensor.clone())

    class ReceiverComm:
        device = torch.device("cpu")

        def broadcast(self, tensor, **kwargs):
            tensor.copy_(wire.get(timeout=5))

    receiver = object.__new__(transport.SparseHCCLWeightTransferEngine)
    receiver.model_update_group = ReceiverComm()
    receiver.model = torch.nn.Module()
    sender = object.__new__(transport.SparseHCCLTrainerWeightTransferEngine)
    sender.model_update_group = SenderComm()
    sender.client = SimpleNamespace(
        update_weights=lambda info: receiver.receive_weights(receiver.parse_update_info(info))
    )
    patches = [
        transport.SparseWeightPatch(
            "a", torch.tensor([1, 3], dtype=torch.int32), torch.tensor([2.0, 4.0], dtype=torch.bfloat16), (8,)
        ),
        transport.SparseWeightPatch(
            "b", torch.tensor([0], dtype=torch.int32), torch.tensor([9.0], dtype=torch.float32), (3,)
        ),
        transport.SparseWeightPatch(
            "a", torch.tensor([5], dtype=torch.int32), torch.tensor([-7.0], dtype=torch.bfloat16), (8,)
        ),
    ]
    sender._broadcast_chunk(patches)
    assert len(sends) == 3  # One index buffer and two value dtypes, not six broadcasts.
    assert [patch.name for patch in received] == [patch.name for patch in patches]
    for expected, actual in zip(patches, received, strict=True):
        assert actual.values.dtype == expected.values.dtype
        assert torch.equal(actual.indices, expected.indices)
        assert torch.equal(actual.values, expected.values)


@pytest.mark.parametrize(
    "parts, expected",
    [
        ([], True),
        ([[], []], True),
        ([[3]], True),
        ([[0, 3, 5], [0, 1], [], [0]], True),
        ([[0, 3, 3], [0, 1]], False),
        ([[4, 2]], False),
        ([[0], [1, 0]], False),
        ([[], [0, 0], []], False),
    ],
)
def test_sorted_unique_indices_respects_patch_boundaries(parts, expected):
    from verl.checkpoint_engine.sparse_hccl_engine import _indices_are_sorted_unique

    patches = [SimpleNamespace(indices=torch.tensor(part, dtype=torch.int32)) for part in parts]
    assert _indices_are_sorted_unique(patches) is expected


def test_seed_preserves_checkpoint_dtypes(monkeypatch):
    monkeypatch.setattr(adapter, "_dist_rank_world", lambda: (0, 1))
    weights = [
        ("bf16", torch.tensor([1.5, -0.0], dtype=torch.bfloat16)),
        ("fp32", torch.tensor([1.0001, -0.0], dtype=torch.float32)),
    ]
    source = SimpleNamespace(
        get_per_tensor_param=lambda **kwargs: (iter(weights), None), prime_delta_snapshots=lambda: None
    )
    engine = adapter.VLLMWeightTransferCheckpointEngine(bucket_size=1024)
    engine._client = Client()
    trainer = Trainer()
    engine._send_sparse_weights(source, trainer)
    patches = [p for chunk in trainer.chunks for p in chunk]
    assert len(patches) == len(weights)
    for (name, tensor), patch in zip(weights, patches, strict=True):
        assert patch.name == name
        assert patch.values.dtype == tensor.dtype
        assert torch.equal(patch.values.view(torch.uint8), tensor.view(torch.uint8))


@pytest.mark.parametrize("fail", [False, True])
def test_pipeline_completion_precedes_finish(monkeypatch, fail):
    monkeypatch.setattr(adapter, "_dist_rank_world", lambda: (0, 1))
    events = []

    class PipelineClient(Client):
        def finish_weight_update(self):
            events.append("finish")
            super().finish_weight_update()

    class PipelineTrainer(Trainer):
        def send_weight_chunk(self, patches):
            events.append("enqueue")
            super().send_weight_chunk(patches)

        def drain_pending(self):
            events.append("drain")
            if fail:
                raise RuntimeError("receiver failed")

    engine = adapter.VLLMWeightTransferCheckpointEngine(bucket_size=64, skip_seed=True, max_inflight_chunks=2)
    engine._client = client = PipelineClient()
    trainer, source = PipelineTrainer(), Source()
    engine._send_sparse_weights(source, trainer)
    source.weight[0, 0] = 9
    if fail:
        with pytest.raises(RuntimeError, match="receiver failed"):
            engine._send_sparse_weights(source, trainer)
        assert events == ["enqueue", "drain"]
        assert client.finished == 0
    else:
        engine._send_sparse_weights(source, trainer)
        assert events == ["enqueue", "drain", "finish"]
        assert client.finished == 1
