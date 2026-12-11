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
"""CheckpointEngine integration for vLLM's native WeightTransferEngine backends."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import ray
import torch

from verl.checkpoint_engine.base import CheckpointEngine, CheckpointEngineRegistry
from verl.utils.net_utils import get_free_port

VLLM_NATIVE_BACKENDS = {"vllm_sparse_hccl": "sparse_hccl"}
_SPARSE_MAX_ENTRY_ELEMS = 64 << 20


def resolve_vllm_weight_transfer_backend(
    checkpoint_backend: str | None,
    engine_kwargs: Mapping[str, Any] | None = None,
    *,
    allow_delta_sharded: bool = False,
) -> str | None:
    """Resolve vLLM's weight_transfer_config backend from checkpoint_engine and engine_kwargs."""
    wtc = (engine_kwargs or {}).get("weight_transfer_config")
    if wtc is not None and not isinstance(wtc, Mapping):
        raise TypeError("rollout.engine_kwargs.vllm.weight_transfer_config must be a mapping")
    configured = wtc.get("backend") if wtc is not None else None
    expected = VLLM_NATIVE_BACKENDS.get(checkpoint_backend or "")
    if expected is not None and configured not in (None, expected):
        raise ValueError(
            f"checkpoint_engine.backend={checkpoint_backend!r} requires vLLM weight_transfer_config "
            f"backend={expected!r}, got {configured!r}"
        )
    return expected or configured


class VerlRayVLLMWeightSyncClient:
    """Structural VLLMWeightSyncClient fanning out to one or more vLLMHttpServer Ray actors."""

    def __init__(self, server_handles: list[Any], replica_world_sizes: list[int]) -> None:
        if not server_handles or len(server_handles) != len(replica_world_sizes):
            raise ValueError("server_handles and replica_world_sizes must be non-empty and have matching lengths")
        self.server_handles = list(server_handles)
        self.replica_world_sizes = [int(ws) for ws in replica_world_sizes]

    @property
    def total_workers(self) -> int:
        return sum(self.replica_world_sizes)

    def _fanout(self, method: str, *args: Any) -> None:
        ray.get([getattr(h, method).remote(*args) for h in self.server_handles])

    def init_weight_transfer_engine(self, init_info: dict[str, Any]) -> None:
        if "rank_offset" in init_info:
            offset = int(init_info["rank_offset"])
            payloads = []
            for ws in self.replica_world_sizes:
                payloads.append({**init_info, "rank_offset": offset})
                offset += ws
        else:
            return self._fanout("init_weight_transfer_engine", init_info)
        ray.get([h.init_weight_transfer_engine.remote(p) for h, p in zip(self.server_handles, payloads, strict=True)])

    def shutdown_weight_transfer_engine(self) -> None:
        self._fanout("shutdown_weight_transfer_engine")

    def start_weight_update(self) -> None:
        self._fanout("start_weight_update")

    def update_weights(self, update_info: dict[str, Any] | list[dict[str, Any]]) -> None:
        self._fanout("update_weights", update_info)

    def finish_weight_update(self, weight_version: str | None = None) -> None:
        self._fanout("finish_weight_update", weight_version)


def _iter_engine_params(engine: Any, *, shards: bool = False, layered_summon: bool = False):
    params, peft_config = (
        engine.get_per_tensor_param_shard()
        if shards
        else engine.get_per_tensor_param(layered_summon=layered_summon, base_sync_done=True)
    )
    if peft_config is not None:
        raise NotImplementedError(
            "vLLM native weight transfer does not support unmerged LoRA adapters; "
            "set actor_rollout_ref.model.lora.merge=True or checkpoint_engine.backend='naive'."
        )
    return iter(params)


def _dist_rank_world() -> tuple[int, int]:
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        return torch.distributed.get_rank(), torch.distributed.get_world_size()
    return 0, 1


def _broadcast_rendezvous_endpoint(rank: int) -> tuple[str, int]:
    endpoint: list[Any] = [None]
    if rank == 0:
        ip = ray.util.get_node_ip_address().strip("[]")
        endpoint[0] = (ip, int(get_free_port(ip)[0]))
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        torch.distributed.broadcast_object_list(endpoint, src=0)
    return endpoint[0]


class VLLMWeightTransferCheckpointEngine(CheckpointEngine):
    """CheckpointEngine delegating transport and reload directly to vLLM's native WeightTransferEngine."""

    is_vllm_native = True
    requires_engine = True
    is_colocated = False
    vllm_backend: str = "sparse_hccl"

    def __init__(
        self,
        bucket_size: int,
        is_master: bool = False,
        rebuild_group: bool = False,
        layered_summon: bool = False,
        rollout_dtype: torch.dtype | str = torch.bfloat16,
        batch_gather: int = 32,
        skip_seed: bool = False,
        snapshot_device: str = "cpu",
        max_inflight_chunks: int = 0,
        **trainer_kwargs: Any,
    ) -> None:
        self.bucket_size = int(bucket_size)
        self.is_master = is_master
        self.rebuild_group = rebuild_group
        self.layered_summon = layered_summon
        self.rollout_dtype = getattr(torch, rollout_dtype) if isinstance(rollout_dtype, str) else rollout_dtype
        self.batch_gather = int(batch_gather)
        self.skip_seed = bool(skip_seed)
        if snapshot_device not in ("cpu", "device"):
            raise ValueError("snapshot_device must be cpu or device")
        self.snapshot_device = snapshot_device
        if max_inflight_chunks < 0:
            raise ValueError("max_inflight_chunks must be nonnegative")
        self.max_inflight_chunks = int(max_inflight_chunks)
        self.trainer_kwargs = dict(trainer_kwargs)
        self._client: VerlRayVLLMWeightSyncClient | None = None
        self._target_sig: tuple[tuple[Any, int], ...] | None = None
        self._trainer_engine: Any = None
        self._shard_seeded = False

    def prepare(self) -> dict[str, Any]:
        return {}

    @classmethod
    def build_topology(cls, actor_wg_world_size: int, rollout_world_size: int, metadata: list[dict]):
        return {}, {}

    def init_process_group(self, **kwargs: Any) -> None:
        pass

    def configure_targets(self, server_handles: list[Any], replica_world_sizes: list[int]) -> None:
        """Bind target vLLM server actors; re-initializes if the replica set changed."""
        sig = tuple(
            (h._ray_actor_id.hex() if hasattr(getattr(h, "_ray_actor_id", None), "hex") else id(h), int(w))
            for h, w in zip(server_handles, replica_world_sizes, strict=True)
        )
        if sig == self._target_sig and self._client is not None:
            return
        self._shutdown_trainer_engine()
        self._client = VerlRayVLLMWeightSyncClient(server_handles, replica_world_sizes)
        self._target_sig = sig

    def _shutdown_trainer_engine(self) -> None:
        if self._trainer_engine is None:
            return
        rank, _ = _dist_rank_world()
        try:
            self._trainer_engine.shutdown()
        finally:
            self._trainer_engine = None
        if rank == 0 and self._client is not None:
            self._client.shutdown_weight_transfer_engine()

    def finalize(self) -> None:
        if self.rebuild_group:
            self._shutdown_trainer_engine()

    def _ensure_trainer_engine(self, engine: Any) -> Any:
        if self._trainer_engine is not None:
            return self._trainer_engine
        if self._client is None:
            raise RuntimeError("configure_targets() must be called before send_weights()")
        from verl.checkpoint_engine.sparse_hccl_engine import (
            SparseHCCLTrainerInitInfo,
            SparseHCCLTrainerWeightTransferEngine,
        )

        rank, _ = _dist_rank_world()
        addr, port = _broadcast_rendezvous_endpoint(rank)
        init_info = SparseHCCLTrainerInitInfo(
            master_address=addr,
            master_port=port,
            world_size=1 + self._client.total_workers,
            rank=rank,
        )
        self._trainer_engine = SparseHCCLTrainerWeightTransferEngine.trainer_init(
            init_info=init_info,
            client=self._client,
        )
        if rank == 0 and self.max_inflight_chunks:
            self._trainer_engine.enable_send_pipeline(self.max_inflight_chunks)
        return self._trainer_engine

    def _send_sparse_weights(self, engine: Any, trainer_engine: Any) -> dict[str, float] | None:
        from vllm.distributed.weight_transfer.sparse_nccl_engine import SparseWeightPatch

        from verl.checkpoint_engine.delta_sync.gather_queue import _GatherQueue

        assert self._client is not None
        is_sender = _dist_rank_world()[0] == 0
        pending: list[Any] = []
        pending_bytes = flushes = changed_elems = total_elems = wire_bytes = 0
        started = False

        def _push(name: str, shape: tuple[int, ...], indices: torch.Tensor, values: torch.Tensor) -> None:
            nonlocal pending_bytes, flushes, changed_elems, wire_bytes, started
            n = int(indices.numel())
            if n == 0:
                return
            changed_elems += n
            eb = torch.int32.itemsize + values.element_size()
            wire_bytes += n * eb
            for s in range(0, n, _SPARSE_MAX_ENTRY_ELEMS):
                e = min(s + _SPARSE_MAX_ENTRY_ELEMS, n)
                pb = (e - s) * eb
                if not started:
                    self._client.start_weight_update()
                    started = True
                if pending and pending_bytes + pb > self.bucket_size:
                    trainer_engine.send_weight_chunk(pending)
                    pending.clear()
                    pending_bytes = 0
                    flushes += 1
                pending.append(SparseWeightPatch(name=name, indices=indices[s:e], values=values[s:e], full_shape=shape))
                pending_bytes += pb

        if not self._shard_seeded:
            if not self.skip_seed:
                for name, tensor in _iter_engine_params(engine, layered_summon=self.layered_summon):
                    tensor = tensor.detach()
                    if not tensor.is_floating_point():
                        continue
                    # Preserve checkpoint dtypes, including FP32 norms/routers.
                    # The receiver loader casts to each destination parameter.
                    if not is_sender:
                        del tensor
                        continue
                    flat = tensor.contiguous().reshape(-1)
                    numel, shape = int(flat.numel()), tuple(tensor.shape)
                    total_elems += numel
                    for s in range(0, numel, _SPARSE_MAX_ENTRY_ELEMS):
                        e = min(s + _SPARSE_MAX_ENTRY_ELEMS, numel)
                        _push(name, shape, torch.arange(s, e, dtype=torch.int32, device=flat.device), flat[s:e])
            engine.delta_snapshot_device = self.snapshot_device
            engine.prime_delta_snapshots()
            self._shard_seeded = True
        else:
            weights, _ = engine.get_per_tensor_param_delta_shard()

            def _consume(name, _dtype_str, full_shape, full_numel, aidx, aval):
                nonlocal total_elems
                total_elems += int(full_numel)
                if aidx is not None and aval is not None and aidx.numel() > 0:
                    _push(name, tuple(full_shape), aidx.contiguous().to(dtype=torch.int32), aval.contiguous())

            gq = _GatherQueue(self.batch_gather, self.bucket_size, is_sender, _consume)
            for slots, dtype_str, counts, hf_idx, hf_val, pg in weights:
                gq.put(pg, slots, dtype_str, counts, hf_idx, hf_val)
            gq.flush_all()

        if not is_sender:
            return None
        if pending:
            trainer_engine.send_weight_chunk(pending)
            flushes += 1
        if started:
            if self.max_inflight_chunks:
                trainer_engine.drain_pending()
            self._client.finish_weight_update()
        if not total_elems:
            return None
        return {
            "checkpoint_engine/changed_ratio": changed_elems / total_elems,
            "checkpoint_engine/changed_elems": float(changed_elems),
            "checkpoint_engine/payload_mbytes": wire_bytes / (1 << 20),
            "checkpoint_engine/flushes": float(flushes),
        }

    async def send_weights(self, engine: Any, global_steps: int | None = None) -> dict[str, float] | None:
        trainer_engine = self._ensure_trainer_engine(engine)
        return self._send_sparse_weights(engine, trainer_engine)

    async def receive_weights(self, global_steps: int | None = None):
        raise NotImplementedError("vLLM native weight transfer delivers weights directly to vLLM workers")


CheckpointEngineRegistry.register("vllm_sparse_hccl")(VLLMWeightTransferCheckpointEngine)
