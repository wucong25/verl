# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""HCCL transport for upstream sparse weight transfer engines."""

from collections import deque
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING, ClassVar

import torch

if TYPE_CHECKING:
    from vllm_ascend.distributed.device_communicators.pyhccl import PyHcclCommunicator

from vllm.distributed.weight_transfer.base import (
    VLLMWeightSyncClient,
    WeightSource,
)
from vllm.distributed.weight_transfer.sparse_nccl_engine import (
    SparseNCCLTrainerInitInfo,
    SparseNCCLTrainerWeightTransferEngine,
    SparseNCCLWeightTransferEngine,
    SparseNCCLWeightTransferUpdateInfo,
)
from vllm.distributed.weight_transfer.sparse_nccl_engine import (
    SparseWeightPatch as SparseWeightPatch,
)
from vllm.model_executor.model_loader.checkpoint_weight_patch import CheckpointWeightPatch
from vllm_ascend.distributed.weight_transfer.hccl_engine import (
    HCCLWeightTransferEngine,
    HCCLWeightTransferInitInfo,
)

from .npu_checkpoint_patch import load_checkpoint_weight_patches

__all__ = [
    "SparseWeightPatch",
    "SparseHCCLTrainerInitInfo",
    "SparseHCCLWeightTransferUpdateInfo",
    "SparseHCCLWeightTransferEngine",
    "SparseHCCLTrainerWeightTransferEngine",
]


def _checkpoint_loader_layers(model: torch.nn.Module) -> Iterator[torch.nn.Module]:
    from vllm_ascend.ops.fused_moe.routed_experts import AscendUnquantizedFusedMoEMethod

    for layer in model.modules():
        if isinstance(getattr(layer, "quant_method", None), AscendUnquantizedFusedMoEMethod):
            yield layer


def _validate_checkpoint_weight_loader_view(layer: torch.nn.Module) -> None:
    import torch_npu
    from vllm_ascend.ascend_config import get_ascend_config

    config = get_ascend_config()
    if config.weight_nz_mode or config.enable_fused_mc2 or layer.dynamic_eplb:
        raise NotImplementedError("Sparse HCCL requires ND experts and fused MC2 and dynamic EPLB disabled")
    parameters = [getattr(layer, name, None) for name in ("w13_weight", "w2_weight")]
    if any(parameter is None for parameter in parameters):
        raise NotImplementedError("Checkpoint sparse updates require unsplit ND expert weights")
    if any(torch_npu.get_npu_format(parameter) not in (0, 2) for parameter in parameters):
        raise NotImplementedError("Checkpoint sparse updates require ND expert weights")


@contextmanager
def _checkpoint_weight_loader_view(layer: torch.nn.Module) -> Iterator[None]:
    """Expose [expert, output, input] views over Ascend's transposed storage.

    Restore inference views even if loading fails; written values are not rolled back.
    """
    _validate_checkpoint_weight_loader_view(layer)
    parameters = [layer.w13_weight, layer.w2_weight]
    originals = [parameter.data for parameter in parameters]
    try:
        for parameter, original in zip(parameters, originals, strict=False):
            parameter.data = original.transpose(1, 2)
        yield
    finally:
        for parameter, original in zip(parameters, originals, strict=False):
            parameter.data = original


@contextmanager
def checkpoint_loader_views(model: torch.nn.Module) -> Iterator[None]:
    """Expose loader layouts while preserving the inference tensor storage."""
    with ExitStack() as stack:
        for layer in _checkpoint_loader_layers(model):
            stack.enter_context(_checkpoint_weight_loader_view(layer))
        yield


def _indices_are_sorted_unique(patches) -> bool:
    """Prove uniqueness in linear time, allowing arbitrary ordering between patches."""
    if patches and all(p.indices.device.type == "npu" for p in patches):
        from .npu_index_order import indices_have_proven_order

        return indices_have_proven_order(patches)
    nonempty = [patch.indices for patch in patches if patch.indices.numel()]
    if not nonempty:
        return True
    indices = torch.cat(nonempty)
    unordered = indices[1:] <= indices[:-1]
    boundaries = []
    offset = 0
    for part in nonempty[:-1]:
        offset += part.numel()
        boundaries.append(offset - 1)
    if boundaries:
        boundary_indices = torch.tensor(boundaries, dtype=torch.int64, device=indices.device)
        unordered.index_fill_(0, boundary_indices, False)
    return not unordered.any().item()


@dataclass
class SparseHCCLTrainerInitInfo(SparseNCCLTrainerInitInfo):
    backend: ClassVar[str] = "sparse_hccl"


@dataclass
class SparseHCCLWeightTransferUpdateInfo(SparseNCCLWeightTransferUpdateInfo):
    """Optionally coalesce a chunk into one index buffer and one per value dtype."""

    packed: bool = False


class SparseHCCLWeightTransferEngine(SparseNCCLWeightTransferEngine):
    init_info_cls = HCCLWeightTransferInitInfo
    update_info_cls = SparseHCCLWeightTransferUpdateInfo
    model_update_group: "PyHcclCommunicator | None"

    def init_transfer_engine(self, init_info: HCCLWeightTransferInitInfo) -> None:
        self._validate_model_support()
        with torch.accelerator.device_index(self.device.index):
            HCCLWeightTransferEngine.init_transfer_engine(self, init_info)

    def _validate_model_support(self) -> None:
        if self.parallel_config.pipeline_parallel_size > 1:
            raise NotImplementedError("Sparse HCCL does not support pipeline parallelism")
        if self.parallel_config.enable_eplb:
            raise NotImplementedError("Sparse HCCL does not support EPLB")
        if self.model_config.quantization is not None:
            raise NotImplementedError("Sparse HCCL requires unquantized floating-point weights")
        for layer in _checkpoint_loader_layers(self.model):
            _validate_checkpoint_weight_loader_view(layer)
        for parameter in self.model.parameters():
            if parameter.device.type == "npu":
                import torch_npu

                if torch_npu.get_npu_format(parameter) not in (0, 2):
                    raise NotImplementedError("Sparse HCCL requires ND model weights (weight_nz_mode=0)")

    def receive_weights(self, update_info: SparseHCCLWeightTransferUpdateInfo) -> None:
        """Receive sparse flat-index patches from the trainer and apply them."""
        if self.model_update_group is None:
            raise RuntimeError("HCCL weight transfer not initialized. Call init_transfer_engine() first.")

        # Receive on the communicator's device rather than relying on the
        # ambient current device in the RPC thread.
        device = self.model_update_group.device
        with torch.accelerator.device_index(device.index):
            stream = torch.npu.current_stream(device)
            patches = []
            counts = update_info.num_updates_list
            packed_indices = None
            packed_values = {}
            value_offsets = {}
            if update_info.packed:
                packed_indices = torch.empty(sum(counts), dtype=torch.int32, device=device)
                self.model_update_group.broadcast(packed_indices, src=0, stream=stream)
                for dtype_name in sorted(set(update_info.dtype_names)):
                    count = sum(n for d, n in zip(update_info.dtype_names, counts, strict=True) if d == dtype_name)
                    buffer = torch.empty(count, dtype=getattr(torch, dtype_name), device=device)
                    self.model_update_group.broadcast(buffer, src=0, stream=stream)
                    packed_values[dtype_name] = buffer
                    value_offsets[dtype_name] = 0
            index_offset = 0
            for name, dtype_name, shape, num_updates in zip(
                update_info.names,
                update_info.dtype_names,
                update_info.shapes,
                update_info.num_updates_list,
                strict=True,
            ):
                dtype = getattr(torch, dtype_name)
                if packed_indices is not None:
                    indices = packed_indices[index_offset : index_offset + num_updates]
                    offset = value_offsets[dtype_name]
                    values = packed_values[dtype_name][offset : offset + num_updates]
                    index_offset += num_updates
                    value_offsets[dtype_name] += num_updates
                else:
                    indices = torch.empty(num_updates, dtype=torch.int32, device=device)
                    values = torch.empty(num_updates, dtype=dtype, device=device)
                    if num_updates:
                        self.model_update_group.broadcast(indices, src=0, stream=stream)
                        self.model_update_group.broadcast(values, src=0, stream=stream)
                patches.append(
                    CheckpointWeightPatch(
                        name=name,
                        shape=tuple(shape),
                        dtype=dtype,
                        values=values,
                        indices=indices,
                    )
                )
            fast_apply = getattr(self.model, "apply_sparse_checkpoint_patches", None)
            if patches and fast_apply is not None:
                patches = fast_apply(patches)
            if patches:
                from .npu_sparse_direct import apply_expert_patches

                patches = apply_expert_patches(self.model, patches)
            if patches:
                with checkpoint_loader_views(self.model):
                    load_checkpoint_weight_patches(
                        self.model,
                        patches,
                        validate_unique_indices=not _indices_are_sorted_unique(patches),
                    )
            stream.synchronize()

    def shutdown(self) -> None:
        if self.model_update_group is not None:
            # NOTE: Upstream sparse engines only clear the communicator reference; explicitly destroy
            # the HCCL communicator here to release native resources before dropping the reference.
            self.model_update_group.close()
            self.model_update_group = None


class SparseHCCLTrainerWeightTransferEngine(SparseNCCLTrainerWeightTransferEngine):
    init_info_cls = SparseHCCLTrainerInitInfo
    model_update_group: "PyHcclCommunicator | None"

    @classmethod
    def trainer_init(
        cls,
        init_info: SparseHCCLTrainerInitInfo,
        *,
        client: VLLMWeightSyncClient,
        source: WeightSource | None = None,
    ) -> "SparseHCCLTrainerWeightTransferEngine":
        engine = cls(client=client, source=source, is_sender=init_info.is_sender)
        if not engine.is_sender:
            return engine
        worker_init_info = HCCLWeightTransferInitInfo(
            master_address=init_info.master_address,
            master_port=init_info.master_port,
            rank_offset=1,
            world_size=init_info.world_size,
        )

        with ExitStack() as cleanup:
            cleanup.callback(engine.shutdown)
            # Trainer and workers must enter HCCL initialization concurrently.
            with ThreadPoolExecutor(max_workers=1) as exe:
                future = exe.submit(
                    engine.client.init_weight_transfer_engine,
                    asdict(worker_init_info),
                )
                engine.model_update_group = HCCLWeightTransferEngine.trainer_init(init_info)
                future.result()
            cleanup.pop_all()

        return engine

    def enable_send_pipeline(self, max_inflight_chunks: int) -> None:
        """Overlap export with ordered sends, retaining at most this many chunks."""
        if max_inflight_chunks < 1:
            raise ValueError("max_inflight_chunks must be positive")
        if getattr(self, "_send_pool", None) is not None:
            raise RuntimeError("Send pipeline is already enabled")
        assert self.model_update_group is not None
        self._send_depth = max_inflight_chunks
        self._pending_sends = deque()
        self._send_error = None
        self._send_stream = torch.npu.Stream(device=self.model_update_group.device)
        self._send_pool = ThreadPoolExecutor(max_workers=1)

    def drain_pending(self) -> None:
        """Include completion and inference-side errors in the caller's sync boundary."""
        error = None
        pending = getattr(self, "_pending_sends", ())
        while pending:
            try:
                pending.popleft().result()
            except BaseException as exc:
                if error is None:
                    error = exc
        if error is not None:
            raise error

    def _broadcast_chunk(self, patches: list[SparseWeightPatch]) -> None:
        pool = getattr(self, "_send_pool", None)
        if pool is None:
            return self._broadcast_chunk_sync(patches)
        if self._send_error is not None:
            raise self._send_error
        if len(self._pending_sends) >= self._send_depth:
            self._pending_sends.popleft().result()
        # Packing copies each payload once into an owned contiguous buffer.
        # Exporters can reuse their source storage after readiness is recorded.
        packed = self._pack_chunk(patches)
        if packed is None:
            return
        ready = torch.npu.Event()
        ready.record(torch.npu.current_stream(self.model_update_group.device))

        def send():
            if self._send_error is not None:
                raise self._send_error
            try:
                torch.npu.set_device(self.model_update_group.device)
                with torch.npu.stream(self._send_stream):
                    self._send_stream.wait_event(ready)
                    self._broadcast_packed_chunk(*packed)
            except BaseException as exc:
                self._send_error = exc
                raise

        self._pending_sends.append(pool.submit(send))

    def _pack_chunk(self, patches: list[SparseWeightPatch]):
        assert self.model_update_group is not None
        patches = [patch for patch in patches if patch.indices.numel()]
        if not patches:
            return None
        with torch.accelerator.device_index(self.model_update_group.device.index):
            update_info = SparseHCCLWeightTransferUpdateInfo(
                names=[patch.name for patch in patches],
                dtype_names=[str(patch.values.dtype).split(".")[-1] for patch in patches],
                shapes=[list(patch.full_shape) for patch in patches],
                num_updates_list=[patch.indices.numel() for patch in patches],
                packed=True,
            )
            indices = torch.cat([patch.indices.to(torch.int32) for patch in patches])
            values = {
                dtype_name: torch.cat(
                    [patch.values for patch in patches if str(patch.values.dtype).split(".")[-1] == dtype_name]
                )
                for dtype_name in sorted(set(update_info.dtype_names))
            }
        return update_info, indices, values

    def _broadcast_chunk_sync(self, patches: list[SparseWeightPatch]) -> None:
        packed = self._pack_chunk(patches)
        if packed is not None:
            self._broadcast_packed_chunk(*packed)

    def _broadcast_packed_chunk(self, update_info, indices, values) -> None:
        assert self.model_update_group is not None
        device = self.model_update_group.device
        with torch.accelerator.device_index(device.index):
            # update_weights (workers receive) must run concurrently with the
            # trainer-side broadcasts — both rendezvous inside the same HCCL calls.
            executor = ThreadPoolExecutor(max_workers=1)
            try:
                future = executor.submit(self.client.update_weights, asdict(update_info))
                # Surface an RPC that failed before the worker entered HCCL rather
                # than broadcasting to a peer that will never receive.
                if future.done():
                    future.result()
                stream = torch.npu.current_stream(device)
                self.model_update_group.broadcast(indices, src=0, stream=stream)
                for buffer in values.values():
                    self.model_update_group.broadcast(buffer, src=0, stream=stream)
                future.result()  # surface inference-side errors
            finally:
                # A failed broadcast can leave the RPC blocked in the matching
                # receive. Waiting for that thread would hide the original error.
                executor.shutdown(wait=False, cancel_futures=True)
            self._post_send_sync()

    def _post_send_sync(self) -> None:
        if self.model_update_group is not None:
            torch.npu.current_stream(self.model_update_group.device).synchronize()

    def shutdown(self) -> None:
        try:
            self.drain_pending()
        finally:
            pool = getattr(self, "_send_pool", None)
            if pool is not None:
                pool.shutdown(wait=True, cancel_futures=True)
                self._send_pool = None
            if self.model_update_group is not None:
                self.model_update_group.close()
                self.model_update_group = None
