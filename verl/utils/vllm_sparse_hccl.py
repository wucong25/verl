# SPDX-License-Identifier: Apache-2.0
"""Register the optional sparse HCCL transport without modifying vllm_ascend."""


def register():
    from vllm.distributed.weight_transfer.factory import (
        WeightTransferEngineFactory,
        WeightTransferTrainerFactory,
    )

    module = "verl.checkpoint_engine.sparse_hccl_engine"
    factories = (
        (WeightTransferEngineFactory, "SparseHCCLWeightTransferEngine"),
        (WeightTransferTrainerFactory, "SparseHCCLTrainerWeightTransferEngine"),
    )
    # The general plugin and explicit server/worker startup can both call us.
    # Mark our lazy loaders so repeated registration does not replace another plugin.
    for factory, _ in factories:
        existing = factory._registry.get("sparse_hccl")
        if existing is not None and not getattr(existing, "_verl_sparse_hccl", False):
            raise ValueError("sparse_hccl is already registered by another weight transfer plugin")
    for factory, class_name in factories:
        if "sparse_hccl" not in factory._registry:
            factory.register_engine("sparse_hccl", module, class_name)
            factory._registry["sparse_hccl"]._verl_sparse_hccl = True


class SparseHCCLWorkerExtension:
    """Lifecycle RPC for Ascend workers lacking vLLM's shutdown RPC."""

    def verl_shutdown_weight_transfer_engine(self):
        engine = getattr(self, "weight_transfer_engine", None)
        if engine is not None:
            engine.shutdown()
