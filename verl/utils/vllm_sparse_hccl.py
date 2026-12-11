# SPDX-License-Identifier: Apache-2.0
"""Register the optional sparse HCCL transport without modifying vllm_ascend."""


def register():
    from vllm.distributed.weight_transfer.factory import (
        WeightTransferEngineFactory,
        WeightTransferTrainerFactory,
    )

    module = "verl.checkpoint_engine.sparse_hccl_engine"
    WeightTransferEngineFactory.register_engine("sparse_hccl", module, "SparseHCCLWeightTransferEngine")
    WeightTransferTrainerFactory.register_engine("sparse_hccl", module, "SparseHCCLTrainerWeightTransferEngine")


class SparseHCCLWorkerExtension:
    """Lifecycle RPC for Ascend workers lacking vLLM's shutdown RPC."""

    def verl_shutdown_weight_transfer_engine(self):
        engine = getattr(self, "weight_transfer_engine", None)
        if engine is not None:
            engine.shutdown()
