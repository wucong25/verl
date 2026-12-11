# SPDX-License-Identifier: Apache-2.0
"""Register sparse HCCL in each worker before vLLM constructs its engine.

vLLM resolves worker_extension_cls in every worker process before constructing
the worker. This explicit path also works without installed entry-point metadata
or when VLLM_PLUGINS excludes the optional general plugin.
"""

from verl.utils.vllm_sparse_hccl import register
from verl.workers.rollout.vllm_rollout.utils import (
    vLLMColocateWorkerExtension as SparseHCCLColocateWorkerExtension,
)

register()

__all__ = ["SparseHCCLColocateWorkerExtension"]
