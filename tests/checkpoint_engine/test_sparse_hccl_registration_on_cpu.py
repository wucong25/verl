# SPDX-License-Identifier: Apache-2.0
import importlib
import sys
from types import ModuleType

import pytest
from vllm.distributed.weight_transfer.factory import (
    WeightTransferEngineFactory,
    WeightTransferTrainerFactory,
)

from verl.utils.vllm_sparse_hccl import register


@pytest.fixture
def registries(monkeypatch):
    for factory in (WeightTransferEngineFactory, WeightTransferTrainerFactory):
        monkeypatch.setattr(factory, "_registry", {})
    return WeightTransferEngineFactory._registry, WeightTransferTrainerFactory._registry


def test_registration_is_idempotent(registries):
    register()
    loaders = [registry["sparse_hccl"] for registry in registries]
    register()
    assert loaders == [registry["sparse_hccl"] for registry in registries]


def test_conflicting_plugin_is_not_overwritten(registries):
    def foreign():
        return None

    registries[1]["sparse_hccl"] = foreign
    with pytest.raises(ValueError, match="another weight transfer plugin"):
        register()
    assert not registries[0]
    assert registries[1]["sparse_hccl"] is foreign


def test_worker_extension_registers_without_plugin_discovery(registries, monkeypatch):
    monkeypatch.setenv("VLLM_PLUGINS", "")
    # Isolate registration from the existing extension's model/NPU dependencies.
    utils_name = "verl.workers.rollout.vllm_rollout.utils"
    utils = ModuleType(utils_name)
    utils.vLLMColocateWorkerExtension = type("ExistingWorkerExtension", (), {})
    monkeypatch.setitem(sys.modules, utils_name, utils)
    name = "verl.workers.rollout.vllm_rollout.sparse_hccl_worker"
    monkeypatch.delitem(sys.modules, name, raising=False)
    extension = importlib.import_module(name)
    assert extension.SparseHCCLColocateWorkerExtension is utils.vLLMColocateWorkerExtension
    assert all("sparse_hccl" in registry for registry in registries)
    register()  # A later explicit server/plugin call must remain harmless.
