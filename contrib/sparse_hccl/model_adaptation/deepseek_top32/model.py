# SPDX-License-Identifier: Apache-2.0
"""Per-layer expert counts for the pruned DeepSeek V4 checkpoint.

Loaded as an external model class; no vllm_ascend source file is modified.
"""

import copy
from contextlib import contextmanager

import vllm_ascend.models.deepseek_v4.model as ascend_model
from vllm_ascend.ascend_config import get_ascend_config

BaseMoE = ascend_model.DeepseekV4MoE
BaseModel = ascend_model.AscendDeepseekV4ForCausalLM


def layer_config(config, layer_idx):
    counts = getattr(config, "num_experts_per_layer", None)
    if counts is None or len(counts) != config.num_hidden_layers:
        raise ValueError("Top32 requires num_experts_per_layer for every transformer layer")
    if any(isinstance(n, bool) or not isinstance(n, int) or n < config.num_experts_per_tok for n in counts):
        raise ValueError("Every expert count must be an integer >= num_experts_per_tok")
    if not 0 <= layer_idx < len(counts):
        raise ValueError("Top32 adapter requires speculative decoding disabled")
    local = copy.copy(config)
    local.n_routed_experts = counts[layer_idx]
    local.num_local_experts = counts[layer_idx]
    return local


class Top32MoE(BaseMoE):
    def __init__(self, config, parallel_config, quant_config=None, prefix="", is_draft_layer=False):
        if is_draft_layer or parallel_config.enable_eplb or getattr(get_ascend_config(), "mix_placement", False):
            raise ValueError("Top32 adapter requires MTP, EPLB and mix_placement disabled")
        idx = int(prefix.split(".")[-2])
        super().__init__(layer_config(config, idx), parallel_config, quant_config, prefix, is_draft_layer)


class DeepseekV4Top32ForCausalLM(BaseModel):
    def __init__(self, *, vllm_config, prefix=""):
        if vllm_config.speculative_config is not None:
            raise ValueError("Top32 adapter requires speculative decoding disabled")
        # The upstream decoder constructs its MoE through this module binding.
        # Restrict the replacement to model construction and always restore it.
        previous = ascend_model.DeepseekV4MoE
        ascend_model.DeepseekV4MoE = Top32MoE
        try:
            super().__init__(vllm_config=vllm_config, prefix=prefix)
        finally:
            ascend_model.DeepseekV4MoE = previous

    @contextmanager
    def _all_expert_ids(self):
        original = self.config
        config = copy.copy(original)
        config.n_routed_experts = max(config.num_experts_per_layer)
        self.config = config
        try:
            yield
        finally:
            self.config = original

    def get_expert_mapping(self):
        with self._all_expert_ids():
            return super().get_expert_mapping()

    def load_weights(self, weights):
        with self._all_expert_ids():
            return super().load_weights(weights)

    def apply_sparse_checkpoint_patches(self, patches):
        from .sparse import apply_expert_patches
        from vllm.distributed.parallel_state import get_tp_group

        # Sparse transport broadcasts identical patches to all TP ranks.
        return apply_expert_patches(self, patches, validation_group=get_tp_group().device_group)
