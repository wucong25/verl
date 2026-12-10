# Optimized Ascend Sparse HCCL

This branch preserves the implementation measured with Qwen3-30B-A3B:
MindSpeed training TP4 / PP2 / EP1 on 8 NPUs and two rollout TP4 replicas on
another 8 NPUs. Its baseline is the tested veRL commit `acaee214f`.

## Code and dependencies

veRL changes are committed directly: sparse HCCL integration, overlapped
sending, padded HCCL aggregation, grouped expert delta export and HF-coordinate
conversion, plus rollout lifecycle and QAT guards.

Trainer-side expert conversion is model-independent: `sparse_mapping.py`
adapts the exact Bridge `GatedMLPMapping` and `RowParallelMapping` layouts
(including an unpermuted `AutoMapping` row delegate). Both individual and
grouped export reuse these adapters. Selection uses mapping semantics and
output shapes, without a model-type or HF-name check. Unsupported/custom
mappings and permutations retain the generic probe. This does not broaden
the separate Ascend receiver kernels' supported layouts; the Qwen3 TP linear
kernel in the Ascend patch remains guarded by its own compatibility checks.

The complete Ascend change is
[vllm-ascend-sparse-hccl-optimized.patch](../../docker/ascend/patches/vllm-ascend-sparse-hccl-optimized.patch).
It adds registration, the sparse engine, expert scatter and Qwen3 TP linear
scatter. Apply it to **clean Ascend commit
`a02a95ca44fb6eb98ba41caa70a78f930005ffd0`**. Do not stack it with the native,
minimal-image or earlier experimental sparse patches.

The tested image has vLLM `0.30.0+empty`, commit
`ced6857afa0ea7b2e3f0846a62e1394e90f15607`, and Ascend
`0.30.1.dev59+ga02a95ca4`. **No vLLM core source change is needed** at that
commit: it already supplies the sparse protocol and checkpoint loader.
`hccl_common.py` is not needed; initialization reuses the image's HCCL engine.
Keep the image's compiled Ascend operators and Triton installation available;
a source-only checkout without the built custom operators is insufficient.

```bash
git -C "$VLLM_ASCEND_ROOT" apply --check /path/to/verl/docker/ascend/patches/vllm-ascend-sparse-hccl-optimized.patch
git -C "$VLLM_ASCEND_ROOT" apply /path/to/verl/docker/ascend/patches/vllm-ascend-sparse-hccl-optimized.patch
bash examples/ascend_sparse_hccl/run_qwen3_30b_a3b_mindspeed.sh data.seed=42
```

The launcher sources CANN Toolkit and ATB. Override `MODEL_PATH`,
`GSM8K_SOURCE`, `GSM8K_PARQUET`, `VLLM_ROOT`, `VLLM_ASCEND_ROOT`, and
`RUN_WORK_DIR` as necessary. Defaults use the image checkouts, model under
`/mnt/weight/Qwen3-30B-A3B`, and GSM8K under `/mnt/share/datasets/gsm8k`.

The fast path is intended for BF16 Qwen3 MoE with ND expert weights, rollout
PP1, and no quantization or EPLB. Unsupported mappings retain the generic
loader. The launcher retains KV cache, uses eager inference, and enables
`packed_sparse`, `grouped_expert_export`, `VERL_PACK_VIEWS` and
`VERL_QWEN3_TP_LINEAR`. `skip_seed=True` requires identical actor/rollout
checkpoint initialization; set `SPARSE_HCCL_SKIP_SEED=False` otherwise.

## Reproduce the timing workload

```bash
TOTAL_TRAINING_STEPS=4 VERL_PROFILE_WEIGHT_SYNC=1 \
bash examples/ascend_sparse_hccl/run_qwen3_30b_a3b_mindspeed.sh \
  data.seed=42 data.max_response_length=256 \
  actor_rollout_ref.rollout.response_length=256 \
  actor_rollout_ref.rollout.ignore_eos=True \
  reward.custom_reward_function.path=examples/ascend_sparse_hccl/benchmark_reward.py
```

Repeat with `CHECKPOINT_BACKEND=nccl` for the image's full HCCL baseline,
after the previous job has released its NPUs. This benchmark uses a hash reward
to produce nonempty updates; it is not an accuracy or convergence benchmark.

Both runs completed four steps. Steps 3–4 averaged **3.7692 s sparse vs
12.1392 s full synchronization (3.22×)** and **22.0267 s vs 31.7055 s per step
(1.44×)**. See [performance details](PERFORMANCE.md) and [raw results](results.json).
These short fixed-output measurements should not be extrapolated to arbitrary
sparsity, natural EOS termination or other models.

## Validation

```bash
python -m pytest -q tests/checkpoint_engine/test_vllm_weight_transfer_on_cpu.py tests/checkpoint_engine/test_sharded_delta_on_cpu.py
python -m pytest -q tests/checkpoint_engine/test_sparse_mapping_on_cpu.py
bash tests/special_npu/run_sparse_hccl_smoke.sh
```

The measured tree passed 28 CPU tests and both 8+8 E2E runs. The two-card smoke
defaults to visible NPU ordinals 0 and 8 (`SPARSE_HCCL_TEST_CARDS` overrides
them); it checks basic transport and loading, not the complete TP4 fast path.
The latest E2E run does not add a new bitwise actor/rollout equality check.
This contribution was prepared with OpenAI Codex assistance.

The mapping differential tests require Megatron-Bridge. They compare sparse
and grouped output with the real Bridge converters (communication stubbed
locally), using TP1/2/4, arbitrary HF names, EP union slots, empty updates,
and rebound parameter storage. They also check unsupported-layout fallback.

The subsequent model-independent mapping refactor passed 65 CPU tests and
two six-step TP4/PP2 E2E runs. Steady synchronization averaged 4.1401 s before
and 4.3005 s after (+3.9%); trainer export averaged 1.0428 s and 0.8249 s.
See [the refactor report](MAPPING_REFACTOR.md) for the scope, raw measurements
and limitations of this short comparison.
