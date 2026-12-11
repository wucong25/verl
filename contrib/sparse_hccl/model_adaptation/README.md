# DeepSeek V4 top32 adaptation

This directory is separate from the verl sparse transport patch. No image vLLM,
vllm_ascend, Megatron-Core or MindSpeed source files are edited.

## Inference and replay

`pyproject.toml` and `deepseek_top32/__init__.py` register
`DeepseekV4Top32ForCausalLM`. `model.py` adapts heterogeneous expert counts while
retaining the image's Ascend model. `sparse.py` provides optional native expert
writeback, with the generic checkpoint loader as fallback. It supports the
measured unquantized ND TP configuration; quantization, PP, EPLB, NZ and fused
MC2 are outside this validation.

`llm_mapping.py` and `llm_export.py` describe native TP8 checkpoint names and
placements, including gate/up packing and dtype conversion back to checkpoint
storage. The replay harness depends on these two files and the saved HF/native
schemas under `artifacts/`. It does not import the reference training framework.

## Real-update generation

The isolated checkout `MindSpeed-LLM-reference` is pinned to
`1f3ac6fecd35443002f1a6d7367304caf01ff52e`. The compatibility patch is
`mindspeed-llm-import-compat.EXPERIMENTAL.patch`; it applies only to this reference
checkout. `MINDSPEED_LLM_VERSION=018` selects its compatible source tree.
The image framework checkouts remain untouched. This is an external model probe,
not an implementation of DeepSeek V4 in verl's live MindSpeedEngine builder.

- `llm_config.py`: checkpoint-derived model/training arguments.
- `llm_build.py`: heterogeneous per-layer expert counts.
- `llm_checkpoint.py`: strict native TP checkpoint loading and byte verification.
- `llm_cann.py`: eager attention dtype, grouped-GEMM list-size and compressor
  precision adaptation. The unused sparse-MLA facade is archived in `experiments/`.
- `llm_gradients.py`: sequence-parallel annotations before replicated-gradient
  reduction; essential to replica consistency.
- `llm_real_step.py`: one real AdamW step, parameter changes, saved shards and
  cross-rank replica verification.
- `probe_mindspeed_llm_step.py`: strict load, GSM8K forward/backward and step.

`run_mindspeed_llm_step.sh` is the recorded successful invocation. It writes
`artifacts/real-update2` and associated evidence; **do not rerun it over that
existing evidence**. To generate another update, first copy the probe/step
configuration and choose a new output directory. Performance reproduction uses
the existing saved update and does not need to regenerate it.

The old `training.py`, `training_bridge.py`, Megatron-LM reference checkout and
other probes are historical experiments, not dependencies of the validated
replay. Do not treat their presence as a passing live trainer integration.

## Validation

CPU mapping/export/checkpoint tests are `test_llm_checkpoint.py` and
`test_llm_export.py`. The legacy sparse-MLA keyword tests are archived in `experiments/`; they do not
validate the eager training path and are excluded from delivery.
The canonical four-rank expert adapter test is `benchmarks/test_expert_installed.py`
with `artifacts/expert-installed-test1.log`/`.exit`; it imports the installed adapter.
Full model sparse/full receiver equality is independently checked in each
`benchmarks/reshard_real_final.py` run. See the parent README for the timer
boundaries and current performance results.
