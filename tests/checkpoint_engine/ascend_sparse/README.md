# Ascend sparse synchronization checks

Run these checks in the Ascend training environment, with the repository on
`PYTHONPATH`, MindSpeed and Megatron Bridge installed, and idle NPUs. Source CANN
and ATB before running:

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
source /usr/local/Ascend/nnal/atb/set_env.sh
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
T=tests/checkpoint_engine/ascend_sparse
python "$T/check_expert_coordinates.py"
python "$T/check_expert_nan_tiles.py"
python "$T/check_expert_batch_integration.py"
python "$T/check_sparse_repack.py"
python "$T/check_expert_metadata.py"
python "$T/check_expert_routing.py"
python "$T/check_scatter_address_width.py"
python "$T/check_scatter_bf16_words.py"
python "$T/check_scatter_nan_rejection.py"
python "$T/check_model_load_gc.py"
torchrun --nnodes=1 --nproc_per_node=4 \
  --master_addr=127.0.0.1 --master_port=29587 "$T/check_sparse_gather.py"
```

- Coordinate checks compare slots, counts, indices and raw value bits against
  the native Bridge probe, including multiple TP sizes, mapping wrappers,
  mixed dtypes, empty inputs and NaNs.
- NaN checks cover realistic expert shapes and values on both sides of kernel
  tile boundaries, including all-NaN inputs, infinity and negative zero.
- Batch integration checks preserve ordering, process-group identity and batch
  limits, and exercise native fallback and missing-result detection.
- Repack checks compare rank and parameter ordering with direct tensor slicing.
- HCCL checks compare gathered results with independently constructed CPU
  payloads, with and without forced payload partitioning.
- Receiver metadata checks compare expert views, strides, offsets and storage
  pointers, including noncontiguous parameters and invalid expert IDs.
- Receiver routing checks compare complete guarded storage against CPU writes
  for legacy and modular experts, TP1/3/4, expert remapping and unsupported paths.
- Scatter address-width checks compare complete guarded storage with CPU writes,
  including empty and mixed TP lanes, raw value bits, int64 fallback above
  2**31 storage elements, and a large logical boundary with small storage.
  The large-address case needs slightly more than 4 GiB of free NPU memory.
- BF16 word checks cover all 65,282 non-NaN bit patterns, including subnormals,
  signed zeros and infinities, while preserving untouched storage containing NaNs.
  A separate NaN-containing payload check requires rejection before any write.
- Send ownership checks cover queued source reuse, strided views, mixed payload
  dtypes, NaN/Inf/negative zero, empty patches, error propagation and transport order.

- Model-load checks exercise real NPU storage restoration, repeated loads,
  gradient and frozen-parameter handling, and explicit GC/cache cleanup controls.

These are correctness checks and component timings, not evidence of end-to-end
training speed. For actual training verification, enable both
`VERL_SPARSE_VERIFY_EXPORT=1` and `VERL_SPARSE_VERIFY_NATIVE=1` in the Ray worker
environment. Disable both for performance measurements. Confirm the repository
path in the actual worker environment on both nodes before collecting timings.
