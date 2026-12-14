# Ascend sparse HCCL weight synchronization

This change optimizes the verl-owned transport and expert update path. It does not modify vLLM or vLLM-Ascend source files. AI assistance was used to implement and validate it.

**The 5x target remains unmet.** Submitted code includes the V26+V28b+V29+V30 receiver changes; the earlier V19 measurements remain below. V19's best clean four-update result (perf15) is **5.742451 seconds mean**, with trainers on 7.150.8.103. The current-code full baseline (full-baseline3) is **20.730085 seconds**, with trainers on 7.150.13.110; these opposite placements do not form a controlled speedup comparison. The same-placement V19 run (perf19, `batch_gather=2048`) averaged **6.343683 seconds**, an arithmetic ratio of **3.2678x**, subject to the run qualifications recorded below.

Experimental V26 changes the final native write to BF16 `index_put_`; V28b and V29 replace Python tuple tile schedules with NumPy arrays; V30 uses NumPy metadata matrices. These changes are now included in submitted code. The combination passed verify22's double oracle. Perf27 completed four updates at **4.993026 seconds mean**, an arithmetic **4.1518x** against full-baseline3 with the same actual node placement. External workloads appeared during initialization, and log warnings remain unresolved; this is not a clean controlled speedup claim. It does not establish removal of the receiver GC spike. The detailed sections below preserve earlier measurements and their limitations.

## Implementation

- Pack sparse expert coordinates into storage-relative indices and group native int16 writes by backing storage, preserving BF16 bits and transposed expert views.
- Validate bounds, NaNs and index uniqueness before writes. Unsupported layouts use the native checkpoint loader. The direct path supports unquantized ND BF16 experts; fused MC2, dynamic EPLB and NZ layouts are not supported.
- Batch index-order checks, use shifts for power-of-two widths, and transfer validation status to CPU once per batch.
- Pack asynchronous send payloads into owned contiguous buffers before recording their readiness event so exporter buffer reuse cannot corrupt an in-flight chunk. This removes the intermediate per-patch clones while retaining bounded queuing and send-error propagation.
- Capture the NPU device and stream explicitly for full HCCL broadcast threads.
- Apply the existing verl compatibility hook to modular RoutedExperts as well as legacy FusedMoE.
- Convert supported Bridge expert mappings directly from sparse coordinates, batching up to 64 records or 16 MiB of sparse input. A fused NPU kernel maps gate/up/down coordinates and preserves raw value bits; unsupported mappings retain native export. NaN filtering matches the native probe.
- Repack rank-major gathered payloads into parameter-major buffers with one tiled NPU kernel instead of per-parameter tensor concatenations.
- Reuse the exchanged count matrix when partitioning payload rounds, avoiding repeated count collectives and host transfers.
- Reuse parameter storage metadata within each receiver call and describe expert views in Python, avoiding repeated tensor-view dispatch. Nothing is cached across model sleep or parameter replacement.
- Skip the explicit full Python garbage collection during NPU shard export model reload; automatic collection and the existing offload collection remain enabled.
- Use int32 receiver address arithmetic and packed indices when storage, strides and logical boundaries fit; retain int64 otherwise. This passed actual training correctness checks and the four-update perf15 measurement below.

## Configuration

Source the runtime environments before starting Ray and training on both nodes:

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
source /usr/local/Ascend/nnal/atb/set_env.sh
```

Use the existing vllm_sparse_hccl backend with the best measured configuration (perf15, also used in perf12):

```text
+actor_rollout_ref.rollout.checkpoint_engine.engine_kwargs.vllm_sparse_hccl.snapshot_device=device
+actor_rollout_ref.rollout.checkpoint_engine.engine_kwargs.vllm_sparse_hccl.batch_gather=1024
+actor_rollout_ref.rollout.checkpoint_engine.engine_kwargs.vllm_sparse_hccl.max_inflight_chunks=2
actor_rollout_ref.rollout.checkpoint_engine.update_weights_bucket_megabytes=128
```

Device snapshots and queued packed payloads consume additional HBM. Keep the queue bounded. Set VERL_SPARSE_VERIFY_NATIVE=1 in every worker environment for native-loader bitwise verification; leave it unset for timing runs.

## Measured result

The table below measures the initial receiver optimization in commit c4bfb8dc. The subsequent batched export, repack and count-reuse changes in commit 760b4f17 were measured separately in perf6; see the result below. Component timings must not be interpreted as training speedup.

Two nodes with 16 logical Ascend devices each; Qwen3-30B-A3B; MindSpeed TP4/PP2/EP2/ETP4; standalone rollout TP4 on the second node; GSM8K, batch 16, n=2, prompt 512, response 256, learning rate 1e-6. Base verl revision e1b0aabeecad52be3f9d289e7619ccd3752dfa93. Requested image derived from container 2b8f03b81e77, image digest df5c2b37de5fe6fdc028a23d5819b5d0cd4b3e3f9491d111552001d7ffc3b95e. vLLM revision ced6857afa0ea7b2e3f0846a62e1394e90f15607; installed vLLM-Ascend revision c05c5d17991e5d722fec852a922d81303f704fe9.

| Training update | Full HCCL (s) | Sparse HCCL (s) |
| --- | ---: | ---: |
| 1 | 22.855685 | 11.766583 |
| 2 | 20.566764 | 14.646067 |
| 3 | 20.645329 | 10.983174 |
| 4 | 20.851014 | 11.346000 |
| Mean | 21.229698 | 12.185456 |

The measured end-to-end update_weights speedup is **1.7422x**, not 5x. The 5x target would require a mean at most 4.245940 seconds. Both runs completed four updates and exited 0; sparse timing had oracle and sampler disabled. Initial full seeding is outside these training-update timings. The baseline emitted a DataLoader/torchair atexit warning after the final metrics.

## Validation

The actual two-step native-loader oracle run passed 384 batches across all 16 receiver processes, covering 544,976 expert patch applications, with no fallback or mismatch. Entire destination views, including unchanged positions, were compared bitwise. External Python/shared-library manifests matched before and after the changes on both nodes.

NPU checks passed for grouped shared-storage writes with TP1/3/4, non-power-of-two shapes, storage offsets and guard regions; invalid-batch rejection before writes; 107 index-order cases; and asynchronous BF16/FP32 noncontiguous source-buffer reuse with send-error propagation. The following standalone checks reproduce the corresponding checks against the installed verl tree:

```bash
PYTHONPATH=. python tests/checkpoint_engine/ascend_sparse/check_grouped_layout.py
PYTHONPATH=. python tests/checkpoint_engine/ascend_sparse/check_index_order.py
PYTHONPATH=. python tests/checkpoint_engine/ascend_sparse/check_send_ownership.py
```

These require the pinned Ascend/vLLM environment and an available NPU. They were originally run as diagnostic scripts; the committed copies replace absolute candidate-file imports with package imports. They are intentionally not collected by CPU-only pytest.

Raw evidence remains in /efs_rl/w00848261/sparse-hccl-diag: baseline2-summary.json, perf4-summary.json, perf4-metrics.txt, verify3-103-collected.json, verify3-oracle-raw103.txt and external-code-v4-{110,103}.json. The training wrappers there preserve the complete environment-specific launch configuration. No 5x performance claim is made by this commit.

Submission checks: Ruff lint and formatting checks passed. All six production Python files match the tested server implementation at AST level after normalizing import order; the temporary placement diagnostic print was excluded. The packaged NPU checks were not rerun during submission while the existing diagnostic job was still active.

## Batched export validation

The subsequent two-step training run (verify6) enabled both `VERL_SPARSE_VERIFY_EXPORT=1` and `VERL_SPARSE_VERIFY_NATIVE=1`. All 16 trainer ranks passed 90,872 native-export comparisons covering 552,928,289 sparse elements. All 16 receiver processes passed 432 native-loader batches covering 545,440 patch applications, with no fallback or mismatch. This run exited 0. Its 64.97/66.18-second update timings include both expensive oracles and are not performance measurements.

The packaged checks in [the Ascend test README](../tests/checkpoint_engine/ascend_sparse/README.md) were rerun against the formatted production files on Ascend: 1,152 mixed expert comparisons, 288 large NaN/tile-boundary comparisons, 297 integration comparisons, raw-bit repack checks and 27 four-rank HCCL cases all passed. These cover BF16/FP16/FP32, empty inputs, NaNs, infinity, negative zero, ordering and payload partitioning. Ruff lint and formatting checks also passed.

Additional evidence under the same diagnostic directory: `verify6-103-export.json`, `verify6-110-collected.json`, `verify6-metrics.txt`, `verify6-ray-{110,103}.tgz`, `v11-review-tests.log` and `v11-formatted-installed-manifest.json`. Both external-code manifests `external-code-v11-{110,103}.json` match the previous manifests; vLLM and installed vLLM-Ascend were not edited. The perf6 source preflight checked both Ray nodes, and the actual trainer environment was recorded in `perf6-actor-env103.txt` with the optimized source path and neither oracle enabled.

## Batched export performance

The clean four-step perf6 run completed with exit 0, both oracles and profiling disabled, and no direct-path fallback reported on either node. Its `timing_s/update_weights` values were 10.146371, 9.958071, 6.606734 and 6.916970 seconds: **8.407037 seconds mean, 2.5252x faster than full HCCL**. This still misses the 5x target. All four updates, including the slower first two, are included in the mean; initial full seeding is excluded as in the baseline.

The configuration matches the baseline described above. The trainer ran on 7.150.8.103 and the standalone rollout on 7.150.13.110; placement was reversed relative to perf4, so the change from perf4 should not be treated as an isolated component benchmark. Evidence: `perf6-summary.json`, `perf6-metrics.txt`, `perf6-{110,103}-collected.json`, `perf6-ray-{110,103}.tgz`, `perf6-ray-source.json`, `perf6-actor-env103.txt`, and `sparse-perf6.exit` under the diagnostic directory.

## Receiver metadata validation

The two-step verify7 run exercised the new metadata descriptors with both native oracles enabled and exited 0. All 16 trainer ranks passed 90,780 export comparisons covering 589,867,533 sparse elements. All 16 receiver processes passed 464 native-loader batches covering 544,800 patch applications, with no fallback or mismatch. Each receiver completed 29 batches and 34,050 patch applications. Oracle mode still applies patches through the descriptor path; tensor views are created separately for full-view bitwise comparison.

The packaged metadata and routing checks passed on Ascend against the identical production file: 160 metadata layouts and six routing cases covering legacy/modular experts, TP1/3/4, remapped expert IDs, guarded storage and unsupported paths. A separate component comparison also verified complete BF16 storage equality before and after the change. These checks do not establish end-to-end speedup; perf6 above predates this receiver change.

Evidence under the diagnostic directory: `verify7-103-export.json`, `verify7-110-collected.json`, `verify7-metrics.txt`, `verify7-ray-{110,103}.tgz`, `verify7-ray-source.json`, `verify7-actor-env103.txt`, `v12-review-tests.log` and `test-receiver-scale-v12.log`. The two verify7 update timings include expensive oracles and must not be used as performance measurements.

## Single-pack sender validation

The two-step verify8 run enabled both oracles and exited 0. All 16 trainer ranks passed 90,783 export comparisons covering 514,710,653 sparse elements. All 16 receiver processes passed 400 native-loader batches covering 544,864 patch applications, with no fallback or mismatch. Each receiver completed 25 batches and 34,054 patch applications. After final metrics, the driver reported a DataLoader child killed by signal; this shutdown exception is retained in the log. No EngineDeadError was observed.

The packaged send check passed on Ascend: queued source-buffer reuse, strided views, BF16/FP16/FP32, integer index conversion, NaN/Inf/negative zero, empty patches, failure propagation and direct transport ordering. Ruff lint and formatting checks passed. Both external-code manifests matched their predecessors, confirming vLLM and installed vLLM-Ascend were unchanged.

Evidence: `verify8-110-export.json`, `verify8-103-collected.json`, `verify8-ray-{110,103}.tgz`, `verify8-ray-source.json`, `verify8-actor-env110.txt`, `v13-review-tests.log` and `external-code-v13-{110,103}.json` under the diagnostic directory. The 62.21/65.02-second update timings include both expensive oracles and are not performance results. The subsequent clean performance measurement is reported below.

## Receiver metadata and single-pack sender performance

The subsequent clean perf8 run of commit e20bc472 completed four updates and exited 0, with both oracles and profiling disabled. Its update timings were 7.149874, 10.915922, 6.344343 and 5.806376 seconds: **7.554129 seconds mean, 2.8103x faster than full HCCL**. This still misses the 5x target. All four updates are included; initial full seeding is excluded. No fallback, traceback or EngineDeadError was observed.

The trainer ran on 7.150.8.103 and standalone rollout on 7.150.13.110, matching perf6 placement. The actual trainer environment and both Ray nodes were checked for optimized source paths and disabled oracles. Evidence under the diagnostic directory: `perf8-summary.json`, `perf8-metrics.txt`, `perf8-{110,103}-collected.json`, `perf8-ray-{110,103}.tgz`, `perf8-ray-source.json`, `perf8-actor-env103.txt` and `sparse-perf8.exit`.


## Sparse export garbage collection

A diagnostic profile of the preceding implementation sampled 7.95 seconds in the explicit `gc.collect()` at the end of `load_megatron_model_to_gpu`, out of 18.85 seconds sampled under the sender synchronization stack. Sampling lag reached 3.09 seconds, so these values identify a hotspot rather than precise stage timings. The diagnostic run is not a clean performance result.

Ascend sharded export now defers that explicit full Python heap scan to the existing model-offload boundary. Parameter restoration and device allocator cleanup remain in place, automatic Python GC stays enabled, and other callers retain the default explicit collection. This avoids scanning a large live Python object graph immediately before consuming the loaded weights.

The two-step verify9 training run enabled both native oracles and exited 0. All 16 trainer ranks passed 90,861 export comparisons covering 532,820,369 sparse elements. All 16 receiver processes passed 416 batches covering 545,392 patch applications, with no fallback or mismatch. Each receiver completed 26 batches and 34,087 patch applications. No traceback or EngineDeadError was observed. The 61.10/69.65-second update timings include expensive oracles and are not performance results.

Evidence under the diagnostic directory: `profile13-hotspots.txt`, `profile13-{sender,receiver}-profile.json`, `verify9-103-export.json`, `verify9-110-collected.json`, `verify9-ray-{110,103}.tgz`, `verify9-ray-source.json`, `verify9-actor-env103.txt` and `external-code-v14-{110,103}.json`. Both external-code manifests match their predecessors. The latest clean performance result above predates this GC change; no new speedup is claimed here.

The packaged `check_model_load_gc.py` passed 30 real NPU load cases against the production package, covering BF16/FP16/FP32, first restoration and repeated loads, gradients, frozen parameters, default collection and explicit deferral. It also checks that device allocator cleanup is retained. Evidence: `v14-review-tests.log`.

## Sparse export GC performance

The clean perf9 run of commit ad80f555 completed four updates and exited 0 with both oracles and profiling disabled. Its update timings were 6.739692, 10.745980, 6.058459 and 5.426638 seconds: **7.242692 seconds mean, 2.9312x faster than full HCCL**. This remains above the 5x target of 4.245940 seconds. All four updates are included; initial full seeding is excluded. No fallback, traceback or EngineDeadError was observed.

Placement and configuration match perf8. The observed mean decreased from 7.554129 to 7.242692 seconds (about 4.1%); these single runs do not establish statistical significance. The preceding sampled GC hotspot did not translate into a comparably large end-to-end improvement. Further optimization requires fresh stage evidence.

Evidence under the diagnostic directory: `perf9-summary.json`, `perf9-metrics.txt`, `perf9-{110,103}-collected.json`, `perf9-ray-{110,103}.tgz`, `perf9-ray-source.json`, `perf9-actor-env103.json` and `sparse-perf9.exit`. Both Ray archives were saved before resetting the runtime.

## Larger synchronization bucket experiment

Increasing `update_weights_bucket_megabytes` from 128 to 512, with `batch_gather=256` and the same production code, passed the two-step verify10 run. All 16 trainer ranks compared 90,684 entries covering 565,558,526 sparse elements. All 16 receivers each checked eight batches and 34,016 patch applications: 544,256 applications overall, with no mismatch or fallback. Both external-code manifests remained unchanged. The 68.94/68.19-second oracle-enabled timings are not performance results.

The subsequent clean four-step perf10 run measured 8.725605, 10.817824, 6.100050 and 6.024460 seconds: **7.916985 seconds mean, 2.6815x faster than full HCCL**. Placement matched perf9, with both oracles and profiling disabled and actual trainer source paths checked. Sending required only 4, 4, 4 and 3 chunks, but the mean was worse than the 128 MiB result of 7.242692 seconds. Fewer chunks alone did not improve end-to-end performance in this trial; retain 128 MiB as the best measured configuration. These single runs do not establish statistical significance. The 5x target remains unmet.

Both runs completed their requested steps and exited 0, with final validation reported as `None`, no EngineDeadError, and a DataLoader child-killed traceback during shutdown. Raw logs preserve these warnings. Evidence under the diagnostic directory: `verify10-summary.json`, `verify10-103-export.json`, `verify10-110-collected.json`, `verify10-actor-env103.txt`, `external-code-verify10-{110,103}.json`, `perf10-summary.json`, `perf10-metrics.txt`, `perf10-{110,103}-collected.json`, `perf10-actor-env103.json`, both runs' `*-ray-source.json`, and both runs' `*-ray-{110,103}.tgz` archives saved before runtime reset.

## Larger gather batch experiment

With the bucket restored to 128 MiB, increasing `batch_gather` from 256 to 1024 passed the two-step verify11 correctness run. All 16 trainer ranks compared 90,809 entries covering 551,986,603 sparse elements. Each of the 16 receivers checked 27 batches and 34,066 patch applications: 545,056 applications overall, with no mismatch or fallback. Both oracles were confirmed enabled in the actual trainer environment. The 67.14/64.34-second oracle-enabled update timings are not performance results.

Both requested steps completed and the process exited 0. A DataLoader child-killed traceback and an `EngineDeadError` were logged after final validation; their root cause was not independently established. The correctness checks cover the completed updates, not a claim that shutdown was error-free. Evidence: `verify11-summary.json`, `verify11-103-export.json`, `verify11-110-collected.json`, `verify11-actor-env103.json`, `verify11-ray-source.json`, and `verify11-ray-{110,103}.tgz`.

The subsequent perf11 attempt is **invalid as a performance measurement**: it exited 1 before recording any update timings. A separate training job occupied all 16 NPUs on 7.150.8.103 after the preflight, leaving 21.32 GiB free where rollout startup required 30.63 GiB. The conflicting job was identified by process ancestry and container membership and cleared under the user's authorization. Its failure must not be attributed to the gather configuration or included in speedup statistics. Evidence: `perf11-invalid.json`, `perf11-terminal-npu103.txt`, `perf11-occupier-cleanup.json`, and both `perf11-ray-{110,103}.tgz` archives.

The clean retry, perf12, completed four updates and exited 0 with production commit ad80f555, a 128 MiB bucket, `batch_gather=1024`, device snapshots and at most two in-flight sends. Both oracles and profiling were disabled. Timings were 6.293886, 9.360004, 5.797636 and 5.412730 seconds: **6.716064 seconds mean, 3.1610x relative to the recorded full baseline**. All four updates are included; initial full seeding is excluded. No fallback or mismatch was logged. Independent bitwise correctness evidence is the verify11 run above, not the disabled oracles in this timing run.

The trainer ran on 7.150.8.103 and the driver/standalone rollout on 7.150.13.110, matching perf9. The observed mean is about 7.3% lower than perf9; these single runs and differing sparse payloads do not establish statistical significance. The full baseline used the opposite node roles, so the 3.1610x ratio is not a matched-placement comparison. The target remains a mean at or below 4.245940 seconds against that baseline.

After final validation, a DataLoader child-killed traceback was recorded; no EngineDeadError was found in the archived worker output. Evidence under the diagnostic directory: `perf12-summary.json`, `perf12-metrics.txt`, `perf12-{110,103}-collected.json`, `perf12-actor-env103.json`, `perf12-ray-source.json`, `sparse-perf12.exit`, and both `perf12-ray-{110,103}.tgz` archives saved before any runtime reset.

## Guarded int32 receiver scatter

Diagnostic profile16 separated receiver stages with explicit stream synchronization. Across 16 receiver processes (56 batches each), the median batch excluding each process's first batch spent about 0.148 seconds in grouped scatter and 0.048 seconds in validation kernels. These intrusive stage measurements are not clean training performance results. Two attempted compaction strategies were rejected after hardware tests: prefix-sum compaction was slower, and packing address/value into one word did not improve steady-state time.

The receiver now uses int32 address arithmetic and packed indices only when backing storage size, strides and logical shard boundaries fit signed int32. Otherwise it retains the int64 path. Raw int16 value bits, complete validation before writes, TP filtering and native scatter remain unchanged. No vLLM or vLLM-Ascend source is modified.

Hardware checks passed existing grouped-layout and expert-routing tests, ten independent CPU full-storage comparisons, a backing storage above 2**31 elements, and a large logical boundary with small storage. Cases include transposed destinations, multiple tiles, empty and mixed TP lanes, infinities and negative zero. A 768-patch component test decreased from roughly 0.252 seconds to 0.146 seconds; this is a component result, not an end-to-end speedup claim.

The two-step verify12 training run enabled both oracles and exited 0. All 16 trainers compared 91,082 entries covering 579,082,232 sparse elements. All 16 receivers passed 464 batches and 546,640 patch applications, each completing 29 batches and 34,165 applications. No mismatch or fallback was recorded. One DataLoader child-killed record appeared at shutdown; no EngineDeadError was found in either archive. Oracle-enabled timings are not performance results. The subsequent clean perf15 measurement is recorded below; the 5x goal remains unmet.

Evidence under the diagnostic directory: `profile16-{103,110}-receiver-stages.json`, `profile16-ray-{110,103}.tgz`, `v19-final-hardware-test.log`, `v19-boundary-hardware-test.log`, `v19-installed-manifest.json`, `external-code-v19-{110,103}.json`, `verify12-summary.json`, `verify12-103-export.json`, `verify12-110-collected.json`, `verify12-actor-env103.json`, `verify12-ray-source.json`, and both `verify12-ray-{110,103}.tgz` archives. Both external-code manifests match their predecessors, and both Ray archives were saved before resetting the runtime.

The packaged `check_scatter_address_width.py` also passed against the installed production package on an idle NPU (`v19-portable-test.log`, exit 0). It uses the repository import directly, without experimental module injection.

The first clean performance attempt after this change, perf13, is invalid: it exited 1 during model initialization and recorded zero update metrics. An external GLM-4.7 VLLM job occupied 55,026 MiB (about 53.7 GiB) on 7.150.8.103; a 3.38 GiB trainer allocation failed with only 1.72 GiB free. Both Ray logs were archived before resetting the runtime. The identified service process tree was cleared under the user's authorization, using container membership and process start-time guards. Evidence: `perf13-invalid.json`, `perf13-terminal-npu103.txt`, `perf13-occupier-cleanup.json`, and `perf13-ray-{110,103}.tgz`. This failure does not measure sparse synchronization performance.

The perf14 retry also exited 1 before any update metrics, during model initialization: HCCL Scatter/Broadcast reported an AICPU `RunAicpuKfcResInitV2` failure (507018). An external GLM-4.7 service started on 7.150.13.110 after preflight and occupied all 16 NPUs. This concurrent occupancy was confirmed, but its causal role in the AICPU error has not been established. Both Ray archives and the 110 runtime plog were saved before reset; the identified external service tree was cleared with process identity guards. Evidence: `perf14-invalid.json`, `perf14-terminal-npu{110,103}.txt`, `perf14-occupier-cleanup.json`, `perf14-ray-{110,103}.tgz`, and `perf14-plog-110.tgz`. This attempt supplies no sparse performance result.

The clean perf15 retry completed all four updates and exited 0 with production commit 584caa2b: **5.645750, 7.765106, 4.978515 and 4.580434 seconds**, averaging **5.742451 seconds**. This is about 14.5% below perf12's mean with the same configuration and trainer/rollout placement. These single runs use different training updates and do not establish statistical significance. The historical full-baseline ratio is **3.6970x**, with the reversed-placement caveat above; 5x remains unmet.

Both Ray nodes passed source checks, and all 16 actual trainer processes on 7.150.8.103 loaded opt-src with oracle/profiling flags absent. Both collectors recorded no fallback or mismatch. Both Ray archives were saved and parsed before runtime reset. The archives contain one DataLoader child-killed record at shutdown, no EngineDeadError, and one training-side reduce_scatter input/output-size warning. The same kind of reduce_scatter warning appears in perf12 and verify12 (with different element counts); this is not proof that the warning is harmless, nor a new failure of sparse scatter. The separate verify12 double-oracle result covers weight synchronization correctness, not every training operator.

Evidence: `perf15-summary.json`, `perf15-metrics.txt`, `perf15-{110,103}-collected.json`, `perf15-actor-env103.json`, `perf15-ray-source.json`, `sparse-perf15.exit`, and `perf15-ray-{110,103}.tgz`.

## Current-code full HCCL baseline

Full-baseline3 used production code 584caa2b, the same model/training setup and 128 MiB synchronization bucket, with both oracles and profiling disabled. It completed four updates and exited 0: **21.447645, 20.334929, 20.542926 and 20.594839 seconds**, averaging **20.730085 seconds**. All 16 actual trainer processes loaded opt-src. Ray placed training on 7.150.13.110 and independent rollout on 7.150.8.103, opposite perf15; this still does not provide a matched-placement speedup claim. A 5x comparison against this mean would require at most 4.146017 seconds, subject to matching placement.

Both Ray archives were saved and parsed before resetting the runtime. They contain no EngineDeadError, one DataLoader child-killed record, and one training-side reduce_scatter input/output-size warning (3,221,504 input elements versus 3,325,952 expected). The warning therefore also occurs with full synchronization; this does not establish that it is harmless. Evidence: `baseline3-summary.json`, `baseline3-metrics.txt`, `baseline3-{110,103}-collected.json`, `baseline3-actor-env110.json`, `baseline3-ray-source.json`, `full-baseline3.exit`, and `baseline3-ray-{110,103}.tgz`.

## Parked experiment: CPU count exchange (V22)

V22 kept sparse per-slot counts on the CPU and used the existing process group's Gloo backend when available; index/value payloads still used HCCL. Device counts and pure HCCL groups retained device exchange. No vLLM or vLLM-Ascend source or shared library changed (both external manifests matched V19).

Correctness passed: the production-import four-NPU test covered 112 cases, including CPU/device counts, a pure HCCL subgroup on global ranks 2 and 3, FP16/BF16/FP32 raw bits, empty payloads and partitioning. The two-step verify13 run exited 0: 16 trainers compared 91,176 entries and 560,289,683 elements; 16 receiver processes checked 448 batches and 547,232 patch applications, with no mismatch or fallback. Both oracles were enabled, so those timings are not performance evidence.

The first performance attempt, perf16, failed during rollout initialization before any update: external training processes occupied about 37-38 GB per device on 7.150.8.103. Both logs were archived before the identified task tree was cleared with process identity guards under the user's authorization.

The clean perf17 retry completed four updates and exited 0, with both oracles and profiling disabled. Its times were **5.738069, 8.487940, 5.132113 and 4.702925 seconds**, averaging **6.015262 seconds**. All 16 actual trainers loaded the candidate source on 7.150.8.103, matching perf15's placement and configuration. This mean is **4.75% higher** than perf15's 5.742451 seconds. Single runs with different training updates do not establish statistical significance, but this test does not demonstrate a benefit. **V22 was parked and its two production files restored to the V19 baseline; it is not included in the submitted implementation.**

Both perf17 Ray archives were saved and parsed before any reset (110: 653,107 bytes/574 members; 103: 409,115 bytes/196 members). Collectors recorded no fallback or mismatch; no oracle coverage is claimed for this performance run. Archives contain no EngineDeadError, one DataLoader child-killed record, and one training-side reduce_scatter size warning (2,887,680 input elements versus 2,899,968 expected). The warning is not proven harmless. The separate verify13 result verifies synchronization, not every training operator. The 5x goal remains unmet, and a matched-placement full baseline is still required.

Evidence under `/efs_rl/w00848261/sparse-hccl-diag`: `v22-portable-test.log`, `verify13-summary.json`, `verify13-ray-{110,103}.tgz`, `external-code-v22-{110,103}.json`, `perf16-invalid.json`, `perf17-summary.json`, `perf17-metrics.txt`, `perf17-{110,103}-collected.json`, `perf17-actor-env103.json`, `perf17-ray-source.json`, `sparse-perf17.exit`, `perf17-ray-{110,103}.tgz`, and `v22-rollback-perf17.json`. Candidate files remain in `v22-parked-perf17/` for follow-up investigation.

## Gather batch 2048 correctness validation

After restoring V19, verify14 increased only `batch_gather` to 2048, retaining the 128 MiB bucket, device snapshots and at most two in-flight sends. Both oracles were confirmed enabled in all 16 actual trainers on 7.150.13.110. Two updates completed and the run exited 0: trainers compared 91,068 entries covering 562,455,436 elements; all 16 receiver processes each checked 27 batches and 34,157 patch applications, totaling 432 batches and 546,512 applications. No mismatch or fallback was recorded. Oracle-enabled timings are not performance evidence.

Both Ray archives were saved and parsed before reset (110: 1,303,167 bytes/554 members; 103: 350,786 bytes/216 members). Neither contained EngineDeadError or a DataLoader child-killed record. One training-side reduce_scatter size warning reported 3,094,528 input elements versus 3,088,384 expected; synchronization oracle coverage does not establish that this training warning is harmless.

The first clean timing attempt, perf18, exited 1 during model initialization with HcclScatter/AICPU `RunAicpuKfcResInitV2` error 0x2a and recorded zero update metrics. External GLM-4.7 workers concurrently occupied roughly 24,169-24,178 MB per device on 7.150.8.103; their causal role in the initialization failure is not established. Both Ray archives and the 103 runtime plog were saved and parsed before reset. The identified external service tree was cleared under the user's authorization using process start-time and container guards. This failed attempt supplies no performance result.

Evidence under the diagnostic directory: `verify14-summary.json`, `verify14-110-export.json`, `verify14-103-collected.json`, `verify14-actor-env110.json`, `verify14-ray-{110,103}.tgz`, `perf18-invalid.json`, `perf18-ray-{110,103}.tgz`, `perf18-plog-103.tgz`, and `perf18-occupier-cleanup103.json`. The 2048 configuration requires a completed timing run before recommending it over 1024.

The clean perf19 retry completed four updates and exited 0 with V19 and `batch_gather=2048`: **5.794491, 9.496649, 5.157098 and 4.926493 seconds**, averaging **6.343683 seconds**. Actual trainer source and absence of oracle/profiling flags were checked on all 16 processes. Training ran on 7.150.13.110, with driver and independent rollout on 7.150.8.103, matching full-baseline3. Against that baseline's 20.730085-second mean, the observed speedup is **3.2678x**. All four updates are included; 5x remains unmet. This run does not demonstrate a benefit over the earlier 1024 configuration; its comparison with perf15 is additionally limited by reversed placement and different training updates.

Both collectors recorded no fallback or mismatch; correctness evidence remains the separate verify14 double-oracle run. Both Ray archives were saved and parsed before runtime reset (110: 664,180 bytes/554 members; 103: 348,577 bytes/216 members). They contain no EngineDeadError, one DataLoader child-killed record, and one training-side reduce_scatter size warning (2,510,848 input elements versus 2,572,288 expected). These warnings are not proven harmless. Evidence: `perf19-summary.json`, `perf19-metrics.txt`, `perf19-{110,103}-collected.json`, `perf19-actor-env110.json`, `perf19-ray-source.json`, `sparse-perf19.exit`, and `perf19-ray-{110,103}.tgz`.

## Candidate V23: index selection before scatter

V23 replaces the two advanced-index gathers immediately before native `index_put_` with `index_select(0, positions)`. Validation, nonzero compaction, raw int16 values and the guarded narrow/wide address paths are unchanged. This candidate is installed only in the diagnostic runtime and is not included in the submitted production code. vLLM and installed vLLM-Ascend Python/shared-library manifests on both nodes match V19.

The two-step verify15 run passed both synchronization oracles and exited 0. All 16 actual trainers had both verification flags enabled; they compared 90,994 entries and 587,850,909 elements. Each of 16 receiver processes checked 28 batches and 34,133 patch applications, totaling 448 batches and 546,128 applications, with no mismatch or fallback. Both Ray archives were saved before reset. External training jobs appeared during initialization and were cleared under the user's authorization. The archives also record a training reduce_scatter size warning (2,734,080 versus 2,793,472 expected elements) and a driver atexit DataLoader child-killed/ERR03005 error. These are not proven harmless; oracle coverage concerns synchronization, not every training operator.

Perf20 completed four updates and exited 0 with both oracles and profiling disabled, a 128 MiB bucket, `batch_gather=1024`, device snapshots and at most two in-flight sends. Times were **5.477375, 9.593326, 4.776468 and 4.641806 seconds**, averaging **6.122244 seconds**. Training ran on 7.150.13.110 and independent rollout on 7.150.8.103, matching full-baseline3; the arithmetic ratio is **3.3860x**, below 5x. However, external training appeared on both nodes during initialization and was cleared without restarting this run. **This is not a clean performance result or proof of a V23 benefit.** A repeat without concurrent occupancy is required.

Both final collectors recorded no fallback or mismatch; performance runs have no oracle coverage. Both perf20 Ray archives were saved and parsed before reset (110: 700,336 bytes/554 members; 103: 362,383 bytes/216 members). They contain no EngineDeadError, one DataLoader child-killed record and one training reduce_scatter warning (3,205,120 versus 3,235,840 expected elements). Evidence under the diagnostic directory: `verify15-summary.json`, `verify15-110-export.json`, `verify15-103-collected.json`, `verify15-actor-env110.json`, `verify15-ray-{110,103}.tgz`, `external-code-v23-{110,103}.json`, `perf20-summary.json`, `perf20-metrics.txt`, `perf20-{110,103}-collected.json`, `perf20-actor-env110.json`, `perf20-occupier-cleanup{110,103}.json`, `sparse-perf20.exit`, and `perf20-ray-{110,103}.tgz`.

Perf21 repeated V23 with the same synchronization configuration and completed four updates, exiting 0. Times were **5.488597, 4.572256, 12.578291 and 4.462172 seconds**, averaging **6.775329 seconds**; the third-update spike is included. All 16 actual trainers on 7.150.8.103 loaded opt-src without oracle/profiling flags. Placement matches perf15, but reverses full-baseline3. External training jobs again appeared during initialization and were cleared without restarting the run. Neither a clean performance result nor an overall V23 benefit is established. The arithmetic full-baseline3 ratio, **3.0596x**, is not a matched-placement speedup claim; 5x remains unmet.

Both final collectors recorded no fallback or mismatch. Both Ray archives were saved and parsed before resetting the runtime (110: 727,467 bytes/574 members; 103: 453,699 bytes/196 members). They contain no EngineDeadError, one DataLoader child-killed record and one training reduce_scatter warning (2,902,016 versus 2,883,584 expected elements); these warnings are not proven harmless. Evidence: `perf21-summary.json`, `perf21-metrics.txt`, `perf21-{110,103}-collected.json`, `perf21-actor-env103.json`, `perf21-ray-source.json`, `perf21-occupier-cleanup{110,103}.json`, `perf21-occupier2-cleanup110.json`, `sparse-perf21.exit`, and `perf21-ray-{110,103}.tgz`.

## Parked experiment: native index_copy (V24)

V24 replaces V23's final `index_put_` with `index_copy_`, converting the selected destination indices to int64. All validation and raw int16 value handling remain unchanged. Isolated hardware tests passed grouped scatter, routing, CPU-reference cases, the storage-address int64 fallback and the large logical-boundary guard. Component comparisons also passed full-storage bit equality.

For 768 patches, V23 component timings were **0.123112, 0.124915 and 0.421268 seconds**, including an outlier; V24 took **0.191475, 0.187257 and 0.186332 seconds**. The 96-patch case was also slower with V24. These component measurements do not measure actual training synchronization. Because V24 showed no improvement over the stable V23 timings, it was parked without installation or a training run and is not included in production code. Evidence: `npu_sparse_direct_v24.py`, `test-index-copy-v24.py`, `test-receiver-scale-v24.py`, `v24-hardware-test.log` and `v24-component-test.log` under the diagnostic directory.

## Further receiver experiments: V25 and V26

V25 replaced the final V23 scatter with native `npu_scatter_nd_update_`, retaining int16 raw values and the existing validation/address guards. Hardware correctness and full-storage component equality passed. After clearing an identified external task, the 768-patch retest measured **0.243898, 0.244416 and 0.243792 seconds**, versus V23's **0.125892, 0.128147 and 0.416888 seconds** (including its outlier). The 96-patch case was also slower. V25 was parked without runtime installation or a training run; it is not submitted production code. Evidence: `v25-hardware-test.log`, `v25-component-retest.log`, and `v25-retest-preflight-npu110.txt`.

V26 instead views the destination storage and selected raw values as BF16 for the final native `index_put_`, with `accumulate=False`; validation and address calculation remain unchanged. Hardware checks passed grouped scatter, routing, CPU-reference cases, wide storage and logical-boundary guards. An additional bitwise test passed all **65,282 non-NaN BF16 words**, including subnormals, signed zeros and infinities, and checked untouched backing storage containing NaN words. This does not claim coverage of writing NaN payloads. Evidence: `v26-hardware-test.log` and `v26-bitwords-test.log`.

The V26 768-patch component retest passed full-storage equality and measured **0.111997, 0.111763 and 0.111927 seconds**, versus V23's **0.124356, 0.128081 and 0.404222 seconds**, including an outlier. These are component timings, not training synchronization timings or proof of a 5x speedup. Evidence: `v26-component-retest.log` and `v26-retest-preflight-npu110.txt`. V26 is installed only in the diagnostic opt-src tree; submitted production code remains V19. Actual training correctness is covered by verify16 below; performance remains pending. Both external vLLM/vLLM-Ascend code manifests match the prior manifests (`external-code-v26-{110,103}.json`).

A separate test supplied all 65,536 BF16 bit patterns, including NaNs. The existing validation correctly rejected this payload before any write, and the complete backing storage remained bitwise unchanged (`test-bf16-nan-reject-v26.py`, `v26-nan-reject-test.log`). The initial all-word test incorrectly expected NaN writes to succeed and failed with the intended validation error (`v26-allwords-test.log`); its expectation was corrected without changing the implementation. Together with the non-NaN test, this covers accepted-value bit preservation and atomic rejection of this NaN-containing batch.

Verify16 subsequently completed two training updates and exited 0. All 16 actual trainers on 7.150.8.103 loaded opt-src with both oracles enabled. The export oracle compared **90,684 entries and 463,523,579 elements** across 16 workers. All 16 receiver processes on 7.150.13.110 checked 23 batches and 34,020 patch applications each: **368 batches and 544,320 applications**, with no mismatch or fallback. This establishes the tested synchronization correctness, not a performance result; external jobs also appeared during initialization and were cleared with process identity guards.

Both Ray archives were saved and parsed before resetting the runtime (110: 707,635 bytes/574 members; 103: 1,057,415 bytes/196 members). They contain no EngineDeadError, one DataLoader child-killed record and one training reduce_scatter size warning (3,084,288 input elements versus 3,096,576 expected). These warnings are not proven harmless. V26 remains a diagnostic candidate pending performance testing. Evidence: `verify16-summary.json`, `verify16-103-export.json`, `verify16-110-collected.json`, `verify16-actor-env103.json`, `sparse-verify16.exit`, `verify16-ray-{110,103}.tgz`, and `verify16-occupier*-cleanup*.json`.

Perf22 subsequently completed four updates and exited 0 with V26, a 128 MiB bucket, `batch_gather=1024`, device snapshots and at most two in-flight sends. All 16 actual trainers on 7.150.8.103 loaded opt-src without oracle/profiling flags; the driver and independent rollout ran on 7.150.13.110. Times were **5.465188, 9.629555, 4.653924 and 4.442071 seconds**, averaging **6.047685 seconds**, including the second-update spike. External training jobs appeared on both nodes during initialization and were cleared with identity guards without restarting this run. Later occupancy snapshots showed only this task, but cannot establish absence of interference throughout the run. Placement also reverses full-baseline3. The arithmetic baseline ratio, **3.4278x**, is therefore not a matched, interference-free speedup claim. This run does not establish an overall V26 benefit or meet 5x; V26 remains diagnostic-only.

Both final collectors recorded no fallback or mismatch; performance runs have no oracle coverage. Both Ray archives were saved and parsed before reset (110: 701,525 bytes/574 members; 103: 421,935 bytes/196 members). They contain no EngineDeadError, one DataLoader child-killed record and one training reduce_scatter size warning (2,340,864 input elements versus 2,392,064 expected), not proven harmless. Evidence: `perf22-summary.json`, `perf22-metrics.txt`, `perf22-{110,103}-collected.json`, `perf22-actor-env103.json`, `perf22-ray-source.json`, `external-code-perf22-{110,103}.json`, `perf22-occupier2-cleanup{110,103}.json`, `perf22-live2-npu{110,103}.txt`, `sparse-perf22.exit`, and `perf22-ray-{110,103}.tgz`.

## Parked experiment: BF16 scatter_ (V27/V27b)

V27 replaced V26's final BF16 `index_put_` with `scatter_(0, selected_indices.to(torch.int64), selected_values)`. Routing and CPU-reference cases passed, but the test with storage addresses above signed int32 triggered a device vector exception (507035/invalid GM address). V27 is unsafe for that tested boundary and was not installed. V27b restricted `scatter_` to the existing `use_i32` guard and retained V26's `index_put_` otherwise. After resetting the diagnostic container, this guarded candidate passed routing, CPU-reference, wide-storage fallback and logical-boundary checks. Additional tests passed all 65,282 non-NaN BF16 words, atomic rejection of a NaN-containing all-word batch, and offsets above `2**30` and near `2**31` inside the narrow-address range, with complete backing-storage checks.

The V27b component test passed full-storage equality but showed a large slowdown. For 96 patches, V26 took **0.015657, 0.014979 and 0.014960 seconds**, versus V27b's **0.380898, 0.380789 and 0.380974 seconds**. For 768 patches, V26 took **0.111672, 0.111514 and 0.484305 seconds**, including an outlier, versus **23.326233, 23.327737 and 23.319826 seconds** for V27b. The preflight snapshot was idle and the live snapshot showed only the diagnostic process. These are isolated component results, not training timings. V27b was parked without runtime installation or a training run; submitted production remains V19 and the diagnostic runtime remains V26.

Evidence under the diagnostic directory: `v27-hardware-test.log`, `npu_sparse_direct_v27b.py`, `v27b-hardware-test.log`, `v27b-bitwords-test.log`, `test-scatter-narrow-boundary-v27b.py`, `v27b-narrow-boundary-test.log`, `v27b-component-test.log`, and `v27b-component-{preflight,live}-npu110.txt`.

## Sender diagnostic: second-update wait (profile17)

An independent copy of V26 wrapped `_send_sparse_weights` with per-call cProfile and observed GC callbacks. It did not change GC policy or vLLM/vLLM-Ascend code. Both Ray nodes passed source/hash checks, and all 16 actual trainers on 7.150.13.110 loaded `profile17-src` without oracle flags; the driver ran on 7.150.8.103. Four training steps exited 0. All **80 profiles** were present and successful: one seed call and four delta calls for each of the 16 trainer PIDs. Profiling is intrusive, and external jobs appeared during initialization before scoped cleanup. These measurements are diagnostic, not benchmark results or evidence of an overall V26 improvement.

The four trainer `update_weights` timings were **6.499574, 9.089876, 5.654691 and 5.231505 seconds**. Inside the profiled sender call, the corresponding durations were **6.408364, 9.001181, 5.567378 and 5.148764 seconds**. The second delta reproduced the spike: sender `get_objects` self time was **3.903613 seconds**, versus **0.562058** and **0.678766 seconds** in the first and third deltas. The other trainers' median second-delta call was **4.978503 seconds**. Sender observed GC durations stayed around **0.051–0.060 seconds** across all four deltas, so this evidence does not attribute the spike to sender GC. It points toward receiver/RPC waiting, without identifying which receiver operation or scheduling delay caused it.

Every delta also spent **1.235–1.324 seconds** in two storage `resize_` calls. The saved pstats caller chain identifies `load_megatron_model_to_gpu` as their caller. This is a separate model-restoration cost to investigate; merely moving it outside the timing interval would not establish an end-to-end gain. CPU profiles include waits and do not establish device-kernel durations. GC callbacks observe events across threads rather than proving exclusive time attributable to this call.

Both Ray archives were saved and parsed before any reset (110: 748,139 bytes/554 members; 103: 393,022 bytes/216 members). They contain no EngineDeadError, one DataLoader child-killed record and one training reduce_scatter size warning (2,822,144 input elements versus 2,908,160 expected), not proven harmless. No oracle was enabled in this diagnostic. Production remains V19 and the 5x goal remains unmet. Evidence: `profile17-summary.json`, `profile17-profile-summary.json`, `profile17-sync-*.{json,pstats}`, `profile17-actor-env110.json`, `profile17-instrumentation-manifest.json`, `profile17-ray-source.log`, `external-code-profile17-{110,103}.json`, `profile17-metrics.txt`, `sparse-profile17.exit`, and `profile17-ray-{110,103}.tgz`.

## Receiver diagnostic: generation-2 GC spike (profile18)

An independent V26 copy instrumented only verl's sparse HCCL receiver and its async start/update/finish RPC wrappers. All 16 actual trainers on 7.150.13.110 loaded `profile18-src`; the four RPC servers and 16 receivers ran on 7.150.8.103. Both nodes passed source checks, and external vLLM/vLLM-Ascend file hashes remained unchanged. Four training steps exited 0. The final collector validated **28,680 records**, all successful, covering the seed and four delta sessions for every server and receiver. Per-receiver batch counts matched each server: **1,379 seed batches, then 13, 13, 15 and 12 delta batches**. Session matching uses clocks only within the same host. This intrusive diagnostic included external jobs during initialization and is not a benchmark or correctness-oracle run.

Trainer update timings were **6.097819, 8.896755, 5.478561 and 4.887214 seconds**. The second delta reproduced the spike at receiver batch 1,404 in all 16 receiver processes. Per-server cumulative update RPC times were **5.702123–6.289027 seconds**, versus **2.750279–2.763014** for the first delta. Receiver 3894 spent **3.935051 seconds** in that slow batch; observed GC took **3.705362 seconds**, including a **3.702204-second generation-2 collection on the receiving thread**. This directly supports receiver full-heap GC as a major contributor to the reproduced spike. First, third and fourth delta sessions had maximum per-receiver observed GC totals of approximately **0.0291, 0.0328 and 0.0313 seconds**. Profiling overhead and observed GC are not independent exclusive costs; these figures do not prove a production speedup.

Seed batch 1,264 also showed GC pauses while `npu_index_order.py` built Python `(row, tile)` tuples. A separate, uninstalled V28 candidate replaces that schedule construction with a CPU tensor. It passed **88 exact CPU schedule comparisons**, including empty, zero-count, multirow and large cases. Preliminary CPU-only component results favored the candidate for one row/5,390 tiles and 32 rows/8,192 tiles, but it regressed for 1,024 rows/8,192 tiles (**0.023240 seconds**, versus **0.003420** for the tuple reference). No NPU or actual-training test of V28 has run, and it is not included in production. The delta GC was attributed to different Python allocation sites, so removing this seed allocation alone is not established as a fix for the delta spike.

Both Ray archives were saved and parsed before any reset (110: **695,453 bytes/554 members**; 103: **368,080 bytes/216 members**). The 110 archive contains **four EngineDeadError records**, each preceded by an engine-core shutdown warning at 19:54:33; their harmlessness is not established despite the successful four-step exit. There is also one training reduce_scatter size warning (**2,859,008 versus 2,883,584 expected elements**) and one DataLoader child-killed record on 103. No oracle was enabled. Production remains V19, runtime candidate V26 is unchanged, and 5x remains unmet.

Evidence under the diagnostic directory: `profile18-summary.json`, `profile18-rpc-summary.json`, `profile18-rpc-*.jsonl`, `profile18-receiver-*.pstats`, `profile18-actor-env110.json`, `profile18-instrumentation-manifest.json`, `external-code-profile18-{110,103}.json`, `profile18-metrics.txt`, `sparse-profile18.exit`, `profile18-ray-{110,103}.tgz`, `npu_index_order_v28.py`, `test-order-schedule-v28.py`, and `v28-order-schedule-cpu-test.log`.


## Candidate: vectorized tile schedules (V28b/V29)

V28b replaces the order check's per-tile Python tuples with NumPy `repeat`/`cumsum` arrays, exposed to Torch through `from_numpy`. It preserves the schedule shape, int32 dtype, row/tile mapping and device kernels. All **88 CPU schedule comparisons** passed, including empty and zero-count rows. CPU construction for 1,024 rows/8,192 tiles took **0.000117 seconds**, versus **0.003509 seconds** for the tuple reference, resolving V28's many-row regression. With ordinary GC enabled and thresholds unchanged, 100 constructions of the 32-row/8,192-tile case caused **737 generation-0 and 66 generation-1 collections** in the reference, versus **zero collections** in V28b. This small standalone allocation test does not establish removal of the training generation-2 spike.

The standalone NPU order suite passed **107 cases**, including duplicate rejection, column-band order, tile boundaries and mixed batches. V28b was installed only in the experimental `opt-src` tree alongside V26. Both Ray nodes passed eight-file source/hash checks, and vLLM/vLLM-Ascend hashes remained unchanged. The two-step `verify17` run has started with both correctness oracles enabled; all 16 actual trainers on 7.150.8.103 were verified to load the intended source and flags. Its final correctness results are recorded below; performance testing remains pending. No candidate production code is submitted here.

An independent V29 candidate applies the same construction to the expert scatter schedule, preserving the validation and write kernels. Its **88 CPU mapping comparisons** passed; the same 100-call allocation test recorded **[737, 66, 0]** collections for the reference and **[0, 0, 0]** for the candidate. V29 is not installed and has not run on an NPU or in training. Hardware correctness and V26 comparison scripts are prepared for execution after the current training run finishes and its logs are archived. These CPU checks are not training benchmarks; the 5x goal remains unmet.

Evidence under the diagnostic directory: `npu_index_order_v28b.py`, `v28b-order-schedule-cpu-test.log`, `v28b-index-order-hardware.log`, `v28b-installed-manifest.json`, `verify17-ray-source.json`, `verify17-actor-env103.json`, `external-code-verify17-{110,103}.json`, `npu_sparse_direct_v29.py`, and `v29-scatter-schedule-cpu-test.log`.

Verify17 subsequently completed two training updates and exited 0 with V26+V28b. All 16 actual trainers on 7.150.8.103 loaded opt-src with both correctness oracles enabled. The export oracle compared **90,801 entries and 526,783,349 elements** across 16 workers. All 16 receivers on 7.150.13.110 checked matching positive batch/application counts: **416 batches and 544,928 patch applications** in total, with no mismatch or fallback. This establishes correctness for this tested run; it does not establish a performance improvement or removal of the generation-2 GC spike. External jobs appeared during initialization and were cleared with identity guards. Later occupancy snapshots showed only this task.

Both Ray archives were saved and parsed before resetting the containers (110: **709,980 bytes/574 members**; 103: **1,065,163 bytes/196 members**). There were no EngineDeadError records, one DataLoader child-killed record on 110 and one training reduce_scatter size warning on 103 (**3,057,664 input versus 3,112,960 expected elements**). These warnings are not proven harmless. V28b remains experimental, V29 remains uninstalled, and the 5x goal remains unmet. Evidence: `verify17-summary.json`, `verify17-103-export.json`, `verify17-110-collected.json`, `sparse-verify17.exit`, and `verify17-ray-{110,103}.tgz`.

After those archives and container resets, standalone V29 NPU tests passed grouped layouts/batch rejection (3 cases), expert routing (6), independent CPU-reference/full-storage comparisons (10), storage addresses above signed int32, and logical shard boundaries above int32. An external job appeared before the component test and was cleared with identity guards; the hardware test is correctness evidence only. The subsequent component preflight confirmed idle devices. V26/V29 full-storage bit equality passed. For 96 patches, V26 took **0.015148, 0.014816 and 0.014899 seconds**, versus V29's **0.014629, 0.014556 and 0.014560**. For 768 patches, V26 took **0.112145, 0.111938 and 0.382902 seconds** (including an outlier), versus **0.108045, 0.108236 and 0.108312**. These modest component improvements do not establish training performance or elimination of the GC spike. V29 remains uninstalled and has no actual-training validation. Evidence: `v29-hardware-test.log`, `v29-component-test.log`, `v29-component-idle-npu110.txt`, and `v29-occupier-{ancestry,cleanup}110.json`.

## Combined candidate: verify18 initialization failure

V29 was subsequently installed only in the experimental opt-src tree, alongside V26 and V28b. Both Ray nodes passed the eight-file source check, external vLLM/vLLM-Ascend hashes remained unchanged, and all 16 actual trainers on 7.150.8.103 had both correctness oracles enabled. The run exited **1** during vLLM startup on 7.150.13.110: `HcclAllreduce` reported an AICPU `0x2a` failure in `RunAicpuKfcResInitV2`. It produced **zero update timing records and zero oracle comparisons**. Empty mismatch lists therefore do not constitute a correctness pass.

External workloads appeared repeatedly on both nodes during initialization and were cleared with identity guards. Their presence qualifies the run, but does not by itself prove the cause of the startup error. Both Ray archives were saved and parsed before any reset (110: **500,851 bytes/549 members**; 103: **236,983 bytes/176 members**). Combined candidate training correctness and performance remain unverified; submitted production remains V19. Evidence: `verify18-summary.json`, `verify18-actor-env103.json`, `verify18-ray-source.json`, `external-code-verify18-{110,103}.json`, `sparse-verify18.exit`, and `verify18-ray-{110,103}.tgz`.

## Combined candidate: verify19 double-oracle result

The unchanged experimental V26+V28b+V29 combination completed two updates and exited 0 in verify19. Both Ray nodes passed the eight-file source check, and external vLLM/vLLM-Ascend hashes remained unchanged. All 16 actual trainers on 7.150.8.103 loaded opt-src with both correctness oracles enabled. The export oracle compared **91,135 entries and 559,812,276 elements** across 16 workers. All 16 receivers on 7.150.13.110 checked equal positive per-worker counts, totaling **432 batches and 546,960 patch applications**, with **zero mismatch and zero fallback**. This validates the tested updates; it does not establish a performance improvement.

External workloads appeared during initialization and were cleared with identity guards. A bounded watcher subsequently checked only the two identified external launch scripts, validated process identities, and recorded occupancy and cleanup actions. Both watchers stopped after the run exited. The oracle-enabled update times, **65.676030 and 61.742301 seconds**, are not performance measurements.

Both Ray archives were saved and parsed before cleanup (110: **721,473 bytes/574 members**; 103: **1,063,435 bytes/196 members**). There were no EngineDeadError records, one DataLoader child-killed record on 110 and one training reduce_scatter warning on 103 (**2,729,984 input versus 2,719,744 expected elements**). These warnings are not proven harmless. Production remains V19, the combined candidate remains experimental, and the 5x goal remains unmet. Evidence: `verify19-summary.json`, `verify19-actor-env103.json`, `verify19-ray-source.json`, `verify19-103-export.json`, `verify19-110-collected.json`, `external-code-verify19-{110,103}.json`, `verify19-occupancy-watch-{110,103}.jsonl`, `sparse-verify19.exit`, and `verify19-ray-{110,103}.tgz`.

## Combined candidate: perf23 failed before timing

Perf23 used the same V26+V28b+V29 source, 128 MiB buckets, `batch_gather=1024` and two in-flight chunks. All 16 actual trainers on 7.150.13.110 loaded opt-src without oracle or profiling flags; the driver was on 7.150.8.103. Both nodes passed the eight-file source check, and external vLLM/vLLM-Ascend hashes remained unchanged. This placement matches full-baseline3, but the run exited **1 with zero update timings**, so it supplies no speedup measurement.

The first explicit engine failure was `VllmWorker-2 died unexpectedly (exit code: None)` on 110 at 21:25:57 in the recorded log, followed by `Executor failed` and `EngineDeadError`. The container's OOM-kill counters were zero when inspected. The root cause remains undetermined. External workloads had appeared during initialization and were cleared with identity guards; their presence alone does not establish causation. Both bounded occupancy watchers stopped after the run.

Both Ray archives were saved and parsed before cleanup (110: **547,431 bytes/534 members**; 103: **201,763 bytes/196 members**). Empty fallback/mismatch lists without completed updates are not a validation result. Evidence: `perf23-summary.json`, `perf23-failure-archives.json`, `perf23-error-detail.json`, `perf23-actor-env110.json`, `perf23-ray-source.json`, `external-code-perf23-{110,103}.json`, `perf23-occupancy-watch-{110,103}.jsonl`, `sparse-perf23.exit` and `perf23-ray-{110,103}.tgz`.

## Combined candidate: perf24 interrupted by container restart

Perf24 retained V26+V28b+V29, 128 MiB buckets, `batch_gather=1024` and two in-flight chunks. The eight-file Ray source check and external source hashes passed before launch. All 16 actual trainers on 7.150.8.103 loaded opt-src without oracle or profiling flags; the driver was on 7.150.13.110. This placement matches perf15, but is opposite full-baseline3. External workloads appeared during initialization and were cleared with identity guards. Later snapshots mapped all 33 NPU processes on each node to the test containers.

Initialization stack snapshots showed the colocated IPC receiver waiting in NPU `synchronize()` while the sender waited for its bucket acknowledgement. A later snapshot showed that wait had ended, and the four-step training loop began. These snapshots were taken before timing records; they do not prove a deadlock or identify a sparse-path bottleneck.

The launching `docker exec` then exited **137 with zero update timings**. Docker recorded kill, stop, die, start and restart events for the 110 container, whose new `StartedAt` was **2026-12-14T21:44:34.770645884Z**. The restart initiator is unknown; exit 137 alone is not an OOM diagnosis. The wrapper did not write its exit file, so the observed shell status was recorded afterward with explicit provenance.

Both Ray archives were saved and parsed before subsequent task cleanup (110: **587,035 bytes/574 members**; 103: **380,976 bytes/196 members**). No EngineDeadError records were found. The 103 archive contained a reduce_scatter warning (**2,385,920 input versus 2,408,448 expected elements**), not proven harmless. This interrupted run supplies neither performance evidence nor a new correctness pass. Evidence: `perf24-summary.json`, `perf24-exit-provenance.txt`, `perf24-container110-events.txt`, `perf24-actor-env103.json`, `perf24-current-occupancy{110,103}.json`, `perf24-init-*-stack*.txt`, `perf24-ray-source.json`, `external-code-perf24-{110,103}.json`, and `perf24-ray-{110,103}.tgz`.
## Resident-parameter experiment: verify20 failed during initialization

Verify20 tested V26+V28b+V29 with `actor_rollout_ref.actor.megatron.param_offload=False`, two steps and both correctness oracles. All 16 actual trainers on 103 loaded opt-src with both verification flags. The run exited **1 before any oracle comparisons or update timings**. The rollout workers on 110 rejected startup because free memory (as low as **30.07 GiB**) was below the configured **30.63 GiB** requirement.

A terminal occupancy snapshot identified an external AReaL training job using eight devices on 110, with approximately 18–31 GiB per worker. Its driver and eight RPC workers were cleared with PID, start-time, command and container identity guards. This establishes external occupancy, but does not isolate every contribution to startup memory use or establish that resident parameters fit during training. The test containers were also renamed to `wc-sparse-opt-20261215` following earlier unexplained restarts; their IDs and source files were retained.

Both Ray archives were saved and parsed before cleanup (110: **359,587 bytes/549 members**; 103: **197,750 bytes/176 members**). Evidence: `verify20-summary.json`, `verify20-actor-env103.json`, `verify20-recovered-ray-source.json`, `verify20-terminal-occupiers110.json`, `verify20-areal-cleanup110.json`, and `verify20-ray-{110,103}.tgz`. A successful resident-parameter experiment still requires both correctness oracles, memory measurements and a new full-sync baseline with the same configuration and actual node placement.

## Resident-parameter retest: verify21 interrupted by container stop

Verify21 retained the verify20 configuration after clearing external NPU workloads. Both nodes passed the eight-file source check, unchanged external-library hashes and prelaunch idle checks. All 16 actual trainers on 103 loaded opt-src with both verification flags. At **2026-12-15 06:09:37 +08:00**, Docker recorded SIGTERM for the 110 test container, followed by SIGKILL ten seconds later and stop/die events. The launching exec exited **137**. The container remained stopped; its restart policy was `no`. The initiator was not identified. Renaming the container had not prevented this interruption.

There were **zero completed oracle comparisons and zero update timings**. Both archives were saved before task cleanup, including copying logs directly from the stopped 110 container: 110 **166,797 bytes/419 members**, 103 **55,356 bytes/141 members**. Evidence: `verify21-summary.json`, `verify21-exit-provenance.txt`, `verify21-container110-events.txt`, `verify21-actor-env103.json`, `verify21-ray-source.json`, `external-code-verify21-{110,103}.json` and `verify21-ray-{110,103}.tgz`. No performance conclusion follows from this interrupted run.

## V30 candidate: fewer tracked metadata allocations

V30 replaces the scatter and order-check Python metadata containers with preallocated NumPy int64 matrices and `torch.from_numpy`. Device kernels, address guards, schedules and GC policy are unchanged. The candidate was installed in experimental opt-src after the standalone checks below; production code was unchanged at that stage; the combination was subsequently submitted after verify22 and perf27.

A CPU test extracted the actual metadata-building prefixes from reference and candidate functions. All **16 metadata-matrix and tile-total comparisons** passed. Across 100 calls with 1,865 rows, scatter metadata construction averaged **0.008294 s** for the reference and **0.007522 s** for V30; generation 0/1/2 collection counts were **[184,16,0]** and **[0,0,0]**. Order metadata averaged **0.003894 s** and **0.003781 s**, with counts **[2,0,0]** and **[0,0,0]**. Automatic GC remained enabled with unchanged thresholds. These measurements do not establish removal of the full-training generation-2 spike.

Standalone NPU tests on 103 exited 0: grouped layouts/batch rejection, six expert-routing cases, ten independent CPU-reference/full-storage comparisons, storage addresses above signed int32, and logical shard boundaries above int32. The order checker passed **107 cases**, including duplicate rejection and a 25-patch batch. Other training processes occupied the node during these tests, so these results are correctness evidence only. The V29/V30 component comparison exited 0 with full-storage bit equality. For 768 patches, three V29 samples were 0.108372, 0.108143 and 0.108484 s; V30 samples were 0.109031, 0.108742 and 0.108855 s. This shows no steady component speedup. The proposed benefit remains reduced tracked allocations, which needs full-training GC and timing evidence.

The existing 110 test container was restarted after preserving the interrupted-run evidence. Both external-library hash comparisons passed. Verify22 used the original parameter-offload configuration and both correctness oracles. All 16 actual trainers on 110 loaded opt-src with both verification flags; the driver is on 103. The eight-file Ray source check passed on both nodes. External workloads reappeared during initialization and were cleared with identity guards, so the run is qualified by that concurrency. Verify22 subsequently exited 0 after both steps. All 16 export workers passed 91,113 entries / 584,467,345 elements; all 16 receivers passed 464 batches / 546,880 patch applications, with equal positive counts per receiver and no mismatches or fallbacks. This establishes combined weight-sync correctness for the tested run, not performance. The 5x goal remains unmet.

Both Ray archives were saved and parsed before cleanup: 110 **1,479,703 bytes/554 members**, 103 **429,013 bytes/216 members**. No EngineDeadError records were found. The 110 archive contains a reduce_scatter warning (3,069,952 input versus 3,129,344 expected elements); the 103 archive records DataLoader worker 102227 being killed. These warnings have not been proven harmless. Final evidence is in `verify22-summary.json`, `verify22-110-export.json`, `verify22-103-collected.json` and `verify22-ray-{110,103}.tgz`.

Evidence: `npu_sparse_direct_v30.py`, `npu_index_order_v30.py`, `test-metadata-v30.py`, `v30-metadata-cpu-test.log`, `test-metadata-hardware-v30.py`, `v30-metadata-hardware.log`, `test-index-order-v30.py`, `v30-index-order-hardware.log`, `test-receiver-scale-v30.py`, `v30-component-test.log`, `v30-installed-manifest.json`, `verify22-ray-source.json` and `verify22-actor-env110.json` under the diagnostic directory.

## Combined V30 candidate: perf27 completed

Perf27 used V26+V28b+V29+V30 with the original parameter-offload configuration, 128 MiB buckets, `batch_gather=1024`, and two in-flight chunks. All 16 actual trainers on 110 loaded opt-src without oracle or profiling flags; TaskRunner was on 103, matching full-baseline3. Both nodes passed the eight-file source check and unchanged vLLM/vLLM-Ascend hash checks. Verify22 independently established the combined candidate's tested weight-sync correctness.

The run exited 0 after four updates: **5.251925, 4.405126, 4.578719, 5.736333 seconds**, mean **4.993026 seconds**. Compared with full-baseline3's 20.730085 seconds, the arithmetic ratio is **4.1518x**. All four samples are included. The 5x threshold is 4.146017 seconds, so the target remains unmet. External workloads repeatedly appeared during initialization and were cleared with identity guards. Point-in-time occupancy snapshots do not establish exclusive access throughout the run. This measurement does not isolate the contributions of V26, V28b, V29 or V30, or prove that generation-2 GC was eliminated.

Complete-step times were **82.482786, 49.808829, 49.883531, 49.899564 seconds**. Peak recorded allocated/reserved memory was **40.081935/40.539063 GiB**. Both Ray archives were saved and parsed before cleanup: 110 **702,722 bytes/554 members**, 103 **357,393 bytes/216 members**. No EngineDeadError records were found. The 110 archive contains a reduce_scatter warning (3,616,768 input versus 3,473,408 expected elements); the 103 archive records DataLoader worker 117359 being killed. Neither warning has been proven harmless.

Reproduce collection with `collect-sparse-run.py perf27-103` on 103, archive both Ray log directories, then run `summarize-perf27.py`. Evidence under the diagnostic directory: `run-sparse-perf27.sh`, `perf27-summary.json`, `perf27-metrics.txt`, `perf27-actor-env110.json`, `perf27-ray-source.json`, `external-code-perf27-{110,103}.json`, `perf27-occupancy-watch-{110,103}.jsonl`, `sparse-perf27.exit` and `perf27-ray-{110,103}.tgz`.


## Submission of the combined receiver changes

The submitted receiver files have identical Python ASTs to the V30 candidate files used by verify22 and perf27; formatting is the only difference. The diff retains validation before writes, int64 address fallback and automatic GC policy. It replaces advanced gathers with `index_select`, writes BF16 views through native `index_put_`, and builds tile schedules and metadata using NumPy arrays. No vLLM or vLLM-Ascend source is changed.

Validation includes the previously recorded combined double oracle, full-storage CPU-reference checks, int32 boundary tests and order checks. Ruff formatting/checks passed for both receiver files and the two portable BF16 regression checks. The measured 4.1518x ratio remains qualified as described above; submitting this implementation does not establish the 5x goal or isolate each change's performance contribution.

The portable `check_scatter_bf16_words.py` and `check_scatter_nan_rejection.py` were rerun on node 103 against combined opt-src and exited 0: all 65,282 non-NaN words preserved exact bits, and the 65,536-word payload containing NaNs was rejected with the complete backing storage unchanged. Output is saved as `v30-submission-bits.log`. These checks import the selected repository implementation and contain no diagnostic-directory or candidate-module dependency.

## Resident parameters with combined V30: verify23 interrupted

Verify23 used the submitted combined implementation, `param_offload=False`, two steps and both weight oracles. All 16 actual trainers on 110 loaded opt-src with both verification flags; TaskRunner was on 103. Both nodes passed source and external-library hash checks. Both were idle immediately before launch, but an external workload reappeared on 103 during initialization and was cleared with identity guards.

Docker recorded SIGTERM for the 110 container at **2026-12-15 07:26:02 +08:00**, SIGKILL ten seconds later, and stop/die events. The launching exec exited **137**. The container remained stopped, with `OOMKilled=false` when inspected; the stop initiator remains unknown. There were **zero export comparisons, receiver oracle batches or update timings**. The approximately 13.9–14.2 GB per-process memory snapshot during model loading does not establish that the full resident training configuration fits.

Both archives were preserved before cleanup, including copying logs from the stopped container: 110 **251,350 bytes/494 members**, 103 **66,105 bytes/66 members**. Evidence: `verify23-summary.json`, `verify23-exit-provenance.txt`, `verify23-container110-events.txt`, `verify23-actor-env110.json`, `verify23-ray-source.json`, `verify23-loading-npu110.txt` and `verify23-ray-{110,103}.tgz`. The resident sparse/full scripts passed a comparison of their common explicit overrides (`resident-pair-script-check.json`), but neither performance run has been launched. No resident-memory or performance conclusion follows from this interrupted verification.
