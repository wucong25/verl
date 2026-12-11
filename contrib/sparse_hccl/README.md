# Sparse HCCL migration snapshot

See the [Chinese migration and performance report](REPORT.zh-CN.md) for measured
results, bottleneck analysis, correctness checks and acceptance limitations.

This branch ports sparse weight synchronization to verl v0.9.0
(`483b8a009ba3a97563edee3a19887e4862b8094a`). The implementation lives in
`verl/checkpoint_engine/` and integrates with the existing rollout worker.
It registers the `vllm_sparse_hccl` checkpoint engine and vLLM plugin from verl.
Neither vLLM nor vllm_ascend source files are modified.

When `actor_rollout_ref.rollout.checkpoint_engine.backend=vllm_sparse_hccl`,
the server selects a worker extension module that registers `sparse_hccl` in
each worker before construction. This explicit path does not require plugin
entry-point installation or a `VLLM_PLUGINS` allowlist change. All nodes must
still import this branch's source; restart the job's workers after updating.
The verl backend name is `vllm_sparse_hccl`; the vLLM backend is `sparse_hccl`.
General-plugin registration remains available and is idempotent with this path.

## Code and dependencies

- Core: batched bitwise delta detection, dtype-preserving gather, bounded HCCL
  transmission, native checkpoint-loader validation and sparse NPU writeback.
- `model_adaptation/`: independent DeepSeek V4 top32 model, export and training
  adapters. These are not required by the generic transport.
- `benchmarks/`: recorded real-update replay and correctness tests.
- Original measurements, exit statuses, test logs, schemas and update metadata
  remain on the test host at `/mnt/share/w0848261/artifacts/`; generated artifacts
  are excluded from Git. Report references to these files are host paths.

The tested environment pins vllm_ascend v0.30.0 to
`c09d3e20b9c45c80b34ae3781440d90904a44023` and vLLM to
`ced6857afa0ea7b2e3f0846a62e1394e90f156077`, with torch 2.10.0,
torch-npu 2.10.0.post7 and CANN 9.2.1. The fast loader uses private vLLM 0.30.0
interfaces; compatibility with other versions is not established.
The training reference dependency and its isolated compatibility patch are
documented in `model_adaptation/README.md`.

## Validation status

The installed implementation passed 29 CPU tests and the diff, generic loader
and four-rank expert NPU correctness tests. The recorded commands are in
`benchmarks/five_x/run_installed5x_validation.sh`; their logs and exit statuses
remain on the test host. Core formatting and lint checks passed.

The first installed end-to-end run (`reshard-real-installed5x-1.json`) measured
19.7652 s sparse versus 32.8477 s full HCCL, **1.6619x**, with all four rollout
parameter hashes matching bitwise. This first run after source changes may
include cold compilation; cache timestamps alone cannot quantify that cost.
The prior candidate's 5.4358x result does not establish a 5x result for the
installed implementation. **The 5x objective is not yet accepted.**

The completed second installed run measured 6.3642 s sparse versus 31.8995 s
full HCCL, **5.0124x**, with all four hashes matching. This is one warm-cache
result above the target, not evidence of stable or cold-start 5x performance.

Measurements replay a saved real GSM8K AdamW update using
`/mnt/share/deepseekv4_top32`: TP8 training shards on devices 0-7 to TP4 rollout
on devices 8-11. The timer includes export, diff, gather, send, apply and device
completion. Initial loading, snapshot priming, optimizer execution, update-file
loading and final hash checks are outside the timer. Sparse runs precede full
runs; order is not randomized. This measures complete resharding replay, not
full PPO training throughput or a live Ray/MindSpeedEngine training lifecycle.

The actual update changes 5,477,213,689 elements (~9.31%), sends 31,402.27 MiB
in 62 chunks, and uses a persistent device snapshot (~15.06 GiB on source rank
0). The first installed run peaks at ~39.50 GiB allocated on source rank 0.
Compiler caches are not cleared. Quantization, PP, EPLB, NZ and fused MC2 are
outside the validated model configuration. Failed and slow historical results
are retained; missing exit statuses must not be interpreted as successful runs.

## Reproduction layout

Scripts preserve the measured absolute paths. On the recorded machine the
checkout is `/mnt/share/w0848261/verl`; the contents of this directory map to
`/mnt/share/w0848261/` (model_adaptation, benchmarks, artifacts and env.sh).
Review destination files before copying; do not overwrite existing evidence.
The uv-managed `.venv`, pinned framework checkouts, original model weights and
`artifacts/real-update2/*.safetensors` are external inputs, not Git files.
The saved update JSON records, schemas and tensor shards remain on the host.
Use `uv pip install -e model_adaptation` in the recorded environment to register
the independent model plugin if not already installed.

Source `env.sh` before running: it sources both CANN and ATB setup scripts and
activates the existing environment. For a fresh replay, choose a new output
filename and ensure devices 0-11 are available:

```bash
cd /mnt/share/w0848261
source env.sh
export OMP_NUM_THREADS=1 VLLM_ALLOW_INSECURE_SERIALIZATION=1
python benchmarks/reshard_real_installed5x.py \
  --densities 0 --repeats 1 --batch-gather 256 --bucket-mb 512 \
  --output artifacts/reshard-real-new-run.json
```

The density argument is a compatibility placeholder; the harness enforces a
single actual saved update and does not synthesize the requested sparsity.
The validation runner refuses existing logs; use new labels for another suite.
NPU unit tests use devices 12-15. Re-generating the real update requires the
separate training adapter and reference dependency; do not run its recorded
script over the existing `real-update2` evidence.

AI assistance was used to implement and validate this migration. This is a
development branch snapshot, not an upstream PR or a claim of human review.
