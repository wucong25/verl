"""Native TP8-to-TP4 resharding replay of one actual GSM8K AdamW update.

Training and rollout use disjoint NPU sets. The timer includes HF export,
differencing (sparse only), native TP gather, HCCL transfer, receiver loading,
and NPU completion. Checkpoint loading, optimizer execution, update-file replay,
and exact model hashing are outside the timer. This is not a PPO/Ray lifecycle
benchmark. The full baseline uses HCCLCheckpointEngine directly in vLLM workers.
No synthetic sparse updates are generated; one saved update is consumed once.
"""
import argparse
import json
import multiprocessing as mp
import os
import socket
import struct
import time
from pathlib import Path

ROOT = Path('/mnt/share/w0848261')
MODEL = Path('/mnt/share/deepseekv4_top32')


def manifest(world):
    entries = []
    for path in sorted(MODEL.glob('*.safetensors')):
        with path.open('rb') as f:
            header = json.loads(f.read(struct.unpack('<Q', f.read(8))[0]))
        for name, info in header.items():
            if name == '__metadata__' or name.startswith('mtp.'):
                continue
            size = info['data_offsets'][1] - info['data_offsets'][0]
            entries.append(dict(name=name, file=path.name, shape=info['shape'], dtype=info['dtype'], size=size))
    loads = [0] * world
    for entry in sorted(entries, key=lambda x: (-x['size'], x['name'])):
        owner = min(range(world), key=loads.__getitem__)
        entry['owner'] = owner
        loads[owner] += entry['size']
    return sorted(entries, key=lambda x: x['name'])


class PipeClient:
    total_workers = 4

    def __init__(self, pipe):
        self.pipe = pipe

    def __getattr__(self, name):
        def call(*args):
            self.pipe.send((name, args))
            ok, value = self.pipe.recv()
            if not ok:
                raise RuntimeError(value)
            return value
        return call


from native_update_installed_source import NativeInstalledCheckpointSource as CheckpointSource


def source_worker(rank, world, port, pipe, entries, densities, repeats, bucket_mb, batch_gather, verify_seed=False):
    os.environ['ASCEND_RT_VISIBLE_DEVICES'] = ','.join(map(str, range(world)))
    import asyncio
    from concurrent.futures import ThreadPoolExecutor
    from datetime import timedelta
    import torch
    import torch.distributed as dist
    import torch_npu  # noqa: F401
    from verl.checkpoint_engine.hccl_checkpoint_engine import HCCLCheckpointEngine
    from verl.checkpoint_engine.vllm_weight_transfer import VLLMWeightTransferCheckpointEngine

    torch.npu.set_device(rank)
    dist.init_process_group('hccl', init_method=f'tcp://127.0.0.1:{port}', rank=rank,
                            world_size=world, timeout=timedelta(minutes=30))
    # Training workers import their engine during initialization, before sync.
    import verl.workers.engine.utils  # noqa: F401

    import verl.checkpoint_engine.delta_sync.gather_queue as gather_module
    host_stages = {'gather_call_s': 0.0, 'gather_calls': 0, 'queue_flush_s': 0.0}
    original_gather = gather_module.gather_slot_entries_to_rank0
    original_flush = gather_module._GatherQueue._flush
    def timed_gather(*args, **kwargs):
        start = time.perf_counter()
        try:
            return original_gather(*args, **kwargs)
        finally:
            host_stages['gather_call_s'] += time.perf_counter() - start
            host_stages['gather_calls'] += 1
    def timed_flush(*args, **kwargs):
        start = time.perf_counter()
        try:
            return original_flush(*args, **kwargs)
        finally:
            host_stages['queue_flush_s'] += time.perf_counter() - start
    gather_module.gather_slot_entries_to_rank0 = timed_gather
    gather_module._GatherQueue._flush = timed_flush
    source = CheckpointSource(entries, rank)
    client = PipeClient(pipe)
    if verify_seed:
        source.mutate(0.001, 73)
    sparse = VLLMWeightTransferCheckpointEngine(bucket_mb << 20, is_master=rank == 0, skip_seed=not verify_seed, batch_gather=batch_gather, snapshot_device="device", max_inflight_chunks=8)
    sparse._client = client
    asyncio.run(sparse.send_weights(source))
    transfer_time = [0.0]
    original_send = sparse._trainer_engine.send_weight_chunk

    def timed_send(patches):
        start = time.perf_counter()
        try:
            return original_send(patches)
        finally:
            transfer_time[0] += time.perf_counter() - start

    sparse._trainer_engine.send_weight_chunk = timed_send
    dist.barrier()
    full = HCCLCheckpointEngine(bucket_mb << 20, is_master=rank == 0)
    metadata = full.prepare()
    if rank == 0:
        with ThreadPoolExecutor(1) as pool:
            pending = pool.submit(client.full_init, metadata, bucket_mb)
            full.init_process_group(0, 5, metadata)
            pending.result()
        client.ready({'source_ranks': world, 'rollout_tp': 4, 'checkpoint_tensors': len(entries),
                      'checkpoint_bytes': sum(e['size'] for e in entries), 'snapshot': 'installed_device_full_copy', 'snapshot_bytes_on_source_rank0': sum(v.numel() * v.element_size() for v in source.snapshots.values()), 'source_rank0_peak_npu_bytes_at_ready': torch.npu.max_memory_allocated(), 'source_layout': 'native TP8 shards; real GSM8K AdamW update replay; rollout TP4'})
    else:
        full.init_process_group(-1, 5, None)

    if verify_seed:
        seed_hash = client.digest() if rank == 0 else None
        dist.barrier()
        if rank == 0:
            with ThreadPoolExecutor(1) as pool:
                pending = pool.submit(client.full_receive)
                weights, _ = source.get_per_tensor_param()
                asyncio.run(full.send_weights(weights))
                pending.result()
        else:
            weights, _ = source.get_per_tensor_param()
            asyncio.run(full.send_weights(weights))
        torch.npu.synchronize()
        dist.barrier()
        if rank == 0:
            full_hash = client.digest()
            if seed_hash != full_hash:
                raise AssertionError(f'Initial seed/full hash mismatch: {seed_hash} != {full_hash}')
            client.record({'phase': 'initial_seed_correctness', 'bitwise_equal': True,
                           'hashes': full_hash, 'controlled_mutation_density': 0.001,
                           'timed': False})
        dist.barrier()

    for step, density in enumerate(d for d in densities for _ in range(repeats)):
        source.mutate(density, step)
        source.diff_host_s = 0.0
        transfer_time[0] = 0.0
        for key in host_stages:
            host_stages[key] = 0
        dist.barrier()
        start = time.perf_counter()
        metrics = asyncio.run(sparse.send_weights(source))
        torch.npu.synchronize()
        sparse_s = time.perf_counter() - start
        dist.barrier()
        timings = torch.tensor([sparse_s, source.diff_host_s], device=f'npu:{rank}', dtype=torch.float32)
        dist.all_reduce(timings, op=dist.ReduceOp.MAX)
        if rank == 0:
            print('SPARSE_STAGE', json.dumps({'step': step, 'density': density, 'seconds': timings[0].item(), 'diff_host_s': timings[1].item(), 'enqueue_backpressure_host_s': transfer_time[0], 'metrics': metrics}), flush=True)
            sparse_hash = client.digest()
        dist.barrier()

        start = time.perf_counter()
        if rank == 0:
            with ThreadPoolExecutor(1) as pool:
                pending = pool.submit(client.full_receive)
                weights, _ = source.get_per_tensor_param()
                asyncio.run(full.send_weights(weights))
                receiver_timings = pending.result()
        else:
            weights, _ = source.get_per_tensor_param()
            asyncio.run(full.send_weights(weights))
        torch.npu.synchronize()
        full_s = time.perf_counter() - start
        elapsed = torch.tensor(full_s, device=f'npu:{rank}', dtype=torch.float32)
        dist.all_reduce(elapsed, op=dist.ReduceOp.MAX)
        if rank == 0:
            print('FULL_STAGE', json.dumps({'step': step, 'seconds': elapsed.item(), 'receivers': receiver_timings}), flush=True)
            full_hash = client.digest()
            if sparse_hash != full_hash:
                raise AssertionError(f'Sparse/full model hash mismatch: {sparse_hash} != {full_hash}')
            client.record({'step': step, 'update_source': 'artifacts/real-update2', 'sparse_s': timings[0].item(),
                           'diff_export_host_s': timings[1].item(), 'enqueue_backpressure_host_s': transfer_time[0], 'full_s': elapsed.item(), 'source_rank0_peak_npu_bytes': torch.npu.max_memory_allocated(),
                           'speedup': elapsed.item() / timings[0].item(), 'sparse_metrics': metrics,
                           'source_rank0_host_stages_nested_no_extra_sync': dict(host_stages),
                           'full_receiver_timings': receiver_timings, 'hashes': full_hash, 'bitwise_equal': True})
        dist.barrier()
    if rank == 0:
        sparse._shutdown_trainer_engine()
        client.done()
    dist.destroy_process_group()


def receiver_full_init(worker, metadata, bucket_mb):
    from verl.checkpoint_engine.hccl_checkpoint_engine import MasterMetadata
    if isinstance(metadata, dict):
        metadata = MasterMetadata(**metadata)
    from verl.checkpoint_engine.hccl_checkpoint_engine import HCCLCheckpointEngine
    from vllm.distributed.parallel_state import get_tensor_model_parallel_rank
    worker._bench_full = HCCLCheckpointEngine(bucket_mb << 20)
    worker._bench_full.prepare()
    worker._bench_full.init_process_group(get_tensor_model_parallel_rank() + 1, 5, metadata)


def receiver_full_receive(worker):
    import asyncio
    import torch
    from verl.checkpoint_engine.sparse_hccl_engine import checkpoint_loader_views
    model = worker.model_runner.get_model()
    from concurrent.futures import ThreadPoolExecutor
    loop = asyncio.new_event_loop()
    # HCCL broadcasts execute in this pool; each thread needs the worker NPU.
    loop.set_default_executor(ThreadPoolExecutor(
        max_workers=1, initializer=torch.npu.set_device,
        initargs=(torch.npu.current_device(),)))
    weights = worker._bench_full.receive_weights()
    wait_s = 0.0

    def generate():
        nonlocal wait_s
        while True:
            start = time.perf_counter()
            try:
                item = loop.run_until_complete(anext(weights))
            except StopAsyncIteration:
                break
            wait_s += time.perf_counter() - start
            yield item
    start = time.perf_counter()
    try:
        with torch.no_grad(), checkpoint_loader_views(model):
            model.load_weights(generate())
        torch.npu.synchronize()
    finally:
        loop.run_until_complete(weights.aclose())
        loop.run_until_complete(loop.shutdown_default_executor())
        loop.close()
    return {'receive_apply_s': time.perf_counter() - start, 'receive_wait_host_s': wait_s}


def receiver_digest(worker):
    import hashlib
    import torch
    digest = hashlib.sha256()
    for name, weight in sorted(worker.model_runner.get_model().named_parameters()):
        digest.update(name.encode())
        # Bound host staging while hashing every parameter byte, including zeros.
        flat = weight.detach().contiguous().view(torch.uint8).flatten()
        for start in range(0, flat.numel(), 64 << 20):
            digest.update(flat[start:start + (64 << 20)].cpu().numpy().tobytes())
    return digest.hexdigest()


def receiver_profile_apply(worker):
    import time
    import torch
    import verl.checkpoint_engine.sparse_hccl_engine as transport
    from vllm.distributed.parallel_state import get_tensor_model_parallel_rank
    model = worker.model_runner.get_model()
    rank = get_tensor_model_parallel_rank()
    def timed(function, stage):
        def wrapped(*args, **kwargs):
            torch.npu.synchronize()
            start = time.perf_counter()
            result = function(*args, **kwargs)
            torch.npu.synchronize()
            patches = args[-1]
            print('APPLY_PROFILE', {'rank': rank, 'stage': stage, 'seconds': time.perf_counter()-start,
                  'patches': len(patches), 'elements': sum(p.values.numel() for p in patches),
                  'remaining': len(result) if isinstance(result, list) else None}, flush=True)
            return result
        return wrapped
    import deepseek_top32.sparse as expert_sparse
    original_kernel = expert_sparse._expert_patch

    class ProfileKernel:
        def __getitem__(self, grid):
            launch = original_kernel[grid]
            def run(*args, **kwargs):
                torch.npu.synchronize()
                start = time.perf_counter()
                result = launch(*args, **kwargs)
                torch.npu.synchronize()
                print('KERNEL_PROFILE', {'rank': rank, 'apply': kwargs['APPLY'],
                      'seconds': time.perf_counter()-start, 'tasks': grid[0]}, flush=True)
                return result
            return run

    expert_sparse._expert_patch = ProfileKernel()
    model.apply_sparse_checkpoint_patches = timed(model.apply_sparse_checkpoint_patches, 'expert')
    import vllm.model_executor.model_loader.checkpoint_weight_patch as generic
    original_chunk = generic._load_weight_chunk
    chunk_stats = [0.0, 0]
    def profile_chunk(*args, **kwargs):
        torch.npu.synchronize()
        start = time.perf_counter()
        result = original_chunk(*args, **kwargs)
        torch.npu.synchronize()
        chunk_stats[0] += time.perf_counter() - start
        chunk_stats[1] += 1
        return result
    generic._load_weight_chunk = profile_chunk
    original_generic = transport.load_checkpoint_weight_patches
    def profile_generic(*args, **kwargs):
        chunk_stats[:] = [0.0, 0]
        # CPU operator timings identify launch overhead; chunk syncs separate
        # native model loading from validation and checkpoint staging.
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as prof:
            result = original_generic(*args, **kwargs)
            torch.npu.synchronize()
        if rank == 0:
            print('GENERIC_CHUNKS', chunk_stats, flush=True)
            print(prof.key_averages().table(sort_by='self_cpu_time_total', row_limit=16), flush=True)
        return result
    transport.load_checkpoint_weight_patches = timed(profile_generic, 'generic')


def receiver_loader_chunk(worker, chunk_mb):
    from functools import partial
    import verl.checkpoint_engine.sparse_hccl_engine as transport
    transport.load_checkpoint_weight_patches = partial(
        transport.load_checkpoint_weight_patches, max_chunk_bytes=chunk_mb << 20)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--densities', default='0')
    p.add_argument('--repeats', type=int, default=1)
    p.add_argument('--bucket-mb', type=int, default=256)
    p.add_argument('--batch-gather', type=int, default=32)
    p.add_argument('--loader-chunk-mb', type=int, default=512)
    p.add_argument('--output', default=str(ROOT / 'artifacts/sync-results.json'))
    p.add_argument('--profile-apply', action='store_true')
    p.add_argument('--verify-seed', action='store_true')
    args = p.parse_args()
    assert args.repeats == 1 and args.densities == '0' and not args.verify_seed, 'One actual optimizer update only'
    os.environ['ASCEND_RT_VISIBLE_DEVICES'] = '8,9,10,11'
    os.environ['VLLM_USE_V2_MODEL_RUNNER'] = '1'
    from vllm import LLM, SamplingParams
    llm = LLM(model=str(MODEL), hf_overrides={'architectures': ['DeepseekV4Top32ForCausalLM']},
              tensor_parallel_size=4, dtype='bfloat16', max_model_len=512, max_num_seqs=2,
              max_num_batched_tokens=512, enforce_eager=True, gpu_memory_utilization=0.85,
              additional_config={'weight_nz_mode': 0, 'enable_fused_mc2': False},
              weight_transfer_config={'backend': 'sparse_hccl'},
              worker_extension_cls='verl.utils.vllm_sparse_hccl.SparseHCCLWorkerExtension')
    llm.collective_rpc(receiver_loader_chunk, args=(args.loader_chunk_mb,))
    if args.profile_apply:
        llm.collective_rpc(receiver_profile_apply)
    smoke = llm.generate(['What is 2 + 3?'], SamplingParams(temperature=0, max_tokens=8, ignore_eos=True))
    results = {'scope': 'native TP8 to TP4 complete export-transfer-apply replay of one real GSM8K AdamW update; optimizer outside timer; no PPO or Ray lifecycle; full receiver no IPC hop',
               'initial_tokens': smoke[0].outputs[0].token_ids, 'runs': []}
    context = mp.get_context('spawn')
    parent, child = context.Pipe()
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0))
        port = sock.getsockname()[1]
    entries = manifest(8)
    procs = [context.Process(target=source_worker, args=(rank, 8, port, child if rank == 0 else None,
              entries, [float(d) for d in args.densities.split(',')], args.repeats, args.bucket_mb, args.batch_gather, args.verify_seed)) for rank in range(8)]
    try:
        for proc in procs:
            proc.start()
        finished = False
        while not finished:
            if not parent.poll(5):
                bad = [(i, proc.exitcode) for i, proc in enumerate(procs) if proc.exitcode not in (None, 0)]
                if bad:
                    raise RuntimeError(f'Source ranks failed: {bad}')
                continue
            method, argv = parent.recv()
            try:
                if method == 'init_weight_transfer_engine':
                    value = llm.init_weight_transfer_engine({'init_info': argv[0]})
                elif method == 'update_weights':
                    value = llm.update_weights({'update_info': argv[0]})
                elif method == 'shutdown_weight_transfer_engine':
                    value = llm.collective_rpc('verl_shutdown_weight_transfer_engine')
                elif method == 'full_init':
                    value = llm.collective_rpc(receiver_full_init, args=argv)
                elif method == 'full_receive':
                    value = llm.collective_rpc(receiver_full_receive)
                elif method == 'digest':
                    value = llm.collective_rpc(receiver_digest)
                elif method in ('ready', 'record'):
                    if method == 'ready':
                        results['topology'] = argv[0]
                        results['configuration'] = {'batch_gather': args.batch_gather, 'bucket_mb': args.bucket_mb, 'profile_apply': args.profile_apply, 'source_export': 'hf_delta_export', 'loader_chunk_mb': args.loader_chunk_mb}
                    else:
                        results['runs'].append(argv[0])
                    Path(args.output).write_text(json.dumps(results, indent=2))
                    print(method.upper(), json.dumps(argv[0]), flush=True)
                    value = None
                elif method == 'done':
                    finished, value = True, None
                else:
                    value = getattr(llm, method)(*argv)
                parent.send((True, value))
            except Exception as exc:
                parent.send((False, repr(exc)))
                raise
        for proc in procs:
            proc.join(30)
            if proc.exitcode != 0:
                raise RuntimeError(f'Source exit {proc.exitcode}')
    finally:
        for proc in procs:
            if proc.is_alive():
                proc.terminate()
                proc.join(15)
                if proc.is_alive():
                    proc.kill()
                    proc.join(15)
        llm.llm_engine.engine_core.shutdown()


if __name__ == '__main__':
    main()
