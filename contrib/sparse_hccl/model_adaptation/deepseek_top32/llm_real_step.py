"""Single real AdamW step diagnostic, isolated from transport timing.

CPU FP32 master parameters and moments; streaming is equivalent to one AdamW
step because there is no cross-parameter clipping. States are discarded after
this diagnostic's single step, so this is not a resumable training optimizer.
"""
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import torch
import torch.distributed as dist
from safetensors.torch import save_file
from .llm_mapping import checkpoint_sources


def real_step(model, config, rank):
    from megatron.core.distributed.finalize_model_grads import _allreduce_non_tensor_model_parallel_grads
    from .llm_gradients import mark_sequence_parallel_parameters
    annotated = mark_sequence_parallel_parameters(model, config)
    print("SP_ANNOTATIONS", rank, len(annotated), flush=True)
    model.ddp_config = SimpleNamespace(use_megatron_fsdp=False)
    _allreduce_non_tensor_model_parallel_grads([model], config)
    root = Path("artifacts/real-update2")
    root.mkdir(exist_ok=True)
    # Checkpoint dtype comes from the actual safetensors metadata, not runtime
    # compressor storage (which is promoted to FP32 for training).
    from safetensors import safe_open
    hfroot = Path("/mnt/share/deepseekv4_top32")
    index = json.loads((hfroot / "model.safetensors.index.json").read_text())["weight_map"]
    dtypes = {}
    for filename in set(index.values()):
        with safe_open(str(hfroot / filename), framework="pt", device="cpu") as f:
            for name in f.keys():
                dtypes[name] = f.get_slice(name).get_dtype()
    dtype_map = {"BF16": torch.bfloat16, "F32": torch.float32, "F16": torch.float16, "I64": torch.int64, "I32": torch.int32}
    records, replicas, shards = [], {}, {}
    shard_bytes = 0
    shard_id = 0
    hyper = dict(lr=1e-6, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01, foreach=False)
    def flush():
        nonlocal shard_id, shard_bytes, shards
        if shards:
            save_file(shards, str(root / f"rank{rank}-part{shard_id:03d}.safetensors"))
            shard_id += 1
            shards = {}
            shard_bytes = 0
    for i, (name, p) in enumerate(model.named_parameters()):
        mapping = checkpoint_sources(name)
        dtype = dtype_map[dtypes[mapping[0][0]]]
        old = p.detach().cpu().to(dtype).contiguous()
        if p.grad is not None:
            master = torch.nn.Parameter(p.detach().cpu().float())
            master.grad = p.grad.detach().cpu().float()
            opt = torch.optim.AdamW([master], **hyper)
            opt.step()
            p.data.copy_(master.detach().to(device=p.device, dtype=p.dtype))
            del opt, master
        new = p.detach().cpu().to(dtype).contiguous()
        changed = (old.view(torch.uint8).reshape(-1, old.element_size()) != new.view(torch.uint8).reshape(-1, new.element_size())).any(dim=1).sum().item()
        records.append(dict(name=name, elements=p.numel(), changed=changed, dtype=str(dtype), has_grad=p.grad is not None))
        if all(dim is None for _, dim in mapping):
            replicas[name] = hashlib.sha256(new.view(torch.uint8).numpy().tobytes()).hexdigest()
        shards[name] = new
        shard_bytes += new.numel() * new.element_size()
        if shard_bytes >= 512 * 1024**2:
            flush()
        p.grad = None
        if i % 256 == 0:
            print("REAL_ADAMW_PROGRESS", rank, i, name, flush=True)
    flush()
    total = sum(r["elements"] for r in records)
    changed = sum(r["changed"] for r in records)
    report = dict(scope="single real GSM8K AdamW update; no PPO, no resharding timing",
                  hyperparameters=hyper, gradient_clipping=None, optimizer_state_persisted=False,
                  router_bias_update=False, records=records, changed=changed, elements=total, density=changed/total)
    (root / f"rank{rank}.json").write_text(json.dumps(report, indent=2))
    peers = [None] * dist.get_world_size()
    dist.all_gather_object(peers, replicas)
    mismatches = [name for name in replicas if len({peer[name] for peer in peers}) != 1]
    (root / f"replicas-rank{rank}.json").write_text(json.dumps(dict(checked=len(replicas), mismatches=mismatches), indent=2))
    print("REAL_ADAMW_DONE", rank, changed, total, "density", changed/total, "replica_mismatches", len(mismatches), flush=True)
    assert not mismatches, mismatches[:20]
