"""Replay actual native TP AdamW output; never synthesizes sparse updates."""
import json
import time
from pathlib import Path
import torch
import torch.distributed as dist
from safetensors import safe_open
from deepseek_top32.llm_mapping import checkpoint_sources
from deepseek_top32.llm_export import export_hf_shards

ROOT=Path("/mnt/share/w0848261")
MODEL=Path("/mnt/share/deepseekv4_top32")
UPDATE=ROOT/"artifacts/real-update2"


class NativeCheckpointSource:
    def __init__(self, entries, rank):
        self.entries, self.rank = entries, rank
        self.world=8
        self.weights, self.snapshots = {}, {}
        self.diff_host_s=0.0
        self.schema=json.loads((ROOT/"artifacts/deepseek-hf-tensor-schema.json").read_text())
        state=json.loads((ROOT/"artifacts/mindspeed-llm-state-schema.json").read_text())
        index=json.loads((MODEL/"model.safetensors.index.json").read_text())["weight_map"]
        from contextlib import ExitStack
        self.axes={}
        with ExitStack() as stack:
            files={f:stack.enter_context(safe_open(str(MODEL/f),framework="pt",device="cpu")) for f in set(index.values())}
            for name in state:
                if name.endswith("_extra_state"):
                    continue
                pieces=[]
                for hf,axis in checkpoint_sources(name):
                    self.axes[hf]=axis
                    view=files[index[hf]].get_slice(hf)
                    shape=view.get_shape()
                    slices=[slice(None)]*len(shape)
                    if axis is not None:
                        assert shape[axis]%self.world==0
                        width=shape[axis]//self.world
                        slices[axis]=slice(rank*width,(rank+1)*width)
                    pieces.append(view[tuple(slices)])
                value=torch.cat(pieces,0) if len(pieces)>1 else pieces[0]
                if ".compressor." in name or ".kv_compressor." in name:
                    if name.endswith(("wkv.weight","wgate.weight")):
                        value=value.float()
                self.weights[name]=value.to(f"npu:{rank}")
        assert set(self.axes)=={e["name"] for e in entries}
        torch.npu.synchronize()

    def raw(self):
        yield from export_hf_shards(self.weights.items(),self.schema,self.rank,self.world,dist.group.WORLD)

    def prime_delta_snapshots(self):
        self.snapshots={name: local.cpu().flatten() for name,local,spec in self.raw() if local.is_floating_point()}

    def get_per_tensor_param(self, **kwargs):
        def generate():
            for name,local,spec in self.raw():
                axis=self.axes[name]
                if axis is None:
                    combined=local
                else:
                    # Same native TP exporter for full and sparse. Dense gather
                    # and the dim-1 layout conversion stay inside the timer.
                    flat=local.flatten()
                    merged=torch.empty(flat.numel()*self.world,dtype=flat.dtype,device=flat.device)
                    dist.all_gather_into_tensor(merged,flat)
                    combined=torch.cat([piece.view(local.shape) for piece in merged.chunk(self.world)],dim=axis)
                yield name,combined
        return generate(),None

    def get_per_tensor_param_delta_shard(self):
        from verl.workers.engine.utils import hf_delta_export,_hf_entry_identity
        def generate():
            raw=((name,local,spec) for name,local,spec in self.raw() if local.is_floating_point())
            exported=iter(hf_delta_export(raw,self.snapshots,_hf_entry_identity))
            while True:
                start=time.perf_counter()
                try:
                    record=next(exported)
                except StopIteration:
                    self.diff_host_s+=time.perf_counter()-start
                    break
                self.diff_host_s+=time.perf_counter()-start
                yield record
        return generate(),None

    def mutate(self, density, step):
        if step!=0:
            raise ValueError("Only one actual update exists; repeated zero-delta steps are forbidden")
        audit=json.loads((UPDATE/f"replicas-rank{self.rank}.json").read_text())
        if audit["mismatches"]:
            raise ValueError("Training replicas disagree; refuse benchmark")
        loaded=set()
        for path in sorted(UPDATE.glob(f"rank{self.rank}-part*.safetensors")):
            with safe_open(str(path),framework="pt",device="cpu") as reader:
                for name in reader.keys():
                    if name in loaded:
                        raise ValueError(f"Duplicate updated parameter: {name}")
                    self.weights[name].copy_(reader.get_tensor(name))
                    loaded.add(name)
        report=json.loads((UPDATE/f"rank{self.rank}.json").read_text())
        assert loaded=={r["name"] for r in report["records"]}
        torch.npu.synchronize()
