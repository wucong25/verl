import torch
from deepseek_top32.llm_export import export_hf_shards
from verl.workers.engine.spec import translate_flat_indices

def test_gate_up_and_strided_down():
    gate = torch.arange(24, dtype=torch.float32).reshape(6,4)
    up = gate + 100
    down = torch.arange(24, dtype=torch.float32).reshape(4,6)
    names = ["layers.0.ffn.experts.0.w1.weight", "layers.0.ffn.experts.0.w3.weight", "layers.0.ffn.experts.0.w2.weight"]
    full = dict(zip(names, [gate,up,down]))
    schema = {n: dict(shape=list(t.shape), dtype="F32") for n,t in full.items()}
    rebuilt = {n: torch.zeros_like(t).flatten() for n,t in full.items()}
    group = object()
    for rank in range(2):
        fused = torch.cat([gate.chunk(2,0)[rank], up.chunk(2,0)[rank]],0)
        local_down = down.chunk(2,1)[rank]
        records = list(export_hf_shards([
            ("decoder.layers.0.mlp.experts.linear_fc1.weight0", fused),
            ("decoder.layers.0.mlp.experts.linear_fc2.weight0", local_down)], schema,rank,2,group))
        for name,value,spec in records:
            idx=translate_flat_indices(torch.arange(value.numel()),spec.place)
            rebuilt[name][idx]=value.flatten()
            assert spec.contributes and spec.gather_group is group
    for name in full:
        assert torch.equal(rebuilt[name], full[name].flatten())

def test_replicated_checkpoint_dtype():
    name="layers.0.attn.compressor.wkv.weight"
    schema={name:dict(shape=[2,2],dtype="BF16")}
    value=torch.tensor([[1.0001,-0.0],[3.25,4.0]],dtype=torch.float32)
    for rank in range(2):
        [(key,local,spec)] = export_hf_shards(
            [("decoder.layers.0.self_attention.compressor.wkv.weight",value)],schema,rank,2,object())
        assert key==name and local.dtype==torch.bfloat16
        assert torch.equal(local.view(torch.uint8),value.bfloat16().view(torch.uint8))
        assert spec.contributes==(rank==0)

def test_reject_incomplete_fused():
    import pytest
    schema={f"layers.0.ffn.experts.0.{w}.weight":dict(shape=[4,2],dtype="F32") for w in ["w1","w3"]}
    with pytest.raises(ValueError,match="Unexported"):
        list(export_hf_shards([("decoder.layers.0.mlp.experts.linear_fc1.weight0",torch.zeros(5,2))],schema,0,2,None))
