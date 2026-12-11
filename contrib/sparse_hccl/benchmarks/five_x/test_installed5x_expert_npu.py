import os
os.environ['ASCEND_RT_VISIBLE_DEVICES'] = '12,13,14,15'
import torch
import torch_npu
from types import SimpleNamespace as NS
from unittest.mock import patch
import sys
sys.path.insert(0, str(__import__('pathlib').Path(__file__).parent))
import importlib.util
spec=importlib.util.spec_from_file_location('dense_bitput','/mnt/share/w0848261/model_adaptation/deepseek_top32/sparse.py')
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
def apply_expert_patches(model, patches):
    return module.apply_expert_patches(model, patches, validation_group=dist.group.WORLD)
from vllm.model_executor.model_loader.checkpoint_weight_patch import CheckpointWeightPatch

import torch.distributed as dist
rank = int(os.environ['LOCAL_RANK'])
torch.npu.set_device(rank)
dist.init_process_group('hccl')
H, I, E, TP = 256, 256, 5, 4
for rank in [rank]:
    layer = NS(w13_weight=torch.randn(E,H,2*I//TP,device='npu',dtype=torch.bfloat16),
               w2_weight=torch.randn(E,I//TP,H,device='npu',dtype=torch.bfloat16),
               moe_config=NS(moe_parallel_config=NS(tp_size=TP,ep_size=1)))
    model = NS(model=NS(layers=[NS(mlp=NS(experts=NS(routed_experts=layer)))]))
    expected13,expected2 = layer.w13_weight.cpu().clone(),layer.w2_weight.cpu().clone()
    patches=[]
    for expert in [1, 3]:
        for proj in ['w1','w2','w3']:
            shape=(H,I) if proj=='w2' else (I,H)
            idx=torch.unique(torch.cat([torch.arange(0,H*I,7),torch.tensor([H*I-1])])).to('npu',dtype=torch.int32)
            if proj == 'w2':
                order=torch.argsort((idx % I) // (I//8),stable=True)
                idx=idx[order].contiguous()
            vals=torch.arange(idx.numel(),device='npu').to(torch.bfloat16)
            patches.append(CheckpointWeightPatch(name=f'layers.0.ffn.experts.{expert}.{proj}.weight',shape=shape,dtype=torch.bfloat16,values=vals,indices=idx))
            for i,v in zip(idx.cpu().tolist(),vals.cpu().tolist()):
                row,col=divmod(i,shape[1])
                if proj=='w2' and rank*I//TP<=col<(rank+1)*I//TP:
                    expected2[expert,col-rank*I//TP,row]=v
                elif proj!='w2' and rank*I//TP<=row<(rank+1)*I//TP:
                    expected13[expert,col,row-rank*I//TP+(I//TP if proj=='w3' else 0)]=v
    pointers=(layer.w13_weight.data_ptr(),layer.w2_weight.data_ptr())
    with patch('vllm.distributed.parallel_state.get_tensor_model_parallel_rank',return_value=rank), patch('vllm.distributed.parallel_state.get_tensor_model_parallel_world_size',return_value=TP):
        remaining=apply_expert_patches(model,patches)
    torch.npu.synchronize()
    assert not remaining
    assert torch.equal(expected13,layer.w13_weight.cpu()),rank
    assert torch.equal(expected2,layer.w2_weight.cpu()),rank
    assert pointers==(layer.w13_weight.data_ptr(),layer.w2_weight.data_ptr())
    print('PASS rank',rank,flush=True)
print('PASS expert sparse TP mapping and storage identity',flush=True)
with patch('vllm.distributed.parallel_state.get_tensor_model_parallel_rank',return_value=rank), patch('vllm.distributed.parallel_state.get_tensor_model_parallel_world_size',return_value=TP):
    p = patches[0]
    before13, before2 = layer.w13_weight.clone(), layer.w2_weight.clone()
    for indices in [torch.tensor([7,0], device='npu',dtype=torch.int32),torch.tensor([0,0],device='npu',dtype=torch.int32)]:
        unordered = p._replace(indices=indices,values=p.values[:2])
        fallback = apply_expert_patches(model,[unordered])
        assert len(fallback)==1 and fallback[0] is unordered
    for indices,values in [(torch.tensor([-1],device='npu',dtype=torch.int32),p.values[:1]),
                           (torch.tensor([H*I],device='npu',dtype=torch.int32),p.values[:1]),
                           (p.indices[:1],torch.tensor([float('nan')],device='npu',dtype=torch.bfloat16))]:
        try:
            apply_expert_patches(model,[p._replace(indices=indices,values=values)])
        except ValueError:
            pass
        else:
            raise AssertionError('Malformed patch was accepted')
    assert torch.equal(before13,layer.w13_weight)
    assert torch.equal(before2,layer.w2_weight)
print('PASS invalid input rejection, unsorted/duplicate fallback, no partial writes',flush=True)

with patch('vllm.distributed.parallel_state.get_tensor_model_parallel_rank',return_value=rank), patch('vllm.distributed.parallel_state.get_tensor_model_parallel_world_size',return_value=TP):
    p = patches[0]
    cross = p.indices.clone()
    cross[4096] = cross[4095]
    bad = p._replace(indices=cross)
    result = apply_expert_patches(model, [bad])
    assert len(result) == 1 and result[0] is bad
    vals = p.values.clone()
    vals[-1] = float('nan')
    try:
        apply_expert_patches(model, [p._replace(values=vals)])
    except ValueError:
        pass
    else:
        raise AssertionError('Last tile NaN accepted')
    assert not apply_expert_patches(model, [p._replace(indices=p.indices[:0], values=p.values[:0])])
    assert torch.equal(before13, layer.w13_weight)
    assert torch.equal(before2, layer.w2_weight)
print('PASS cross-tile duplicate, last-tile NaN, empty patch', flush=True)

with patch('vllm.distributed.parallel_state.get_tensor_model_parallel_rank',return_value=rank), patch('vllm.distributed.parallel_state.get_tensor_model_parallel_world_size',return_value=TP):
    p = patches[0]
    alias = p._replace(name='model.' + p.name)
    fallback = apply_expert_patches(model, [p, alias])
    assert len(fallback) == 2 and fallback[0] is p and fallback[1] is alias
print('PASS canonical checkpoint-name alias fallback', flush=True)

dist.barrier()
dist.destroy_process_group()
