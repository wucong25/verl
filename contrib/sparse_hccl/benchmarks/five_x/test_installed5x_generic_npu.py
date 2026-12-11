import os
os.environ['ASCEND_RT_VISIBLE_DEVICES']='12'
import importlib.util,sys
from pathlib import Path
import torch,torch_npu
spec=importlib.util.spec_from_file_location('candidate','/mnt/share/w0848261/verl/verl/checkpoint_engine/npu_checkpoint_patch.py')
candidate=importlib.util.module_from_spec(spec);spec.loader.exec_module(candidate)
import vllm.model_executor.model_loader.checkpoint_weight_patch as native
native.load_checkpoint_weight_patches=candidate.load_checkpoint_weight_patches
# The native suite exercises validation, duplicate handling, batching and loader semantics.
import pytest
result=pytest.main(['/mnt/share/w0848261/benchmarks/five_x/test_upstream_checkpoint_weight_patch.py','-q'])
if result:sys.exit(result)
torch.npu.set_device(0)
class Model(torch.nn.Module):
 def __init__(self,dtype):
  super().__init__();self.weight=torch.nn.Parameter(torch.ones(8193,device='npu',dtype=dtype))
 def load_weights(self,weights):
  names=[]
  for name,value in weights:self.weight.data.copy_(value);names.append(name)
  return names
for dtype in (torch.bfloat16,torch.float16,torch.float32):
 model=Model(dtype);bits=torch.int16 if dtype!=torch.float32 else torch.int32
 indices=torch.tensor([0,2,17,4095,8192],device='npu',dtype=torch.int32)
 values=torch.tensor([0.,-0.,1.,-2.,float('inf')],device='npu',dtype=dtype)
 expected=model.weight.detach().cpu().clone();expected[indices.cpu().long()]=values.cpu()
 patch=candidate.CheckpointWeightPatch('weight',(8193,),dtype,values,indices)
 candidate.load_checkpoint_weight_patches(model,[patch],validate_unique_indices=False)
 assert torch.equal(model.weight.detach().cpu().view(bits),expected.view(bits))
print('PASS NPU integer-bit sparse generic staging including signed zero and infinity',flush=True)

for dtype in (torch.bfloat16,torch.float16,torch.float32):
 for index_dtype in (torch.int32, torch.int64):
  for invalid in ('negative','overflow','nan'):
   model=Model(dtype)
   before=model.weight.detach().cpu().clone()
   indices=torch.arange(8193,device='npu',dtype=index_dtype)
   values=torch.zeros(8193,device='npu',dtype=dtype)
   if invalid=='negative': indices[4096]=-1
   elif invalid=='overflow': indices[-1]=8193
   else: values[-1]=float('nan')
   patch=candidate.CheckpointWeightPatch('weight',(8193,),dtype,values,indices)
   try:
    candidate.load_checkpoint_weight_patches(model,[patch],validate_unique_indices=False)
   except ValueError: pass
   else: raise AssertionError(invalid)
   assert torch.equal(before,model.weight.detach().cpu())
  empty=candidate.CheckpointWeightPatch('weight',(8193,),dtype,values[:0],indices[:0])
  candidate.load_checkpoint_weight_patches(model,[empty],validate_unique_indices=False)
print('PASS fused NaN/bounds across tile boundary, int32/int64, empty and no writes on error',flush=True)

# Exercise repeated names and validation-before-first-write on the NPU fast path.
model=Model(torch.bfloat16)
idx=torch.tensor([0],device='npu',dtype=torch.int32)
p1=candidate.CheckpointWeightPatch('weight',(8193,),torch.bfloat16,torch.tensor([2.],device='npu',dtype=torch.bfloat16),idx)
p2=p1._replace(values=torch.tensor([3.],device='npu',dtype=torch.bfloat16))
assert candidate.load_checkpoint_weight_patches(model,[p1,p2],max_chunk_bytes=64,validate_unique_indices=False)=={'weight'}
assert model.weight[0].item()==3. and torch.all(model.weight[1:]==1).item()
before=model.weight.detach().clone()
bad=p2._replace(indices=torch.tensor([8193],device='npu',dtype=torch.int32))
try:
 candidate.load_checkpoint_weight_patches(model,[p1,bad],max_chunk_bytes=64,validate_unique_indices=False)
except ValueError: pass
else: raise AssertionError('Invalid later patch accepted')
assert torch.equal(model.weight,before)
print('PASS NPU repeated-name/chunk ordering and validation before any patch write',flush=True)
