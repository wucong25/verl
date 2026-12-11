import os
os.environ['ASCEND_RT_VISIBLE_DEVICES']='12'
import torch,torch_npu,importlib.util
spec=importlib.util.spec_from_file_location('verl.checkpoint_engine.delta_sync.foreach_candidate','/mnt/share/w0848261/verl/verl/checkpoint_engine/delta_sync/batched_diff.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
torch.npu.set_device(0)
for dtype in (torch.float32,torch.float16,torch.bfloat16):
 buffer=torch.zeros(8193,device='npu',dtype=dtype)
 snapshots=[buffer.clone() for _ in range(19)]
 ptrs=[s.data_ptr() for s in snapshots]
 expected=[]
 def records():
  for i,snapshot in enumerate(snapshots):
   buffer.fill_(i+1)
   buffer[4096]=-0.
   expected.append(buffer.clone())
   yield i,buffer,snapshot,i%3!=0
 result=list(m.iter_batched_shard_deltas(records(), 1<<20))
 for (i,idx,val),want in zip(result,expected,strict=True):
  assert snapshots[i].data_ptr()==ptrs[i]
  assert torch.equal(snapshots[i].cpu().view(torch.uint8),want.cpu().view(torch.uint8))
  if i%3==0: assert idx.numel()==0
  else:
   assert idx.numel()==8193
   assert torch.equal(val.cpu().view(torch.uint8),want.cpu().view(torch.uint8))
print('PASS foreach snapshot refresh: reused exporter, signedzero, noncontributor, bitwise snapshots, storage preserved')
