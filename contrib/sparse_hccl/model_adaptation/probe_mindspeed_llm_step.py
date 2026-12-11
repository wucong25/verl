"""Real checkpoint and GSM8K backward smoke; no optimizer or PPO claim."""
import os
import sys
import json
from pathlib import Path
from datetime import timedelta
os.environ["CUDA_DEVICE_MAX_CONNECTIONS"] = "1"
from deepseek_top32.llm_config import training_args
sys.argv += training_args("/mnt/share/deepseekv4_top32")
from mindspeed_llm import megatron_adaptor
import torch
import torch.distributed as dist
from megatron.training.arguments import parse_args, validate_args, core_transformer_config_from_args
from megatron.training.global_vars import set_args
from megatron.core import parallel_state
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
from pretrain_deepseek4 import gpt_builder
from deepseek_top32.llm_build import per_layer_experts
rank = int(os.environ["LOCAL_RANK"])
torch.npu.set_device(rank)
dist.init_process_group("hccl", timeout=timedelta(minutes=20))
args = validate_args(parse_args())
set_args(args)
parallel_state.initialize_model_parallel(tensor_model_parallel_size=8, pipeline_model_parallel_size=1,
    expert_model_parallel_size=1, expert_tensor_parallel_size=8)
model_parallel_cuda_manual_seed(1234)
config = core_transformer_config_from_args(args)
config.perform_initialization = False
hf = json.loads(Path("/mnt/share/deepseekv4_top32/config.json").read_text())
with per_layer_experts(args, hf["num_experts_per_layer"]):
    model = gpt_builder(args, config=config)
from deepseek_top32.llm_checkpoint import load_checkpoint
result = load_checkpoint(model, "/mnt/share/deepseekv4_top32", rank, 8, torch.device("npu", rank))
Path(f"artifacts/mindspeed-llm-load-rank{rank}.json").write_text(json.dumps(result, indent=2))
print("CHECKPOINT_LOAD_OK", rank, result["loaded_tensors"], result["verified_bytes"], flush=True)
dist.barrier()
from tokenizers import Tokenizer
tokenizer = Tokenizer.from_file("/mnt/share/deepseekv4_top32/tokenizer.json")
dataset_path = Path("/mnt/share/datasets/gsm8k/train.jsonl")
with dataset_path.open() as stream:
    for sample_index, line in enumerate(stream):
        record = json.loads(line)
        text = record["question"] + "\n" + record["answer"]
        encoded = tokenizer.encode(text).ids
        if len(encoded) >= 129:
            break
    else:
        raise ValueError("No sample fills the configured sequence")
ids = encoded[:129]
print("GSM8K_SAMPLE", rank, sample_index, len(encoded), flush=True)
input_ids = torch.tensor([ids[:128]], dtype=torch.long, device=torch.device("npu", rank))
position_ids = torch.arange(128, device=input_ids.device).unsqueeze(0)
labels = torch.tensor([ids[1:]], dtype=torch.long, device=input_ids.device)
from deepseek_top32.llm_cann import install_eager_attention_dtype
install_eager_attention_dtype()
from deepseek_top32.llm_cann import install_grouped_gemm_list_limit
install_grouped_gemm_list_limit()
from deepseek_top32.llm_cann import prepare_compressor_precision
precision_changes = prepare_compressor_precision(model)
print("COMPRESSOR_FP32", rank, len(precision_changes), flush=True)
model.train()
loss = model(input_ids=input_ids, position_ids=position_ids, attention_mask=None, labels=labels)
torch.npu.synchronize()
assert torch.isfinite(loss).all(), "Nonfinite forward loss"
print("CHECKPOINT_TRAIN_FORWARD_OK", rank, list(loss.shape), loss.float().mean().item(), flush=True)
loss.float().mean().backward()
torch.npu.synchronize()
finite = True
grad_parameters = 0
grad_elements = 0
for name, parameter in model.named_parameters():
    if parameter.grad is not None:
        finite = finite and bool(torch.isfinite(parameter.grad).all())
        grad_parameters += 1
        grad_elements += parameter.grad.numel()
assert finite and grad_parameters > 0
result = dict(scope="GSM8K real-checkpoint forward/backward smoke; no optimizer or PPO yet",
              mean_loss=loss.float().mean().item(), finite_gradients=finite,
              gradient_parameters=grad_parameters, gradient_elements=grad_elements,
              peak_npu_bytes=torch.npu.max_memory_allocated(), sample_index=sample_index,
              dataset=str(dataset_path), tokens=128)
Path(f"artifacts/mindspeed-llm-backward-rank{rank}.json").write_text(json.dumps(result, indent=2))
print("CHECKPOINT_BACKWARD_OK", rank, result, flush=True)
dist.barrier()
from deepseek_top32.llm_real_step import real_step
real_step(model, config, rank)
dist.destroy_process_group()
