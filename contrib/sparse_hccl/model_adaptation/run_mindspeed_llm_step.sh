#!/usr/bin/env bash
cd /mnt/share/w0848261
source env.sh
export MINDSPEED_LLM_VERSION=018 OMP_NUM_THREADS=1 CUDA_DEVICE_MAX_CONNECTIONS=1
export PYTHONPATH=/mnt/share/w0848261/model_adaptation/MindSpeed-LLM-reference:$PYTHONPATH
timeout 3600 torchrun --standalone --nproc_per_node=8 model_adaptation/probe_mindspeed_llm_step.py > artifacts/mindspeed-llm-step2.log 2>&1
status=$?
echo "$status" > artifacts/mindspeed-llm-step2.exit
exit "$status"
