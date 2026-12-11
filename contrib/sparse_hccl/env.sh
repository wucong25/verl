source /usr/local/Ascend/ascend-toolkit/set_env.sh
source /usr/local/Ascend/nnal/atb/set_env.sh
source /mnt/share/w0848261/.venv/bin/activate
export UV_CACHE_DIR=/mnt/share/w0848261/.uv-cache
export PYTHONPATH=/mnt/share/w0848261/verl:/mnt/share/w0848261/model_adaptation:/mnt/share/w0848261/vllm-ascend-v0.30.0:/vllm${PYTHONPATH:+:$PYTHONPATH}
export TOKENIZERS_PARALLELISM=false
export VLLM_WORKER_MULTIPROC_METHOD=spawn

