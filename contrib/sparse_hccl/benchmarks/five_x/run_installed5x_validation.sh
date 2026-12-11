cd /mnt/share/w0848261
source env.sh
export OMP_NUM_THREADS=1 VLLM_ALLOW_INSECURE_SERIALIZATION=1
run_check() {
    label="$1"
    shift
    if [ -e "artifacts/$label.log" ]; then echo "Refusing to overwrite $label"; exit 2; fi
    "$@" > "artifacts/$label.log" 2>&1
    result=$?
    echo "$result" > "artifacts/$label.exit"
    if [ "$result" -ne 0 ]; then exit "$result"; fi
}
run_check installed5x-cpu1 python -m pytest verl/tests/checkpoint_engine/test_batched_diff_on_cpu.py verl/tests/checkpoint_engine/test_gather_dtype_on_cpu.py verl/tests/checkpoint_engine/test_sparse_hccl_on_cpu.py -q
run_check installed5x-diff-npu1 python benchmarks/five_x/test_installed5x_diff_npu.py
run_check installed5x-generic-npu1 python benchmarks/five_x/test_installed5x_generic_npu.py
run_check installed5x-expert-npu1 torchrun --standalone --nproc-per-node=4 benchmarks/five_x/test_installed5x_expert_npu.py
for repeat in 1 2 3; do
    run_check reshard-real-installed5x-$repeat python benchmarks/reshard_real_installed5x.py --densities 0 --repeats 1 --batch-gather 256 --bucket-mb 512 --output artifacts/reshard-real-installed5x-$repeat.json
done
