"""Run with torchrun --nproc_per_node=4 on an otherwise idle Ascend node."""

import os

import torch
import torch.distributed as dist
import torch_npu  # noqa: F401

from verl.checkpoint_engine.delta_sync.sparse_gather import gather_slot_entries_to_rank0


def payload(rank, slots, dtype):
    counts = torch.tensor([(rank * 7 + i * 3) % 23 for i in range(slots)], dtype=torch.int64)
    n = int(counts.sum())
    index = torch.arange(n, dtype=torch.int32) + rank * 100000
    value = (torch.arange(n, dtype=torch.float32) % 37 - 18).to(dtype)
    if n > 3:
        value[0] = float("nan")
        value[1] = float("inf")
        value[2] = -0.0
    return counts, index, value


def main():
    torch.npu.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("hccl")
    rank, world = dist.get_rank(), dist.get_world_size()
    passed = 0
    try:
        for dtype in (torch.float16, torch.bfloat16, torch.float32):
            for slots in (1, 9, 256):
                reference = [payload(r, slots, dtype) for r in range(world)]
                counts, index, value = reference[rank]
                for budget in (None, 64, 2048):
                    actual = gather_slot_entries_to_rank0(
                        index.npu(), value.npu(), counts.npu(), max_round_bytes=budget
                    )
                    if rank == 0:
                        assert len(actual) == slots
                        bits = torch.int32 if dtype == torch.float32 else torch.int16
                        for slot, (got_index, got_value) in enumerate(actual):
                            expected_index, expected_value = [], []
                            for rank_counts, rank_index, rank_value in reference:
                                start = int(rank_counts[:slot].sum())
                                end = start + int(rank_counts[slot])
                                expected_index.append(rank_index[start:end])
                                expected_value.append(rank_value[start:end])
                            assert torch.equal(got_index.cpu(), torch.cat(expected_index))
                            assert torch.equal(got_value.view(bits).cpu(), torch.cat(expected_value).view(bits))
                    else:
                        assert actual is None
                    passed += 1
                    dist.barrier()
        if rank == 0:
            print(f"PASS {passed} HCCL cases across {world} ranks against independent CPU payloads", flush=True)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
