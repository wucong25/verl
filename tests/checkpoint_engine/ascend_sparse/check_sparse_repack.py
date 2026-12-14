import time

import torch
import torch_npu  # noqa: F401

from verl.checkpoint_engine.delta_sync.npu_sparse_repack import repack_gathered


def main():
    torch.npu.set_device(0)
    g = torch.Generator().manual_seed(751)

    def reference(idx, val, counts, max_n):
        offsets = [r * max_n for r in range(len(counts))]
        out = []
        for i in range(len(counts[0])):
            ii = []
            vv = []
            for r in range(len(counts)):
                n = counts[r][i]
                if n:
                    ii.append(idx[offsets[r] : offsets[r] + n])
                    vv.append(val[offsets[r] : offsets[r] + n])
                offsets[r] += n
            out.append((torch.cat(ii), torch.cat(vv)) if ii else (idx[:0], val[:0]))
        return out

    for world, k, limit in [(1, 3, 7), (4, 9, 5000), (8, 256, 10000)]:
        counts = torch.randint(0, limit, (world, k), generator=g).tolist()
        for row in counts:
            row[0] = 0
        counts[-1][-1] = 0
        max_n = max(map(sum, counts))
        for dtype in [torch.bfloat16, torch.float16, torch.float32]:
            idx = torch.randint(0, 2**30, (world * max_n,), generator=g, dtype=torch.int32).to("npu")
            bits = torch.int16 if dtype != torch.float32 else torch.int32
            raw = torch.randint(-32768, 32767, (world * max_n,), generator=g, dtype=bits)
            val = raw.view(dtype).to("npu")
            expected = reference(idx, val, counts, max_n)
            actual = repack_gathered(idx, val, counts, max_n)
            for (ei, ev), (ai, av) in zip(expected, actual, strict=True):
                assert torch.equal(ei, ai)
                assert torch.equal(ev.view(bits), av.view(bits))
            for label, fn in [("old", reference), ("repack", repack_gathered)]:
                torch.npu.synchronize()
                start = time.perf_counter()
                for _ in range(3):
                    result = fn(idx, val, counts, max_n)
                torch.npu.synchronize()
                print(label, world, k, str(dtype), (time.perf_counter() - start) / 3, flush=True)
            del expected, actual, result, idx, val, raw
    print("PASS rank/slot ordering, empty slots, BF16/FP16/FP32 raw bits", flush=True)


if __name__ == "__main__":
    main()
