import copy
import os

import mindspeed.megatron_adaptor  # noqa: F401
import torch
import torch_npu  # noqa: F401
from check_expert_coordinates import make_examples
from megatron.bridge.models.conversion.param_mapping import AutoMapping

from verl.workers.engine import utils
from verl.workers.engine.megatron import delta_export as delta
from verl.workers.engine.megatron.delta_export import _native_mcore_hf_delta_entry


def main():
    torch.npu.set_device(0)
    items, expected, _ = make_examples()
    # Include a non-expert native fallback and a non-owned pipeline lockstep entry.
    rec, idx, val, slots = items[3]
    r = copy.copy(rec)
    r.probe = copy.copy(rec.probe._mapping if isinstance(rec.probe, AutoMapping) else rec.probe)
    r.probe.megatron_param = "decoder.layers.0.mlp.linear_fc1.weight"
    r.megatron_name = r.probe.megatron_param
    items.append((r, idx, val, slots))
    expected.append(_native_mcore_hf_delta_entry(r, None, idx, val, {}))
    r = copy.copy(rec)
    r.param = None
    r.megatron_name = "unowned-stage"
    r.probe = None
    items.append((r, idx[:0], val[:0], slots))
    expected.append(_native_mcore_hf_delta_entry(r, None, idx[:0], val[:0], {}))
    # Unknown slot cache follows the native path and initializes the cache.
    r = copy.copy(rec)
    r.slots = None
    r.megatron_name = "uncached-owner"
    items.append((r, idx, val, None))
    expected.append(_native_mcore_hf_delta_entry(r, None, idx, val, {}))
    os.environ["VERL_SPARSE_VERIFY_EXPORT"] = "1"
    for max_entries, max_bytes in [(1, 100000), (7, 600), (64, 1 << 20)]:
        groups = [object() for _ in items]
        cache = {}
        calls = []

        def build(records, calls=calls, max_entries=max_entries, max_bytes=max_bytes, cache=cache):
            calls.append(len(records))
            size = sum(
                idx.numel() * idx.element_size() + val.numel() * val.element_size() for _, _, _, idx, val in records
            )
            assert len(records) <= max_entries and (size <= max_bytes or len(records) == 1)
            return delta.mcore_hf_delta_entries(
                [(items[name][0], place, idx, val) for name, _, place, idx, val in records], cache
            )

        source = (((i, None, None, groups[i]), idx, val) for i, (_, idx, val, _) in enumerate(items))
        actual = list(utils._iter_batched_hf_entries(source, build, max_entries=max_entries, max_bytes=max_bytes))
        assert len(actual) == len(items)
        for i, (entry, want) in enumerate(zip(actual, expected, strict=True)):
            assert entry[-1] is groups[i] and entry[:2] == want[:2]
            assert torch.equal(entry[2], want[2]) and torch.equal(entry[3], want[3])
            bits = torch.int32 if entry[4].dtype == torch.float32 else torch.int16
            assert torch.equal(entry[4].view(bits), want[4].view(bits))
        assert sum(calls) == len(items)
        assert "uncached-owner" in cache
    assert list(utils._iter_batched_hf_entries(iter(()), lambda records: [])) == []
    try:
        list(utils._iter_batched_hf_entries([((0, None, None, None), idx, val)], lambda records: []))
    except ValueError:
        pass
    else:
        raise AssertionError("missing batch entry was silently dropped")
    print(
        "PASS integration 297 native entries, oracle ON, bounded batches, group order, "
        "native/non-owned/uncached fallback, missing-entry detection",
        flush=True,
    )


if __name__ == "__main__":
    main()
