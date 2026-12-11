# Copyright 2026 Bytedance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0
"""Bounded batching of shard differences with CPU or same-device snapshots.

One nonzero/count synchronization and host transfer per batch, rather than per
parameter. Snapshot refresh transfers only changed indices and values to CPU.
Input tensors are copied before advancing an exporter that may reuse its buffer.
Same-device snapshots instead refresh with a dense device copy.
"""

import torch

from .sparse_gather import shard_delta_indices


def iter_batched_shard_deltas(records, max_batch_bytes=256 << 20):
    """Yield (context, local_indices, values) for each input record in order.

    Records contain (context, local_tensor, snapshot, contributes). A false
    contributes flag refreshes the snapshot but returns an empty delta. The
    byte budget bounds batched input data, except for a single larger shard;
    temporary concatenation and host copies require additional workspace.
    """
    if max_batch_bytes <= 0:
        raise ValueError("max_batch_bytes must be positive")
    batch, size = [], 0

    def flush_one(batch):
        current = torch.cat([item[1] for item in batch])
        previous = torch.cat([item[2] for item in batch]).to(current.device)
        ends, end = [], 0
        for _, local, _, _ in batch:
            end += local.numel()
            ends.append(end)
        if current.device.type == "npu" and current.dtype in (torch.float16, torch.bfloat16, torch.float32):
            from .npu_delta import shard_delta_indices as npu_shard_delta_indices

            end_tensor = torch.tensor(ends, device=current.device)
            cuts = []

            def before_gather(indices):
                cuts.extend(torch.searchsorted(indices, end_tensor).cpu().tolist())

            indices, values = npu_shard_delta_indices(current, previous, 0, before_gather=before_gather)
        else:
            indices, values = shard_delta_indices(current, previous, 0)
            cuts = torch.searchsorted(indices, torch.tensor(ends, device=indices.device)).cpu().tolist()
        del previous
        host_snapshot = batch[0][2].device.type == "cpu"
        if host_snapshot:
            indices_host = indices.cpu()
            values_host = values.cpu()
        if not host_snapshot:
            torch._foreach_copy_([item[2] for item in batch], [item[1] for item in batch])
        start, first = 0, 0
        results = []
        for (context, local, snapshot, contributes), end, last in zip(batch, ends, cuts, strict=True):
            # Refresh only bytes proven different; unchanged snapshot values
            # already equal current, including NaN bit patterns and signed zero.
            if host_snapshot:
                snapshot.index_copy_(0, indices_host[first:last] - start, values_host[first:last])
            if contributes:
                delta_indices = indices[first:last] - start
                delta_values = values[first:last]
            else:
                delta_indices = indices[:0]
                delta_values = values[:0]
            results.append((context, delta_indices, delta_values))
            start, first = end, last
        return results

    def flush():
        groups = {}
        for position, item in enumerate(batch):
            _, local, snapshot, _ = item
            key = (local.device, local.dtype, snapshot.device)
            groups.setdefault(key, []).append((position, item))
        ordered = [None] * len(batch)
        for members in groups.values():
            results = flush_one([item for _, item in members])
            for (position, _), result in zip(members, results, strict=True):
                ordered[position] = result
        return ordered

    for context, local, snapshot, contributes in records:
        local = local.detach().contiguous().view(-1)
        if (
            (snapshot.device.type != "cpu" and snapshot.device != local.device)
            or snapshot.dtype != local.dtype
            or snapshot.numel() != local.numel()
        ):
            raise ValueError("Shard snapshot must match dtype/size and reside on CPU or the source device")
        item_bytes = local.numel() * local.element_size()
        if batch and size + item_bytes > max_batch_bytes:
            yield from flush()
            batch, size = [], 0
        batch.append((context, local.clone(), snapshot.view(-1), contributes))
        size += item_bytes
    if batch:
        yield from flush()
