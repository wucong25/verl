"""Strict streamed HF loading for the isolated PP1/EP1 MindSpeed-LLM adapter."""
import json
from contextlib import ExitStack
from pathlib import Path
import torch
from safetensors import safe_open
from .llm_mapping import checkpoint_sources


@torch.no_grad()
def load_checkpoint(model, model_path, tp_rank, tp_size, device):
    root = Path(model_path)
    index = json.loads((root / 'model.safetensors.index.json').read_text())['weight_map']
    used = set()
    count = 0
    verified_bytes = 0
    dtype_changes = []
    model.to(device=device)
    targets = dict(model.named_parameters())
    persistent = model.state_dict()
    targets.update({name: value for name, value in model.named_buffers() if name in persistent})
    del persistent
    with ExitStack() as stack:
        files = {f: stack.enter_context(safe_open(str(root / f), framework='pt', device='cpu'))
                 for f in set(index.values())}
        for name, target in targets.items():
            pieces = []
            for source, dim in checkpoint_sources(name):
                view = files[index[source]].get_slice(source)
                shape = view.get_shape()
                if dim is None:
                    value = view[:]
                else:
                    if shape[dim] % tp_size:
                        raise ValueError(f'Cannot shard {source}: {shape}')
                    width = shape[dim] // tp_size
                    slices = [slice(None)] * len(shape)
                    slices[dim] = slice(tp_rank * width, (tp_rank + 1) * width)
                    value = view[tuple(slices)]
                pieces.append(value)
                used.add(source)
            value = torch.cat(pieces, dim=0) if len(pieces) > 1 else pieces[0]
            if value.shape != target.shape:
                raise ValueError(f'{name}: checkpoint {value.shape}, model {target.shape}')
            if value.dtype != target.dtype:
                dtype_changes.append([name, str(target.dtype), str(value.dtype)])
            # Preserve the Parameter object and its Megatron parallel attributes.
            # No optimizer exists yet. The checkpoint determines storage precision.
            target.data = value.to(device=device, copy=True)
            readback = target.detach().cpu().contiguous().view(torch.uint8)
            expected = value.contiguous().view(torch.uint8)
            if not torch.equal(readback, expected):
                raise ValueError(f'Checkpoint readback mismatch: {name}')
            verified_bytes += value.numel() * value.element_size()
            count += 1
    unused = sorted(k for k in index if not k.startswith('mtp.') and k not in used)
    if unused:
        raise ValueError(f'Unloaded checkpoint keys: {unused}')
    return {'loaded_tensors': count, 'verified_bytes': verified_bytes,
            'dtype_changes': dtype_changes, 'bitwise_readback': True,
            'mtp_loaded': False, 'training_executed': False}
