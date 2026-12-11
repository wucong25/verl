"""Checkpoint mapping for the experimental MindSpeed-LLM TP/EP1 builder.

Each entry is (HF name, TP split dimension or None). Multiple sources are
concatenated on dimension zero after splitting (SwiGLU gate then up).
"""
import re


def checkpoint_sources(name):
    global_names = {
        'embedding.word_embeddings.weight': ('embed.weight', 0),
        'output_layer.weight': ('head.weight', 0),
        'final_layernorm.weight': ('norm.weight', None),
        'hc_head.hc_base': ('hc_head_base', None),
        'hc_head.hc_scale': ('hc_head_scale', None),
        'hc_head.hc_fn.weight': ('hc_head_fn', None),
    }
    if name in global_names:
        return [global_names[name]]
    match = re.fullmatch(r'decoder.layers.(\d+)\.(.*)', name)
    if match is None:
        raise KeyError(name)
    layer, suffix = match.groups()
    prefix = f'layers.{layer}.'
    fixed = {
        'input_layernorm.weight': ('attn_norm.weight', None),
        'pre_mlp_layernorm.weight': ('ffn_norm.weight', None),
        'mlp.router.weight': ('ffn.gate.weight', None),
        'mlp.router.expert_bias': ('ffn.gate.bias', None),
        'mlp.router.tid2eid': ('ffn.gate.tid2eid', None),
        'self_attention.attn_sink': ('attn.attn_sink', 0),
        'self_attention.linear_q.weight': ('attn.wq_a.weight', None),
        'self_attention.linear_kv.weight': ('attn.wkv.weight', None),
        'self_attention.linear_q_up_proj.weight': ('attn.wq_b.weight', 0),
        'self_attention.linear_o_down_proj.weight': ('attn.wo_a.weight', 0),
        'self_attention.linear_o_up_proj.weight': ('attn.wo_b.weight', 1),
        'self_attention.q_layernorm.weight': ('attn.q_norm.weight', None),
        'self_attention.kv_layernorm.weight': ('attn.kv_norm.weight', None),
    }
    if suffix in fixed:
        key, dim = fixed[suffix]
        return [(prefix + key, dim)]
    for module, hf in [('attn_mhc', 'hc_attn'), ('mlp_mhc', 'hc_ffn')]:
        for local, remote in [('hc_base','base'), ('hc_scale','scale'), ('hc_fn.weight','fn')]:
            if suffix == f'{module}.{local}':
                return [(prefix + f'{hf}_{remote}', None)]
    if suffix.startswith('self_attention.compressor.'):
        return [(prefix + suffix.replace('self_attention.', 'attn.', 1), None)]
    if suffix.startswith('self_attention.indexer.'):
        return [(prefix + suffix.replace('self_attention.', 'attn.', 1).replace('kv_compressor.', 'compressor.'), None)]
    expert = re.fullmatch(r'mlp.experts.linear_fc([12]).weight(\d+)', suffix)
    shared = re.fullmatch(r'mlp.shared_experts.linear_fc([12]).weight', suffix)
    if expert or shared:
        fc = (expert or shared).group(1)
        base = f'ffn.experts.{expert.group(2)}' if expert else 'ffn.shared_experts'
        if fc == '1':
            return [(prefix + base + f'.{w}.weight', 0) for w in ('w1','w3')]
        return [(prefix + base + '.w2.weight', 1)]
    raise KeyError(name)
