"""Missing sequence-parallel annotations in the isolated DSv4 reference."""
def mark_sequence_parallel_parameters(model, config):
    if not config.sequence_parallel:
        return []
    # MHC operates on local sequence slices. Compressor APE and normalization
    # are likewise applied before the SP gather. Their gradients must be SUMmed
    # across TP, just like LinearNoTP's explicitly annotated weight.
    from mindspeed_llm.tasks.models.transformer.deepseek4.mhc import MHC
    from mindspeed_llm.tasks.models.transformer.deepseek4.compressor import Compressor
    marked = []
    for name, module in model.named_modules():
        if isinstance(module, MHC):
            for attr in ("hc_base", "hc_scale"):
                getattr(module, attr).sequence_parallel = True
                marked.append(f"{name}.{attr}")
        elif isinstance(module, Compressor):
            module.ape.sequence_parallel = True
            module.norm.weight.sequence_parallel = True
            marked.extend([f"{name}.ape", f"{name}.norm.weight"])
    return marked
