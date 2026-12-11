def register():
    from vllm import ModelRegistry
    ModelRegistry.register_model(
        "DeepseekV4Top32ForCausalLM",
        "deepseek_top32.model:DeepseekV4Top32ForCausalLM",
    )

