"""Out-of-tree vLLM general plugin for DeepSeek DeepSpec EAGLE-3 draft models.

Registers `Qwen3Eagle3Model` -> `Eagle3Qwen3ForCausalLM` and the custom
speculative method `deepspec_eagle3` (`base_method="eagle3"`), converting
DeepSpec's 0-based `target_layer_ids` (`[1, 9, 17, 25, 33]`) via `+1` into
vLLM's `eagle_aux_hidden_state_layer_ids` (`[2, 10, 18, 26, 34]`) in memory.

Usage with vLLM:
    --speculative-config '{"method": "deepspec_eagle3",
        "model": "deepseek-ai/eagle3_qwen3_8b_ttt7", "num_speculative_tokens": 5}'
"""

from __future__ import annotations


def register() -> None:
    """Register DeepSpec EAGLE-3 model mapping and speculative method in vLLM."""
    from vllm import ModelRegistry
    from vllm.v1.worker.gpu.spec_decode.speculator_config import (
        register_speculative_method,
        registered_speculative_methods,
    )

    if "Qwen3Eagle3Model" not in ModelRegistry.get_supported_archs():
        ModelRegistry.register_model(
            "Qwen3Eagle3Model",
            "vllm.model_executor.models.qwen3_eagle3:Eagle3Qwen3ForCausalLM",
        )

    if "deepspec_eagle3" not in registered_speculative_methods():
        register_speculative_method(
            "deepspec_eagle3",
            "vllm_deepspec_eagle3.config.DeepSpecEagle3SpeculatorConfig",
        )
