"""SpeculatorConfig for DeepSeek DeepSpec EAGLE-3 checkpoints on vLLM."""

from __future__ import annotations

from typing import TYPE_CHECKING

from vllm.v1.worker.gpu.spec_decode.eagle.config import (
    Eagle3SpeculatorConfig,
    wrap_eagle_hf_config,
)

if TYPE_CHECKING:
    from vllm.config import SpeculativeConfig


class DeepSpecEagle3SpeculatorConfig(Eagle3SpeculatorConfig):
    """Speculator config adapter for DeepSeek DeepSpec EAGLE-3 checkpoints.

    Maps DeepSpec's 0-based decoder layer indices (`target_layer_ids`, e.g.
    `[1, 9, 17, 25, 33]`) to vLLM's `idx + 1` auxiliary hidden-state indices
    (`eagle_aux_hidden_state_layer_ids`, e.g. `[2, 10, 18, 26, 34]`) and
    rewrites `Qwen3Eagle3Model` to `Eagle3Qwen3ForCausalLM` in memory.
    """

    base_method = "eagle3"

    @classmethod
    def adapt_draft_model_config(cls, spec: SpeculativeConfig) -> None:
        draft = spec.draft_model_config
        hf_config = draft.hf_config

        aux_ids = getattr(hf_config, "eagle_aux_hidden_state_layer_ids", None)
        if aux_ids is None:
            target_layer_ids = getattr(hf_config, "target_layer_ids", None)
            if (
                not isinstance(target_layer_ids, (list, tuple))
                or not target_layer_ids
                or any(
                    not isinstance(layer_id, int) or isinstance(layer_id, bool)
                    for layer_id in target_layer_ids
                )
            ):
                raise ValueError(
                    "DeepSpec EAGLE-3 draft config must define a non-empty list of "
                    f"integer 'target_layer_ids'; got {target_layer_ids!r}."
                )

            aux_ids = [int(layer_id) + 1 for layer_id in target_layer_ids]
            if spec.target_model_config is not None:
                num_target_layers = spec.target_model_config.get_total_num_hidden_layers()
                if min(aux_ids) < 1 or max(aux_ids) > num_target_layers:
                    raise ValueError(
                        f"Mapped eagle_aux_hidden_state_layer_ids {aux_ids} are out of "
                        f"valid range [1, {num_target_layers}] for "
                        f"target_layer_ids={target_layer_ids}."
                    )

            hf_config.eagle_aux_hidden_state_layer_ids = aux_ids
            hf_config.num_aux_hidden_states = len(aux_ids)

        if getattr(hf_config, "architectures", None) == ["Qwen3Eagle3Model"]:
            hf_config.architectures = ["Eagle3Qwen3ForCausalLM"]

        wrap_eagle_hf_config(spec, "eagle3")

        wrapped_config = spec.draft_model_config.hf_config
        if getattr(wrapped_config, "eagle_aux_hidden_state_layer_ids", None) is None:
            wrapped_config.eagle_aux_hidden_state_layer_ids = list(aux_ids)
        if getattr(wrapped_config, "num_aux_hidden_states", None) is None:
            wrapped_config.num_aux_hidden_states = len(aux_ids)
