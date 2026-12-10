"""Check whether a candidate vLLM image exposes Mini through its LoRA interface."""

import json

import vllm
from vllm.model_executor.models.interfaces import supports_lora
from vllm.models.inkling2.nvidia.loop import Inkling2LoopForConditionalGeneration
from vllm.models.inkling2.nvidia.model import Inkling2ForConditionalGeneration

ATTENTION_NAMES = {
    "q_proj": "wq_du",
    "k_proj": "wk_dv",
    "v_proj": "wv_dv",
    "relative_position_bias": "wr_du",
    "o_proj": "wo_ud",
}
MODELS = (Inkling2ForConditionalGeneration, Inkling2LoopForConditionalGeneration)


def main():
    report = {}
    for model in MODELS:
        architecture = model.__name__
        report[architecture] = {
            "imported": True,
            "class": f"{model.__module__}.{model.__name__}",
            "supports_lora": supports_lora(model),
        }
        if model is Inkling2LoopForConditionalGeneration and supports_lora(model):
            mapper = model.hf_to_vllm_mapper
            names = [f"model.language_model.layers.6.self_attn.{layer}.linear.lora_A.weight" for layer in ATTENTION_NAMES]
            expected = [f"model.layers.6.attn.{layer}.lora_A.weight" for layer in ATTENTION_NAMES.values()]
            actual = mapper.apply_list(names)
            report[architecture]["halo_attention_mapping"] = actual == expected
    print(json.dumps({"vllm_version": vllm.__version__, "architectures": report}, indent=2))
    return 0 if report[Inkling2LoopForConditionalGeneration.__name__].get("halo_attention_mapping") else 1


if __name__ == "__main__":
    raise SystemExit(main())
