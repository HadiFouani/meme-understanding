"""Exact checkpoint IDs and immutable revisions verified from the PDF's links."""
from dataclasses import dataclass


@dataclass(frozen=True)
class ModelSpec:
    repo_id: str
    revision: str
    class_name: str
    language_prefix: str
    vision_prefix: str
    connector_prefixes: tuple[str, ...]
    custom_code: bool = False


MODELS = {
    "qwen3_vl_8b": ModelSpec(
        "Qwen/Qwen3-VL-8B-Instruct", "0c351dd01ed87e9c1b53cbc748cba10e6187ff3b",
        "Qwen3VLForConditionalGeneration", "model.language_model", "model.visual",
        ("model.visual.merger", "model.visual.deepstack_merger_list")),
    "internvl3_5_8b": ModelSpec(
        "OpenGVLab/InternVL3_5-8B-HF", "741a7d03020411e666c6109218ab71e08151ef86",
        "InternVLForConditionalGeneration", "model.language_model", "model.vision_tower",
        ("model.multi_modal_projector",)),
    "gemma4_12b": ModelSpec(
        "google/gemma-4-12B-it", "43c9d014b231474fa7212dbb48a762566c2b255d",
        "Gemma4UnifiedForConditionalGeneration", "model.language_model", "model.embed_vision",
        ("model.embed_vision",)),
    "phi4_multimodal": ModelSpec(
        "microsoft/Phi-4-multimodal-instruct", "93f923e1a7727d1c4f446756212d9d3e8fcc5d81",
        "AutoModelForCausalLM", "model", "model.embed_tokens_extend",
        (), custom_code=True),
    "llava_next_7b": ModelSpec(
        "llava-hf/llava-v1.6-mistral-7b-hf", "2424fdd47412fccc66d91719126b420e9fbd7065",
        "LlavaNextForConditionalGeneration", "model.language_model", "model.vision_tower",
        ("model.multi_modal_projector",)),
}

FRAMEWORKS = {
    "RGCL": "https://github.com/JingbiaoMei/RGCL",
    "RA-HMD": "https://github.com/JingbiaoMei/RGCL",
}


def spec_for(name):
    try:
        return MODELS[name]
    except KeyError:
        raise ValueError(f"Unknown model {name!r}. Choose from {', '.join(MODELS)}") from None
