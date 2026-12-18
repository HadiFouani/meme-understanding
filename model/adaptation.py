"""Apply the document's full, frozen-vision, LM-LoRA or vision+LM-LoRA strategy."""
from .registry import spec_for

STRATEGIES = ("full", "frozen_vision", "lora_lm", "lora_vision_language")


def within(name, prefix):
    return name == prefix or name.startswith(prefix + ".")


def lora_targets(model, spec, strategy):
    suffixes = {"q_proj", "k_proj", "v_proj", "o_proj", "qkv", "proj", "gate_proj", "up_proj", "down_proj"}
    targets = []
    for n, module in model.named_modules():
        if not (hasattr(module, "in_features") and hasattr(module, "out_features")):
            continue
        language = within(n, spec.language_prefix) and n.rsplit(".", 1)[-1] in suffixes
        # Visual projection names vary by family. Include visual linears but
        # exclude separate mergers; encoder-free Gemma adapts its visual embedder.
        visual = strategy == "lora_vision_language" and within(n, spec.vision_prefix)
        connector = any(within(n, c) for c in spec.connector_prefixes)
        if language or (visual and (not connector or spec.vision_prefix in spec.connector_prefixes)):
            targets.append(n)
    return targets


def apply_strategy(model, name, strategy, config):
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    spec = spec_for(name)
    if strategy not in STRATEGIES:
        raise ValueError(f"Choose a strategy from {STRATEGIES}")
    if spec.custom_code:
        raise NotImplementedError("Phi-4 ships modality adapters and custom code; validate a dedicated fine-tuning adapter before using this generic strategy helper.")
    quantized = bool(getattr(model, "is_loaded_in_4bit", False) or getattr(model, "is_loaded_in_8bit", False))
    if quantized and strategy in ("full", "frozen_vision"):
        raise ValueError("Full or connector+LM training needs unquantized weights. Set quantization='none'.")
    for p in model.parameters():
        p.requires_grad = strategy == "full"
    if strategy == "frozen_vision":
        # Only LM, output head and connectors train; audio branches stay frozen.
        for n, p in model.named_parameters():
            p.requires_grad = within(n, spec.language_prefix) or within(n, "lm_head") or any(within(n, c) for c in spec.connector_prefixes)
    elif strategy.startswith("lora_"):
        if quantized:
            model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=config["sft"]["gradient_checkpointing"])
        targets = lora_targets(model, spec, strategy)
        if not any(within(n, spec.language_prefix) for n in targets):
            raise ValueError("No LM LoRA targets matched; refusing an empty/wrong adapter")
        if strategy == "lora_vision_language" and not any(within(n, spec.vision_prefix) for n in targets):
            raise ValueError("No visual LoRA targets matched; inspect this architecture before training")
        cfg = config["lora"]
        model = get_peft_model(model, LoraConfig(r=cfg["r"], lora_alpha=cfg["alpha"],
            lora_dropout=cfg["dropout"], target_modules=targets, bias="none", task_type="CAUSAL_LM"))
    if not any(p.requires_grad for p in model.parameters()):
        raise ValueError("Strategy left no trainable parameters")
    model.config.use_cache = False
    if config["sft"]["gradient_checkpointing"]:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    return model
