"""Local-only Qwen runtime shared by prompting, QLoRA and bounded WSP."""
from __future__ import annotations

import time
from pathlib import Path

from .prompts import parse_response


def peft_device_map(base_device_map):
    """Translate the existing Qwen placement to PEFT's wrapper namespace.

    Passing an explicit map prevents PEFT from calling infer_auto_device_map
    against the GPU's *remaining* memory after the base is already loaded.
    """
    if not base_device_map or "disk" in base_device_map.values():
        raise ValueError("This evaluator requires an explicit GPU/CPU map without disk offloading")
    return {"base_model.model" + ("." + name if name else ""): device
            for name, device in base_device_map.items()}


def load_qwen(config, for_training=False, adapter=None):
    """Explicit caller only. No downloads and no inference-only offload in training."""
    import torch
    from transformers import AutoProcessor, BitsAndBytesConfig, Qwen3VLForConditionalGeneration, set_seed
    from model.registry import spec_for

    cfg = config["model"]
    spec = spec_for(cfg["name"])
    if cfg["name"] != "qwen3_vl_8b" or cfg["repo_id"] != spec.repo_id or cfg["revision"] != spec.revision:
        raise ValueError("This experiment is pinned to the registered Qwen3-VL-8B-Instruct revision")
    from .checkpoint_cache import checkpoint_location
    base = checkpoint_location(config)
    print(f"Loading Qwen from: {base}", flush=True)
    for name in ("config.json", "model.safetensors.index.json", "preprocessor_config.json"):
        if not (base / name).is_file():
            raise FileNotFoundError(f"Incomplete local checkpoint: {base / name}; no automatic download is allowed")
    # Verify all referenced shards exist; original acquisition SHA verification is
    # recorded separately, rather than rehashing 17.5 GB on every model load.
    import json
    index = json.loads((base / "model.safetensors.index.json").read_text(encoding="utf-8"))
    for shard in set(index["weight_map"].values()):
        if not (base / shard).is_file():
            raise FileNotFoundError(f"Missing checkpoint shard: {shard}")
    if not torch.cuda.is_available():
        raise RuntimeError("This prepared 4-bit runtime requires a CUDA GPU")
    set_seed(config["data"]["seed"])
    dtype = getattr(torch, cfg["dtype"])
    device = torch.cuda.current_device()
    total_gib = torch.cuda.get_device_properties(device).total_memory / 2**30
    offload_head = not for_training and total_gib < cfg.get("cpu_head_below_gib", 10)
    device_map = {"model": device, "lm_head": "cpu"} if offload_head else {"": device}
    processor = AutoProcessor.from_pretrained(str(base), local_files_only=True, trust_remote_code=False)
    processor.image_processor.size = {"shortest_edge": cfg["min_pixels"], "longest_edge": cfg["max_pixels"]}
    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                              bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=dtype,
                              llm_int8_enable_fp32_cpu_offload=offload_head)
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        str(base), local_files_only=True, trust_remote_code=False, dtype=dtype,
        attn_implementation=cfg["attention"], quantization_config=quant,
        device_map=device_map, low_cpu_mem_usage=True,
    )
    if adapter:
        from peft import PeftModel
        adapter_path = Path(adapter).resolve()
        if not (adapter_path / "adapter_config.json").is_file():
            raise FileNotFoundError(f"Not a saved PEFT adapter: {adapter_path}")
        placement = peft_device_map(device_map)
        print(f"Attaching LoRA adapter with fixed placement: {placement}", flush=True)
        model = PeftModel.from_pretrained(
            model, str(adapter_path), is_trainable=False, local_files_only=True,
            device_map=placement, torch_device=f"cuda:{device}",
        )
        if "disk" in getattr(model, "hf_device_map", {}).values():
            raise RuntimeError("Unexpected disk dispatch after attaching the adapter")
    model.eval()
    return model, processor


def generate(model, processor, messages, config, max_new_tokens=None, *, return_token_ids=False):
    import torch

    maximum = int(max_new_tokens or config["baseline"]["max_new_tokens"])
    if not 1 <= maximum <= 512:
        raise ValueError("Use a bounded new-token allowance between 1 and 512")
    batch = processor.apply_chat_template(messages, tokenize=True, return_dict=True,
                                          return_tensors="pt", add_generation_prompt=True)
    length = int(batch["input_ids"].shape[1])
    if length > config["model"]["max_input_tokens"]:
        raise ValueError(f"Prompt has {length} tokens, exceeds the configured context budget; no visual tokens were truncated")
    batch = batch.to(next(model.get_input_embeddings().parameters()).device)
    calls = 0

    def count_forward(_module, _args):
        nonlocal calls
        calls += 1

    hook = model.register_forward_pre_hook(count_forward)
    started = time.monotonic()
    try:
        model.eval()
        with torch.inference_mode():
            output = model.generate(**batch, do_sample=False, max_new_tokens=maximum,
                                    logits_to_keep=1, use_cache=True)
        torch.cuda.synchronize()
    finally:
        hook.remove()
    generated = output[:, length:]
    raw = processor.batch_decode(generated, skip_special_tokens=True)[0].strip()
    parsed = parse_response(raw)
    return {**({"token_ids": generated[0].tolist()} if return_token_ids else {}),
            "raw_response": raw, "prediction": parsed["label"] if parsed else None,
            "input_tokens": length, "generated_tokens": int(generated.shape[1]),
            "forward_passes": calls, "elapsed_seconds": time.monotonic() - started,
            "hit_token_limit": int(generated.shape[1]) >= maximum}
