"""Experimental 6-GB QLoRA pilot with a differentiable frozen CPU output head.

Explicit execution only. Uses the installed original 8B checkpoint, four-bit
NF4, small images and q/v adapters in the final language layers. This recipe
has not been benchmarked on the laptop; it may still run out of memory.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
from pathlib import Path
import random
import time
import traceback

from .common import environment_metadata, file_sha256, load_config, new_run, write_json
from .data import load_manifest, load_rows
from .train import BinaryResponseCollator, _check_datasets


def fixed_subset(rows, count):
    """Choose a nested deterministic balanced subset; never inspect test data."""
    if count < 2 or count > len(rows):
        raise ValueError("Requested laptop sample size is outside the frozen pool")
    import hashlib
    pools = {label: sorted((r for r in rows if r["label"] == label),
                           key=lambda r: hashlib.sha256(r["id"].encode()).hexdigest()) for label in (0, 1)}
    quotas = {0: count // 2, 1: count - count // 2}
    if any(len(pools[label]) < quotas[label] for label in (0, 1)):
        raise ValueError("Frozen pool cannot supply the balanced laptop sample")
    return sorted(pools[0][:quotas[0]] + pools[1][:quotas[1]], key=lambda r: r["id"])


def cpu_output_head(head):
    """Explicit differentiable CPU placement; no inference auto-offload hook."""
    import torch
    from accelerate.hooks import remove_hook_from_module
    remove_hook_from_module(head, recurse=True)
    head.to(device="cpu", dtype=torch.float32)
    for parameter in head.parameters():
        parameter.requires_grad = False

    class FrozenCPUHead(torch.nn.Module):
        def __init__(self, linear):
            super().__init__()
            self.linear = linear

        @property
        def weight(self):
            return self.linear.weight

        def forward(self, hidden):
            device = hidden.device
            # .to() preserves autograd across CPU/GPU; no detach/no_grad here.
            return self.linear(hidden.to(device="cpu", dtype=torch.float32)).to(device)

    return FrozenCPUHead(head)


def load_laptop_model(config):
    import torch
    from transformers import AutoProcessor, BitsAndBytesConfig, Qwen3VLForConditionalGeneration
    from peft import LoraConfig, get_peft_model
    from model.registry import spec_for

    spec = spec_for(config["model"]["name"])
    if config["model"]["name"] != "qwen3_vl_8b" or spec.repo_id != config["model"]["repo_id"] or spec.revision != config["model"]["revision"]:
        raise ValueError("The laptop pilot requires the pinned registered Qwen revision")
    from .checkpoint_cache import checkpoint_location
    base = checkpoint_location(config)
    index = json.loads((base / "model.safetensors.index.json").read_text(encoding="utf-8"))
    for shard in set(index["weight_map"].values()):
        if not (base / shard).is_file():
            raise FileNotFoundError(f"Missing local model shard: {shard}")
    processor = AutoProcessor.from_pretrained(str(base), local_files_only=True, trust_remote_code=False)
    processor.image_processor.size = {"shortest_edge": config["model"]["min_pixels"],
                                      "longest_edge": config["model"]["max_pixels"]}
    # Tied CPU head/GPU input embeddings cannot use this placement unchanged.
    architecture = json.loads((base / "config.json").read_text(encoding="utf-8"))
    text_config = architecture.get("text_config", {})
    if architecture.get("tie_word_embeddings", False) or text_config.get("tie_word_embeddings", False):
        raise ValueError("This CPU-head recipe requires untied input/output embeddings")
    device = torch.cuda.current_device()
    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                              bnb_4bit_compute_dtype=torch.float16, llm_int8_enable_fp32_cpu_offload=True)
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        str(base), local_files_only=True, trust_remote_code=False, dtype=torch.float16,
        quantization_config=quant, device_map={"model": device, "lm_head": "cpu"},
        attn_implementation="sdpa", low_cpu_mem_usage=True,
    )
    model.lm_head = cpu_output_head(model.lm_head)
    for parameter in model.parameters():
        parameter.requires_grad = False
    # Avoid the generic k-bit helper's blanket FP32 embedding conversion, which
    # would consume the laptop's remaining VRAM. Only small LM norms upcast.
    for name, module in model.named_modules():
        if name.startswith("model.language_model.") and name.endswith(("input_layernorm", "post_attention_layernorm", ".norm", "q_norm", "k_norm")):
            module.to(dtype=torch.float32)
    total_layers = int(model.config.text_config.num_hidden_layers)
    last = int(config["laptop"]["adapter_last_layers"])
    if not 1 <= last <= total_layers:
        raise ValueError("adapter_last_layers is outside this model's layer range")
    targets = []
    for name, module in model.named_modules():
        for layer in range(total_layers - last, total_layers):
            if name.startswith(f"model.language_model.layers.{layer}.") and name.endswith(("q_proj", "v_proj")):
                if hasattr(module, "in_features"):
                    targets.append(name)
    if len(targets) != last * 2:
        raise ValueError("Did not match both q/v projections in every selected language layer")
    cfg = config["training"]
    model = get_peft_model(model, LoraConfig(r=cfg["lora_rank"], lora_alpha=cfg["lora_alpha"],
        lora_dropout=cfg["lora_dropout"], target_modules=targets, bias="none", task_type="CAUSAL_LM"))
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    # Non-reentrant checkpointing supports trainable LoRA parameters with frozen
    # inputs. Avoid forcing gradients through the first 32 frozen layers.
    base_model = model.get_base_model()
    if hasattr(base_model, "_require_grads_hook"):
        base_model.disable_input_require_grads()
    trainable = [(name, p) for name, p in model.named_parameters() if p.requires_grad]
    if not trainable or any("lora_" not in name or ".language_model." not in name for name, _ in trainable):
        raise AssertionError("Only selected language LoRA parameters may train")
    return model, processor, {"targets": targets, "trainable_parameters": sum(p.numel() for _, p in trainable),
                              "cpu_head_is_differentiable": True, "generic_kbit_fp32_embedding_cast": False}


def response_loss(model, batch):
    """Compute logits only for response-predicting positions, with exact shift."""
    import torch
    import torch.nn.functional as functional
    labels = batch.pop("labels")
    try:
        positions = (labels[0] != -100).nonzero().flatten()
        if not len(positions) or int(positions[0]) < 1:
            raise ValueError("Expected a nonempty response after the masked prompt")
        boundary = int(positions[0])
        if not torch.equal(positions, torch.arange(boundary, labels.shape[1], device=labels.device)):
            raise ValueError("Laptop loss requires a contiguous response suffix, batch size 1")
        count = labels.shape[1] - boundary
        output = model(**batch, use_cache=False, logits_to_keep=count + 1)
        logits = output.logits[:, :-1, :].float()
        targets = labels[:, boundary:]
        if logits.shape[:2] != targets.shape:
            raise AssertionError("Response logit/label shift is misaligned")
        return functional.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1))
    finally:
        batch["labels"] = labels


def train_laptop(config, *, scale="pilot", max_steps=2, execute_training=False):
    if not execute_training:
        raise ValueError("Add --execute-training when ready; nothing has started")
    if scale not in ("pilot", "matched") or max_steps < 1:
        raise ValueError("Use pilot/matched and a positive step bound")
    import torch
    from transformers import set_seed
    if not torch.cuda.is_available():
        raise RuntimeError("A CUDA GPU is required; no CPU-only fallback will be started")
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Expose exactly one CUDA GPU for this laptop recipe")
    torch.set_num_threads(int(config["laptop"]["cpu_threads"]))
    directory = Path(config["data"]["manifest_dir"])
    load_manifest(directory)
    manifest_hash = file_sha256(directory / "manifest.json")
    train_rows = load_rows(directory, "matched_train" if scale == "matched" else "pilot_train")
    if scale == "pilot":
        train_rows = fixed_subset(train_rows, int(config["laptop"]["pilot_examples"]))
    val_rows = fixed_subset(load_rows(directory, "baseline_val"), int(config["laptop"]["validation_examples"]))
    _check_datasets(train_rows, val_rows)
    accumulation = int(config["training"]["gradient_accumulation_steps"])
    if accumulation < 1:
        raise ValueError("Accumulation must be positive")
    set_seed(config["data"]["seed"])
    run = new_run(config, "laptop_qlora_" + scale)
    meta = {"status": "initializing", "task": "original_fhm_hate_0_1", "scale": "laptop_" + scale,
            "prepared_manifest_sha256": manifest_hash, "training_ids": [r["id"] for r in train_rows],
            "validation_ids": [r["id"] for r in val_rows], "test_data_loaded": False,
            "config": config, "environment": environment_metadata(), "base_weights_modified": False,
            "limitations": "Experimental 6-GB recipe; reduced vision resolution and restricted adapters change the configuration compared with cloud training."}
    write_json(run / "manifest.json", meta)
    started = time.monotonic()
    model = optimizer = None
    try:
        model, processor, setup = load_laptop_model(config)
        meta.update(setup)
        write_json(run / "manifest.json", meta)
        collator = BinaryResponseCollator(processor, config)
        device = torch.device("cuda", torch.cuda.current_device())
        trainable = [p for p in model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(trainable, lr=config["training"]["learning_rate"])
        scaler = torch.amp.GradScaler("cuda")
        ordered = list(train_rows)
        random.Random(config["data"]["seed"]).shuffle(ordered)
        steps = min(max_steps, math.ceil(len(ordered) / accumulation))
        measurements, previews = [], []
        torch.cuda.reset_peak_memory_stats()
        model.eval()
        with torch.no_grad():
            for label in (0, 1):
                row = next(item for item in train_rows if item["label"] == label)
                batch = {key: value.to(device) if hasattr(value, "to") else value for key, value in collator([row]).items()}
                with torch.autocast("cuda", dtype=torch.float16):
                    loss = response_loss(model, batch)
                if not bool(torch.isfinite(loss)):
                    raise FloatingPointError("Nonfinite two-class preflight loss")
                previews.append({**collator.last_preview, "forward_loss": float(loss)})
                del batch, loss
        write_json(run / "loss_mask_preflight.json", {"examples": previews, "backward_verified": False})
        model.train()
        model.get_base_model().model.visual.eval()
        for step in range(steps):
            chunk = ordered[step * accumulation:(step + 1) * accumulation]
            optimizer.zero_grad(set_to_none=True)
            losses = []
            step_started = time.monotonic()
            for row in chunk:
                batch = {key: value.to(device) if hasattr(value, "to") else value for key, value in collator([row]).items()}
                if row["label"] not in {item["label"] for item in previews}:
                    previews.append(dict(collator.last_preview))
                    write_json(run / "loss_mask_preflight.json", {"examples": previews, "backward_verified": False})
                with torch.autocast("cuda", dtype=torch.float16):
                    loss = response_loss(model, batch)
                if not bool(torch.isfinite(loss)):
                    raise FloatingPointError("Nonfinite laptop training loss")
                losses.append(float(loss.detach()))
                scaler.scale(loss / len(chunk)).backward()
                del loss, batch
            scaler.unscale_(optimizer)
            gradients = [p.grad for p in trainable if p.grad is not None]
            if not gradients or not any(bool((g != 0).any()) for g in gradients):
                raise RuntimeError("No nonzero adapter gradient reached the optimizer")
            if not all(bool(torch.isfinite(g).all()) for g in gradients):
                raise FloatingPointError("Nonfinite adapter gradient")
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            scaler.step(optimizer)
            scaler.update()
            torch.cuda.synchronize()
            measurements.append({"step": step + 1, "examples": len(chunk), "mean_loss": sum(losses) / len(losses),
                "seconds": time.monotonic() - step_started,
                "peak_gpu_gib": torch.cuda.max_memory_allocated() / 2**30})
            write_json(run / "step_measurements.json", measurements)
            write_json(run / "loss_mask_preflight.json", {"examples": previews, "backward_verified": True,
                       "finite_nonzero_adapter_gradients": True})
            print(json.dumps(measurements[-1]), flush=True)
        optimizer.zero_grad(set_to_none=True)
        model.eval()
        validation = []
        with torch.no_grad():
            for row in val_rows:
                batch = {key: value.to(device) if hasattr(value, "to") else value for key, value in collator([row]).items()}
                with torch.autocast("cuda", dtype=torch.float16):
                    loss = response_loss(model, batch)
                if not bool(torch.isfinite(loss)):
                    raise FloatingPointError("Nonfinite validation loss")
                validation.append(float(loss))
                del batch, loss
        if file_sha256(directory / "manifest.json") != manifest_hash:
            raise RuntimeError("Prepared data changed during the pilot")
        model.save_pretrained(run / "adapter", safe_serialization=True)
        processor.save_pretrained(run / "processor")
        optimizer_steps = sum(m["examples"] for m in measurements)
        seconds_per_image = sum(m["seconds"] for m in measurements) / optimizer_steps
        report = {"steps": len(measurements), "training_example_passes": optimizer_steps,
                  "validation_loss": sum(validation) / len(validation), "validation_count": len(val_rows),
                  "seconds_per_training_image": seconds_per_image,
                  "peak_gpu_gib": torch.cuda.max_memory_allocated() / 2**30,
                  "wall_seconds": time.monotonic() - started,
                  "adapter_bytes": sum(p.stat().st_size for p in (run / "adapter").iterdir() if p.is_file()),
                  "full_epoch_training_seconds_estimate": seconds_per_image * len(load_rows(directory, "train")),
                  "estimate_excludes": "Validation, loading, saving, transfers and sustained thermal throttling; not a promise the full dataset fits the context limit."}
        write_json(run / "training_report.json", report)
        meta.update(status="complete", adapter_dir=str(run / "adapter"),
                    consumed_training_ids=[r["id"] for r in ordered[:optimizer_steps]])
        write_json(run / "manifest.json", meta)
        return run
    except Exception as error:
        is_oom = isinstance(error, torch.cuda.OutOfMemoryError)
        meta.update(status="out_of_memory" if is_oom else "failed", error=str(error))
        write_json(run / "manifest.json", meta)
        (run / "failure.txt").write_text(traceback.format_exc(), encoding="utf-8")
        if is_oom:
            raise RuntimeError(f"The reduced 8B pilot did not fit. No base weights were modified. Failure report: {run}. Do not infer a training-time estimate from this failure.") from error
        raise
    finally:
        del model, optimizer
        gc.collect()
        torch.cuda.empty_cache()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="experiments/facebook/config.laptop.json")
    parser.add_argument("--scale", choices=("pilot", "matched"), default="pilot")
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--execute-training", action="store_true")
    args = parser.parse_args(argv)
    if not args.execute_training:
        parser.error("No training started. Pass --execute-training to run the laptop feasibility pilot")
    config = load_config(args.config)
    maximum = args.max_steps if args.max_steps is not None else int(config["laptop"]["default_max_steps"])
    print(train_laptop(config, scale=args.scale, max_steps=maximum, execute_training=True))


if __name__ == "__main__":
    main()
