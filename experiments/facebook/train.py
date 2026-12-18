"""Explicit, adapter-only QLoRA runs for the original Facebook binary task.

Importing this module does not import torch, load a model, read a corpus, create
outputs, or start training. Run it as ``python -m experiments.facebook.train``
only after preparing and reviewing the fixed data manifest. Training additionally
requires ``--execute-training``. No inference or test-set evaluation is performed
by this script.
"""
from __future__ import annotations

import argparse
import importlib.metadata
import json
import math
from pathlib import Path
import statistics
import time
import traceback


class BinaryDataset:
    """Keep original annotations in memory; decode each image in the collator."""

    def __init__(self, rows):
        self.rows = list(rows)
        if not self.rows:
            raise ValueError("The selected training/validation subset is empty")
        for row in self.rows:
            if type(row.get("label")) is not int or row["label"] not in (0, 1):
                raise ValueError(f"{row.get('id')}: original binary label must be integer 0 or 1")

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        return self.rows[index]


class BinaryResponseCollator:
    """Supervise the answer and end token only; never truncate image tokens."""

    def __init__(self, processor, config):
        self.processor = processor
        self.config = config
        self.max_length = int(config["training"]["max_sequence_length"])
        self.last_preview = None

    def __call__(self, examples):
        import torch
        from .data import load_image
        from .prompts import answer, messages

        if len(examples) != 1:
            raise ValueError("The verified response mask requires microbatch size 1")
        row = examples[0]
        if type(row.get("label")) is not int or row["label"] not in (0, 1):
            raise ValueError("Unknown, Boolean, AI-derived or non-binary labels cannot be targets")
        expected = answer(row["label"])
        image = load_image(row, self.config)
        try:
            prompt = messages(image, row.get("text", ""), variant="standard", explain=False)
            completed = prompt + [{"role": "assistant", "content": [{"type": "text", "text": expected}]}]
            prefix = self.processor.apply_chat_template(
                prompt, add_generation_prompt=True, tokenize=True,
                return_dict=True, return_tensors="pt",
            )
            batch = self.processor.apply_chat_template(
                completed, add_generation_prompt=False, tokenize=True,
                return_dict=True, return_tensors="pt",
            )
        finally:
            image.close()

        prefix_ids = prefix["input_ids"][0]
        ids = batch["input_ids"][0]
        boundary = len(prefix_ids)
        if len(ids) > self.max_length:
            raise ValueError(
                f"{row['id']}: {len(ids)} tokens exceed {self.max_length}. "
                "Adjust the explicit pixel/context budget; visual tokens are never truncated."
            )
        if boundary >= len(ids) or not torch.equal(prefix_ids, ids[:boundary]):
            raise ValueError(f"{row['id']}: chat template does not preserve the exact prompt prefix")
        labels = batch["input_ids"].clone()
        labels[:, :boundary] = -100
        if "attention_mask" in batch:
            labels[batch["attention_mask"] == 0] = -100
        if not bool((labels != -100).any()):
            raise ValueError(f"{row['id']}: response has no supervised tokens")
        if not bool((labels[:, :boundary] == -100).all()):
            raise AssertionError("Prompt/image token masking failed")
        tokenizer = self.processor.tokenizer
        for token in ("<|image_pad|>", "<|video_pad|>", "<|vision_start|>", "<|vision_end|>"):
            token_id = tokenizer.convert_tokens_to_ids(token)
            if isinstance(token_id, int) and token_id != tokenizer.unk_token_id:
                if bool((labels == token_id).any()):
                    raise AssertionError(f"Visual token {token} is incorrectly supervised")
        batch["labels"] = labels
        self.last_preview = {
            "id": row["id"], "label": row["label"], "expected_answer": expected,
            "sequence_tokens": len(ids), "masked_prompt_tokens": boundary,
            "supervised_tokens": int((labels != -100).sum().item()),
            "supervised_text": tokenizer.decode(labels[labels != -100].tolist(), skip_special_tokens=False),
            "prompt_prefix_verified": True, "prompt_and_visual_tokens_masked": True,
        }
        return batch


def _balance(rows):
    return {"non_hateful": sum(r["label"] == 0 for r in rows), "hateful": sum(r["label"] == 1 for r in rows)}


def _check_datasets(training, validation):
    for name, rows in (("training", training), ("validation", validation)):
        if not rows or set(r.get("label") for r in rows) != {0, 1}:
            raise ValueError(f"{name} must have both original binary classes")
        if len({r["id"] for r in rows}) != len(rows):
            raise ValueError(f"{name} contains repeated source IDs")
        if any(not r.get("group_id") for r in rows):
            raise ValueError(f"{name} contains an ungrouped example")
    if {r["id"] for r in training} & {r["id"] for r in validation}:
        raise ValueError("Training and validation share IDs")
    if {r["group_id"] for r in training} & {r["group_id"] for r in validation}:
        raise ValueError("Training and validation share duplicate/template groups")


def _apply_language_adapters(model, config):
    from model.adaptation import apply_strategy

    cfg = config["training"]
    adapted = apply_strategy(model, config["model"]["name"], "lora_lm", {
        "lora": {"r": int(cfg["lora_rank"]), "alpha": int(cfg["lora_alpha"]),
                 "dropout": float(cfg["lora_dropout"])},
        "sft": {"gradient_checkpointing": True},
    })
    trainable = [(name, p) for name, p in adapted.named_parameters() if p.requires_grad]
    if not trainable:
        raise ValueError("No language adapter parameters were created")
    for name, _ in trainable:
        if "lora_" not in name or ".language_model." not in name:
            raise AssertionError(f"A non-language-adapter parameter is trainable: {name}")
    if any(p.requires_grad for name, p in adapted.named_parameters() if ".visual." in name):
        raise AssertionError("Vision encoder/connector must remain frozen")
    adapted.config.use_cache = False
    return adapted, {
        "trainable_parameters": sum(p.numel() for _, p in trainable),
        "trainable_parameter_names": [name for name, _ in trainable],
        "vision_and_connector_frozen": True,
        "base_parameters_frozen": True,
    }


def _preflight(model, processor, collator, rows, run, device):
    """Prove both labels have response-only supervision and a finite forward loss."""
    import torch
    from .common import write_json

    previews = []
    previous_mode = model.training
    model.eval()
    try:
        for label in (0, 1):
            row = next(r for r in rows if r["label"] == label)
            batch = collator([row])
            preview = dict(collator.last_preview)
            batch = {key: value.to(device) if hasattr(value, "to") else value for key, value in batch.items()}
            with torch.no_grad():
                output = model(**batch)
            loss = float(output.loss.detach().float().cpu())
            if not math.isfinite(loss):
                raise FloatingPointError(f"{row['id']}: non-finite preflight loss")
            preview["forward_loss"] = loss
            previews.append(preview)
            del batch, output
    finally:
        model.train(previous_mode)
    write_json(run / "loss_mask_preflight.json", {"passed": True, "examples": previews})
    return previews


def _packages():
    result = {}
    for name in ("torch", "transformers", "peft", "accelerate", "bitsandbytes", "Pillow"):
        try:
            result[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            result[name] = "not_installed"
    return result


def train(config, *, scale="pilot", execute_training=False, max_steps=None,
          allow_small_gpu=False, hourly_gpu_price=None):
    """Run only after an explicit invocation; never alter the pinned base weights."""
    if not execute_training:
        raise RuntimeError("Preparation only. Supply --execute-training explicitly when ready to run.")
    if scale not in ("pilot", "matched", "full"):
        raise ValueError("scale must be pilot, matched or full")
    if scale == "full" and max_steps is not None:
        raise ValueError("The first full run is one epoch; --max-steps applies only to pilot/matched runs")
    if max_steps is not None and max_steps < 1:
        raise ValueError("--max-steps must be positive")
    if hourly_gpu_price is not None and (not math.isfinite(hourly_gpu_price) or hourly_gpu_price < 0):
        raise ValueError("Hourly GPU price must be a finite, nonnegative number")

    from .common import file_sha256, new_run, validate_output_path, write_json
    from .data import load_manifest, load_rows

    directory = Path(config["data"]["manifest_dir"])
    manifest = load_manifest(directory, require_ready=True)
    manifest_hash = file_sha256(directory / "manifest.json")
    subset = {"pilot": "pilot_train", "matched": "matched_train", "full": "train"}[scale]
    training_rows = load_rows(directory, subset)
    validation_rows = load_rows(directory, "baseline_val")
    _check_datasets(training_rows, validation_rows)
    base_dir = Path(config["model"]["base_dir"])
    validate_output_path(Path(config["paths"]["runs_root"]), base_dir)

    import torch
    from transformers import Trainer, TrainerCallback, TrainingArguments, set_seed
    from .runtime import load_qwen

    if not torch.cuda.is_available():
        raise RuntimeError("QLoRA requires a CUDA GPU; CPU/offloaded training is not supported")
    if int(__import__("os").environ.get("WORLD_SIZE", "1")) != 1:
        raise RuntimeError("This pilot is a single-GPU recipe; multi-GPU execution is not configured")
    gpu = torch.cuda.get_device_properties(torch.cuda.current_device())
    total_gib = gpu.total_memory / (1024 ** 3)
    minimum = float(config["training"].get("min_vram_gb", 20))
    if total_gib < minimum and not allow_small_gpu:
        raise RuntimeError(
            f"GPU has {total_gib:.1f} GiB; the prepared pilot guard is {minimum:g} GiB. "
            "The laptop's 6 GiB training feasibility is unvalidated. "
            "Only use --allow-small-gpu for a deliberate memory experiment."
        )
    seed = int(config["data"]["seed"])
    set_seed(seed)
    run = new_run(config, "qlora_" + scale)
    validate_output_path(run, base_dir)
    cfg = config["training"]
    accumulation = int(cfg["gradient_accumulation_steps"])
    if accumulation < 1:
        raise ValueError("gradient_accumulation_steps must be positive")
    epoch_steps = math.ceil(len(training_rows) / accumulation)
    requested_steps = max_steps if max_steps is not None else int(cfg.get("pilot_max_steps", 32))
    step_limit = -1 if scale == "full" else min(requested_steps, epoch_steps)
    interval = max(1, min(8, step_limit)) if step_limit > 0 else None
    base_fingerprint = {
        name: file_sha256(base_dir / name)
        for name in ("config.json", "model.safetensors.index.json") if (base_dir / name).is_file()
    }
    provenance = {
        "status": "initializing", "experiment": "facebook_original_binary",
        "task": "original_fhm_hate_0_1", "scale": scale, "seed": seed,
        "config": config, "prepared_manifest_sha256": manifest_hash,
        "prepared_file_hashes": manifest.get("files", {}),
        "training_subset": subset, "validation_subset": "baseline_val",
        "training_ids": [r["id"] for r in training_rows],
        "validation_ids": [r["id"] for r in validation_rows],
        "training_balance": _balance(training_rows), "validation_balance": _balance(validation_rows),
        "source_refs": {r["id"]: r.get("source_refs", []) for r in training_rows},
        "training_image_sha256": {r["id"]: r.get("image_sha256") for r in training_rows},
        "group_ids": {r["id"]: r["group_id"] for r in training_rows},
        "base_model_dir": str(base_dir), "base_metadata_sha256": base_fingerprint,
        "checkpoint_kind": "peft_adapter_only", "base_weights_modified": False,
        "epochs": 1, "effective_batch_size": accumulation,
        "max_steps": step_limit, "gpu": gpu.name, "gpu_total_gib": total_gib,
        "versions": _packages(), "test_data_loaded": False,
        "execution_authorized_by": "explicit --execute-training for this invocation",
    }
    write_json(run / "manifest.json", provenance)

    class StepMeasurements(TrainerCallback):
        def __init__(self):
            self.started = None
            self.steps = []

        def on_step_begin(self, args, state, control, **kwargs):
            torch.cuda.synchronize()
            self.started = time.perf_counter()
            # Frozen visual modules stay in evaluation mode during training.
            for name, module in kwargs["model"].named_modules():
                if name.endswith("model.visual"):
                    module.eval()

        def on_step_end(self, args, state, control, **kwargs):
            torch.cuda.synchronize()
            if self.started is not None:
                self.steps.append({
                    "optimizer_step": int(state.global_step),
                    "seconds": time.perf_counter() - self.started,
                    "cuda_allocated_gib": torch.cuda.memory_allocated() / (1024 ** 3),
                    "cuda_peak_allocated_gib": torch.cuda.max_memory_allocated() / (1024 ** 3),
                })
                write_json(run / "step_measurements.json", self.steps)

    started = time.perf_counter()
    try:
        load_started = time.perf_counter()
        model, processor = load_qwen(config, for_training=True)
        if not getattr(model, "is_loaded_in_4bit", False):
            raise RuntimeError("QLoRA requires a four-bit NF4 base model")
        device_map = getattr(model, "hf_device_map", {})
        if any(str(device) in ("cpu", "disk") for device in device_map.values()):
            raise RuntimeError("Inference-style CPU/disk offloading is forbidden for training")
        model, adapter_report = _apply_language_adapters(model, config)
        load_seconds = time.perf_counter() - load_started
        provenance.update(adapter_report)
        provenance["model_load_and_adapter_seconds"] = load_seconds
        write_json(run / "manifest.json", provenance)
        collator = BinaryResponseCollator(processor, config)
        _preflight(model, processor, collator, training_rows, run, torch.device("cuda", torch.cuda.current_device()))
        torch.cuda.reset_peak_memory_stats()
        measurements = StepMeasurements()
        dtype = config["model"]["dtype"]
        args = TrainingArguments(
            output_dir=str(run / "checkpoints"), overwrite_output_dir=False,
            num_train_epochs=1, max_steps=step_limit,
            learning_rate=float(cfg["learning_rate"]),
            per_device_train_batch_size=1, per_device_eval_batch_size=1,
            gradient_accumulation_steps=accumulation,
            gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False},
            eval_strategy="steps" if interval else "epoch",
            save_strategy="steps" if interval else "epoch",
            eval_steps=interval, save_steps=interval or 500,
            save_total_limit=int(cfg["save_total_limit"]),
            load_best_model_at_end=True, metric_for_best_model="eval_loss", greater_is_better=False,
            prediction_loss_only=True, remove_unused_columns=False, label_names=["labels"],
            report_to="none", fp16=dtype == "float16", bf16=dtype == "bfloat16",
            seed=seed, data_seed=seed, dataloader_num_workers=0,
            optim="adamw_torch", logging_steps=1,
            # A one-step matched run must not spend its only update at zero LR.
            warmup_ratio=0.0 if scale == "matched" or 0 < step_limit <= 2 else 0.03,
        )
        trainer = Trainer(
            model=model, args=args, train_dataset=BinaryDataset(training_rows),
            eval_dataset=BinaryDataset(validation_rows), data_collator=collator,
            processing_class=processor, callbacks=[measurements],
        )
        provenance["status"] = "training"
        write_json(run / "manifest.json", provenance)
        result = trainer.train()
        evaluation_started = time.perf_counter()
        validation_metrics = trainer.evaluate()
        validation_seconds = time.perf_counter() - evaluation_started
        save_started = time.perf_counter()
        adapter_dir = run / "adapter"
        validate_output_path(adapter_dir, base_dir)
        trainer.model.save_pretrained(adapter_dir, safe_serialization=True)
        processor.save_pretrained(run / "processor")
        save_seconds = time.perf_counter() - save_started
        if not (adapter_dir / "adapter_config.json").is_file():
            raise AssertionError("The final checkpoint is not a PEFT adapter")
        if (adapter_dir / "model.safetensors").exists() or (adapter_dir / "model.safetensors.index.json").exists():
            raise AssertionError("A full-model checkpoint was unexpectedly saved")
        if file_sha256(directory / "manifest.json") != manifest_hash:
            raise RuntimeError("The prepared split manifest changed while training")
        for name, digest in base_fingerprint.items():
            if file_sha256(base_dir / name) != digest:
                raise RuntimeError("Pinned base model metadata changed during training")

        full_count = len(load_rows(directory, "train"))
        durations = [row["seconds"] for row in measurements.steps]
        mean_step = statistics.mean(durations) if durations else None
        full_steps = math.ceil(full_count / accumulation)
        estimate_seconds = (
            mean_step * full_steps + validation_seconds + save_seconds + load_seconds
            if mean_step is not None else None
        )
        report = {
            "train_metrics": result.metrics, "validation_metrics": validation_metrics,
            "best_checkpoint": trainer.state.best_model_checkpoint,
            "best_validation_loss": trainer.state.best_metric,
            "global_steps": int(trainer.state.global_step), "completed_epochs": trainer.state.epoch,
            "wall_seconds": time.perf_counter() - started,
            "validation_seconds": validation_seconds, "final_save_seconds": save_seconds,
            "optimizer_step_seconds_mean": mean_step,
            "optimizer_step_seconds_median": statistics.median(durations) if durations else None,
            "cuda_peak_allocated_gib": torch.cuda.max_memory_allocated() / (1024 ** 3),
            "cuda_peak_reserved_gib": torch.cuda.max_memory_reserved() / (1024 ** 3),
            "adapter_bytes": sum(p.stat().st_size for p in adapter_dir.rglob("*") if p.is_file()),
            "full_one_epoch_estimate": {
                "training_examples": full_count, "optimizer_steps": full_steps,
                "seconds": estimate_seconds,
                "hourly_gpu_price": hourly_gpu_price,
                "estimated_gpu_cost": estimate_seconds / 3600 * hourly_gpu_price
                if estimate_seconds is not None and hourly_gpu_price is not None else None,
                "limitations": (
                    "Extrapolation from observed optimizer-step timings on this GPU and image budget. "
                    "Includes one measured validation pass, final adapter save and base load; "
                    "excludes data transfer, provisioning, storage, interruptions and extra evaluations. "
                    "Image/text length and first-step initialization affect throughput."
                ),
            },
            "classification_metrics": "Run the separate evaluator on validation; test remains unopened here.",
        }
        write_json(run / "training_report.json", report)
        provenance.update(status="complete", adapter_dir=str(adapter_dir),
                          best_checkpoint=trainer.state.best_model_checkpoint)
        write_json(run / "manifest.json", provenance)
        return run
    except Exception as error:
        provenance.update(status="failed", error_type=type(error).__name__, error=str(error))
        write_json(run / "manifest.json", provenance)
        (run / "failure.txt").write_text(traceback.format_exc(), encoding="utf-8")
        raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="experiments/facebook/config.json")
    parser.add_argument("--scale", choices=("pilot", "matched", "full"), default="pilot")
    parser.add_argument("--execute-training", action="store_true", help="Explicitly permit this invocation to load weights and train")
    parser.add_argument("--max-steps", type=int, help="Pilot/matched upper bound; never exceeds one epoch")
    parser.add_argument("--allow-small-gpu", action="store_true", help="Override the cloud-memory guard for a deliberate unvalidated experiment")
    parser.add_argument("--hourly-gpu-price", type=float, help="Your actual provider price; enables measured full-run cost projection")
    args = parser.parse_args(argv)
    if not args.execute_training:
        parser.error("No training started. Add --execute-training only when you intend to run.")
    from .common import load_config
    run = train(load_config(args.config), scale=args.scale, execute_training=args.execute_training,
                max_steps=args.max_steps, allow_small_gpu=args.allow_small_gpu,
                hourly_gpu_price=args.hourly_gpu_price)
    print(json.dumps({"run": str(run), "status": "complete"}))


if __name__ == "__main__":
    main()
