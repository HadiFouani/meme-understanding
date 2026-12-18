"""SFT construction only. Nothing here calls trainer.train()."""
import json
from .architectures import make_messages
from .adaptation import apply_strategy
from .data import validate_partitions
from .registry import spec_for
from .storage import new_run


class ResponseOnlyCollator:
    """One image per microbatch, verified response boundary, no visual-token truncation."""
    def __init__(self, processor, max_length=4096):
        self.processor, self.max_length = processor, max_length

    def __call__(self, examples):
        import torch
        if len(examples) != 1:
            raise ValueError("Initial VLM setup uses batch_size=1; use gradient accumulation")
        example = examples[0]
        label = example["label"]
        if type(label) is not bool:
            raise ValueError("Unknown labels cannot become SFT targets")
        messages = make_messages(example["image"])
        answer = json.dumps({"label": "hateful" if label else "non-hateful"})
        completed = messages + [{"role": "assistant", "content": [{"type": "text", "text": answer}]}]
        prefix = self.processor.apply_chat_template(messages, add_generation_prompt=True,
            tokenize=True, return_dict=True, return_tensors="pt")
        batch = self.processor.apply_chat_template(completed, add_generation_prompt=False,
            tokenize=True, return_dict=True, return_tensors="pt")
        prompt_ids, ids = prefix["input_ids"][0], batch["input_ids"][0]
        n = len(prompt_ids)
        if len(ids) > self.max_length:
            raise ValueError("Example exceeds max_sequence_length; adjust image resolution or context budget explicitly, never truncate visual tokens")
        if n >= len(ids) or not torch.equal(prompt_ids, ids[:n]):
            raise ValueError("Processor does not preserve the prompt prefix; verify response masking for this checkpoint")
        labels = batch["input_ids"].clone()
        labels[:, :n] = -100
        if "attention_mask" in batch:
            labels[batch["attention_mask"] == 0] = -100
        if not (labels != -100).any():
            raise ValueError("No response tokens remain for supervision")
        batch["labels"] = labels
        return batch


def build_trainer(model, processor, name, train, validation, config, *, strategy=None):
    """Prepare Trainer and a unique Drive run. Caller decides when to start training."""
    if not config.get("training_enabled"):
        raise RuntimeError("Training is disabled in model/settings.json; this preparation task does not enable it")
    from transformers import Trainer, TrainingArguments
    if config["task"] != "labels.identity_hate":
        raise NotImplementedError("Define a task-specific prompt before training another semantic label")
    if spec_for(name).custom_code:
        raise NotImplementedError("Validate Phi-4's dedicated publisher training stack first")
    if train.task != config["task"] or validation.task != train.task:
        raise ValueError("Train, validation and configured target tasks must match")
    validate_partitions(train, validation)
    strategy = strategy or config["default_strategy"]
    model = apply_strategy(model, name, strategy, config)
    run = new_run(name, train.source_names, strategy, config)
    provenance = {
        "model": name, "repo_id": spec_for(name).repo_id, "revision": spec_for(name).revision,
        "datasets": sorted(train.source_names), "strategy": strategy, "settings": config,
        "task": train.task, "train_counts": train.counts, "val_counts": validation.counts,
        "train_files": sorted({str(p.resolve()) for p, _ in train.rows}),
        "val_files": sorted({str(p.resolve()) for p, _ in validation.rows}),
        "dedup_limitation": "Checks known exact image groups only; full fresh/near-duplicate audit is not complete",
        "checkpoint_kind": "adapter" if hasattr(model, "peft_config") else "full_model",
    }
    (run / "manifest.json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    cfg = config["sft"]
    args = TrainingArguments(
        output_dir=str(run / "checkpoints"), overwrite_output_dir=False,
        num_train_epochs=cfg["epochs"], learning_rate=cfg["learning_rate"],
        per_device_train_batch_size=1, per_device_eval_batch_size=1,
        gradient_accumulation_steps=cfg["gradient_accumulation_steps"],
        gradient_checkpointing=cfg["gradient_checkpointing"],
        gradient_checkpointing_kwargs={"use_reentrant": False},
        eval_strategy="epoch", save_strategy="epoch", save_total_limit=cfg["save_total_limit"],
        load_best_model_at_end=True, metric_for_best_model="eval_loss", greater_is_better=False,
        prediction_loss_only=True, remove_unused_columns=False, report_to="none",
        fp16=config["dtype"] == "float16", bf16=config["dtype"] == "bfloat16",
        seed=config["seed"], data_seed=config["seed"], dataloader_num_workers=0,
        label_names=["labels"], optim="adamw_torch")
    trainer = Trainer(model=model, args=args, train_dataset=train, eval_dataset=validation,
        data_collator=ResponseOnlyCollator(processor, cfg["max_sequence_length"]), processing_class=processor)
    return trainer, run, provenance
