# Cloud pilot: commands to use later

These are instructions, not an executed run. No GPU has been provisioned, no
training has started, and no feasibility or speed measurement exists yet.

Use one CUDA GPU with at least about 24 GB of physical VRAM for the initial
recipe, preferably 48 GB for more headroom, and at least 32 GB host RAM. The
script guards at 20 GiB of reported VRAM; this is a starting requirement, not a
claim that every 24 GB configuration will fit. The laptop's 6 GB training setup
is unvalidated and is blocked unless deliberately overridden.

1. Copy this repository to the cloud machine. Install a compatible CUDA PyTorch
   build and the pinned versions in `model/requirements.txt`. Do not replace a
   working CUDA build with a CPU wheel. Provisioning and installation remain
   manual and are not performed by these scripts.
2. Stage the original Facebook JSONL files and images on the GPU machine's local
   SSD. Preserve their relative paths. Copy the prepared split files, manifest
   and review evidence unchanged. Do not train over a slow mounted Drive path.
3. Make a separate configuration copy with the cloud-local `model.base_dir`,
   `data.raw_root`, `data.harmonised_file`, `data.manifest_dir` and
   `paths.runs_root`. Obtain the same pinned Qwen revision already used in the
   project: `0c351dd01ed87e9c1b53cbc748cba10e6187ff3b`. These scripts do not
   automatically download weights. Keep output runs outside `model.base_dir`.
4. Complete the prepared split review before loading a model. Moving the
   manifest does not authorize changing its hashed record files. If your
   configuration uses relative paths, follow the main experiment README's path
   resolution rules when copying it.

From the repository root, after reviewing the configuration and costs:

```sh
# At most one epoch of 256 frozen training examples; no test examples are read.
python -m experiments.facebook.train --config experiments/facebook/config.cloud.json --scale pilot --max-steps 16 --execute-training

# Matched-label-budget arm: same 16 labeled training examples as the WSP arm.
python -m experiments.facebook.train --config experiments/facebook/config.cloud.json --scale matched --execute-training

# Only after validation and pilot measurements justify scaling: one epoch.
python -m experiments.facebook.train --config experiments/facebook/config.cloud.json --scale full --execute-training
```

Pass `--hourly-gpu-price YOUR_ACTUAL_PRICE` to record an estimate from the
observed optimizer-step timing. The report gives peak allocated/reserved CUDA
memory, step durations, validation time, adapter bytes and a one-epoch compute
projection. It excludes transfer, storage, provisioning and interruptions; it
does not promise a fixed cost. The first steps can be slower than steady state.

Before scaling, inspect `loss_mask_preflight.json` for both classes, finite
losses and prompt/visual tokens masked as `-100`; check training losses,
validation loss, memory headroom and checkpoint files. Then run the separate
classification evaluator on the fixed validation sample and compare macro-F1,
per-class precision/recall and invalid responses against the unmodified model.
Validation loss selects an SFT checkpoint; it is not classification accuracy.
Do not use the test set to decide whether to scale or choose a checkpoint.

Each invocation creates a separate run directory. `checkpoints/` contains
Trainer checkpoints, `adapter/` contains only the selected LoRA weights and
configuration, and `processor/` records image/tokenizer processing. The original
17.5 GB checkpoint is neither overwritten nor copied into the final adapter.
Copy the small run artifacts back to `data/WEIGHTS` after
training and before releasing ephemeral cloud storage. Never delete the local
cloud copy until the returned artifacts have been verified.

Reference implementation and training guidance:
[Qwen3-VL fine-tuning](https://github.com/QwenLM/Qwen3-VL/tree/main/qwen-vl-finetune),
[PEFT checkpoint format](https://huggingface.co/docs/peft/developer_guides/checkpoint).
