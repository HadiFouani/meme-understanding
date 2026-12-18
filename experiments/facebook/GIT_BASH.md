# Git Bash: laptop workflow, steps 0–4

These numbers refer to the execution stages in the experiment README:
**stage 3 is the QLoRA pilot**. The commands below have not been executed.

Run from the repository root with Python on PATH or set FB_PYTHON.
All paths are quoted for spaces; no PowerShell syntax is needed.

## Local checkpoint cache after the Drive tensor-read error

The laptop profile now stages the active Qwen checkpoint on the local SSD.
Direct tensor slicing on the streamed Drive mount failed with Windows
`Incorrect function (os error 1)`; this is a file-read failure, not proof of bad
model labels or insufficient GPU memory. A virtual-filesystem read limitation
is the working diagnosis, not a confirmed cause. No original files were deleted.

Before stage 2 (and before laptop QLoRA or WSP), run once:

```bash
bash experiments/facebook/run_gitbash.sh cache-model
```

This sequentially copies the existing approximately 17.5-GB checkpoint from the configured model directory
to `model/local_cache/qwen3_vl_8b/<revision>/`, along with processor/tokenizer
metadata. It downloads nothing directly from Hugging Face and never loads Qwen.
Drive itself may fetch streamed source bytes. Each shard is verified against
its pinned SHA256 before it is accepted. Partial copies resume on rerunning the
same command; checksum failures preserve the source and local evidence. A
completed cache is reused across later quick/matrix runs. Those commands still
reload the model into RAM/VRAM on each invocation, but from SSD.

After it reports `SSD checkpoint verified`, run:

```bash
bash experiments/facebook/run_gitbash.sh 2 quick
```

There is no need to rerun the dataset audit/freeze. Cache copying may take time
on a slow Drive connection, but gives byte progress and avoids another model
load failing halfway through a streamed tensor read. The original weights and
datasets remain on Drive; only the active model has an additional local copy.
The cache requires roughly 17.6 GB of extra local disk space, excluding Drive's
own caching.

The staging code and small-file regression tests have been supplied, not run.
Full model loading from the SSD cache remains to be verified. The default
safetensors file backend uses memory mapping:
[safetensors documentation](https://huggingface.co/docs/safetensors/api/torch).

**Current first-baseline protocol:** `config.laptop.json` now selects official
`train` / `dev_unseen` / `test_unseen` partitions, stored in `prepared_official/`.
It reuses the completed audit in `prepared/`. No template/near-duplicate review
is required for this arm. Shared templates are not automatically duplicates.
Exact overlap is excluded from training; validation copies overlapping final
test are excluded, while eligible released final-test rows/IDs are retained.
Reports record exclusions and FG disagreements, with original FHM labels as
authority. This changes the earlier strict workflow described below.

If you already completed stage 1 audit, the next two commands are:

```bash
bash experiments/facebook/run_gitbash.sh 1 freeze
bash experiments/facebook/run_gitbash.sh 2 quick
```

Run the second command only after the first prints `ready`. Do not repeat the
image audit or fill the 7,546 template-review rows for this official baseline.
The old strict bundle and its unreviewed files are preserved. The original
`config.json` still defines the separate strict experiment.

## Laptop profile

`config.laptop.json` inherits the original configuration. It uses the installed
Qwen3-VL-8B checkpoint, keeps its original weights untouched, and stores new runs
under `data/WEIGHTS/experiments/facebook_laptop`.

The experimental QLoRA recipe in `train_laptop.py` uses:

- Four-bit NF4 weights, FP16 computation and images around 256 x 256 pixels.
- Rank-4 adapters on q/v projections of the final four language layers.
- Frozen vision encoder, connector, embeddings and base weights.
- Microbatch 1, accumulation 4, sequence length capped at 1,024 without truncation.
- A frozen CPU output head with explicit differentiable CPU/GPU transfers.
  Only response-position logits are computed; prompt/image tokens stay masked.
- No inference-only auto-offload training, no generic FP32 expansion of the
  large embedding matrix, and no automatic GPU/cloud/model download fallback.
- A short manual optimizer loop, avoiding Trainer moving the CPU head to GPU.

This is a modified, restricted QLoRA recipe rather than the original cloud
configuration. It is a **feasibility attempt, not a guarantee of fitting 6 GB**.
CPU RAM can also be limiting. Reducing adapter size does not remove base-model
memory requirements. If an out-of-memory error occurs, inspect the printed run
directory's failure report; do not keep increasing the training size.

The profile requests 32 fixed validation examples at preparation, rather than
128. Quick prompting therefore makes 64 query generations; the full matrix
makes 384. If you already froze a ready bundle with another size, its existing
counts remain authoritative. Keep that bundle or select a new `manifest_dir`
before preparing a new version. Do not delete/rewrite frozen splits to change
results. Use the same image profile and frozen sample for each comparison.

## 0. Check the environment and synthetic tests

```bash
bash experiments/facebook/run_gitbash.sh 0
```

This runs synthetic protocol/CPU tests and prints the Python executable, CUDA
availability, GPU name and VRAM. It does not load Qwen, scan Drive datasets or
train a real model. CPU tests cover response-loss shifting and the CPU head's
input gradient. An actual cross-device backward pass is checked only by stage 3.

Equivalent interpreter, if calling a Python command directly:

```bash
python -m unittest experiments.facebook.tests.test_protocol experiments.facebook.tests.test_laptop
```

## 1. Audit data, review groups, freeze splits

```bash
bash experiments/facebook/run_gitbash.sh 1 audit
bash experiments/facebook/run_gitbash.sh 1 review-files
```

For the **strict protocol** only: the first command scans the original Facebook images and writes a `needs_review`
bundle. The second copies review templates into `experiments/facebook/reviews/`
without overwriting existing edits. Inspect `prepared/conflicts.jsonl`, image
failures and image/group audit material. Open the review files in VS Code:

```bash
code experiments/facebook/reviews/near_duplicate_review.csv
code experiments/facebook/reviews/template_review.json
```

Review every candidate pair; record `same_meme`, `same_template`, `different` or
`uncertain`, reviewer and preserved audit fingerprint. Review template families
across the full image population, record their members and method in the JSON,
and only then mark that review completed. Do not simply replace empty decisions
with `different`, or mark the JSON complete without review.

After completing review in the strict protocol (or immediately after a completed
audit in the official protocol):

```bash
bash experiments/facebook/run_gitbash.sh 1 freeze
```

`freeze` now reuses the completed audit rather than decoding/hashing images
again. It checks source-annotation hashes and image size/modification times,
then applies your review decisions and rebuilds the splits. A completed audit
from the older script can be recovered from its original saved fingerprint.
Let any running audit finish first. Missing/incomplete/changed audit evidence
causes an error; freeze never silently starts another long scan. Metadata checks
can still take time on Drive and do not prove image contents unchanged when both
size and timestamps are preserved. Images are checked against their frozen pixel
hashes when later loaded for experiments. For a deliberate fresh content audit,
use `1 audit` before freezing a new ready bundle.

Continue only when the printed status is `ready`. The same source labels,
quarantine, groupwise validation and final-test protections apply as documented
in the main README. A ready bundle is immutable; stage 1 refuses to overwrite it.

## 2. Run the baseline on validation

Start with one wording and one balanced demonstration pair:

```bash
bash experiments/facebook/run_gitbash.sh 2 quick
```

After that succeeds, the optional full predeclared wording/pair matrix is:

```bash
bash experiments/facebook/run_gitbash.sh 2 matrix
```

Record the printed run directory. Predictions, metrics and invalid-response
counts go there. No final-test images are used. Image/OCR inputs are passed as
actual decoded pixels and text; reference labels are never query inputs.

## 3. Try laptop QLoRA, then evaluate

Adapter evaluation now passes an explicit PEFT device map matching the loaded
base (Qwen body on GPU, output head on CPU on the low-memory configuration). This avoids PEFT
recalculating placement from remaining free VRAM and incorrectly requesting
disk offload for most decoder layers. An `offload_dir` is not added as a way to
mask this placement error; no retraining or new adapter is needed for this fix.

Close the interactive Qwen app or any other GPU model first so its weights do
not occupy the GPU in parallel. Keep Drive connected and the laptop plugged in.

Run **two optimizer updates**, up to eight training images, first:

```bash
bash experiments/facebook/run_gitbash.sh 3 check
```

This loads the reduced recipe, verifies finite two-class forward losses and
response masking, then requires finite nonzero adapter gradients before an
optimizer update. It reports actual time and peak GPU allocation. It saves a
small adapter separately if successful. This is a real training attempt.

Only if that succeeds, start a fresh 32-image pilot, eight optimizer updates,
at most one epoch:

```bash
bash experiments/facebook/run_gitbash.sh 3 pilot
```

Inspect the new run's `loss_mask_preflight.json`, `step_measurements.json`,
`training_report.json` and `manifest.json`. The report includes measured
seconds/image and an arithmetic full-training estimate, with explicit excluded
overheads. Eight validation examples supply a small loss check; the separate
classification evaluator still uses the same main validation sample as the
baseline. The laptop recipe saves its final adapter rather than choosing among
multiple checkpoints. No full training run starts automatically.

Use the **actual** adapter path printed by the successful run:

```bash
bash experiments/facebook/run_gitbash.sh 3 evaluate "data/WEIGHTS/experiments/facebook_laptop/ACTUAL_RUN/adapter"
```

Replace `ACTUAL_RUN` with the real nested run path, including its kind and
timestamp. This compares zero/two-shot adapter behaviour with stage 2 quick on
the same examples, wording, image budget and demonstration pair. No CPU head
wrapper is saved into the adapter; evaluation loads the usual local Qwen base
plus the small LoRA file. Base weights are neither merged nor overwritten.

## 4. Optional matched-16-example comparison and WSP

After a successful laptop memory test, these three arms share the same sixteen
training-example IDs. Run them separately, inspecting each result:

```bash
# Sixteen labelled demonstrations in the prompt; no training.
bash experiments/facebook/run_gitbash.sh 4 prompting

# One epoch over those same sixteen examples; four optimizer updates.
bash experiments/facebook/run_gitbash.sh 4 qlora

# Optional WSP: start only when you can work on the editor loop immediately.
bash experiments/facebook/run_gitbash.sh 4 wsp-start
```

Evaluate the matched adapter using stage `3 evaluate` with its actual path. The
16-shot prompt can have a higher inference memory peak than the two-shot prompt;
it can still fail on a 6-GB GPU even if stage 2 succeeds.

WSP uses the unchanged budgeted workflow and floating-point language norm scope
from the main README. Opening the editor packet does not automatically call an
editor: supply its prompt/actual training images and inspect its proposed JSON
patch manually. Model loading and editor interaction count toward the run's
30-minute elapsed budget; starting a new command does not reset it. If that
budget expires before a useful candidate, record an unsuccessful experiment.

Using the printed WSP run path and an editor-created candidate:

```bash
bash experiments/facebook/run_gitbash.sh 4 wsp-evaluate "runs/wsp_run" "runs/candidate.json"
bash experiments/facebook/run_gitbash.sh 4 wsp-select "runs/wsp_run"
```

No full dataset training or final-test evaluation is included in stages 0–4.
Validation-supported scaling, frozen final selection and explanation review are
separate commands in the main README. This profile and its new synthetic tests
have not been executed as part of preparing these files.

Technical references: [Qwen forward API](https://huggingface.co/docs/transformers/model_doc/qwen3_vl),
[bitsandbytes quantization](https://huggingface.co/docs/transformers/quantization/bitsandbytes).
The differentiable CPU-head/manual-loop recipe is project-specific and remains
unvalidated; it is not presented as a publisher-tested 6-GB configuration.
