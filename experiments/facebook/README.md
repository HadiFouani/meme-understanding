# Facebook experiment guide

See the [case study](../../portfolio/README.md) for completed runs. The following instructions cover additional optional experiments.

**Git Bash on the low-memory configuration:** use [GIT_BASH.md](GIT_BASH.md) and
`run_gitbash.sh` for stages 0–4. Stage 3 there uses the new restricted laptop
pilot; the original cloud recipe below remains available.

The laptop profile now uses the official Facebook release partitions for the
first baseline, with documented exact-overlap exclusions and no template-review
gate. Its `prepared_official/` bundle is separate from the strict `prepared/`
bundle and reuses that completed image audit. `config.json` retains the strict
protocol described below; `config.laptop.json` explicitly selects `official`.

## What is covered

| Your step | Prepared implementation | Still to do when execution is authorised |
| --- | --- | --- |
| 1. Facebook-only data and original binary labels | `prepare.py`, `data.py` | Read sources; inspect quarantine/conflict reports |
| 2. Leakage-safe splits | Exact pixel audit, near-duplicate candidates, reviewed template families, frozen manifests | Perform the audit and review; freeze a `ready` bundle |
| 3. Zero/few-shot baseline | `prompts.py`, `baseline.py`, `metrics.py`, `select.py`, `explanations.py` | Run inference and review explanation evidence |
| 4. QLoRA script | `train.py`, shared `runtime.py` | Run the supplied checks and validate the training environment |
| 5. Small cloud pilot | Pilot command, loss-mask preflight, memory/speed/storage reports; `cloud.md` | Provision a GPU and actually measure the pilot |
| 6. Fine-tune and compare | One-epoch full command, adapter evaluation, frozen final selection, `compare.py` | Decide from validation whether to scale; train and evaluate |
| 7. Cross-dataset generalisation | Deferred | Build a separately reviewed, semantics-compatible external evaluation set |

WSP is an **optional additional comparison**, after the baseline and QLoRA pilot.
Its implementation is an exploratory, restricted norm-weight editor; it is not
a validated Qwen hateful-meme adaptation method or a reproduction of a paper.

## Data and experiment policy

- The target is the **original FHM `label` 0/1** from its five raw JSONL release
  files, not canonical `labels.identity_hate`, toxicity, or AI predictions.
- Original records and fine-grained source references are preserved. Conflicting
  original/FG labels, inconsistent source IDs, and contradictory exact copies
  are quarantined; labels are never silently overwritten. Related reviewed
  families of quarantined examples are also excluded under this strict protocol.
- Validation is reserved **from official training examples**, about 15% by
  reviewed group. Any family touching an official dev/test release is excluded
  from this training/derived-validation pool. Final evaluation uses the eligible
  original `test_unseen` examples. Exact copies are collapsed with provenance.
- This is a **stricter derived experiment**, not the unchanged official benchmark.
  Grouping/quarantine can change counts. Report actual frozen counts, exclusions
  and the protocol when comparing with published results.
- Images and source data stay on Drive. The prepared bundle contains JSONL
  references, image fingerprints, review evidence and split hashes, not another
  full image copy. Cloud staging can use the same image paths relative to a new
  `data.raw_root`.
- No split is advertised as reviewed merely because it was hashed. A first
  preparation normally produces `needs_review`; inference/training refuse it.
  Perceptual hashes generate candidates and cannot find every visual family.
- Classification inputs contain actual image pixels and OCR text. Targets,
  source labels, reference explanations and test answers are not query inputs.
- Pilot/matched training samples are balanced. Evaluation samples are
  proportionally stratified, approximately preserving partition prevalence.
  All samples are frozen before comparing methods.

## 0. Start in the repository and review configuration

Run commands **later**, from PowerShell in the repository root:

```powershell
$fbPython = 'python'
```

`config.json` points to the existing Qwen checkpoint and data on Drive. Relative
configuration paths resolve against this repository, regardless of shell cwd.
Runs default to `data/WEIGHTS/experiments/facebook`.
Original base weights remain under `WEIGHTS/base_models`; output paths inside
that checkpoint are refused. Nothing automatically downloads a model or rents
a GPU. `execution` fields record disabled defaults; the explicit command flags
authorise only that invocation and do not rewrite configuration.

Optional first check: synthetic tests, with no Drive access or real model load:

```powershell
& $fbPython -m unittest experiments.facebook.tests.test_protocol
```

These tests have been supplied but not run. A successful synthetic test does
not establish cloud training feasibility or annotation quality.

## 1. Audit sources and produce review material

```powershell
& $fbPython -m experiments.facebook.prepare --config experiments/facebook/config.json --execute-preparation
```

This is the first command that scans dataset images. Inspect the generated
`experiments/facebook/prepared/` bundle:

- `conflicts.jsonl`, `image_failures.jsonl`: exclusions and original evidence.
- `image_audit.csv`, `groups.jsonl`: IDs, paths, fingerprints and visual families.
- `near_duplicate_review.todo.csv`, `template_review.todo.json`: review inputs.
- `manifest.json`: actual counts, source hashes and readiness status.

Copy the two `.todo` files into `experiments/facebook/reviews/` using the names
configured in `config.json`: `near_duplicate_review.csv` and
`template_review.json`. Create that folder manually if needed. Fill **every**
candidate decision as `same_meme`, `same_template`, `different` or `uncertain`,
and record the reviewer. Preserve IDs and `audit_fingerprint`.

For template review, inspect the full image population as well as candidate
pairs; put related template/confounder IDs into `groups`, with `group_id` and
`members`. Record reviewer and method, then mark `completed: true` only after
that review. `scope` must remain `all_images_and_candidates`. Review can be AI
assisted, but do not call that independent human verification. Additional group
relationships can be supplied through the optional overrides CSV documented at
the top of `prepare.py`.

After review, use the distinct fast-freeze command:

```powershell
& $fbPython -m experiments.facebook.prepare --config experiments/facebook/config.json --mode freeze --execute-preparation
```

It reuses the saved image audit, checks annotation hashes and image size/mtime,
incorporates reviewed edges, rebuilds groupwise splits and freezes a `ready`
bundle when no blocking decisions remain. It does not decode/rehash all images.
Completed legacy audits are recovered by validating their saved fingerprint.
Metadata checks cannot detect content edits preserving size/mtime; frozen pixel
hashes are checked again whenever experiment images are loaded.
An existing `ready` bundle cannot be overwritten: choose a new `manifest_dir`
for a revised experiment. Review evidence is copied into the bundle for cloud
portability; original source paths remain provenance rather than runtime paths.

## 2. Run validation baselines

First run one wording and one fixed two-shot pair:

```powershell
& $fbPython -m experiments.facebook.baseline --variants standard --shots 0 2 --demo-set balanced_pair_1 --execute-inference
```

Then run the predeclared robustness matrix:

```powershell
& $fbPython -m experiments.facebook.baseline --execute-inference
```

The default matrix is three wordings, zero-shot plus three balanced two-shot
pairs: **12 conditions x 128 validation queries**, before any additional model
arms. Two-shot means one hateful and one non-hateful training example. This
matrix can take substantial time on the laptop; no runtime claim is made here.
For a smaller initial protocol, edit sample sizes **before the first preparation**
and then freeze them. Do not change samples after looking at results.

Every run prints its new output path. Each condition saves `predictions.jsonl`
and `metrics.json`; `results.json` collects summaries. Accuracy, macro-F1,
positive-class and per-class precision/recall, invalid responses, tokens and
latency are recorded. Invalid answers count as failures; they are not converted
to non-hateful or silently removed. AUROC is not reported without probabilities.
Image-only/text-only ablations are available through `--input-mode`; image-only
still contains the text embedded in the image, so it is not a text-free visual
ablation. Classifications use the same strict `{"label":0}` / `{"label":1}` format.

## 3. Run the cloud QLoRA pilot, then evaluate its adapter

Follow `cloud.md` to stage the reviewed bundle/images and pinned base weights
on a cloud GPU. Copy `config.json` to `config.cloud.json` and replace the data,
model and run paths with cloud-local paths. No provider is configured here.

```sh
python -m experiments.facebook.train --config experiments/facebook/config.cloud.json --scale pilot --max-steps 16 --execute-training
```

This uses up to 256 balanced examples, batch size 1, accumulation 16 and at most
one epoch. Vision/connector/base parameters stay frozen; only language LoRA
adapters train. Before training, the script checks both class responses, exact
prompt-prefix masking, visual-token masking and finite forward losses. Trainer
selects a checkpoint by validation loss. All checkpoint/adapter paths are new.

Inspect `loss_mask_preflight.json`, `step_measurements.json`,
`training_report.json`, `manifest.json`, `checkpoints/` and `adapter/`. The report
measures GPU memory, timings and adapter size. Passing your real price through
`--hourly-gpu-price` enables a measured full-epoch compute estimate; transfer,
storage and provisioning are excluded. The laptop's 6 GB training is unvalidated
and blocked by the default memory guard.

Evaluate the saved adapter on the **same validation sample**, using the actual
adapter directory printed by training:

```sh
python -m experiments.facebook.baseline --config experiments/facebook/config.cloud.json --adapter "/actual/run/adapter" --execute-inference
```

Scale only if the pilot works and validation supports it:

```sh
python -m experiments.facebook.train --config experiments/facebook/config.cloud.json --scale full --execute-training
```

The first full run is exactly one epoch over the eligible frozen training pool.
It does not open final-test data for selection. Original weights are never
merged with or overwritten by adapters. Evaluate this new adapter on validation
before freezing its final settings.

## 4. Optional matched-example WSP comparison

Use these arms to match **16 labelled training examples**:

```sh
python -m experiments.facebook.baseline --config experiments/facebook/config.cloud.json --shots 16 --execute-inference
python -m experiments.facebook.train --config experiments/facebook/config.cloud.json --scale matched --execute-training
python -m experiments.facebook.wsp start --config experiments/facebook/config.cloud.json --execute-wsp
```

Evaluate the matched QLoRA adapter through `baseline.py` too. The 256-example
pilot and full run are useful learning experiments but do not have the same
training-label budget as two-shot or 16-shot prompting. WSP uses only the same
16 matched examples and a fixed 32-example subset of the validation sample for
candidate selection; compute and validation-search budgets remain different.

WSP `start` creates an offline editor packet containing actual allowed tensor
slices, matched training labels/image paths and unmodified-model feedback. An
editor must open the images to inspect pixels. Give it `prompts/wsp_editor.txt`
and `editor_packet.json`. No automatic hosted editor or paid API is connected.
External editor costs are unknown/excluded; do not report the whole experiment
as free on that basis. Do not supply private validation predictions or test
data to the editor.

The editor proposes JSON patches, not arbitrary Python. Permitted edits are
bounded changes to floating-point language norm weights. Every candidate starts
from original weights and is restored after evaluation, including on failure.
Limits default to 8 candidate attempts, 1,200 actual forward passes, 8,192
elements, relative tensor L2 change <=0.05 and 30 minutes elapsed. Failed
generations conservatively consume reserved forwards. Time is checked at
operation boundaries; a model load/GPU kernel cannot be interrupted mid-operation.
Reloading a run does not reset its ledger or elapsed time. A killed process can
leave `.wsp.lock`; remove it only after confirming no search process is active.

Using the actual printed WSP run path and editor-created candidate path:

```sh
python -m experiments.facebook.wsp inspect --config experiments/facebook/config.cloud.json --run "/actual/wsp_run" --parameter "model.language_model.layers.0.input_layernorm.weight" --offset 0 --count 32 --execute-wsp
python -m experiments.facebook.wsp evaluate --config experiments/facebook/config.cloud.json --run "/actual/wsp_run" --candidate "/actual/candidate.json" --execute-wsp
python -m experiments.facebook.wsp select --config experiments/facebook/config.cloud.json --run "/actual/wsp_run" --execute-wsp
```

If no candidate improves validation macro-F1, selection retains the unmodified
model. Otherwise it emits `selected_patch.json`; evaluate that patch over all
predeclared wording variants on the same main validation sample:

```sh
python -m experiments.facebook.baseline --config experiments/facebook/config.cloud.json --wsp-patch "/actual/wsp_run/selected_patch.json" --shots 0 --execute-inference
```

## 5. Freeze settings, then open final evaluation once

For each model arm, select from a completed **validation** run:

```powershell
& $fbPython -m experiments.facebook.select --validation-run 'runs/validation_run' --freeze-selection
```

Selection uses validation macro-F1, then invalid rate, fewer shots and condition
ID to break ties. You can specify `--condition` to freeze a particular validation
condition. The resulting `selection.json` binds dataset, weights/patch, image
budget, prompt source and generation settings. Test mode refuses overrides.

```powershell
& $fbPython -m experiments.facebook.baseline --split test --selection 'runs/selection/selection.json' --unlock-final-test --execute-inference
```

For QLoRA or WSP, also pass the same `--adapter` or `--wsp-patch` used during
validation. The default is the frozen 200-example test sample. Add `--full-test`
for the eligible full final partition, decided in advance. Treat both as final
reporting; do not change training/prompts after inspecting sample-test results.
For the strongest main report, choose full final evaluation from the outset.

Compare completed runs with identical split/sample IDs:

```powershell
& $fbPython -m experiments.facebook.compare --runs 'runs/baseline_run' 'runs/adapter_run' --write-comparison
```

## 6. Review explanations separately

```powershell
& $fbPython -m experiments.facebook.explanations generate --selection 'runs/selection/selection.json' --count 24 --execute-inference
```

Add the selected adapter/patch flag if appropriate. This is a separate
validation-only generation pass requesting observable evidence and a short
explanation; it does not replace classification predictions. Fill the new
`review.todo.csv` after opening each referenced image. Reference explanations
and gold labels are not supplied to the model.

Score visual grounding, text faithfulness, identity reasoning and stance
handling from 0 (wrong/unsupported), 1 (partial), to 2 (supported). Mark any
unsupported visual claim `true` or `false`; leave unassessed dimensions blank.
Record `reviewer` and `review_type` as `human` or `ai`. Save a reviewed CSV copy:

```powershell
& $fbPython -m experiments.facebook.explanations score --run 'runs/explanation_run' --reviews 'runs/reviewed.csv' --write-summary
```

Reports keep human and AI review separate and retain unassessed counts. A fluent
explanation does not establish correct classification. Previous Qwen visual
hallucinations make evidence checking particularly relevant.

## References and limits

- [FHM task](https://arxiv.org/abs/2005.04790) and
  [fine-grained annotation definitions](https://github.com/facebookresearch/fine_grained_hateful_memes).
- [Qwen official fine-tuning code](https://github.com/QwenLM/Qwen3-VL/tree/main/qwen-vl-finetune)
  and [PEFT adapter format](https://huggingface.co/docs/peft/developer_guides/checkpoint).
- [Original WSP report](https://rikiyat.github.io/blog/weight-space-programming/)
  and [follow-up text-model study](https://arxiv.org/html/2611.26841v1).

The code has only been inspected as text in this task. Package/API compatibility,
memory fit, losses, throughput, classifier quality, explanation quality and WSP
effectiveness still need actual checks. No result or training speed is claimed.
