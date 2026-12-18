# Free local AI annotation for meme harmonization

## Get an image and its JSON by ID

From a notebook or Python session opened at the repository root:

```python
from Harmonisation.lookup import get_meme

image, record = get_meme("mami_16079.jpg")
display(image)
display(record)
```

For formatted JSON, use `print(json.dumps(record, indent=2, ensure_ascii=False))`
after `import json`. Both source-prefixed IDs and canonical `meme_...` IDs work.
The function returns the actual stored record, preserving null values. Images
inside ZIPs are read in memory without extracting the dataset. A small local
SQLite offset index is built once per queried file and refreshed after exports;
repeated lookups do not scan all records. Supply `data_root`, `corpus_dir`, or
`index_path` as optional keyword arguments to use another location.

This folder implements the eleven **raw-dataset adapters**, schema normalization,
image validation, exact pixel/context grouping, coverage reports and AI annotation
tools. Raw images and original annotations are never modified. The running job's
completion must be confirmed by its reports; the presence of code alone does not
mean a combined corpus has finished.

## Corpus pipeline

Use the repository's repaired existing environment; GPU support was verified:

```powershell
python .\Harmonisation\harmonize.py
```

Default source: `data`.
Default destination: `data\MEME DATASET HARMONISED`.
Local staging/checkpoints: `Harmonisation/cache/harmonisation.sqlite`.

Outputs include `normalized/<dataset>.jsonl` for all eleven sources,
`master_corpus.jsonl`, `reports/coverage.json`, `reports/SUMMARY.md`, duplicate
links, image groups and near-duplicate candidates. `hate_training_candidates`
is an eligibility view, not an assertion that it contains both classes or that
a validated hate classifier can already be trained.

Mappings are documented in `mapping_policy.json` and validated structurally using
`corpus_schema.json`. The expanded project stereotype rule makes original
non-hate annotations insufficient to certify all project negatives. Unknowns
are intentional and must not be silently converted to negatives.

Source adapters retain every annotation row in source references, even when
several rows/images join into one normalized record. IDs are source-namespaced;
cross-source canonical IDs represent exact image pixels AND external context.
OCR variation is retained in provenance and flagged as a text conflict. Exact
image groups span different publications for leakage checking. dHash collisions
are only review candidates; complete augmented/near-duplicate grouping remains
a limitation and must not be described as solved.

The accelerated export path is `finalize_evidence.py`: it reuses the completed
2026-10-29 integrity/decode audit, acquisition byte hashes with matching indexed
sizes, shared image locations, and the available fresh decoded-pixel hashes.
`reports/validation_evidence.json` states this explicitly. ZIP CRC matches alone
are not treated as proven identical images. **Complete fresh pixel deduplication
across all archive images is not complete.** A full rescan through
`finish_harmonization.py` is optional and can be slow on streaming Drive mounts.
Historical validity is not a claim that every byte was re-read today.

Visual review refined mappings: MAMI shaming-only labels need an identity-basis
check; MultiOFF source-positive offense can include gross humor beyond our abuse
definition; ToxicTAGS dangerous content does not automatically establish abuse.
The raw labels are retained in auxiliary/source fields. These distinctions are
implemented in `finalize_evidence.py` and documented in the mapping specification.

Image decoding/hashing is cached by source location, file/archive modification
metadata and archive CRC. Record normalization checkpoints additionally cover
source stats and adapter code. Interruptions can be resumed by rerunning the
same command. Source file changes or code changes invalidate affected cached
normalization. The raw datasets are never deleted or moved.

## Faster compact classifier

`fast_classifier.py` uses an already cached SigLIP image encoder on the GPU,
character TF-IDF text features and small logistic classifiers with per-field
unknown-label masks. This avoids autoregressive generation per example:

```powershell
python .\Harmonisation\fast_classifier.py train
python .\Harmonisation\fast_classifier.py predict --output .\Harmonisation\pilot_predictions.jsonl --limit 100
```

Training excludes final evaluation image groups and uses a separate grouped
holdout for calibration. Image features are cached in SQLite; batch size defaults
to 8. A per-field minimum of 50 supervised examples in each class is required.
An identity-hate classifier cannot be trained if all accepted mappings are positive:
unknown examples are never used as negative training examples.

Source-derived holdout metrics do not establish accuracy on novel datasets or
under independent human annotation. Consequently this script writes **prediction
sidecars** and leaves canonical labels unchanged. Thresholds are estimated only
when calibration support and precision criteria are met. Cross-source predictions
are explicitly flagged as unvalidated. Do not equate score with probability of
being correct on a new domain.

`prepare_review.py` creates deterministic stratified, source-label-blind visual
review sheets. Agent-authored reviews are recorded as `ai_review`, never as
independent human gold. Review annotations and source annotations stay separate.

`probe_encoder.py` measures synthetic preloaded GPU throughput only. Real-image
feature extraction timings in training reports include reads and preprocessing.

## Model choice and hardware

Use **Qwen3-VL through local Ollama**, with `qwen3-vl:4b` as the starting model.
The official quantized download is approximately 3.3 GB and is Apache-2.0 licensed.
`qwen3-vl:2b` is an approximately 1.9 GB fallback. These are download sizes, NOT
guaranteed total VRAM requirements. Actual fit depends on context, image size, other GPU
applications and CPU offloading. No annotation-quality benchmark has established
either model's suitability for this project yet. Small models are economical
pilot candidates, not certified annotators.

There are no API fees, hosted quotas or API keys. Electricity, disk space and
computer runtime still have costs. Inference uses only localhost; no external
image URLs are fetched. Downloading software/model weights requires internet.

Primary references checked on 2026-11-11:

- https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct
- https://ollama.com/library/qwen3-vl:4b
- https://ollama.com/library/qwen3-vl:2b
- https://docs.ollama.com/windows
- https://docs.ollama.com/capabilities/vision
- https://docs.ollama.com/capabilities/structured-outputs
- https://docs.ollama.com/api/chat

## Setup in Windows PowerShell

Run from this repository's root:

```powershell
powershell -ExecutionPolicy Bypass -File .\Harmonisation\setup.ps1
```

This creates a separate `Harmonisation/.venv` with Pillow. It leaves the existing
project environment untouched. Supply -Python to select a Python executable.

Install Ollama from https://ollama.com/download/windows and start it. Ollama's
model page specifies version 0.12.7 or later for this model family. Then:

```powershell
ollama pull qwen3-vl:4b
.\Harmonisation\.venv\Scripts\python.exe .\Harmonisation\annotate_local.py --check
```

Alternatively, `setup.ps1 -PullModel` runs the model pull after dependency setup.
Ollama normally caches weights on the PC under `.ollama/models`; the code and
prediction cache stay in this folder. Prefer a local SSD for active model weights
and checkpoints. Store corpus outputs and images on Drive. If you change
`OLLAMA_MODELS`, follow the official Windows instructions and restart Ollama;
setting it only in a client terminal does not change an already-running server.

## Input contract

One JSON object per line with a unique nonempty string `id`, an `image` reference,
and optionally the agreed fields (`labels`, `phenomena`, `topic`, `target`,
`attack_types`, `text`, `context_text`, `annotation`, `ref`). Unavailable values
are null, not false. Boolean labels must be JSON booleans, not integer codes.
Container fields must be objects or omitted (except `target`, which may be null).
Source labels must be normalized before calling this runner.

An image is either a path relative to `--data-root`:

```json
"PrideMM/extracted/images/img_1.png"
```

or an explicit archive member reference (no extraction required):

```json
{"archive":"PrideMM/archives/PrideMM.zip","member":"PrideMM/path/to/img_1.png"}
```

Those paths illustrate the syntax; use the exact existing file/member from the
normalizer. Do not guess archive members. URI fetching and paths outside the
dataset root are intentionally unsupported. SVGs, broken images and missing files
remain unresolved with error metadata; they are never replaced by synthetic pixels.

The model receives the image, embedded text, external context, project policy and
output schema. It does NOT receive original labels, dataset names, generated
captions, source rationales or collection domain. Keep external tweet text in
`context_text` for MMHS150K; otherwise you change the source's input task.

## Pilot commands

After a normalizer creates a JSONL, first check image access without loading AI:

```powershell
.\Harmonisation\.venv\Scripts\python.exe .\Harmonisation\annotate_local.py --input 'data\MEME DATASET HARMONISED\normalized\PrideMM.jsonl' --output 'data\MEME DATASET HARMONISED\pilot\PrideMM.dryrun.jsonl' --limit 20 --dry-run
```

Then run a small AI pilot (default limit is 20; this does not sample randomly):

```powershell
.\Harmonisation\.venv\Scripts\python.exe .\Harmonisation\annotate_local.py --input 'data\MEME DATASET HARMONISED\normalized\PrideMM.jsonl' --output 'data\MEME DATASET HARMONISED\pilot\PrideMM.ai.jsonl' --limit 20
```

Use `--model qwen3-vl:2b` after pulling that model if the 4B model is too slow or
does not fit. Review whether downsizing harms accuracy. Default input resizing
preserves aspect ratio with a maximum side of 1280; original images are untouched.
If meme text becomes unreadable, increase `--max-side` and rebenchmark memory/time.

For a scientifically useful pilot, prepare a stratified sample across source
classes, dataset domains and difficult examples; the CLI's first-N limit alone
does not create that sample. Compare predictions with independent human review.

## Large-corpus behavior

- Sequential JSONL processing; only one record/image/model response in memory.
- Direct ZIP image access; at most three cached ZIP directory indexes, bounded
  independently of the corpus (large ZIP indexes still consume memory).
- Only null or absent annotation fields are filled. Existing false, true, strings,
  empty arrays and original source objects are retained. Existing-label conflicts
  are recorded, not overwritten. Existing human review status is preserved.
- Structured JSON validation rejects missing keys, invalid classes, non-boolean
  label values and truncated replies. Failures retain source values and record an
  error. All-null abstentions remain unknown.
- Each successful prediction is committed to local SQLite immediately. Cache keys
  include the input record, actual model digest, prompt, schema, image input and
  generation settings. Changed text/image/model/policy cannot silently reuse an
  old prediction. Cache hits remain provisional; they are not human validation.
- Output is streamed to a `.partial` file, then atomically replaces the destination
  when the run completes. On interruption, cached calls survive. Rerun with
  `--resume` and the SAME original input and destination to rebuild the output.
  Previously visited records/images are reread to verify their cache keys, but
  matching model calls are not repeated. Do not use the enriched output as its own
  input. The implementation resumes inference, not the file-read offset.
- Existing output requires `--resume`. Input can never equal output. A run only
  processes the requested limit; it does not append the remaining input rows.
- Every AI-filled field has provenance and a pending-review annotation. There are
  no invented confidence probabilities or claims that AI output is gold.
- Reports contain processed counts, model attempts, cache hits, errors, unresolved
  field counts, wall time and model seconds per attempt. Investigate errors before
  using timing results. Dry runs do not call the model.

After acceptable pilot quality and runtime, explicitly pass `--all --resume` with
the same original input/output. Use one file per source so jobs can be managed
independently. Never run two processes writing the same output/cache concurrently.

## Runtime planning

AI time = number of records needing annotation × measured seconds per call.
One call proposes all relevant fields, not one call per label. A record with only
one unknown field still requires a call. Do not assume 200,000 images all need AI,
or assume all of their fields can be mapped directly. Inventory this after the
raw-dataset normalization/mapping stage.

Illustrative uninterrupted times for **200,000 calls**, NOT measured performance:

| Seconds/call | Continuous days |
|---:|---:|
| 5 | 11.6 |
| 20 | 46.3 |
| 50 | 115.7 |

CPU offloading, laptop temperature, image size, Drive reads, validation, retries
and review can add time. Quality should be checked before pursuing faster bulk
annotation. A local laptop is feasible for pilots but may be impractical for a
complete relabeling of the corpus. Save checkpoints and plan around measured
throughput instead of promising a fixed completion date.

## Verification

```powershell
.\Harmonisation\.venv\Scripts\python.exe -m unittest discover -s Harmonisation -p 'test_*.py' -v
```

Tests use temporary images and a local fake Ollama HTTP server. They verify the
transport, schema, ZIP access, preservation and resume behavior. They do not
measure model annotation quality or speed. See `verification.json` for the actual
environment checks performed during development.
