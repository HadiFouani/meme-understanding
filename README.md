# Foundational Models for Meme Understanding

This project studies how OCR, retrieval and fine-tuning affect hateful meme detection with Qwen3-VL. See the [experiment results](portfolio/README.md) and [aggregate metrics](results/).

Run from the repository root with Python and the dependencies in requirements.txt. Place datasets under data/ or set MEME_DATA_ROOT to an absolute directory in your shell. Keep data, model checkpoints and run logs outside version control. The historical audit and per-example review files are private inputs to the accelerated export scripts. Use Harmonisation/harmonize.py for a fresh corpus build.

## Data locations

Original datasets: `data`.
Harmonised corpus: `data/MEME DATASET HARMONISED`.

- `normalized/<dataset>.jsonl`: individual standardised datasets.
- `master_corpus.jsonl`: consolidated records with source references.
- `reports/`: coverage, validation and duplicate evidence.

Images remain in their original locations or archives; JSON records reference them.
Unknown labels remain `null`. Mask unknown labels during training rather than
converting them to negatives. AI-reviewed or predicted annotations retain provenance;
they are not independently human-validated labels. Complete fresh pixel-level
deduplication remains unfinished.

## Retrieve an image and its JSON

From this repository's root, start the existing Python runtime:

```powershell
python
```

```python
import json
from Harmonisation.lookup import get_meme

image, record = get_meme("mami_16079.jpg")
print(json.dumps(record, indent=2, ensure_ascii=False))
image.show()
```

`get_meme` returns a PIL image and the stored JSON dictionary. It supports
source-prefixed IDs and canonical `meme_...` IDs. The first lookup indexes its
JSONL file locally; subsequent lookups reuse the index.

## Project resources

- [Harmonisation](Harmonisation/README.md): pipeline and lookup documentation.
- [Annotation definitions](Harmonisation/project_v1.txt),
  [mapping policy](Harmonisation/mapping_policy.json), and
  [JSON schema](Harmonisation/corpus_schema.json).
- `outputs/dataset_downloads/validation_results.json`: historical validation
  evidence still used by harmonisation scripts.
- `outputs/dataset_literature_review/` and `outputs/semantic_harmonization/`:
  research notes.
- `notebooks/test.ipynb` and `test_environment.py`: environment and GPU checks.
- [Model environment](model/README.md): model registry, architectures and future
  fine-tuning setup, with separate weights on Drive.

Check the existing Python environment with:

```powershell
python test_environment.py
```

## Experiments

See the [Facebook experiment guide](experiments/facebook/README.md) for data preparation and model setup. The later context experiments use experiments/phase1.py and experiments/phase2.py, followed by experiments/b1_train.py and experiments/calibrate.py. These scripts require locally prepared data, model weights and intermediate artifacts. The [interactive demo](Model%20interactions/chat.py) also requires local model weights.
