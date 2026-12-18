# Model environment

Prepared from `Meme_detection.pdf`. No pretrained weights downloaded and no
training started. `training_enabled` remains `false` in `settings.json`.

From the repository root, using the existing environment:

```powershell
python model/cli.py list
python model/cli.py plan
python model/cli.py check
```

The setup reuses the working CUDA Python environment. It does not install a
second environment or replace its PyTorch build. `requirements.txt` records the
core versions. Transformers Trainer is used directly; TRL is not required.

See [ARCHITECTURE.md](ARCHITECTURE.md) for all five models, architectures A-D,
adaptation methods, data semantics, retrieval extensions and storage layout.

When you decide to download a checkpoint (large download to Drive):

```powershell
python model/cli.py download qwen3_vl_8b
```

Load an already downloaded checkpoint in Python:

```python
from model.storage import settings
from model.loading import load_model
config = settings()
vlm, processor = load_model("qwen3_vl_8b", config)
```

This step actually allocates GPU/host memory; it was not run during preparation.
A low-memory GPU does not guarantee sufficient memory even with 4-bit loading.
Phi-4 needs separate publisher-code compatibility validation; see its reference
requirements rather than downgrading the shared environment.

Use the configured corpus directory. Example indexing without loading all images:

```python
from pathlib import Path
from model.data import HarmonisedDataset
source = Path(config["corpus_root"]) / "normalized" / "MAMI.jsonl"
data = HarmonisedDataset([source], config, split="train")
print(data.counts)  # unknowns remain unknown, not negative training examples
```

`sft.build_trainer` constructs the later Trainer, validates task labels/splits,
applies the selected adaptation strategy and chooses a unique Drive run folder.
It is blocked while training is disabled and never calls `.train()` itself.
`storage.save_checkpoint` saves the final weights and provenance separately.
These are preparation helpers, not a claim that all models have passed a real
image-forward or fine-tuning test. No from-scratch/contrastive training loop,
OCR engine, retrieval service or calibration fit is executed by this setup.

Preparation checks (synthetic data/tokens only):

```powershell
python -m unittest model.test_preparation -v
python model/inspect_architectures.py
```
