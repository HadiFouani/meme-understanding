"""Separate base checkpoints from dataset-specific run artifacts."""
from datetime import datetime, timezone
from pathlib import Path
import json
import re
import uuid
import os

HERE = Path(__file__).resolve().parent


def settings(path=None):
    config = json.loads(Path(path or HERE / "settings.json").read_text(encoding="utf-8"))

    root = Path(os.environ.get("MEME_DATA_ROOT", HERE.parent / "data")).expanduser()
    for key in ("data_root", "weights_root", "corpus_root"):
        value = Path(config.get(key, ""))
        if value.parts[:1] == ("data",):
            config[key] = str(root.joinpath(*value.parts[1:]))
    return config


def slug(value):
    value = re.sub(r"[^a-zA-Z0-9_-]+", "_", value).strip("_")
    if not value:
        raise ValueError("A nonempty model/dataset name is required")
    return value


def weights_root(config):
    root = Path(config["weights_root"])
    # Never create a substitute folder when the Google Drive mount is absent.
    if not root.parent.is_dir():
        raise FileNotFoundError(f"Drive dataset directory unavailable: {root.parent}")
    return root


def base_directory(name, revision, config):
    return weights_root(config) / "base_models" / slug(name) / revision


def new_run(name, datasets, strategy, config):
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    tag = "__".join(slug(d) for d in sorted(set(datasets)))
    if not tag:
        raise ValueError("Record the training dataset names")
    run = weights_root(config) / "runs" / slug(name) / tag / slug(strategy) / (stamp + "_" + uuid.uuid4().hex[:8])
    run.mkdir(parents=True, exist_ok=False)
    return run


def save_checkpoint(model, processor, run, manifest):
    """PEFT models save adapters; ordinary models save full weights. No implicit merge."""
    run = Path(run)
    run.mkdir(parents=True, exist_ok=True)
    kind = "adapter" if hasattr(model, "peft_config") else "full_model"
    model.save_pretrained(run / kind, safe_serialization=True)
    processor.save_pretrained(run / "processor")
    (run / "manifest.json").write_text(json.dumps({**manifest, "checkpoint_kind": kind}, indent=2), encoding="utf-8")
