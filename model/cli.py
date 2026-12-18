"""Preparation CLI. No train command, no implicit model downloads."""
import argparse
import importlib.metadata
import json
from pathlib import Path
import sys

# Also works as `python model/cli.py` with the repaired isolated Python runtime.
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from model.registry import MODELS, FRAMEWORKS, spec_for
from model.storage import settings, base_directory


def directory_status(path):
    try:
        return {"available": Path(path).is_dir()}
    except OSError as error:
        return {"available": None, "error": str(error)}


def check_environment(config):
    names = ("torch", "torchvision", "transformers", "peft", "accelerate", "bitsandbytes", "huggingface_hub", "Pillow")
    packages = {}
    for name in names:
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    import torch
    import transformers
    import peft
    import bitsandbytes
    from transformers import Trainer
    gpu = {"available": torch.cuda.is_available()}
    if gpu["available"]:
        gpu.update(name=torch.cuda.get_device_name(0), vram_gib=round(torch.cuda.get_device_properties(0).total_memory / 2**30, 2))
    return {
        "packages": packages, "python": sys.version, "gpu": gpu,
        "native_model_classes": {name: hasattr(transformers, spec.class_name) for name, spec in MODELS.items() if not spec.custom_code},
        "corpus": directory_status(config["corpus_root"]),
        "weights": directory_status(config["weights_root"]),
        "training_enabled": config["training_enabled"],
        "weights_downloaded_by_check": False,
        "limitation": "Import/configuration checks only, not a full checkpoint load, forward pass or training benchmark. Phi-4 legacy publisher code not validated.",
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--settings", type=Path)
    sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser("list")
    c = sub.add_parser("check")
    c.add_argument("--output", type=Path)
    d = sub.add_parser("download", help="Explicitly download one base model to Drive; no training")
    d.add_argument("name", choices=MODELS)
    plan = sub.add_parser("plan")
    plan.add_argument("--model", choices=MODELS)
    args = p.parse_args()
    config = settings(args.settings)
    if args.command == "list":
        result = {"models": {name: vars(s) for name, s in MODELS.items()}, "frameworks": FRAMEWORKS}
    elif args.command == "check":
        result = check_environment(config)
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    elif args.command == "download":
        from model.loading import download_model
        result = {"downloaded_to": download_model(args.name, config)}
    else:
        name = args.model or config["default_model"]
        spec = spec_for(name)
        result = {"model": name, "base_location": str(base_directory(name, spec.revision, config)),
            "runs_layout": str(Path(config["weights_root"]) / "runs/<model>/<datasets>/<strategy>/<UTC_run_id>"),
            "architecture": config["default_architecture"], "strategy": config["default_strategy"],
            "task": config["task"], "training_enabled": config["training_enabled"],
            "actions": "Plan only: no model download, allocation or training"}
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
