"""Freeze a validation-selected condition before opening final evaluation data."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .common import file_sha256, load_config, new_run, write_json
from .data import load_manifest


def freeze(config, validation_run, condition_id=None):
    source = Path(validation_run).resolve()
    metadata = json.loads((source / "manifest.json").read_text(encoding="utf-8"))
    if metadata.get("version") != "facebook_evaluation_v1" or metadata.get("status") != "complete" or metadata.get("split") != "val":
        raise ValueError("Selection requires a completed validation-only classification run")
    directory = Path(config["data"]["manifest_dir"])
    load_manifest(directory)
    if metadata["data_manifest_sha256"] != file_sha256(directory / "manifest.json"):
        raise ValueError("Validation run used a different data manifest")
    results_path = source / "results.json"
    if file_sha256(results_path) != metadata["results_sha256"]:
        raise ValueError("Validation results changed after completion")
    results = json.loads(results_path.read_text(encoding="utf-8"))
    for result in results:
        name = result["condition"]["condition_id"]
        if file_sha256(source / name / "predictions.jsonl") != result["predictions_sha256"]:
            raise ValueError("Validation predictions changed after completion")
    if condition_id:
        choices = [r for r in results if r["condition"]["condition_id"] == condition_id]
        if len(choices) != 1:
            raise ValueError("Condition is absent or not unique in this validation run")
        chosen = choices[0]
        rule = "explicit validation-only condition selection"
    else:
        chosen = min(results, key=lambda r: (-r["metrics"]["macro_f1"], r["metrics"]["invalid_rate"],
                                             r["condition"]["shots"], r["condition"]["condition_id"]))
        rule = "highest validation macro-F1; ties: lowest invalid rate, fewer shots, lexical condition ID"
    run = new_run(config, "selection")
    payload = {"version": "facebook_selection_v1", "data_manifest_sha256": metadata["data_manifest_sha256"],
               "checkpoint_identity": metadata["checkpoint_identity"], "inference_protocol": metadata["inference_protocol"],
               "condition": chosen["condition"], "input_mode": metadata["input_mode"],
               "validation_run": str(source), "validation_manifest_sha256": file_sha256(source / "manifest.json"),
               "selection_rule": rule, "validation_metrics": chosen["metrics"], "test_used": False}
    write_json(run / "selection.json", payload)
    return run / "selection.json"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config")
    parser.add_argument("--validation-run", required=True)
    parser.add_argument("--condition")
    parser.add_argument("--freeze-selection", action="store_true")
    args = parser.parse_args(argv)
    if not args.freeze_selection:
        parser.error("Add --freeze-selection to write a new selection artifact")
    print(freeze(load_config(args.config), args.validation_run, args.condition))


if __name__ == "__main__":
    main()
