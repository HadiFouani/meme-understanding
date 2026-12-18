"""Compare completed runs on identical examples; no models are loaded."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .common import file_sha256, load_config, new_run, object_sha256, write_json


def compare(config, runs):
    output, expected = [], None
    for location in runs:
        root = Path(location)
        manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
        if manifest.get("version") != "facebook_evaluation_v1" or manifest.get("status") != "complete":
            raise ValueError("Compare completed classification runs only")
        if file_sha256(root / "results.json") != manifest["results_sha256"]:
            raise ValueError("Run results changed after completion")
        signature = (manifest["data_manifest_sha256"], manifest["split"], manifest["subset"],
                     object_sha256(manifest["evaluation_ids"]))
        if expected is not None and signature != expected:
            raise ValueError("Runs differ in split, sample IDs or frozen source data; metrics are not directly comparable")
        expected = signature
        for result in json.loads((root / "results.json").read_text(encoding="utf-8")):
            condition = result["condition"]
            if file_sha256(root / condition["condition_id"] / "predictions.jsonl") != result["predictions_sha256"]:
                raise ValueError("Predictions changed after completion")
            identity = manifest["checkpoint_identity"]
            output.append({"run": str(root.resolve()), "method": identity["method"],
                           "training_scale": identity.get("training_scale"), "input_mode": manifest["input_mode"],
                           "inference_protocol": manifest["inference_protocol"],
                           **condition, **result["metrics"]})
    if not output:
        raise ValueError("No results to compare")
    destination = new_run(config, "comparison")
    write_json(destination / "comparison.json", {"same_evaluation_examples": True, "results": output,
               "caveat": "Pilot/full QLoRA use more labelled examples than two-shot prompting. Use matched QLoRA, matched-shot prompting and WSP for matched training-label budgets; compute budgets still differ."})
    columns = ("method", "training_scale", "condition_id", "input_mode", "count", "accuracy", "macro_f1", "precision", "recall", "invalid_rate")
    lines = ["| " + " | ".join(columns) + " |", "| " + " | ".join("---" for _ in columns) + " |"]
    for row in output:
        lines.append("| " + " | ".join(f"{row[key]:.4f}" if isinstance(row.get(key), float) else str(row.get(key, "")) for key in columns) + " |")
    (destination / "comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return destination


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config")
    parser.add_argument("--runs", nargs="+", required=True)
    parser.add_argument("--write-comparison", action="store_true")
    args = parser.parse_args(argv)
    if not args.write_comparison:
        parser.error("Add --write-comparison to create the comparison report")
    print(compare(load_config(args.config), args.runs))


if __name__ == "__main__":
    main()
