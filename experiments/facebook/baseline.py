"""Fixed zero/two/matched-shot evaluation; no work occurs before an explicit flag."""
from __future__ import annotations

import argparse
from contextlib import nullcontext
import json
from pathlib import Path
import time
import traceback

from .common import (environment_metadata, file_sha256, load_config, new_run,
                     object_sha256, require_execution, write_json)
from .data import load_image, load_manifest, load_rows
from .metrics import classification_metrics
from .prompts import VARIANTS, messages


def conditions(manifest, matched_rows, variants, shots, demo_set="all"):
    result = []
    for variant in variants:
        if variant not in VARIANTS:
            raise ValueError(f"Unknown prompt variant {variant}")
        for n in shots:
            if n == 0:
                choices = [("none", [])]
            elif n == 2:
                choices = [(entry["name"], entry["ids"]) for entry in manifest["demo_sets"]
                           if demo_set == "all" or entry["name"] == demo_set]
                if not choices:
                    raise ValueError("No matching frozen demonstration pair")
            elif n == len(matched_rows):
                choices = [("matched_all", [row["id"] for row in matched_rows])]
            else:
                raise ValueError("Use 0, 2, or the complete matched training budget (default 16)")
            for name, ids in choices:
                result.append({"condition_id": f"{variant}_{n}shot_{name}", "variant": variant,
                               "shots": n, "demo_set": name, "demo_ids": ids})
    return result


def checkpoint_identity(config, adapter=None, wsp_patch=None):
    if adapter and wsp_patch:
        raise ValueError("Compare adapter and WSP as separate arms, not a combined modification")
    identity = {"repo_id": config["model"]["repo_id"], "revision": config["model"]["revision"],
                "method": "prompting", "adapter": None, "wsp_patch": None}
    if adapter:
        path = Path(adapter).resolve()
        required = ("adapter_config.json", "adapter_model.safetensors")
        for name in required:
            if not (path / name).is_file():
                raise FileNotFoundError(f"Adapter file missing: {path / name}")
        metadata = path.parent / "manifest.json"
        provenance = json.loads(metadata.read_text(encoding="utf-8")) if metadata.exists() else None
        if not provenance or provenance.get("status") != "complete" or provenance.get("task") != "original_fhm_hate_0_1":
            raise ValueError("Adapter needs a completed original-FHM training manifest next to it")
        identity.update(method="qlora", adapter=str(path),
                        adapter_sha256={name: file_sha256(path / name) for name in required},
                        adapter_manifest_sha256=file_sha256(metadata),
                        training_scale=provenance["scale"], training_ids=provenance.get("consumed_training_ids", provenance["training_ids"]),
                        training_data_manifest_sha256=provenance["prepared_manifest_sha256"])
    if wsp_patch:
        path = Path(wsp_patch).resolve()
        patch_metadata = json.loads(path.read_text(encoding="utf-8"))
        selected = patch_metadata.get("selection", {})
        expected_hash = file_sha256(Path(config["data"]["manifest_dir"]) / "manifest.json")
        if selected.get("data_manifest_sha256") != expected_hash:
            raise ValueError("Use a validation-selected WSP patch from these frozen splits")
        identity.update(method="wsp", wsp_patch=str(path), wsp_patch_sha256=file_sha256(path))
    return identity


def checkpoint_fingerprint(identity):
    """Storage locations may move to cloud; weight and provenance hashes may not."""
    return object_sha256({key: value for key, value in identity.items() if key not in ("adapter", "wsp_patch")})


def _load_demos(ids, training_by_id, config, input_mode):
    result = []
    try:
        for identifier in ids:
            row = training_by_id[identifier]
            result.append({"id": identifier, "label": row["label"], "text": row["text"],
                           "image": None if input_mode == "text_only" else load_image(row, config)})
    except Exception:
        for item in result:
            if item["image"] is not None:
                item["image"].close()
        raise
    return result


def evaluate(config, *, split="val", variants=None, shots=None, demo_set="all", input_mode=None,
             adapter=None, wsp_patch=None, selection=None, unlock_final_test=False,
             full_test=False, execute_inference=False):
    require_execution(config, "inference", execute_inference)
    directory = Path(config["data"]["manifest_dir"])
    manifest = load_manifest(directory)
    manifest_hash = file_sha256(directory / "manifest.json")
    if split not in ("val", "test"):
        raise ValueError("Evaluation uses val or explicitly unlocked final test")
    if full_test and split != "test":
        raise ValueError("--full-test only applies to final evaluation")
    matched = load_rows(directory, "matched_train")
    training_by_id = {row["id"]: row for row in load_rows(directory, "train")}
    identity = checkpoint_identity(config, adapter, wsp_patch)
    if identity.get("training_data_manifest_sha256", manifest_hash) != manifest_hash:
        raise ValueError("Adapter was trained against different frozen data")
    if split == "test":
        if not unlock_final_test or not selection:
            raise ValueError("Final test requires --unlock-final-test and a frozen validation --selection")
        if variants is not None or shots is not None or input_mode is not None or demo_set != "all":
            raise ValueError("Final test uses the selected settings unchanged; remove prompt/shot/input overrides")
        selected = json.loads(Path(selection).read_text(encoding="utf-8"))
        if selected.get("version") != "facebook_selection_v1" or selected["data_manifest_sha256"] != manifest_hash:
            raise ValueError("Selection does not belong to these frozen splits")
        if checkpoint_fingerprint(selected["checkpoint_identity"]) != checkpoint_fingerprint(identity):
            raise ValueError("The adapter or WSP patch differs from the validation selection")
        if selected["inference_protocol"] != inference_protocol(config):
            raise ValueError("Image/token/generation settings differ from the frozen validation protocol")
        selected_conditions = [selected["condition"]]
        input_mode = selected["input_mode"]
        subset = "test" if full_test else "baseline_test"
    else:
        if selection:
            raise ValueError("--selection is for final evaluation; validation defines the selection")
        selected_conditions = conditions(manifest, matched, variants or config["baseline"]["variants"],
                                         shots if shots is not None else config["baseline"]["shots"], demo_set)
        input_mode = input_mode or config["baseline"]["input_mode"]
        subset = "baseline_val"
    rows = load_rows(directory, subset)
    eval_groups = {row["group_id"] for row in rows}
    for condition in selected_conditions:
        if any(identifier not in training_by_id for identifier in condition["demo_ids"]):
            raise ValueError("Every demonstration must belong to the frozen training partition")
        if any(training_by_id[i]["group_id"] in eval_groups for i in condition["demo_ids"]):
            raise ValueError("A demonstration shares a duplicate/template family with evaluation")
    run = new_run(config, identity["method"] + "_" + split)
    metadata = {"version": "facebook_evaluation_v1", "status": "initializing", "split": split,
                "subset": subset, "data_manifest_sha256": manifest_hash,
                "checkpoint_identity": identity, "inference_protocol": inference_protocol(config),
                "input_mode": input_mode, "conditions": selected_conditions,
                "evaluation_ids": [r["id"] for r in rows], "environment": environment_metadata(),
                "selection_sha256": file_sha256(selection) if selection else None,
                "reference_labels_are_model_inputs": False}
    write_json(run / "manifest.json", metadata)
    from .runtime import generate, load_qwen
    started = time.monotonic()
    try:
        model, processor = load_qwen(config, adapter=adapter)
        if wsp_patch:
            from .wsp import apply_patch
            patch_context = apply_patch(model, wsp_patch, config)
        else:
            patch_context = nullcontext()
        summaries = []
        with patch_context:
            for condition in selected_conditions:
                destination = run / condition["condition_id"]
                destination.mkdir(exist_ok=False)
                demonstrations = _load_demos(condition["demo_ids"], training_by_id, config, input_mode)
                predictions = []
                try:
                    with (destination / "predictions.jsonl").open("x", encoding="utf-8") as stream:
                        for index, row in enumerate(rows, 1):
                            image = None
                            try:
                                if input_mode != "text_only":
                                    image = load_image(row, config)
                                request = messages(image, row["text"], variant=condition["variant"],
                                                   demos=demonstrations, input_mode=input_mode)
                                output = generate(model, processor, request, config)
                            finally:
                                if image is not None:
                                    image.close()
                            record = {"id": row["id"], "label": row["label"], "group_id": row["group_id"],
                                      "image_sha256": row["image_sha256"], **output}
                            predictions.append(record)
                            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
                            stream.flush()
                            print(f"{condition['condition_id']} {index}/{len(rows)}", flush=True)
                finally:
                    for demo in demonstrations:
                        if demo["image"] is not None:
                            demo["image"].close()
                metrics = classification_metrics([r["label"] for r in predictions], [r["prediction"] for r in predictions])
                metrics.update(elapsed_generation_seconds=sum(r["elapsed_seconds"] for r in predictions),
                               generated_tokens=sum(r["generated_tokens"] for r in predictions),
                               forward_passes=sum(r["forward_passes"] for r in predictions))
                write_json(destination / "metrics.json", metrics)
                summaries.append({"condition": condition, "metrics": metrics,
                                  "predictions_sha256": file_sha256(destination / "predictions.jsonl")})
                write_json(run / "results.json", summaries)
        if file_sha256(directory / "manifest.json") != manifest_hash:
            raise RuntimeError("Prepared manifest changed during evaluation")
        metadata.update(status="complete", wall_seconds=time.monotonic() - started,
                        results_sha256=file_sha256(run / "results.json"))
        write_json(run / "manifest.json", metadata)
        return run
    except Exception as error:
        metadata.update(status="failed", error=str(error))
        write_json(run / "manifest.json", metadata)
        (run / "failure.txt").write_text(traceback.format_exc(), encoding="utf-8")
        raise


def inference_protocol(config):
    from . import prompts
    return {"prompt_source_sha256": file_sha256(Path(prompts.__file__)),
            "min_pixels": config["model"]["min_pixels"], "max_pixels": config["model"]["max_pixels"],
            "max_input_tokens": config["model"]["max_input_tokens"],
            "max_new_tokens": config["baseline"]["max_new_tokens"],
            "dtype": config["model"]["dtype"], "quantization": "nf4_double_quant", "do_sample": False}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config")
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--variants", nargs="+", choices=tuple(VARIANTS))
    parser.add_argument("--shots", nargs="+", type=int)
    parser.add_argument("--demo-set", default="all")
    parser.add_argument("--input-mode", choices=("image_text", "image_only", "text_only"))
    parser.add_argument("--adapter")
    parser.add_argument("--wsp-patch")
    parser.add_argument("--selection")
    parser.add_argument("--unlock-final-test", action="store_true")
    parser.add_argument("--full-test", action="store_true")
    parser.add_argument("--execute-inference", action="store_true")
    args = parser.parse_args(argv)
    run = evaluate(load_config(args.config), split=args.split, variants=args.variants, shots=args.shots,
                   demo_set=args.demo_set, input_mode=args.input_mode, adapter=args.adapter,
                   wsp_patch=args.wsp_patch, selection=args.selection, unlock_final_test=args.unlock_final_test,
                   full_test=args.full_test, execute_inference=args.execute_inference)
    print(json.dumps({"run": str(run)}))


if __name__ == "__main__":
    main()
