"""Budgeted, gradient-free, offline-editor weight programming experiment.

This exploratory norm-weight editor is NOT a reproduction of published WSP
results on Qwen3-VL. It accepts declarative edits to real floating-point LM norm
weights, evaluates candidates from the original checkpoint, and restores every
tensor. No optimizer, arbitrary code execution, hosted editor or API is used.
Nothing happens at import time. All search commands require --execute-wsp.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import hashlib
import json
import math
import os
from pathlib import Path
import re
import time
import traceback

from .common import file_sha256, load_config, new_run, write_json
from .data import load_image, load_manifest, load_rows
from .metrics import classification_metrics
from .prompts import messages

ALLOWED = re.compile(r"model\.language_model\.layers\.\d+\.(?:input_layernorm|post_attention_layernorm)\.weight")


def tensor_sha256(tensor):
    import torch
    value = tensor.detach().cpu().contiguous()
    header = json.dumps({"dtype": str(value.dtype), "shape": list(value.shape)}, sort_keys=True).encode()
    return hashlib.sha256(header + value.view(torch.uint8).numpy().tobytes()).hexdigest()


def allowed_parameters(model):
    return {name: parameter for name, parameter in model.named_parameters()
            if ALLOWED.fullmatch(name) and parameter.is_floating_point() and parameter.ndim == 1}


@contextmanager
def apply_patch(model, patch_path, config, *, include_final_norm=False, include_vision_mergers=False):
    """Apply bounded JSON edits in memory and restore exact originals on exit."""
    import torch
    patch = json.loads(Path(patch_path).read_text(encoding="utf-8"))
    identity = {key: config["model"][key] for key in ("repo_id", "revision")}
    if patch.get("schema_version") != 1 or patch.get("base_model") != identity:
        raise ValueError("Patch schema or pinned base-model identity does not match")
    edits = patch.get("edits")
    if not isinstance(edits, list) or not edits:
        raise ValueError("A WSP candidate needs a nonempty declarative edit list")
    parameters = allowed_parameters(model)
    if include_vision_mergers:
        merger = re.compile(r"model\.visual\.(?:merger|deepstack_merger_list\.\d+)\.norm\.weight")
        parameters.update({n: p for n, p in model.named_parameters()
                           if merger.fullmatch(n) and p.ndim == 1 and p.is_floating_point()})
    if include_final_norm:
        name = "model.language_model.norm.weight"
        parameter = model.get_parameter(name)
        if parameter.ndim != 1 or not parameter.is_floating_point():
            raise ValueError("The final language norm must have floating-point scalar gains")
        parameters[name] = parameter
    originals, proposals, used = {}, {}, set()
    limit = int(config["wsp"]["max_changed_elements"])
    for edit in edits:
        name = edit.get("parameter")
        if name not in parameters:
            raise ValueError(f"Parameter outside this experiment's norm-weight scope: {name}")
        parameter = parameters[name]
        if name not in originals:
            originals[name] = parameter.detach().clone()
            proposals[name] = parameter.detach().clone()
        if tensor_sha256(originals[name]) != edit.get("original_sha256"):
            raise ValueError(f"Patch fingerprint differs from original tensor: {name}")
        indices, values = edit.get("indices"), edit.get("values")
        if not isinstance(indices, list) or not indices or not isinstance(values, list) or len(indices) != len(values):
            raise ValueError("Each edit needs equally sized nonempty indices and values")
        if any(type(index) is not int or index < 0 or index >= parameter.numel() for index in indices):
            raise ValueError("Patch contains an invalid tensor index")
        if any(type(value) not in (int, float) or not math.isfinite(value) for value in values):
            raise ValueError("Patch values must be finite numbers")
        for index in indices:
            if (name, index) in used:
                raise ValueError("A parameter element may be edited only once per candidate")
            used.add((name, index))
        if len(used) > limit:
            raise ValueError("Candidate exceeds the changed-element budget")
        positions = torch.tensor(indices, device=parameter.device, dtype=torch.long)
        numbers = torch.tensor(values, device=parameter.device, dtype=parameter.dtype)
        if edit.get("operation") == "add":
            proposals[name][positions] += numbers
        elif edit.get("operation") == "set":
            proposals[name][positions] = numbers
        elif edit.get("operation") == "scale":
            proposals[name][positions] *= numbers
        else:
            raise ValueError("Supported declarative operations are add, set and scale")
    for name, proposed in proposals.items():
        original = originals[name]
        relative = (proposed.float() - original.float()).norm() / original.float().norm().clamp_min(1e-12)
        if not bool(torch.isfinite(proposed).all()) or float(relative) > float(config["wsp"]["max_relative_l2"]):
            raise ValueError(f"Candidate has nonfinite values or exceeds relative L2 bound: {name}")
    try:
        with torch.no_grad():
            for name, proposed in proposals.items():
                parameters[name].copy_(proposed)
        yield {"changed_elements": len(used), "parameter_names": sorted(proposals)}
    finally:
        with torch.no_grad():
            for name, original in originals.items():
                parameters[name].copy_(original)
        for name, original in originals.items():
            if tensor_sha256(parameters[name]) != tensor_sha256(original):
                raise RuntimeError(f"Original parameter restoration failed: {name}")


@contextmanager
def run_lock(run):
    """Concurrent commands are refused. A killed process may leave a stale lock."""
    path = Path(run) / ".wsp.lock"
    with path.open("x", encoding="utf-8") as stream:
        stream.write(str(os.getpid()))
    try:
        yield
    finally:
        path.unlink(missing_ok=True)


def _load_ledger(run, config):
    run = Path(run)
    ledger = json.loads((run / "ledger.json").read_text(encoding="utf-8"))
    if ledger["data_manifest_sha256"] != file_sha256(Path(config["data"]["manifest_dir"]) / "manifest.json"):
        raise ValueError("WSP data bundle changed")
    if ledger["budget"] != config["wsp"]:
        raise ValueError("A WSP run's fixed budget cannot be changed or reset")
    if ledger["base_model"] != {key: config["model"][key] for key in ("repo_id", "revision")}:
        raise ValueError("WSP pinned base-model identity changed")
    from .baseline import inference_protocol
    if ledger["inference_protocol"] != inference_protocol(config):
        raise ValueError("WSP inference protocol changed")
    load_manifest(config["data"]["manifest_dir"])
    return ledger


def _time_guard(ledger):
    if time.time() - ledger["started_unix"] >= ledger["budget"]["max_wall_seconds"]:
        raise RuntimeError("WSP elapsed-time budget exhausted; the existing run cannot be reset")


def _evaluate(model, processor, rows, config, run, ledger):
    """Reserve each generation's maximum forwards before starting it.

    A crash loses that reservation conservatively. Successful calls refund unused
    forwards. A hook enforces actual forward and elapsed-time bounds. Wall time
    is checked at operation boundaries; a GPU kernel or model load cannot be
    interrupted mid-operation by this Python harness.
    """
    from .runtime import generate
    results = []
    maximum = int(ledger["budget"]["max_new_tokens"])
    if not 1 <= maximum <= 512:
        raise ValueError("WSP token budget must be between 1 and 512")
    for row in rows:
        _time_guard(ledger)
        if ledger["forward_passes_spent"] + maximum > ledger["budget"]["max_forward_passes"]:
            raise RuntimeError("Insufficient remaining forward-pass budget for a generation reservation")
        ledger["forward_passes_spent"] += maximum
        write_json(Path(run) / "ledger.json", ledger)
        calls = 0

        def guard(_module, _args):
            nonlocal calls
            _time_guard(ledger)
            if calls >= maximum:
                raise RuntimeError("Generation exceeded its reserved forward-pass budget")
            calls += 1

        hook = model.register_forward_pre_hook(guard)
        image = None
        try:
            image = load_image(row, config)
            request = messages(image, row["text"], variant="standard")
            result = generate(model, processor, request, config, max_new_tokens=maximum)
        except Exception:
            # Retain the full reservation after failure; it must not be reused.
            write_json(Path(run) / "ledger.json", ledger)
            raise
        finally:
            hook.remove()
            if image is not None:
                image.close()
        ledger["forward_passes_spent"] -= maximum - calls
        ledger["generated_tokens"] += result["generated_tokens"]
        write_json(Path(run) / "ledger.json", ledger)
        results.append({"id": row["id"], "label": row["label"], **result})
    return {"metrics": classification_metrics([r["label"] for r in results], [r["prediction"] for r in results]),
            "predictions": results}


def _rows_for_search(config, ledger=None):
    directory = config["data"]["manifest_dir"]
    train = load_rows(directory, "matched_train")
    validation = load_rows(directory, "baseline_val")
    # A label-independent, stable validation subset; never official final test.
    validation = sorted(validation, key=lambda row: hashlib.sha256(row["id"].encode()).hexdigest())[:int(config["wsp"]["val_size"])]
    if len(validation) < 2 or {row["label"] for row in validation} != {0, 1}:
        raise ValueError("WSP needs both classes in its fixed validation subset; choose a larger preset val_size before starting the search")
    if ledger and ([r["id"] for r in train] != ledger["training_ids"] or [r["id"] for r in validation] != ledger["validation_ids"]):
        raise ValueError("WSP supervision or selection examples changed")
    return train, validation


def start(config):
    from .baseline import inference_protocol
    from .runtime import load_qwen
    load_manifest(config["data"]["manifest_dir"])
    training, validation = _rows_for_search(config)
    if any(type(config["wsp"][key]) not in (int, float) or not math.isfinite(config["wsp"][key]) or config["wsp"][key] <= 0
           for key in ("max_candidates", "max_forward_passes", "max_wall_seconds", "max_changed_elements", "max_relative_l2")):
        raise ValueError("WSP requires positive finite budgets")
    if config["wsp"]["max_editor_calls"] or config["wsp"]["max_editor_tokens"]:
        raise ValueError("No hosted editor is implemented. This harness permits zero API calls/tokens")
    run = new_run(config, "wsp_search")
    ledger = {"version": "facebook_wsp_v1", "status": "initializing", "started_unix": time.time(),
              "base_model": {key: config["model"][key] for key in ("repo_id", "revision")},
              "data_manifest_sha256": file_sha256(Path(config["data"]["manifest_dir"]) / "manifest.json"),
              "inference_protocol": inference_protocol(config), "budget": config["wsp"],
              "training_ids": [r["id"] for r in training], "validation_ids": [r["id"] for r in validation],
              "forward_passes_spent": 0, "generated_tokens": 0, "candidates": [],
              "editor": {"mode": "offline_interactive", "api_calls": 0, "api_tokens": 0,
                         "external_editor_cost": "unknown/excluded; no API invoked by this code"},
              "test_accessed": False}
    write_json(run / "ledger.json", ledger)
    with run_lock(run):
        try:
            model, processor = load_qwen(config)
            parameters = allowed_parameters(model)
            if not parameters:
                raise RuntimeError("No permitted floating-point norm tensors matched this checkpoint")
            packet = {"base_model": ledger["base_model"], "budget": ledger["budget"],
                      "training_examples": [{"id": r["id"], "image": str(Path(config["data"]["raw_root"]) / r["image"]),
                                             "text": r["text"], "label": r["label"]} for r in training],
                      "parameters": [{"name": n, "shape": list(p.shape), "dtype": str(p.dtype),
                                      "original_sha256": tensor_sha256(p),
                                      "first_32_values": p.detach().cpu().float().tolist()[:32]}
                                     for n, p in parameters.items()],
                      "image_note": "Paths identify real files. The editor must open those images to see pixels; a path alone is not visual input.",
                      "validation_labels_exposed": False}
            write_json(run / "editor_packet.json", packet)
            ledger["unmodified_training"] = _evaluate(model, processor, training, config, run, ledger)
            baseline_val = _evaluate(model, processor, validation, config, run, ledger)
            # The editor receives only aggregate validation metrics.
            write_json(run / "unmodified_validation_private.json", baseline_val)
            ledger["unmodified_validation_metrics"] = baseline_val["metrics"]
            ledger["status"] = "awaiting_candidate"
        except Exception as error:
            ledger.update(status="failed", error=str(error))
            raise
        finally:
            write_json(run / "ledger.json", ledger)
    return run


def evaluate_candidate(config, run, candidate):
    from .runtime import load_qwen
    run, candidate = Path(run), Path(candidate)
    with run_lock(run):
        ledger = _load_ledger(run, config)
        _time_guard(ledger)
        if ledger["status"] not in ("awaiting_candidate", "candidate_complete"):
            raise ValueError("Search is not accepting candidates")
        if len(ledger["candidates"]) >= ledger["budget"]["max_candidates"]:
            raise RuntimeError("Candidate budget exhausted")
        if file_sha256(candidate) in {r["patch_sha256"] for r in ledger["candidates"]}:
            raise ValueError("This exact candidate has already consumed a search attempt")
        number = len(ledger["candidates"]) + 1
        folder = run / f"candidate_{number:02d}"
        folder.mkdir(exist_ok=False)
        frozen = folder / "patch.json"
        frozen.write_bytes(candidate.read_bytes())
        record = {"number": number, "status": "started", "patch": frozen.relative_to(run).as_posix(),
                  "patch_sha256": file_sha256(frozen)}
        ledger["candidates"].append(record)
        write_json(run / "ledger.json", ledger)
        try:
            training, validation = _rows_for_search(config, ledger)
            model, processor = load_qwen(config)
            with apply_patch(model, frozen, config) as patch_report:
                record["patch_report"] = patch_report
                train_result = _evaluate(model, processor, training, config, run, ledger)
                validation_result = _evaluate(model, processor, validation, config, run, ledger)
            write_json(folder / "training_feedback.json", train_result)
            write_json(folder / "validation_private.json", validation_result)
            record.update(status="complete", training_metrics=train_result["metrics"],
                          validation_metrics=validation_result["metrics"], originals_restored=True)
            ledger["status"] = "candidate_complete"
        except Exception as error:
            record.update(status="failed", error=str(error))
            ledger["status"] = "awaiting_candidate"
            (folder / "failure.txt").write_text(traceback.format_exc(), encoding="utf-8")
            raise
        finally:
            write_json(run / "ledger.json", ledger)
    return folder


def inspect_tensor(config, run, parameter, offset, count):
    """Export actual norm values for editor inspection, within the same deadline."""
    from .runtime import load_qwen
    run = Path(run)
    with run_lock(run):
        ledger = _load_ledger(run, config)
        _time_guard(ledger)
        if count < 1 or count > 256 or offset < 0:
            raise ValueError("Inspection count must be 1..256 and offset nonnegative")
        model, _ = load_qwen(config)
        permitted = allowed_parameters(model)
        if parameter not in permitted or offset + count > permitted[parameter].numel():
            raise ValueError("Requested tensor/slice is outside the allowed parameter scope")
        _time_guard(ledger)
        tensor = permitted[parameter]
        payload = {"parameter": parameter, "original_sha256": tensor_sha256(tensor),
                   "indices": list(range(offset, offset + count)),
                   "values": tensor.detach().cpu().float().tolist()[offset:offset + count]}
        destination = run / ("inspection_" + hashlib.sha256(f"{parameter}:{offset}:{count}".encode()).hexdigest()[:12] + ".json")
        write_json(destination, payload)
        return destination


def select_candidate(config, run):
    """Select by validation only, including the unmodified model as a control."""
    run = Path(run)
    with run_lock(run):
        ledger = _load_ledger(run, config)
        if ledger.get("status") == "selected":
            raise ValueError("WSP selection is already frozen")
        completed = [r for r in ledger["candidates"] if r["status"] == "complete"]
        if not completed or "unmodified_validation_metrics" not in ledger:
            raise ValueError("No completed candidates and baseline available")
        chosen = min(completed, key=lambda r: (-r["validation_metrics"]["macro_f1"],
                                                r["validation_metrics"]["invalid_rate"], r["number"]))
        if chosen["validation_metrics"]["macro_f1"] <= ledger["unmodified_validation_metrics"]["macro_f1"]:
            ledger.update(status="selected", selected="unmodified", selection_reason="No candidate improved validation macro-F1")
            write_json(run / "ledger.json", ledger)
            return None
        source = run / chosen["patch"]
        if file_sha256(source) != chosen["patch_sha256"]:
            raise ValueError("Candidate patch changed after evaluation")
        payload = json.loads(source.read_text(encoding="utf-8"))
        payload["selection"] = {"data_manifest_sha256": ledger["data_manifest_sha256"],
                                "matched_training_ids": ledger["training_ids"],
                                "wsp_run": str(run.resolve()), "candidate": chosen["number"],
                                "validation_metrics": chosen["validation_metrics"]}
        destination = run / "selected_patch.json"
        if destination.exists():
            raise FileExistsError("Selected patch already exists")
        write_json(destination, payload)
        ledger.update(status="selected", selected=chosen["number"], selected_patch_sha256=file_sha256(destination))
        write_json(run / "ledger.json", ledger)
        return destination


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("start", "inspect", "evaluate", "select"))
    parser.add_argument("--config")
    parser.add_argument("--run")
    parser.add_argument("--candidate")
    parser.add_argument("--parameter")
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--count", type=int, default=32)
    parser.add_argument("--execute-wsp", action="store_true")
    args = parser.parse_args(argv)
    if not args.execute_wsp:
        parser.error("No WSP search started. Add --execute-wsp only when ready.")
    config = load_config(args.config)
    if args.command == "start":
        result = start(config)
    elif not args.run:
        parser.error("--run is required for existing searches")
    elif args.command == "inspect":
        if not args.parameter:
            parser.error("--parameter is required")
        result = inspect_tensor(config, args.run, args.parameter, args.offset, args.count)
    elif args.command == "evaluate":
        if not args.candidate:
            parser.error("--candidate is required")
        result = evaluate_candidate(config, args.run, args.candidate)
    else:
        result = select_candidate(config, args.run)
    print(json.dumps({"output": str(result) if result else None}))


if __name__ == "__main__":
    main()
