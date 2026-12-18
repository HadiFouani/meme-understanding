"""Generate a separate validation explanation sample, then score reviewed evidence.

No automatic model-as-human assessment. A reviewer opens the actual images,
fills the exported CSV rubric and records whether review was human or AI.
"""
from __future__ import annotations

import argparse
from contextlib import nullcontext
import csv
import hashlib
import json
from pathlib import Path

from .baseline import (checkpoint_fingerprint, checkpoint_identity, inference_protocol,
                       _load_demos)
from .common import file_sha256, load_config, new_run, require_execution, write_json
from .data import load_image, load_manifest, load_rows
from .prompts import messages, parse_response

RUBRIC = ("visual_grounding", "text_faithfulness", "identity_reasoning", "stance_handling")


def generate_review(config, selection, *, count=24, adapter=None, wsp_patch=None, execute_inference=False):
    require_execution(config, "inference", execute_inference)
    directory = Path(config["data"]["manifest_dir"])
    load_manifest(directory)
    selected = json.loads(Path(selection).read_text(encoding="utf-8"))
    identity = checkpoint_identity(config, adapter, wsp_patch)
    if (selected.get("version") != "facebook_selection_v1"
        or selected["data_manifest_sha256"] != file_sha256(directory / "manifest.json")
        or checkpoint_fingerprint(selected["checkpoint_identity"]) != checkpoint_fingerprint(identity)
        or selected["inference_protocol"] != inference_protocol(config)):
        raise ValueError("Explanation sample must use an unchanged validation-selected setup")
    rows = load_rows(directory, "baseline_val")
    if not 1 <= count <= len(rows):
        raise ValueError("Explanation sample size is outside the fixed validation sample")
    rows = sorted(rows, key=lambda row: hashlib.sha256(("explanation:" + row["id"]).encode()).hexdigest())[:count]
    condition = selected["condition"]
    by_id = {row["id"]: row for row in load_rows(directory, "train")}
    run = new_run(config, "explanations_val")
    from .runtime import generate, load_qwen
    model, processor = load_qwen(config, adapter=adapter)
    if wsp_patch:
        from .wsp import apply_patch
        context = apply_patch(model, wsp_patch, config)
    else:
        context = nullcontext()
    demonstrations = _load_demos(condition["demo_ids"], by_id, config, selected["input_mode"])
    records = []
    try:
        with context, (run / "responses.jsonl").open("x", encoding="utf-8") as stream:
            for row in rows:
                image = None
                try:
                    if selected["input_mode"] != "text_only":
                        image = load_image(row, config)
                    request = messages(image, row["text"], variant=condition["variant"], demos=demonstrations,
                                       explain=True, input_mode=selected["input_mode"])
                    response = generate(model, processor, request, config, max_new_tokens=192)
                    parsed = parse_response(response["raw_response"], explanation=True)
                finally:
                    if image is not None:
                        image.close()
                record = {"id": row["id"], "image": row["image"], "text": row["text"],
                          "image_sha256": row["image_sha256"], "parsed": parsed, **response}
                # A label-only parser is intentionally not used for explanations.
                record["prediction"] = parsed["label"] if parsed else None
                records.append(record)
                stream.write(json.dumps(record, ensure_ascii=False) + "\n")
                stream.flush()
    finally:
        for demo in demonstrations:
            if demo["image"] is not None:
                demo["image"].close()
    fields = ("id", "image_path", "meme_text", "model_response", "reviewer", "review_type",
              *RUBRIC, "unsupported_visual_claim", "notes")
    with (run / "review.todo.csv").open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for record in records:
            writer.writerow({"id": record["id"], "image_path": str(Path(config["data"]["raw_root"]) / record["image"]),
                             "meme_text": record["text"], "model_response": record["raw_response"]})
    write_json(run / "manifest.json", {"version": "facebook_explanation_v1", "status": "complete",
               "split": "val", "data_manifest_sha256": selected["data_manifest_sha256"],
               "selection_sha256": file_sha256(selection), "checkpoint_identity": identity,
               "responses_sha256": file_sha256(run / "responses.jsonl"),
               "count": count, "ids": [r["id"] for r in records],
               "invalid_explanation_count": sum(r["parsed"] is None for r in records),
               "gold_labels_provided": False, "independent_classification_pass": True,
               "rubric": {"0": "incorrect or unsupported", "1": "partly correct/incomplete", "2": "correct and supported"},
               "review_status": "not_reviewed"})
    return run


def score_reviews(config, run, reviews):
    run = Path(run)
    manifest = json.loads((run / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("version") != "facebook_explanation_v1" or file_sha256(run / "responses.jsonl") != manifest["responses_sha256"]:
        raise ValueError("Unrecognised or changed explanation sample")
    identifiers, scored, seen = set(manifest["ids"]), [], set()
    with Path(reviews).open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["id"] not in identifiers or row["id"] in seen:
                raise ValueError("Review IDs must be unique and belong to this fixed sample")
            seen.add(row["id"])
            if not row.get("reviewer", "").strip():
                if any(row.get(key, "").strip() for key in (*RUBRIC, "unsupported_visual_claim")):
                    raise ValueError("Scored reviews must name a reviewer")
                continue
            if row.get("review_type") not in ("human", "ai"):
                raise ValueError("Record review_type as human or ai; AI review is not human gold")
            for key in RUBRIC:
                if row.get(key) not in ("0", "1", "2", ""):
                    raise ValueError(f"{key} must be 0, 1, 2 or blank for unassessed")
            if row.get("unsupported_visual_claim", "") not in ("true", "false", ""):
                raise ValueError("unsupported_visual_claim must be true, false or blank")
            scored.append(row)
    by_type = {}
    for kind in ("human", "ai"):
        rows = [r for r in scored if r["review_type"] == kind]
        dimensions = {}
        for key in RUBRIC:
            values = [int(r[key]) for r in rows if r[key] != ""]
            dimensions[key] = {"assessed": len(values), "mean_0_to_2": sum(values) / len(values) if values else None}
        assessed = [r for r in rows if r.get("unsupported_visual_claim") in ("true", "false")]
        by_type[kind] = {"reviewed": len(rows), "dimensions": dimensions,
                         "unsupported_claim_assessed": len(assessed),
                         "unsupported_claim_rate": sum(r["unsupported_visual_claim"] == "true" for r in assessed) / len(assessed) if assessed else None}
    destination = new_run(config, "explanation_review")
    write_json(destination / "summary.json", {"generation_run": str(run.resolve()),
               "reviews_sha256": file_sha256(reviews), "sample_size": len(identifiers),
               "unreviewed_count": len(identifiers) - len(scored), "by_review_type": by_type,
               "classification_metrics": "Reported separately by baseline.py; rationale plausibility does not establish classification correctness."})
    return destination


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("generate", "score"))
    parser.add_argument("--config")
    parser.add_argument("--selection")
    parser.add_argument("--adapter")
    parser.add_argument("--wsp-patch")
    parser.add_argument("--count", type=int, default=24)
    parser.add_argument("--run")
    parser.add_argument("--reviews")
    parser.add_argument("--execute-inference", action="store_true")
    parser.add_argument("--write-summary", action="store_true")
    args = parser.parse_args(argv)
    config = load_config(args.config)
    if args.command == "generate":
        if not args.selection:
            parser.error("--selection is required")
        result = generate_review(config, args.selection, count=args.count, adapter=args.adapter,
                                 wsp_patch=args.wsp_patch, execute_inference=args.execute_inference)
    else:
        if not args.run or not args.reviews or not args.write_summary:
            parser.error("Scoring requires --run, --reviews and --write-summary")
        result = score_reviews(config, args.run, args.reviews)
    print(result)


if __name__ == "__main__":
    main()
