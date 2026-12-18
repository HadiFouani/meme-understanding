"""Paired image-only and context-enriched evaluation."""
import argparse
import json
from pathlib import Path
import random
from statistics import mean
from dataclasses import replace
from model.retrieval import retrieve

from experiments.facebook.metrics import classification_metrics
from model.data import HarmonisedDataset
from model.enrichment import Extractor, cached, context, SOURCE
from model.inference import predict, fast_predict
from time import perf_counter
from model.loading import load_model
from model.storage import settings


def evaluate(samples, classifier, cache, knowledge, stream, source=SOURCE, wikipedia=False, ablate=False):
    truth = []
    arms = ["A", "B1", "B2", "B3", "B4"] if ablate else ["A", "B"]
    predictions = {arm: [] for arm in arms}
    times = {arm: [] for arm in arms}
    for sample in samples:
        image = sample["image"]
        key, data = cached(image, cache, source=source)
        evidence = context(data, knowledge)
        if wikipedia:
            pages = retrieve(data, cache.parent / "wikipedia")
            passages = tuple(f"{p['title']}: {p['passage']} ({p['source']})" for p in pages)
            evidence = replace(evidence, retrieval_passages=(passages + evidence.retrieval_passages)[:3])
        row = dict(id=sample["record"]["id"], cache_key=key,
                   ocr=evidence.ocr, description=evidence.visual_description,
                   passages=evidence.retrieval_passages)
        base = replace(evidence, retrieval_passages=())
        contexts = {"A": None, "B": evidence, "B1": replace(base, visual_description=""),
                    "B2": replace(base, ocr=""), "B3": base, "B4": evidence}
        shift = (2 * len(truth)) % len(arms)
        if ablate and not truth:
            print("Untimed warm-up", flush=True)
            classifier(image, architecture="A", context=None)
        for arm in arms[shift:] + arms[:shift]:
            result = classifier(image, architecture="A" if arm == "A" else "B", context=contexts[arm])
            if ablate:
                result["configuration"] = arm
                times[arm].append(result["first_token_seconds"])
                print(row["id"], arm, result["prediction"], flush=True)
            row[arm] = result
            parsed = result["prediction"]
            predictions[arm].append(None if parsed is None else int(parsed["label"] == "hateful"))
        truth.append(int(sample["label"]))
        row["reference"] = truth[-1]
        print(json.dumps(row), file=stream, flush=True)
    scores = {arm: classification_metrics(truth, values) for arm, values in predictions.items()}
    metrics = ["accuracy", "macro_f1"]
    if len(set(truth)) == 1:
        scores["warning"] = "One reference class only. Accuracy measures recall for that class."
        metrics = ["accuracy"]
        for arm in predictions:
            for name in ("macro_f1", "macro_precision", "macro_recall"):
                scores[arm][name] = None
    for arm in arms[1:]:
        scores[arm + "_minus_A"] = {k: scores[arm][k] - scores["A"][k] for k in metrics}
    if ablate:
        scores["mean_decision_seconds"] = {arm: mean(values) for arm, values in times.items()}
    return scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["check", "prepare", "evaluate"])
    parser.add_argument("--settings", type=Path)
    parser.add_argument("--datasets", nargs="+", default=["FHM_FHM-FG"])
    parser.add_argument("--split", choices=["train", "val", "test"], default="val")
    parser.add_argument("--limit", type=int, default=10, help="0 selects every eligible example")
    parser.add_argument("--knowledge", type=Path)
    parser.add_argument("--ablate", action="store_true", help="Compare A, OCR, caption, both, and both with retrieval")
    parser.add_argument("--response", choices=["json", "fast", "label"], default="fast")
    parser.add_argument("--laptop", action="store_true", help="Use verified local 8B cache and CPU output head on small GPUs")
    parser.add_argument("--caption-8b", action="store_true", help="Separate 8B caption pass instead of SmolVLM")
    parser.add_argument("--wikipedia", action="store_true", help="Fetch reference summaries during prepare, use cached pages during evaluate")
    parser.add_argument("--output", type=Path, default=Path("outputs/context"))
    args = parser.parse_args()
    if args.ablate and (args.stage != "evaluate" or args.response == "json" or not args.wikipedia):
        parser.error("--ablate requires evaluate --wikipedia with fast or label responses")
    cfg = settings(args.settings)
    if cfg["task"] != "labels.identity_hate" or args.limit < 0:
        parser.error("Requires labels.identity_hate and a nonnegative limit")
    if args.stage == "evaluate" and args.split == "train":
        parser.error("Use val or test for evaluation")
    files = [Path(cfg["corpus_root"]) / "normalized" / f"{name}.jsonl" for name in args.datasets]
    started = perf_counter()
    dataset = HarmonisedDataset(files, cfg, split=args.split)
    print("Index seconds", round(perf_counter()-started, 3), flush=True)
    if not len(dataset):
        parser.error(f"No eligible examples: {dataset.counts}")
    indices = list(range(len(dataset)))
    random.Random(cfg["seed"]).shuffle(indices)
    indices = indices[:args.limit or None]
    print(args.split, dataset.counts, "selected", len(indices), flush=True)
    cache = args.output / "cache"
    source = SOURCE
    if args.caption_8b:
        from model.registry import spec_for
        spec = spec_for("qwen3_vl_8b")
        source = f"EasyOCR 1.7.2 en + {spec.repo_id}@{spec.revision} laptop={args.laptop}"

    def qwen():
        if args.laptop:
            from experiments.facebook.common import load_config, HERE
            from experiments.facebook.runtime import load_qwen
            return load_qwen(load_config(HERE / "config.laptop.json"))
        return load_model("qwen3_vl_8b", cfg)

    samples = (dataset[i] for i in indices)
    if args.stage == "check":
        for sample in samples:
            sample["image"].load()
        print("Images decoded successfully")
    elif args.stage == "prepare":
        extractor = None

        def extract(image):
            nonlocal extractor
            if extractor is None:
                load = perf_counter()
                extractor = Extractor(qwen() if args.caption_8b else None, source, cache)
                print("Captioner load seconds", round(perf_counter()-load, 3), flush=True)
            return extractor(image)

        for n, sample in enumerate(samples, 1):
            key, data = cached(sample["image"], cache, extract, source)
            if args.wikipedia:
                retrieval = perf_counter()
                pages = retrieve(data, args.output / "wikipedia", online=True)
                print("Retrieval seconds", round(perf_counter()-retrieval, 3), flush=True)
                print("Wikipedia:", [p["title"] for p in pages], flush=True)
            print(n, key, flush=True)
    else:
        knowledge = json.loads(args.knowledge.read_text(encoding="utf8")) if args.knowledge else []
        load = perf_counter()
        model, processor = qwen()
        load_seconds = perf_counter()-load
        print("Classifier load seconds", load_seconds, flush=True)
        from functools import partial
        from datetime import datetime
        run = args.output / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
        run.mkdir(parents=True)
        with (run / "predictions.jsonl").open("w", encoding="utf8") as stream:
            classifier = partial(predict, model, processor)
            if args.response != "json":
                classifier = partial(fast_predict, model, processor, label_only=args.response == "label")
            scores = evaluate(samples, classifier, cache, knowledge, stream, source, args.wikipedia, args.ablate)
        scores.update(load_seconds=load_seconds, elapsed_seconds=perf_counter()-started, source=source)
        scores.update(selection=vars(args), seed=cfg["seed"], eligible_counts=dataset.counts)
        (run / "metrics.json").write_text(json.dumps(scores, default=str, indent=2), encoding="utf8")
        if "warning" in scores:
            print(scores["warning"])
        print(run, scores["mean_decision_seconds"] if args.ablate else scores["B_minus_A"])


if __name__ == "__main__":
    main()
