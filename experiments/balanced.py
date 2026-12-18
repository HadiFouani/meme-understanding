"""Balanced FHM validation benchmark from harmonized original annotations."""
import json
import random
import sys
from pathlib import Path
from functools import partial
from time import perf_counter
from concurrent.futures import ThreadPoolExecutor

from experiments.context import evaluate
from experiments.facebook.common import load_config, HERE
from experiments.facebook.runtime import load_qwen
from model.storage import settings
from model.enrichment import Extractor, cached
from model.retrieval import retrieve
from model.inference import fast_predict

ROOT = Path("outputs/context")
OUT = ROOT / "balanced100"
CACHE = ROOT / "cache"


def select(cfg):
    frozen = OUT / "sample.json"
    if frozen.exists():
        return json.loads(frozen.read_text())
    pool = []
    with (Path(cfg["corpus_root"]) / "normalized/FHM_FHM-FG.jsonl").open("rb") as stream:
        for line in stream:
            row = json.loads(line)
            if row["split"] != "val" or row["id"].split("_")[-1] in {"72904", "23810", "26453"}:
                continue
            annotations = [ref["original_annotations"] for ref in row["ref"]]
            labels = {a["label"] for a in annotations if type(a.get("label")) is int}
            if len(labels) != 1 or not labels <= {0, 1}:
                continue
            y = labels.pop()
            if any(a["gold_hate"] != [["not_hateful"], ["hateful"]][y]
                   for a in annotations if "gold_hate" in a):
                continue
            pool.append(dict(id=row["id"], image=row["image"], label=y,
                             group=row.get("image_group_id") or row["id"]))
    rng = random.Random(42)
    rng.shuffle(pool)
    seen, selected, counts = set(), [], [0, 0]
    for row in pool:
        if row["group"] in seen or counts[row["label"]] >= 50:
            continue
        seen.add(row["group"])
        counts[row["label"]] += 1
        selected.append(row)
    if counts != [50, 50]:
        raise ValueError(counts)
    frozen.write_text(json.dumps(selected, indent=2))
    return selected


def main():
    from Harmonisation.lookup import _image
    from PIL import Image
    OUT.mkdir(parents=True, exist_ok=True)
    cfg = settings()
    rows = select(cfg)
    print("Selected", len(rows), sum(r["label"] for r in rows), "positive", flush=True)

    def decode(row):
        path = OUT / (row["id"] + ".png")
        if not path.exists():
            image = _image(row["image"], Path(cfg["data_root"]).resolve())
            tmp = path.with_suffix(".tmp")
            image.save(tmp, format="PNG")
            tmp.replace(path)
        with Image.open(path) as im:
            return dict(image=im.convert("RGB"), label=row["label"], record=dict(id=row["id"]))

    if sys.argv[1] == "prepare":
        import torch
        torch.set_num_threads(4)
        extractor = None

        def extract(image):
            nonlocal extractor
            if extractor is None:
                extractor = Extractor(cache=CACHE)
            return extractor(image)

        with ThreadPoolExecutor(5) as pool:
            for n, sample in enumerate(pool.map(decode, rows), 1):
                key, data = cached(sample["image"], CACHE, extract)
                print(n, sample["record"]["id"], key[:8], flush=True)
        return
    samples = [decode(row) for row in rows]
    keys = set()
    for sample in samples:
        key, data = cached(sample["image"], CACHE)
        keys.add(key)
        if sys.argv[1] == "retrieve":
            retrieve(data, ROOT / "wikipedia", online=True)
    if len(keys) != 100:
        raise ValueError("Duplicate pixels")
    if sys.argv[1] == "retrieve":
        return
    model, processor = load_qwen(load_config(HERE / "config.laptop.json"))
    classify = partial(fast_predict, model, processor, decision_only=True)
    start = perf_counter()
    with (OUT / "predictions.jsonl").open("w") as stream:
        scores = evaluate(samples, classify, CACHE, [], stream, wikipedia=True, ablate=True)
    scores.update(seconds_including_warmup=perf_counter()-start, seed=42, target="FHM original validation label")
    (OUT / "metrics.json").write_text(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()
