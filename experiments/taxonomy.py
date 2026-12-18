"""Frozen balanced validation comparison, using two train-only multimodal demonstrations."""
import json
import random
import sys
from pathlib import Path
from statistics import mean, median
from PIL import Image

from experiments.balanced import OUT, CACHE
from experiments.facebook.common import load_config, HERE
from experiments.facebook.data import pixel_sha256
from experiments.facebook.metrics import classification_metrics
from experiments.facebook.runtime import load_qwen
from model.architectures import Context
from model.enrichment import cached
from model.inference import fast_predict

RUN = OUT / "taxonomy"
RULE = """Distinguish overlapping categories. Offensive means insulting or vulgar. Mockery
ridicules. Toxic means hostile or abusive. Harmful promotes harm. Aggression threatens.
None alone establishes hate. Identify who is targeted and why, using text and image
jointly. A joke can attack a protected identity indirectly. A personal insult,
historical depiction or quotation without endorsement does not suffice.
Cross-check fallible context against the image. Decide identity hate only."""
def frozen_rows():
    rows = [json.loads(s) for s in (OUT / "predictions.jsonl").read_text().splitlines()]
    assert len(rows) == len({r["cache_key"] for r in rows}) == 100
    assert sum(r["reference"] for r in rows)==50
    return rows


def image_for(row):
    with Image.open(OUT / (row["id"] + ".png")) as im:
        return im.convert("RGB")


def demos():
    cfg = load_config(HERE / "config.laptop.json")
    val = {pixel_sha256(image_for(row)) for row in frozen_rows()}
    manifest = HERE / "prepared_official"
    def read(name):
        return [json.loads(s) for s in (manifest / name).read_text(encoding="utf8").splitlines()]
    groups = {r["group_id"] for r in read("val.jsonl")}
    pool = read("train.jsonl")
    random.Random(42).shuffle(pool)
    messages, ids = [], []
    for y in (0, 1):
        row = next(r for r in pool if r["label"] == y and r["group_id"] not in groups
                   and r["image_sha256"] not in val and r["split"] == "train")
        path = RUN / (row["id"] + ".png")
        if not path.exists():
            with Image.open(Path(cfg["data"]["raw_root"]) / row["image"]) as im:
                im.convert("RGB").save(path)
        with Image.open(path) as im:
            image = im.convert("RGB")
        assert pixel_sha256(image) == row["image_sha256"]
        ids.append(row["id"])
        messages.extend([dict(role="user", content=[dict(type="image", image=image),
                         dict(type="text", text="Identity hate? 1 hateful, 0 non-hateful. Embedded text: "+row["text"])]),
                         dict(role="assistant", content=[dict(type="text", text=str(y))])])
    print("Train examples", ids, flush=True)
    (RUN / "examples.json").write_text(json.dumps(ids))
    return messages


def filtered(lines):
    return "\n".join(line["text"] for line in lines if line["confidence"] >= 0.4)


def evidence(arm, row, data):
    if arm == "B1":
        return Context(ocr=row["ocr"], provenance="EasyOCR")
    if arm == "filtered":
        return Context(ocr=filtered(data["lines"]), provenance="EasyOCR >= 0.4")
    if arm == "old":
        return Context(row["ocr"], row["description"], provenance=data["provenance"])
    from experiments.selective import build
    return build(arm, row, data)


def run(arms):
    RUN.mkdir(exist_ok=True)
    ROWS = frozen_rows()
    examples = demos()
    model, processor = load_qwen(load_config(HERE / "config.laptop.json"))
    fast_predict(model, processor, image_for(ROWS[0]), architecture="A", context=None, decision_only=True)
    for i, row in enumerate(ROWS):
        import torch
        if torch.cuda.is_available() and torch.cuda.memory_reserved() > 5.3 * 2**30:
            torch.cuda.empty_cache()
        image = image_for(row)
        key, data = cached(image, CACHE)
        assert key == row["cache_key"]
        configs = [(a, shots) for a in arms for shots in ((0,) if a == "Cbase" else (0, 2))]
        k = i % len(configs)
        if "retrieval" in arms:
            k = 0 if i%2==0 else 1
        for arm, shots in configs[k:] + configs[:k]:
            folder = RUN / f"{arm}-{shots}"
            folder.mkdir(exist_ok=True)
            path = folder / (row["id"]+".json")
            if path.exists():
                continue
            ctx = evidence(arm, row, data)
            if arm == "retrieval" and not ctx.retrieval_passages and (RUN / f"B3-{shots}" / path.name).exists():
                # Identical prompts on a miss. Reuse paired generated label only.
                prior = json.loads((RUN / f"B3-{shots}" / path.name).read_text())
                assert prior["context"]["ocr"] == ctx.ocr and prior["context"]["visual_description"] == ctx.visual_description
                prior.update(arm=arm, reused=True)
                path.write_text(json.dumps(prior))
                continue
            result = fast_predict(model, processor, image, architecture="C" if arm.startswith("C") else "B", context=ctx,
                                  taxonomy="" if arm=="Cbase" else RULE, examples=examples if shots else (), decision_only=True)
            result.update(id=row["id"], reference=row["reference"], context=vars(ctx), arm=arm, shots=shots)
            path.write_text(json.dumps(result))
        print("Completed", i+1, flush=True)
    report()


def report():
    ROWS = frozen_rows()
    results = {}
    for folder in sorted(RUN.iterdir()):
        if not folder.name.endswith(("-0", "-2")) or len(list(folder.glob("fhm*.json"))) != 100:
            continue
        records = [json.loads((folder / (r["id"]+".json")).read_text()) for r in ROWS]
        assert all(x["reference"] == y["reference"] and x["id"] == y["id"] for x,y in zip(records,ROWS))
        scores = classification_metrics([r["reference"] for r in records],
            [int(r["raw_response"]) if r["raw_response"] in ("0","1") else None for r in records])
        times = [r["first_token_seconds"] for r in records]
        scores.update(mean=mean(times), median=median(times), f1=scores["per_class"]["1"]["f1"])
        results[folder.name] = scores
        print(folder.name, [round(scores[k],4) for k in ("accuracy","precision","recall","f1","mean","median","invalid_count")])
    (RUN / "metrics.json").write_text(json.dumps(results,indent=2))


if __name__ == "__main__":
    run(sys.argv[1:]) if sys.argv[1:] else report()
