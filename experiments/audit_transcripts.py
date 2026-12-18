"""Evaluate saved OCR against FHM source transcripts, never used in validation prompts."""
import json
import re
from collections import Counter
from pathlib import Path
from experiments.recheck_ocr import distance
from experiments.taxonomy import RUN, OUT, CACHE, frozen_rows
from model.storage import settings


def clean(text):
    return " ".join(re.findall(r"\w+", text.casefold()))


def main():
    root = Path(settings()["corpus_root"])
    refs, counts, boxes = {}, Counter(), 0
    with (root/"normalized/FHM_FHM-FG.jsonl").open("rb") as stream:
        for line in stream:
            r = json.loads(line)
            if (r.get("text") or "").strip():
                counts[r["split"]] += 1
                refs[r["id"]] = clean(r["text"])
            boxes += bool(re.search(rb'"(?:bbox|bboxes|bounding_boxes|boxes|polygons|text_boxes)"\s*:',line))
    rows = frozen_rows()
    report = dict(transcripts=dict(counts), box_key_rows=boxes, validation_count=len(rows))
    for mode in ("original","filtered","reread"):
        chars = words = ce = we = exact = 0
        for row in rows:
            ref = refs[row["id"]]
            lines = json.loads((CACHE/(row["cache_key"]+".json")).read_text(encoding="utf8"))["lines"]
            if mode=="reread":
                lines=json.loads((RUN/"crops"/(row["id"]+".json")).read_text())
            hyp = clean(" ".join(l["text"] for l in lines if mode!="filtered" or l["confidence"]>=.4))
            chars+=len(ref)
            words+=len(ref.split())
            ce+=distance(ref,hyp)
            we+=distance(ref.split(),hyp.split())
            exact+=ref==hyp
        report[mode]=dict(CER=ce/chars,WER=we/words,exact=exact,characters=chars,words=words)
    print(report)
    (OUT/"transcripts.json").write_text(json.dumps(report,indent=2))


if __name__=="__main__":
    main()
