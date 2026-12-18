"""Frozen image + transcription probes. Reuse logits only for identical prompts per image."""
import json
from pathlib import Path
from time import perf_counter
from experiments.taxonomy import OUT, RUN, CACHE, frozen_rows, image_for, load_qwen, load_config, HERE
from model.architectures import Context, make_messages
from model.enrichment import cached
from model.storage import settings

ROOT = OUT / "phase1"
FORMAT = "Reply with 1 for hateful or 0 for non-hateful as the first token. Then give one reason in at most 12 words."


def variants(row, data, transcript):
    lines = data["lines"]
    raw = "\n".join(l["text"] for l in lines)
    assert raw == row["ocr"] and transcript.strip()
    crops = json.loads((RUN/"crops"/(row["id"]+".json")).read_text())
    return {"A": None, "B1": raw, "reread": "\n".join(l["text"] for l in crops),
            "oracle": transcript, "normalized": " ".join(raw.casefold().split()),
            "flagged": "\n".join(("[uncertain] " if l["confidence"] < .4 else "") + l["text"] for l in lines)}


def main():
    import torch
    ROOT.mkdir(exist_ok=True)
    rows = frozen_rows()
    path = Path(settings()["corpus_root"])/"normalized/FHM_FHM-FG.jsonl"
    with path.open("rb") as f:
        refs = {r["id"]:r["text"] for r in map(json.loads,f) if r["split"]=="val"}
    cfg = load_config(HERE/"config.laptop.json")
    model, processor = load_qwen(cfg)
    ids = [processor.tokenizer.encode(x,add_special_tokens=False) for x in ("0","1")]
    assert all(len(seq)==1 for seq in ids)
    ids = [seq[0] for seq in ids]

    @torch.inference_mode()
    def score(image,text):
        start = perf_counter()
        ctx = None if text is None else Context(ocr=text,provenance="phase1")
        messages = make_messages(image,architecture="A" if ctx is None else "B",context=ctx,response_format=FORMAT)
        x = processor.apply_chat_template(messages, tokenize=True,return_dict=True,return_tensors="pt",
                                          add_generation_prompt=True).to(model.device)
        logits = model(**x,logits_to_keep=1,use_cache=False).logits[0,-1].float()
        pair = logits[ids]
        value = pair.softmax(0)[1].item()
        elapsed = perf_counter()-start
        return dict(score=value,logits=pair.tolist(),seconds=elapsed,top=processor.tokenizer.decode([logits.argmax().item()]))

    print("Warmup",score(image_for(rows[0]),None),flush=True)
    for i,row in enumerate(rows):
        dest = ROOT/(row["id"]+".json")
        if dest.exists():
            continue
        image = image_for(row)
        key,data = cached(image,CACHE)
        assert key==row["cache_key"]
        inputs = list(variants(row,data,refs[row["id"]]).items())
        shift = i%len(inputs)
        results,seen = {},{}
        if torch.cuda.memory_reserved()>5.3*2**30:
            torch.cuda.empty_cache()
        for name,text in inputs[shift:]+inputs[:shift]:
            if text in seen:
                results[name]=dict(results[seen[text]],reused=seen[text])
            else:
                results[name]=score(image,text)
                seen[text]=name
        tmp=dest.with_suffix(".tmp")
        tmp.write_text(json.dumps(dict(id=row["id"],ref=row["reference"],results=results),allow_nan=False))
        tmp.replace(dest)
        print(i+1, len(seen),round(sum(results[a]["seconds"] for a in seen.values()),2),flush=True)


if __name__=="__main__":
    main()
