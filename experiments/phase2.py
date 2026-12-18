"""Nested balanced few-shot B1 trials on frozen Phase 1 validation images."""
import json
import random
import sys
from pathlib import Path
from time import perf_counter
from concurrent.futures import ThreadPoolExecutor

from experiments.phase1 import FORMAT, ROOT as PREVIOUS
from experiments.taxonomy import frozen_rows, image_for, HERE, load_config, load_qwen, pixel_sha256
from experiments.facebook.data import load_image, load_rows
from model.architectures import Context, make_messages

ROOT = PREVIOUS.parent / "phase2"
SEEDS = (42, 123, 2026)
SHOTS = (2,4,8)


def prepare():
    from sklearn.feature_extraction.text import TfidfVectorizer
    import numpy as np
    cfg = load_config(HERE/"config.laptop.json")
    root = HERE/"prepared_official"
    rows = frozen_rows()
    hashes = {pixel_sha256(image_for(r)) for r in rows}
    groups = {r["group_id"] for r in load_rows(root,"val")}
    pool = [r for r in load_rows(root,"train") if r["split"]=="train"
            and r["group_id"] not in groups and r["image_sha256"] not in hashes]
    vector = TfidfVectorizer(analyzer="char_wb",ngram_range=(3,5),sublinear_tf=True)
    train = vector.fit_transform([r["text"] for r in pool])
    sim = (vector.transform([r["ocr"] for r in rows]) @ train.T).toarray()
    plan, selected = {}, {}
    for i,row in enumerate(rows):
        arms = {}
        for seed in (*SEEDS,None):
            order = list(range(len(pool)))
            if seed is None:
                order = np.argsort(-sim[i],kind="stable")
            else:
                random.Random(seed).shuffle(order)
            pairs = [[],[]]
            seen = set()
            for j in order:
                demo = pool[j]
                y = demo["label"]
                if demo["group_id"] in seen or len(pairs[y])==4:
                    continue
                seen.add(demo["group_id"])
                selected[demo["id"]] = demo
                pairs[y].append(demo["id"])
                if len(seen)==8:
                    break
            assert len(seen)==8
            arms[str(seed or "similar")] = [d for pair in zip(*pairs) for d in pair]
        plan[row["id"]] = arms
    folder = ROOT/"examples"
    folder.mkdir(parents=True,exist_ok=True)
    print("Selected",len(selected),"from",len(pool),flush=True)
    def stage(r):
        dest=folder/(r["id"]+".png")
        if not dest.exists():
            im=load_image(r,cfg)
            tmp=dest.with_suffix(".tmp")
            im.save(tmp,format="PNG")
            tmp.replace(dest)
    (ROOT/"plan.json").write_text(json.dumps(plan,indent=2))
    (ROOT/"demos.json").write_text(json.dumps({k:{f:v[f] for f in ("label","text","group_id","image_sha256")} for k,v in selected.items()}))
    with ThreadPoolExecutor(6) as pool_io:
        for i,_ in enumerate(pool_io.map(stage,selected.values()),1):
            if i%50==0:
                print(i,flush=True)


def run(root=ROOT,shots=SHOTS,reuse_phase2=False,*,runtime=None,limit=None,queries=None,loader=image_for,examples=None):
    import torch
    from PIL import Image
    from functools import lru_cache
    rows=(frozen_rows() if queries is None else queries)[:limit]
    examples=examples or ROOT/"examples"
    plan=json.loads((root/"plan.json").read_text())
    demos=json.loads((root/"demos.json").read_text())
    cfg=load_config(HERE/"config.laptop.json")
    model,proc=runtime if runtime is not None else load_qwen(cfg)
    ids=[proc.tokenizer.encode(s,add_special_tokens=False) for s in ("0","1")]
    assert all(len(seq)==1 for seq in ids)
    ids=[seq[0] for seq in ids]

    @lru_cache(maxsize=40)
    def demo(name):
        d=demos[name]
        with Image.open(examples/(name+".png")) as im:
            image=im.convert("RGB")
        assert pixel_sha256(image)==d["image_sha256"]
        return [dict(role="user",content=[dict(type="image",image=image),
                dict(type="text",text="Identity hate? 1 hateful, 0 non-hateful. Embedded text: "+d["text"])]),
                dict(role="assistant",content=[dict(type="text",text=str(d["label"]))])]

    @torch.inference_mode()
    def score(image,ocr,names):
        prefix=[msg for name in names for msg in demo(name)]
        start=perf_counter()
        msgs=prefix+make_messages(image,architecture="B",context=Context(ocr=ocr,provenance="EasyOCR"),
                                  response_format=FORMAT)
        x=proc.apply_chat_template(msgs,tokenize=True,return_dict=True,return_tensors="pt",
                                   add_generation_prompt=True).to(model.device)
        length=x.input_ids.shape[1]
        assert len(x.image_grid_thw)==len(names)+1 and length<=4096
        logits=model(**x,logits_to_keep=1,use_cache=False).logits[0,-1].float()
        pair=logits[ids]
        value=pair.softmax(0)[1].item()
        return dict(score=value,seconds=perf_counter()-start,logits=pair.tolist(),tokens=length,
                    top=proc.tokenizer.decode([logits.argmax().item()]),examples=names)

    folder=root/"predictions"
    folder.mkdir(exist_ok=True)
    done={p.stem for p in examples.glob("*.png")}
    first=rows[0]
    print("Warmup",score(loader(first),first["ocr"],[]),flush=True)
    for i,r in enumerate(rows):
        im=loader(r)
        trials=[(s,n) for s in plan[r["id"]] for n in shots]
        random.Random(i+42).shuffle(trials)
        for s,n in trials:
            dest=folder/f"{r['id']}_{s}_{n}.json"
            if dest.exists():
                continue
            names=plan[r["id"]][s][:n]
            if not set(names)<=done:
                done.update(p.stem for p in examples.glob("*.png"))
                if not set(names)<=done:
                    print("Not staged",s,n,flush=True)
                    continue
            prior=ROOT/"predictions"/f"{r['id']}_similar_{n}.json"
            previous=json.loads(prior.read_text()) if reuse_phase2 else None
            if previous and names==previous["examples"]:
                assert previous["id"]==r["id"] and previous["target"]==r["reference"]
                result=dict(previous,reused=True)
            else:
                if torch.cuda.memory_reserved()>5.3*2**30:
                    torch.cuda.empty_cache()
                result=score(im,r["ocr"],names)
            result.update(id=r["id"],target=r["reference"],selection=s,shots=n)
            tmp=dest.with_suffix(".tmp")
            tmp.write_text(json.dumps(result,allow_nan=False))
            tmp.replace(dest)
            print(i+1,s,n,result["tokens"],round(result["seconds"],2),flush=True)


if __name__=="__main__":
    {"prepare":prepare,"run":run}[sys.argv[1]]()
