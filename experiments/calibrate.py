import json, random, sys
from pathlib import Path
from statistics import mean
from experiments import phase2 as p

root=p.ROOT.parent/"calibration"
root.mkdir(exist_ok=True)
tuned=p.ROOT.parent/"qlora_b1"
cfg=p.load_config(p.HERE/"config.laptop.json")
data=p.HERE/"prepared_official"


def save(name,x):
    path=name if isinstance(name,Path) else root/name
    temp=path.with_suffix(".tmp")
    temp.write_text(json.dumps(x,indent=2))
    temp.replace(path)


def metrics(items,t):
    pos=[x for x in items if x["score"]>=t]
    tp=sum(x["target"] for x in pos)
    y=sum(x["target"] for x in items)
    return dict(t=t,accuracy=1-(len(pos)+y-2*tp)/len(items),precision=tp/max(len(pos),1),
                recall=tp/y,f1=2*tp/(len(pos)+y),fp=len(pos)-tp,fn=y-tp,
                fixed=[x["id"] for x in items if x.get("hard") and (x["score"]>=t)==x["target"]])


def prepare():
    old=json.loads((tuned/"results.json").read_text())
    thresholds={}
    for k in ("phase2","zero","four"):
        grid=[metrics(old[k]["items"],i/100) for i in range(1,100)]
        save(k+"_grid.json",grid)
        best=max(grid,key=lambda x:(x["f1"],x["accuracy"],-abs(x["t"]-.5)))
        thresholds[k]=best["t"]
        print(k,best)
    save("thresholds.json",thresholds)
    val=p.load_rows(data,"val")
    train=p.load_rows(data,"train")
    used={r["id"] for r in p.frozen_rows()}
    prior=[r for r in val if r["harmonised_id"] in used or r["original_id"] in {"72904","23810","26453"}]
    groups={r["group_id"] for r in prior+train}
    hashes={r["image_sha256"] for r in prior+train}|{p.pixel_sha256(p.image_for(r)) for r in p.frozen_rows()}
    random.Random(2026).shuffle(val)
    rows=[]
    counts=[0,0]
    for r in val:
        y=r["label"]
        if counts[y]>=100 or r["group_id"] in groups or r["image_sha256"] in hashes or r["harmonised_id"] in used:
            continue
        rows.append(r)
        counts[y]+=1
        groups.add(r["group_id"])
        hashes.add(r["image_sha256"])
    assert counts==[100,100],counts
    save("sample.json",[{k:r[k] for k in ("id","harmonised_id","label","image_sha256","group_id")} for r in rows])
    import easyocr,torch
    from model.enrichment import read_lines
    torch.set_num_threads(4)
    reader=easyocr.Reader(["en"],gpu=False,download_enabled=False)
    def stage(r):
        path=root/(r["id"]+".png")
        if not path.exists():
            p.load_image(r,cfg).save(path)
        return path
    from PIL import Image
    with p.ThreadPoolExecutor(5) as pool:
        for i,path in enumerate(pool.map(stage,rows)):
            if not path.with_suffix(".json").exists():
                with Image.open(path) as im:
                    save(path.stem+".json",read_lines(reader,im))
            if i%10==0:
                print(i+1)


def evaluate(which):
    import time, torch
    from PIL import Image
    from sklearn.feature_extraction.text import TfidfVectorizer
    from experiments.facebook.train_laptop import load_laptop_model
    from peft import set_peft_model_state_dict
    from safetensors.torch import load_file
    import numpy as np
    torch.set_num_threads(4)
    if which=="base":
        model,proc=p.load_qwen(cfg)
    else:
        model,proc,_=load_laptop_model(cfg)
        weights=load_file(tuned/"adapter"/"adapter_model.safetensors")
        status=set_peft_model_state_dict(model,weights)
        assert not status.unexpected_keys and not any("lora_" in k for k in status.missing_keys)
        model.eval()
    samples=json.loads((root/"sample.json").read_text())
    pool=p.load_rows(data,"train")
    assert len(pool)==8500
    vector=TfidfVectorizer(analyzer="char_wb",ngram_range=(3,5),sublinear_tf=True)
    matrix=vector.fit_transform([r["text"] for r in pool])
    examples=root/"examples"
    examples.mkdir(exist_ok=True)
    def stage(r):
        path=examples/(r["id"]+".png")
        if not path.exists():
            old=p.ROOT/"examples"/path.name
            if old.exists():
                path.write_bytes(old.read_bytes())
            else:
                p.load_image(r,cfg).save(path)
    def loader(r):
        with Image.open(root/(r["id"]+".png")) as im:
            image=im.convert("RGB")
        assert p.pixel_sha256(image)==r["image_sha256"]
        return image
    for start in range(0,len(samples),20):
        rows=samples[start:start+20]
        folder=root/which/str(start)
        folder.mkdir(parents=True,exist_ok=True)
        plan,selected={},{}
        for r in rows:
            key=r["id"]
            file=root/(key+".json")
            for _ in range(300):
                if file.exists():
                    break
                time.sleep(2)
            r.update(reference=r["label"],ocr="\n".join(x["text"] for x in json.loads(file.read_text())))
            scores=(vector.transform([r["ocr"]])@matrix.T).toarray()[0]
            seen=set()
            pair=[[],[]]
            for i in np.argsort(-scores,kind="stable"):
                d=pool[i]
                target=pair[d["label"]]
                if d["group_id"] in seen or len(target)==4:
                    continue
                seen.add(d["group_id"])
                target.append(d["id"])
                if len(target)<=2:
                    selected[d["id"]]=d
                if len(seen)==8:
                    break
            plan[key]={"similar":[x for ab in zip(*pair) for x in ab][:4]}
        with p.ThreadPoolExecutor(6) as executor:
            list(executor.map(stage,selected.values()))
        save(folder/"plan.json",plan)
        save(folder/"demos.json",{k:{f:v[f] for f in ("label","text","image_sha256","group_id")} for k,v in selected.items()})
        print(which,start)
        p.run(folder,(4,) if which=="base" else (0,4),runtime=(model,proc),
              queries=rows,loader=loader,examples=examples)


if __name__=="__main__":
    if sys.argv[1]=="prepare":
        prepare()
    else:
        evaluate(sys.argv[1])
