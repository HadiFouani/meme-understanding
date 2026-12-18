"""Phase 2 extensions. All retrieval metadata is constructed from train labels and query pixels/OCR."""
import json
from pathlib import Path
import sys
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from experiments import phase2 as p

ROOT=p.ROOT.parent/"retrieval_trials"
CFG=p.load_config(p.HERE/"config.laptop.json")
REV="f775b65a79762255128c981547af89addcfe0f88"


def pool():
    folder=p.HERE/"prepared_official"
    groups={x["group_id"] for x in p.load_rows(folder,"val")}
    hashes={p.pixel_sha256(p.image_for(r)) for r in p.frozen_rows()}
    data=[r for r in p.load_rows(folder,"train") if r["split"]=="train" and
          r["group_id"] not in groups and r["image_sha256"] not in hashes]
    assert len(data)==8500
    return data


def embed():
    import torch
    from transformers import AutoImageProcessor, SiglipVisionModel
    directory=ROOT/"vectors"
    directory.mkdir(parents=True,exist_ok=True)
    records=p.frozen_rows()+pool()
    name="google/siglip2-base-patch16-384"
    processor=AutoImageProcessor.from_pretrained(name,revision=REV,local_files_only=True)
    model=SiglipVisionModel.from_pretrained(name,revision=REV,local_files_only=True,dtype=torch.float16).eval().cuda()
    torch.set_num_threads(4)
    def read(r):
        if "ocr" in r:
            return p.image_for(r)
        import time
        for attempt in range(4):
            try:
                return p.load_image(r,CFG)
            except OSError:
                time.sleep(1+attempt)
        print("Retry later",r["id"],flush=True)
        return None
    missing=[r for r in records if not (directory/(r["id"]+".npy")).exists()]
    print("Remaining",len(missing),flush=True)
    with ThreadPoolExecutor(12) as executor,torch.inference_mode():
        for start in range(0,len(missing),120):
            chunk=missing[start:start+120]
            images=executor.map(read,chunk)
            for i in range(0,len(chunk),8):
                batch=chunk[i:i+8]
                valid=[(r,im) for r in batch if (im:=next(images)) is not None]
                if not valid:
                    continue
                batch,ims=zip(*valid)
                pixels=processor(images=list(ims),return_tensors="pt").pixel_values
                features=model(pixel_values=pixels.to("cuda",dtype=torch.float16)).pooler_output.float()
                feats=torch.nn.functional.normalize(features).cpu().numpy()
                assert np.isfinite(feats).all()
                for r,v in zip(batch,feats):
                    path=directory/(r["id"]+".npy")
                    tmp=path.with_suffix(".tmp")
                    with tmp.open("wb") as stream:
                        np.save(stream,v)
                    tmp.replace(path)
            print(start+len(chunk),flush=True)


def balanced(order,data):
    bins=[[],[]]
    groups=set()
    for j in order:
        r=data[j]
        if len(bins[r["label"]])<2 and r["group_id"] not in groups:
            groups.add(r["group_id"])
            bins[r["label"]].append(int(j))
        if len(groups)==4:
            return [x for pair in zip(*bins) for x in pair]
    raise ValueError("Insufficient independent examples")


def prepare():
    from sklearn.feature_extraction.text import TfidfVectorizer
    from experiments.audit_transcripts import clean
    data=pool()
    rows=p.frozen_rows()
    refs=json.loads((p.ROOT/"audit.json").read_text())
    old=json.loads((p.ROOT/"plan.json").read_text())
    vec=TfidfVectorizer(analyzer="char_wb",ngram_range=(3,5),sublinear_tf=True)
    t=vec.fit_transform([r["text"] for r in data])
    sims=(vec.transform([r["ocr"] for r in rows]) @ t.T).toarray()
    texts=np.array([clean(r["text"]) for r in data])
    clean_vec=TfidfVectorizer(analyzer="char_wb",ngram_range=(3,5),sublinear_tf=True)
    train_clean=clean_vec.fit_transform(texts)
    targets=[clean(refs[r["id"]]["text"]) for r in rows]
    overlap=(clean_vec.transform(targets)@train_clean.T).toarray()
    if (ROOT/"index.npz").exists():
        with np.load(ROOT/"index.npz") as archive:
            vectors=np.stack([archive[r["id"]] for r in rows+data])
    else:
        vectors=np.stack([np.load(ROOT/"vectors"/(r["id"]+".npy")) for r in rows+data])
    assert np.allclose(np.linalg.norm(vectors,axis=1),1,atol=.002)
    v=vectors[len(rows):]
    vis=vectors[:len(rows)]@v.T
    labels=np.array([r["label"] for r in data])
    groups=np.array([r["group_id"] for r in data])
    difficulty={}
    plan,selected,meta={},{},{}
    for i,r in enumerate(rows):
        key=r["id"]
        text=sims[i]
        visual=vis[i]
        def rank(values):
            return np.argsort(-values,kind="stable")
        order=rank(text)
        assert [data[j]["id"] for j in balanced(order,data)]==old[key]["similar"][:4]
        exact=texts==targets[i]
        near=exact | (overlap[i]>=.80) | (text>=.80)
        # Reciprocal rank fusion avoids relying on the absolute scale of cosine values.
        fused=1/(60+rank(text).argsort())+1/(60+rank(visual).argsort())
        arms={"no_exact":balanced(order[~exact[order]],data),
              "no_near":balanced(order[~near[order]],data),
              "visual":balanced(rank(visual),data),
              "hybrid":balanced(rank(fused),data)}
        # Form opposite-label pairs with similar training text, retaining query proximity.
        neg,pos=[order[labels[order]==y][:40] for y in (0,1)]
        affinity=(t[neg]@t[pos].T).toarray()
        pair_score=.35*(text[neg,None]+text[pos])+.30*affinity
        used=set()
        pairs=[]
        for flat in rank(pair_score.ravel()):
            a,b=np.unravel_index(flat,pair_score.shape)
            j,k=neg[a],pos[b]
            if len({groups[j],groups[k]}-used)!=2:
                continue
            used.update([groups[j],groups[k]])
            pairs.extend([int(j),int(k)])
            if len(pairs)==4:
                break
        arms["contrast"]=pairs
        # Train-only neighborhood disagreement for locally relevant candidates.
        candidates=np.concatenate([order[labels[order]==y][:25] for y in (0,1)])
        missing=[int(j) for j in candidates if int(j) not in difficulty]
        if missing:
            for j,similarities in zip(missing,(t[missing]@t.T).toarray()):
                similarities[groups==groups[j]]=-1
                nn=rank(similarities)[:8]
                difficulty[j]=float(np.mean(labels[nn]!=labels[j]))
        hard_score=.7*text[candidates]+.3*np.array([difficulty[j] for j in candidates])
        arms["hard"]=balanced(candidates[rank(hard_score)],data)
        plan[key]={}
        meta[key]={}
        for name,idx in arms.items():
            assert len(set(groups[idx]))==4 and list(labels[idx])==[0,1,0,1]
            plan[key][name]=[data[j]["id"] for j in idx]
            meta[key][name]=[dict(text=float(text[j]),visual=float(visual[j]),
                                   exact=bool(exact[j]),near=bool(near[j]),difficulty=difficulty.get(j)) for j in idx]
            for j in idx:
                selected[data[j]["id"]]=data[j]
    for name,obj in [("plan",plan),("similarities",meta),("demos",{k:{f:v[f] for f in ("label","text","group_id","image_sha256")} for k,v in selected.items()})]:
        (ROOT/(name+".json")).write_text(json.dumps(obj,indent=2))
    print("Selected",len(selected),flush=True)
    def stage(r):
        folder=p.ROOT/"examples"
        dest=folder/(r["id"]+".png")
        if not dest.exists():
            im=p.load_image(r,CFG)
            tmp=dest.with_suffix(".tmp")
            im.save(tmp,format="PNG")
            tmp.replace(dest)
    with ThreadPoolExecutor(8) as executor:
        list(executor.map(stage,selected.values()))


def run():
    p.run(root=ROOT,shots=(4,),reuse_phase2=True)


if __name__=="__main__":
    {"embed":embed,"prepare":prepare,"run":run}[sys.argv[1]]()
