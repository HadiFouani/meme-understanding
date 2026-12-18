import argparse, json, random, time
import torch
from experiments import phase2 as p
from experiments.facebook.train_laptop import load_laptop_model
from model.enrichment import read_lines


def save(path,data):
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data,indent=2,allow_nan=False))
    tmp.replace(path)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--smoke",action="store_true")
    parser.add_argument("--hours",type=float,default=15)
    a=parser.parse_args()
    start=time.monotonic()
    root=p.ROOT.parent/("qlora_smoke" if a.smoke else "qlora_b1")
    root.mkdir(exist_ok=True)
    if (root/"results.json").exists():
        print("Already completed",root/"results.json")
        return
    if (root/"settings.json").exists() and json.loads((root/"settings.json").read_text())["hours"]!=a.hours:
        parser.error("Resume with the original time budget")
    torch.set_num_threads(4)
    torch.manual_seed(42)
    cfg=p.load_config(p.HERE/"config.laptop.json")
    data=p.HERE/"prepared_official"
    groups={r["group_id"] for r in p.load_rows(data,"val")}
    hashes={p.pixel_sha256(p.image_for(r)) for r in p.frozen_rows()}
    pool=[r for r in p.load_rows(data,"train") if r["split"]=="train"
          and r["group_id"] not in groups and r["image_sha256"] not in hashes]
    rng=random.Random(42)
    rng.shuffle(pool)
    pairs=list(zip(*[[r for r in pool if r["label"]==y] for y in (0,1)]))
    rows=[]
    for epoch in range(3):
        if epoch:
            rng.shuffle(pool)
            pairs=list(zip(*[[r for r in pool if r["label"]==y] for y in (0,1)]))
        rng.shuffle(pairs)
        for i in range(0,len(pairs)-1,2):
            batch=list(pairs[i]+pairs[i+1])
            rng.shuffle(batch)
            rows.extend(batch)
    print("Loading",len(pool))
    model,proc,meta=load_laptop_model(cfg)
    model.gradient_checkpointing_disable()
    model.train()
    model.get_base_model().model.visual.eval()
    params=[v for v in model.parameters() if v.requires_grad]
    opt=torch.optim.AdamW(params,lr=1e-4)
    ids=[proc.tokenizer.encode(s,add_special_tokens=False)[0] for s in ("0","1")]
    import easyocr
    reader=easyocr.Reader(["en"],gpu=False,download_enabled=False)
    print(meta)
    checkpoint=root/"resume.pt"
    step=elapsed=0
    if checkpoint.exists():
        state=torch.load(checkpoint,map_location="cpu",weights_only=True)
        for v,w in zip(params,state["weights"],strict=True):
            v.data.copy_(w)
        opt.load_state_dict(state["opt"])
        step,elapsed=state["step"],state["elapsed"]
        torch.cuda.set_rng_state(state["rng"])
    cache=root/"ocr"
    cache.mkdir(exist_ok=True)
    save(root/"settings.json",dict(meta=meta,config=cfg,hours=a.hours,seed=42,lr=1e-4,
                                   order=[r["id"] for r in rows],batch=4))
    end=2 if a.smoke else len(rows)//4
    while not (root/"evaluation.json").exists() and step<end and (a.smoke or elapsed+time.monotonic()-start<a.hours*3600-900):
        then=time.monotonic()
        records=[]
        for r in rows[step*4:step*4+4]:
            image=p.load_image(r,cfg)
            file=cache/(r["id"]+".json")
            if not file.exists():
                save(file,read_lines(reader,image))
            ocr="\n".join(line["text"] for line in json.loads(file.read_text()))
            msgs=p.make_messages(image,architecture="B",context=p.Context(ocr=ocr,provenance="EasyOCR"),response_format=p.FORMAT)
            x=proc.apply_chat_template(msgs,tokenize=True,return_dict=True,return_tensors="pt",
                                       add_generation_prompt=True).to("cuda")
            logits=model(**x,logits_to_keep=1,use_cache=False).logits[0,-1,ids].float()
            loss=-logits.log_softmax(0)[r["label"]]
            (loss/4).backward()
            records.append([r["id"],r["label"],loss.item()])
            print(step,records[-1],time.monotonic()-then)
        norm=torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
        if a.smoke:
            assert norm.item()>0
        opt.step()
        opt.zero_grad(set_to_none=True)
        step+=1
        used=elapsed+time.monotonic()-start
        save(root/f"step_{step:05}.json",dict(records=records,norm=norm.item(),seconds=time.monotonic()-then,elapsed=used))
        torch.save(dict(weights=[v.detach().cpu() for v in params],opt=opt.state_dict(),
                        step=step,elapsed=used,rng=torch.cuda.get_rng_state()),root/"resume.tmp")
        (root/"resume.tmp").replace(checkpoint)
    assert step
    save(root/"evaluation.json",dict(step=step))
    model.save_pretrained(root/"adapter",save_embedding_layers=False)
    model.eval()
    plan=json.loads((p.ROOT/"plan.json").read_text())
    save(root/"plan.json",{k:{"similar":v["similar"][:4]} for k,v in plan.items()})
    save(root/"demos.json",json.loads((p.ROOT/"demos.json").read_text()))
    torch.cuda.empty_cache()
    p.run(root,(0,4),runtime=(model,proc),limit=2 if a.smoke else None)
    from experiments.b1_summary import report
    report(root,step,a.smoke)


if __name__=="__main__":
    main()
