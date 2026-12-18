"""Re-read low-confidence line crops. Reference transcripts are used only in the audit."""
import json
import re
from PIL import ImageOps
from experiments.taxonomy import RUN, frozen_rows, image_for, CACHE, cached, HERE

def reread(reader, image, line):
    import numpy as np
    if line["confidence"] >= .7:
        return line
    xs, ys = zip(*line["box"])
    crop = image.crop((max(0,int(min(xs))-2), max(0,int(min(ys))-2),
                       min(image.width,int(max(xs))+2), min(image.height,int(max(ys))+2)))
    gray = ImageOps.autocontrast(crop.convert("L"))
    result = reader.recognize(np.asarray(gray), decoder="greedy", reformat=False)
    if not result:
        return line
    _, text, score = result[0]
    if score > max(.35, line["confidence"]+.1) and len(text.strip()) >= len(line["text"])*.65:
        return dict(line, text=text, confidence=float(score), decoder="crop-greedy")
    return line


def distance(a,b):
    d = list(range(len(b)+1))
    for i,x in enumerate(a,1):
        nextrow = [i]
        for j,y in enumerate(b,1):
            nextrow.append(min(d[j]+1,nextrow[-1]+1,d[j-1]+(x!=y)))
        d=nextrow
    return d[-1]


def audit():
    refs = {}
    for s in (HERE/"prepared_official/val.jsonl").read_text(encoding="utf8").splitlines():
        row=json.loads(s)
        refs[row["harmonised_id"]]=row["text"]
    def clean(s):
        return " ".join(re.findall(r"\w+",s.casefold()))
    counts=[0,0,0]
    total=changes=n=0
    for row in frozen_rows():
        if row["id"] not in refs:
            continue
        ref=clean(refs[row["id"]])
        old=json.loads((CACHE/(row["cache_key"]+".json")).read_text(encoding="utf8"))["lines"]
        new=json.loads((RUN/"crops"/(row["id"]+".json")).read_text())
        changes+=sum(x["text"]!=y["text"] for x,y in zip(old,new))
        total+=len(ref)
        n+=1
        for i, lines in enumerate([old,[l for l in old if l["confidence"]>=.4],new]):
            counts[i]+=distance(ref,clean(" ".join(l["text"] for l in lines)))
    print("Matched",n,"changed lines",changes,"normalized CER original/filter/crops",[x/total for x in counts])


if __name__=="__main__":
    import torch
    import easyocr
    torch.set_num_threads(1)
    reader=easyocr.Reader(["en"],gpu=False,detector=False,verbose=False)
    (RUN/"crops").mkdir(exist_ok=True)
    for row in frozen_rows():
        im=image_for(row)
        key,data=cached(im,CACHE)
        lines=[reread(reader,im,line) for line in data["lines"]]
        (RUN/"crops"/(row["id"]+".json")).write_text(json.dumps(lines))
    audit()
