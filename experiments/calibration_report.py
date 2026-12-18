"""Audit paired decisions after both runs. No threshold fitting here."""
import csv,json
from math import comb
from statistics import mean
from pathlib import Path

root=Path("outputs/context/balanced100/calibration")
thresholds=json.loads((root/"thresholds.json").read_text())
samples=json.loads((root/"sample.json").read_text())
old=json.loads((root.parent/"qlora_b1/results.json").read_text())
assert len(samples)==len({r["image_sha256"] for r in samples})==200
assert sum(r["label"] for r in samples)==100
assert not {r["harmonised_id"] for r in samples}&{r["id"] for r in old["phase2"]["items"]}


def write(name,rows):
    with (root/name).open("w",newline="",encoding="utf8") as file:
        w=csv.DictWriter(file,fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)


def summarize(rows,split):
    result=[]
    for arm,t in thresholds.items():
        for cutoff in (.5,t):
            tp=fp=fn=fix=loss=0
            for r in rows:
                pred=r[arm]>=cutoff
                base=r["phase2"]>=.5
                y=r["target"]
                tp+=pred and y
                fp+=pred and not y
                fn+=not pred and y
                fix+=pred==y and base!=y
                loss+=pred!=y and base==y
            n=fix+loss
            prob=min(1.,2*sum(comb(n,k) for k in range(min(fix,loss)+1))/2**n)
            pos=[r[arm] for r in rows if r["target"]]
            neg=[r[arm] for r in rows if not r["target"]]
            auc=mean((p>q)+.5*(p==q) for p in pos for q in neg)
            result.append(dict(split=split,arm=arm,threshold=cutoff,
                accuracy=1-(fp+fn)/len(rows),precision=tp/max(1,tp+fp),recall=tp/(tp+fn),
                f1=2*tp/(2*tp+fp+fn),fp=fp,fn=fn,fix=fix,loss=loss,paired_p=prob,
                auc=auc,seconds=mean(r[arm+"_s"] for r in rows),
                hard_correct=sum(r["hard"] and (r[arm]>=cutoff)==r["target"] for r in rows) if split=="dev" else None))
    return result


def pack(key,y,items,hard=False):
    row=dict(id=key,target=y,hard=hard)
    for k,x in items.items():
        assert x["target"]==y and x["id"]==key
        row[k]=x["score"]
        row[k+"_s"]=x["seconds"]
        row[k+"_pred"]=int(x["score"]>=thresholds[k])
    assert items["four"]["examples"]==items["phase2"]["examples"]
    assert len(items["four"]["examples"])==4 and not items["zero"]["examples"]
    return row


dev=[pack(x["id"],x["target"],{k:old[k]["items"][i] for k in thresholds},x["hard"])
     for i,x in enumerate(old["phase2"]["items"])]
assert sum(x["hard"] for x in dev)==16
write("hard16.csv",[x for x in dev if x["hard"]])
write("dev.csv",summarize(dev,"dev"))
hold=[]
for i,s in enumerate(samples):
    key=s["id"]
    items={}
    for k in thresholds:
        path=root/("base" if k=="phase2" else "adapter")/str(i//20*20)/"predictions"
        items[k]=json.loads((path/f"{key}_similar_{0 if k=='zero' else 4}.json").read_text())
    hold.append(pack(key,s["label"],items))
write("holdout_predictions.csv",hold)
write("comparison.csv",summarize(dev,"dev")+summarize(hold,"holdout"))
