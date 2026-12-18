import csv
import json
from statistics import mean
from experiments import phase2 as p


def report(root,step,smoke):
    with (p.ROOT/"difficulty.csv").open(encoding="utf8") as f:
        hard={r["id"] for r in csv.DictReader(f) if int(r["errors"])==12}
    assert len(hard)==16
    rows=p.frozen_rows()[:2 if smoke else 100]
    assert len(rows)==(2 if smoke else 100)
    results=dict(smoke=smoke,updates=step,training_presentations=4*step,threshold=.5)
    for name,folder,n in [("phase2",p.ROOT,4),("zero",root,0),("four",root,4)]:
        items=[]
        for r in rows:
            key=r["id"]
            x=json.loads((folder/"predictions"/f"{key}_similar_{n}.json").read_text())
            assert x["id"]==key and x["target"]==r["reference"] and len(x["examples"])==n
            if name=="four":
                assert x["examples"]==results["phase2"]["items"][len(items)]["examples"]
            x.update(pred=int(x["score"]>=.5),hard=key in hard)
            items.append(x)
        correct=[x for x in items if x["pred"]==x["target"]]
        tp=sum(x["target"] for x in correct)
        positives=sum(x["target"] for x in items)
        predicted=sum(x["pred"] for x in items)
        results[name]=dict(accuracy=len(correct)/len(items),precision=tp/max(1,predicted),
            recall=tp/max(1,positives),f1=2*tp/max(1,positives+predicted),
            mean_seconds=mean(x["seconds"] for x in items),
            hard_fixed=[x["id"] for x in correct if x["hard"]],items=items)
        print(name,{k:v for k,v in results[name].items() if k!="items"})
    (root/"results.json").write_text(json.dumps(results,indent=2,allow_nan=False))
