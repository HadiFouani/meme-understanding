"""Pair each result with the frozen Phase 2 similarity baseline."""
import csv
import json
from statistics import mean,median
from math import comb
from sklearn.metrics import roc_auc_score
from experiments.retrieval_trials import ROOT,p
from experiments.facebook.metrics import classification_metrics


def write(name,rows):
    with (ROOT/name).open("w",encoding="utf8",newline="") as out:
        w=csv.DictWriter(out,fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)


def main():
    rows=p.frozen_rows()
    plan=json.loads((ROOT/"plan.json").read_text())
    demos=json.loads((ROOT/"demos.json").read_text())
    meta=json.loads((ROOT/"similarities.json").read_text())
    with (p.ROOT/"difficulty.csv").open(encoding="utf8") as f:
        hard={r["id"] for r in csv.DictReader(f) if int(r["errors"])==12}
    assert len(hard)==16
    arms=["similar",*plan[rows[0]["id"]]]
    all_items={}
    details=[]
    for arm in arms:
        folder=(p.ROOT if arm=="similar" else ROOT)/"predictions"
        items=[]
        for row in rows:
            key=row["id"]
            item=json.loads((folder/f"{key}_{arm}_4.json").read_text())
            assert item["id"]==key and item["target"]==row["reference"] and item["selection"]==arm
            if arm!="similar":
                ids=item["examples"]
                assert plan[key][arm]==ids and [demos[d]["label"] for d in ids]==[0,1,0,1]
                assert len({demos[d]["group_id"] for d in ids})==4
                if arm in ("no_near","no_exact"):
                    assert not any(d[arm[3:]] for d in meta[key][arm])
            items.append(item)
            details.append(dict(id=key,arm=arm,target=item["target"],hard=key in hard,
                               score=item["score"],prediction=int(item["score"]>=.5),
                               seconds=item["seconds"],reused=item.get("reused",False),examples=" ".join(item["examples"])))
        all_items[arm]=items
    write("decisions.csv",details)
    y=[r["reference"] for r in rows]
    summary=[]
    for t in (.5,.6):
        base=[int(x["score"]>=t) for x in all_items["similar"]]
        for arm,items in all_items.items():
            s=[x["score"] for x in items]
            pred=[int(x>=t) for x in s]
            m=classification_metrics(y,pred)
            times=[x["seconds"] for x in items if not x.get("reused")]
            fixes=sum(a!=c and b==c for a,b,c in zip(base,pred,y))
            losses=sum(a==c and b!=c for a,b,c in zip(base,pred,y))
            n=fixes+losses
            pv=min(1.,2*sum(comb(n,k) for k in range(min(fixes,losses)+1))/2**n)
            summary.append(dict(arm=arm,threshold=t,accuracy=m["accuracy"],precision=m["precision"],
                    recall=m["recall"],f1=m["per_class"]["1"]["f1"],macro=m["macro_f1"],
                    auc=roc_auc_score(y,s),fp=m["per_class"]["1"]["fp"],fn=m["per_class"]["1"]["fn"],
                    hard_correct=sum(x["id"] in hard and b==c for x,b,c in zip(items,pred,y)),
                    fixes=fixes,losses=losses,paired_p=pv,fresh=len(times),
                    mean_s=mean(times) if times else None,median_s=median(times) if times else None))
    write("comparison.csv",summary)
    cases=[dict(id=r["id"],target=r["reference"],ocr=r["ocr"],**{
          arm:int(items[i]["score"]>=.5) for arm,items in all_items.items()})
          for i,r in enumerate(rows) if r["id"] in hard]
    write("hard16.csv",cases)
    print("Non-binary top tokens",sum(x["top"] not in ("0","1") for items in all_items.values() for x in items))


if __name__=="__main__":
    main()
