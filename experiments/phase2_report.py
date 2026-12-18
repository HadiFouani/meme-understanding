"""Audit completed paired runs and export performance and disagreement records."""
import csv
import json
import re
from statistics import mean,median
from collections import Counter
from sklearn.metrics import roc_auc_score, average_precision_score
from experiments.phase2 import ROOT,PREVIOUS,SEEDS,SHOTS,frozen_rows
from experiments.facebook.metrics import classification_metrics


def save(name,rows):
    with (ROOT/name).open("w",encoding="utf8",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def main():
    rows=frozen_rows()
    demo=json.loads((ROOT/"demos.json").read_text())
    plan=json.loads((ROOT/"plan.json").read_text())
    configs={("phase1",0):[]}
    details=[]
    for row in rows:
        key=row["id"]
        prev=json.loads((PREVIOUS/(key+".json")).read_text())
        assert prev["ref"]==row["reference"]
        configs["phase1",0].append(prev["results"]["B1"])
        for seed in (*map(str,SEEDS),"similar"):
            for n in SHOTS:
                item=json.loads((ROOT/"predictions"/f"{key}_{seed}_{n}.json").read_text())
                ids=item["examples"]
                assert ids==plan[key][seed][:n] and len(set(demo[d]["group_id"] for d in ids))==n
                assert sum(demo[d]["label"] for d in ids)==n//2
                assert item["id"]==key and item["target"]==row["reference"]
                configs.setdefault((seed,n),[]).append(item)
                details.append({**item,"pred50":int(item["score"]>=.5),"pred60":int(item["score"]>=.6)})
    save("decisions.csv",details)
    truth=[r["reference"] for r in rows]
    scores=[]
    for threshold in (.5,.6):
        base=[int(r["score"]>=threshold) for r in configs["phase1",0]]
        for (arm,n),items in configs.items():
            p=[r["score"] for r in items]
            pred=[int(v>=threshold) for v in p]
            m=classification_metrics(truth,pred)
            times=[r["seconds"] for r in items]
            scores.append(dict(arm=arm,n=n,cutoff=threshold,accuracy=m["accuracy"],precision=m["precision"],
                recall=m["recall"],f1=m["per_class"]["1"]["f1"],macro=m["macro_f1"],
                auc=roc_auc_score(truth,p),ap=average_precision_score(truth,p),
                mean_s=mean(times),median_s=median(times),fp=m["per_class"]["1"]["fp"],fn=m["per_class"]["1"]["fn"],
                fixed=sum(x!=y and y==z for x,y,z in zip(base,pred,truth)),
                broken=sum(x!=y and x==z for x,y,z in zip(base,pred,truth))))
    save("comparison.csv",scores)
    errors=[]
    refs=json.loads((ROOT/"audit.json").read_text())
    for i,r in enumerate(rows):
        preds=[int(items[i]["score"]>=.5) for (_,n),items in configs.items() if n]
        y=truth[i]
        mistakes=sum(p!=y for p in preds)
        base=int(configs["phase1",0][i]["score"]>=.5)
        oracle=json.loads((PREVIOUS/(r["id"]+".json")).read_text())["results"]["oracle"]["score"]
        errors.append(dict(id=r["id"],target=y,baseline=base,errors=mistakes,oracle=int(oracle>=.5),
                          cer=refs[r["id"]]["cer"],source_text=refs[r["id"]]["text"],
                          inconsistent=int(0<mistakes<12),ocr=r["ocr"],image=r["id"]+".png"))
    save("difficulty.csv",sorted(errors,key=lambda e:-e["errors"]))
    def clean(s):
        return " ".join(re.findall(r"\w+",s.casefold()))
    overlap=[]
    for (arm,n),items in configs.items():
        if arm!="similar":
            continue
        same=[any(clean(demo[d]["text"])==clean(refs[r["id"]]["text"]) for d in item["examples"])
              for r,item in zip(rows,items)]
        for flag in (True,False):
            idx=[i for i,v in enumerate(same) if v==flag]
            for name in ("phase1","similar",*map(str,SEEDS)):
                values=configs[name,0 if name=="phase1" else n]
                m=classification_metrics([truth[i] for i in idx],[int(values[i]["score"]>=.5) for i in idx])
                overlap.append(dict(arm=name,n=n,same_text=flag,count=len(idx),accuracy=m["accuracy"],
                                    f1=m["per_class"]["1"]["f1"]))
    save("overlap.csv",overlap)
    random_summary=[]
    for t in (.5,.6):
        for n in SHOTS:
            sub=[s for s in scores if s["cutoff"]==t and s["n"]==n and s["arm"]!="similar"]
            random_summary.append(dict(n=n,cutoff=t,min_f1=min(s["f1"] for s in sub),
                max_f1=max(s["f1"] for s in sub),**{k:mean(s[k] for s in sub)
                for k in ("accuracy","precision","recall","f1","macro","auc","mean_s")}))
    save("random_means.csv",random_summary)
    print(Counter((e["target"],e["baseline"],"all" if e["errors"]==12 else "none" if not e["errors"] else "mixed") for e in errors))
    print("Nonbinary top tokens",sum(d["top"] not in ("0","1") for d in details))
    for s in scores:
        print(s["arm"],s["n"],s["cutoff"],*[round(s[k],3) for k in ("accuracy","precision","recall","f1","macro","auc","mean_s")])


if __name__=="__main__":
    main()
