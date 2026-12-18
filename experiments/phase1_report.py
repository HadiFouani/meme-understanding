"""Fixed thresholds and repeated held-out threshold selection on frozen validation scores."""
import csv
import json
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score, precision_recall_curve, auc
from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression
from experiments.phase1 import ROOT, frozen_rows


def metrics(y, pred):
    pos = y == 1
    tp = np.sum(pred & pos,axis=-1)
    tn = np.sum(~pred & ~pos,axis=-1)
    fp,fn = (~pos).sum()-tn,pos.sum()-tp
    f1 = 2*tp/(2*tp+fp+fn)
    return dict(accuracy=(tp+tn)/len(y),precision=tp/np.maximum(1,tp+fp),recall=tp/(tp+fn),
                f1=f1,macro=(f1+2*tn/(2*tn+fp+fn))/2,fp=fp,fn=fn)


def write(name,items):
    with (ROOT/name).open("w",newline="") as out:
        w=csv.DictWriter(out,fieldnames=items[0])
        w.writeheader()
        w.writerows(items)


def load():
    rows=frozen_rows()
    records=[json.loads((ROOT/(r["id"]+".json")).read_text()) for r in rows]
    assert all(r["id"]==s["id"] and r["reference"]==s["ref"] for r,s in zip(rows,records))
    inputs=["A","B1","reread","normalized","flagged","oracle"]
    scores={a:np.array([r["results"][a]["score"] for r in records]) for a in inputs}
    margins={a:np.array([np.diff(r["results"][a]["logits"])[0] for r in records]) for a in inputs}
    times={a:np.array([r["results"][a]["seconds"] for r in records]) for a in inputs}
    for a in ["A","B1"]:
        print(a,"top-token mismatches",sum(r["results"][a]["top"]!=s[a]["raw_response"] for r,s in zip(records,rows)))
    for name,arms in {"A+B1":["A","B1"],"OCR_vote":["B1","reread","normalized","flagged"]}.items():
        scores[name]=np.mean([scores[a] for a in arms],axis=0)
        times[name]=np.sum([times[a] for a in arms],axis=0)
    return rows,np.array([r["ref"] for r in records]),scores,times,margins


def main():
    rows,y,scores,times,margins=load()
    grid=np.arange(1,100)/100
    folds=[list(StratifiedKFold(5,shuffle=True,random_state=42+i).split(y,y)) for i in range(10)]
    summary,sweep,log,details=[],[],[],[]
    for name,p in scores.items():
        precision,recall,_=precision_recall_curve(y,p)
        base=dict(arm=name,auroc=roc_auc_score(y,p),pr_auc=auc(recall,precision),
                  AP=average_precision_score(y,p),mean_s=times[name].mean(),median_s=np.median(times[name]))
        for t in grid:
            sweep.append(dict(arm=name,threshold=t,**metrics(y,p>=t)))
        summary.append(dict(**base,rule="default",**metrics(y,p>=.5),macro_sd=0,threshold=.5))
        for objective in ("macro","f1","exact_f1","exact_macro","regularized","median_split"):
            runs=[]
            cuts=[]
            for n,split in enumerate(folds):
                held=np.zeros(len(y),dtype=bool)
                for k,(fit,test) in enumerate(split):
                    candidates = grid if objective in ("macro","f1") else np.unique(np.r_[.5,p[fit]])
                    m=metrics(y[fit],p[fit]>=candidates[:,None])
                    criterion=m["f1" if objective.endswith("f1") else "macro"]
                    if objective=="regularized":
                        criterion=criterion-.05*abs(candidates-.5)
                    best=np.flatnonzero(criterion==criterion.max())
                    t=candidates[best[np.argmin(abs(candidates[best]-.5))]]
                    if objective=="median_split":
                        t=np.median(p[fit])
                    held[test]=p[test]>=t
                    cuts.append(t)
                    log.append(dict(arm=name,objective=objective,seed=n+42,fold=k,threshold=t))
                    if n==0:
                        for idx in test:
                            details.append(dict(id=rows[idx]["id"],arm=name,objective=objective,fold=k,
                                                threshold=t,score=p[idx],prediction=int(held[idx]),target=y[idx]))
                runs.append(metrics(y,held))
            summary.append(dict(**base,rule=objective,**{key:np.mean([r[key] for r in runs]) for key in runs[0]},
                                macro_sd=np.std([r["macro"] for r in runs]),threshold=np.median(cuts)))
    for arms in (["B1"],["reread"],["A","B1"],["B1","reread","normalized","flagged"]):
        x=np.column_stack([margins[a] for a in arms])
        name="+".join(arms)
        latency=sum(times[a] for a in arms)
        for penalty in (.001,.1,10):
            runs=[]
            for n,split in enumerate(folds):
                held=np.zeros(len(y))
                for k,(fit,test) in enumerate(split):
                    lr=LogisticRegression(C=penalty).fit(x[fit],y[fit])
                    held[test]=lr.predict_proba(x[test])[:,1]
                pr,rc,_=precision_recall_curve(y,held)
                runs.append(dict(**metrics(y,held>=.5),auroc=roc_auc_score(y,held),
                                 pr_auc=auc(rc,pr),AP=average_precision_score(y,held)))
            summary.append(dict(arm=name,rule=f"logistic-{penalty}",threshold=.5,
                            mean_s=latency.mean(),median_s=np.median(latency),
                            macro_sd=np.std([r["macro"] for r in runs]),
                            **{key:np.mean([r[key] for r in runs]) for key in runs[0]}))
    write("comparison.csv",summary)
    write("thresholds.csv",sweep)
    write("folds.csv",log)
    write("held_out.csv",details)
    for r in summary:
        print(r["arm"],r["rule"],*[round(r[k],4) for k in ("accuracy","precision","recall","f1","macro","auroc","pr_auc","threshold","mean_s")])


if __name__=="__main__":
    main()
