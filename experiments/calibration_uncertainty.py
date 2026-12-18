import csv,random,json
from pathlib import Path
root=Path("outputs/context/balanced100/calibration")
with (root/"holdout_predictions.csv").open() as f:
    rows=list(csv.DictReader(f))
rng=random.Random(42)
groups=[[i for i,r in enumerate(rows) if int(r["target"])==y] for y in (0,1)]
def diff(idx):
    def score(k):
        preds=[int(rows[i][k+"_pred"]) for i in idx]
        return 2*sum(preds[100:])/(100+sum(preds))
    return score("four")-score("phase2")
v=sorted(diff(rng.choices(groups[0],k=100)+rng.choices(groups[1],k=100)) for _ in range(10000))
ci=[v[249],v[9749]]
print(ci)
(root/"paired_f1_ci.json").write_text(json.dumps(dict(seed=42,iterations=10000,percentile95=ci)))
