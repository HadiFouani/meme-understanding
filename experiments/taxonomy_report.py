"""Export paired metrics and decisions with a fixed validation order."""
import csv
import json
from statistics import median, mean

from experiments.taxonomy import RUN, frozen_rows
from experiments.facebook.metrics import classification_metrics


def main():
    ROWS = frozen_rows()
    saved = json.loads((RUN/"metrics.json").read_text())
    for row in ROWS:
        contexts = [json.loads((RUN/arm/(row["id"]+".json")).read_text())["context"]
                    for arm in ("C-0","C-2","Cbase-0")]
        assert contexts[0] == contexts[1] == contexts[2]
        assert contexts[0]["ocr"] == row["ocr"]
    summary, decisions = [], []
    for arm in ["A","B1","B2","B3","B4",*sorted(saved)]:
        previous = arm not in saved
        records = [row[arm] if previous else json.loads((RUN/arm/(row["id"]+".json")).read_text())
                   for row in ROWS]
        times = []
        labels = []
        for row, result in zip(ROWS, records):
            if not previous:
                assert result["id"] == row["id"] and result["reference"] == row["reference"]
            pred = result["raw_response"]
            labels.append(int(pred) if pred in ("0","1") else None)
            reused = result.get("reused",False)
            if not reused:
                times.append(result["first_token_seconds"])
            decisions.append([arm,row["id"],row["reference"],pred,
                              "" if reused else result["first_token_seconds"],reused])
        s = classification_metrics([r["reference"] for r in ROWS],labels)
        # Reused retrieval controls are diagnostic only.
        timing = [mean(times),median(times)] if len(times)==100 else ["",""]
        summary.append([arm,s["accuracy"],s["precision"],s["recall"],s["per_class"]["1"]["f1"],
                        *timing,s["invalid_count"],len(times)])
    for name,head,rows in [
        ("comparison",["arm","accuracy","precision","recall","hateful_f1","mean_seconds","median_seconds","invalid","fresh_calls"],summary),
        ("decisions",["arm","id","target","prediction","decision_seconds","reused"],decisions)]:
        with (RUN/(name+".csv")).open("w",newline="") as stream:
            writer=csv.writer(stream)
            writer.writerow(head)
            writer.writerows(rows)
    print("C captions and passage hits", [sum(bool(json.loads(path.read_text())["context"][field])
          for path in (RUN/"C-0").glob("fhm*.json")) for field in ("visual_description","retrieval_passages")])


if __name__=="__main__":
    main()
