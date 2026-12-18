"""Binary metrics with an explicit invalid-response class and fixed denominator."""
from __future__ import annotations


def classification_metrics(truth, predictions):
    truth, predictions = list(truth), list(predictions)
    if len(truth) != len(predictions) or not truth:
        raise ValueError("Metrics need equally sized, nonempty sequences")
    if any(type(y) is not int or y not in (0, 1) for y in truth):
        raise ValueError("Reference labels must be original binary integers")
    if any(p is not None and (type(p) is not int or p not in (0, 1)) for p in predictions):
        raise ValueError("Predictions must be 0, 1 or None for invalid")
    per_class = {}
    for label in (0, 1):
        tp = sum(y == label and p == label for y, p in zip(truth, predictions))
        fp = sum(y != label and p == label for y, p in zip(truth, predictions))
        # Invalid answers are failures, not silently dropped observations.
        fn = sum(y == label and p != label for y, p in zip(truth, predictions))
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per_class[str(label)] = {"precision": precision, "recall": recall, "f1": f1,
                                 "support": truth.count(label), "tp": tp, "fp": fp, "fn": fn}
    valid = [(y, p) for y, p in zip(truth, predictions) if p is not None]
    correct = sum(y == p for y, p in valid)
    confusion = {str(y): {str(p): sum(a == y and b == p for a, b in zip(truth, predictions))
                           for p in (0, 1)} for y in (0, 1)}
    for y in (0, 1):
        confusion[str(y)]["invalid"] = sum(a == y and b is None for a, b in zip(truth, predictions))
    return {"count": len(truth), "accuracy": correct / len(truth),
            "macro_f1": sum(v["f1"] for v in per_class.values()) / 2,
            "macro_precision": sum(v["precision"] for v in per_class.values()) / 2,
            "macro_recall": sum(v["recall"] for v in per_class.values()) / 2,
            "precision": per_class["1"]["precision"], "recall": per_class["1"]["recall"],
            "invalid_count": len(truth) - len(valid), "invalid_rate": 1 - len(valid) / len(truth),
            "valid_only_accuracy": correct / len(valid) if valid else None,
            "per_class": per_class, "confusion": confusion,
            "auroc": None, "auroc_reason": "No calibrated probability scores collected"}
