"""Lazy JSONL access: preserve unknown labels, partitions, provenance and image locators."""
import json
from pathlib import Path


def value_at(record, path):
    obj = record
    for key in path.split("."):
        if not isinstance(obj, dict):
            return None
        obj = obj.get(key)
    return obj


class HarmonisedDataset:
    """Index known labels for one task/split; decode images only on __getitem__."""
    def __init__(self, files, config, *, split, task=None, allow_ai=False):
        if split not in ("train", "val", "test"):
            raise ValueError("Use an explicit train, val or test partition")
        self.config, self.task, self.split = config, task or config["task"], split
        self.rows, self.groups, self.source_names = [], set(), set()
        self.group_counts = {}
        self.counts = {"positive": 0, "negative": 0, "unknown": 0, "excluded_ai": 0}
        seen = set()
        for path in map(Path, files):
            with path.open("rb") as stream:
                while True:
                    offset = stream.tell()
                    line = stream.readline()
                    if not line:
                        break
                    if not line.strip():
                        continue
                    record = json.loads(line)
                    if record.get("split") != split:
                        continue
                    label = value_at(record, self.task)
                    if type(label) is not bool:
                        self.counts["unknown"] += 1
                        continue
                    source = record.get("annotation", {}).get("field_sources", {}).get(self.task)
                    if not allow_ai and source != "source_mapping":
                        self.counts["excluded_ai"] += 1
                        continue
                    key = record.get("canonical_id") or record["id"]
                    if key in seen:
                        continue
                    seen.add(key)
                    self.rows.append((path, offset))
                    self.counts["positive" if label else "negative"] += 1
                    group = record.get("image_group_id") or key
                    self.groups.add(group)
                    self.group_counts[group] = self.group_counts.get(group, 0) + 1
                    self.source_names.add(record["source_dataset"])

    def __len__(self):
        return len(self.rows)

    def record(self, index):
        path, offset = self.rows[index]
        with path.open("rb") as stream:
            stream.seek(offset)
            return json.loads(stream.readline())

    def __getitem__(self, index):
        from Harmonisation.lookup import _image
        record = self.record(index)
        image = _image(record["image"], Path(self.config["data_root"]).resolve())
        return {"image": image, "record": record, "label": value_at(record, self.task)}


def validate_partitions(train, validation):
    if train.split != "train" or validation.split != "val":
        raise ValueError("Model selection requires train and val datasets, never test")
    if not len(train) or not len(validation):
        raise ValueError("Training and validation must both contain eligible known labels")
    for dataset in (train, validation):
        if not dataset.counts["positive"] or not dataset.counts["negative"]:
            raise ValueError(f"{dataset.split} lacks one task class; do not manufacture negative labels from nulls")
        if any(n > 1 for n in dataset.group_counts.values()):
            raise ValueError(f"Repeated image groups within {dataset.split}; resolve duplicates before training")
    overlap = train.groups & validation.groups
    if overlap:
        raise ValueError(f"{len(overlap)} image groups cross train/val; resolve leakage before training")
