"""Prepare FHM labels, provenance, image audits and reviewed fixed group splits.

Nothing runs at import time. The eventual CLI reads all original images once;
it never modifies originals, downloads weights, performs inference or trains.

First invocation produces ``needs_review`` plus review CSV/JSON templates. To
freeze a ready experiment, configure these content-bound review inputs:

* near_duplicate_review_file: CSV columns ``left_id,right_id,decision,reviewer,
  notes,audit_fingerprint``. Exactly one decision per generated candidate pair:
  ``same_meme`` (must have the same original label), ``same_template`` (related
  visuals may have different labels), ``different``, or ``uncertain``. Uncertain
  and missing decisions block readiness. Copy the emitted candidate CSV and
  fill it; do not modify its fingerprint or IDs.
* template_review_file: JSON ``{"audit_fingerprint":"...","completed":true,
  "scope":"all_images_and_candidates","reviewer":"name","notes":"method",
  "groups":[{"group_id":"template_1","members":["fhm_01235",...]}]}``.
  This attests to visual-family review across the full audit population, beyond
  dHash candidates. Shared templates/confounder families stay together. This
  explicit review is needed even if the automatic candidate list is empty.
* group_overrides_file (optional): CSV columns ``original_id,group_id,reason,
  reviewer,audit_fingerprint``. Additional reviewed source/template relationships.

Review templates are emitted only when this script is explicitly run. A ready
manifest cannot be overwritten; use a new manifest directory for a new version.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import random
from typing import Iterable

from .data import file_sha256, load_image, pixel_sha256, safe_child

OFFICIAL_SPLITS = ("train", "dev_seen", "dev_unseen", "test_seen", "test_unseen")
PAPER = "https://arxiv.org/abs/2005.04790"


def stable_json(value) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def digest(value) -> str:
    return hashlib.sha256(stable_json(value).encode("utf-8")).hexdigest()


def normal_id(value) -> str:
    value = str(value)
    if value.startswith("fhm_"):
        value = value[4:]
    if not value.isdigit():
        raise ValueError(f"Expected a numeric original FHM ID, got {value!r}")
    return value.zfill(5)


def source_rows(path: Path) -> Iterable[tuple[int, dict]]:
    with path.open(encoding="utf-8-sig") as stream:
        for line_number, line in enumerate(stream, 1):
            if line.strip():
                yield line_number, json.loads(line)


class Groups:
    def __init__(self, names):
        self.parent = {name: name for name in names}

    def find(self, name):
        root = name
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[name] != name:
            parent = self.parent[name]
            self.parent[name] = root
            name = parent
        return root

    def join(self, left, right):
        a, b = self.find(left), self.find(right)
        if a != b:
            self.parent[max(a, b)] = min(a, b)

    def members(self):
        result = defaultdict(list)
        for name in sorted(self.parent):
            result[self.find(name)].append(name)
        return result


class HammingTree:
    """BK tree for exact Hamming-radius lookup over 64-bit dHashes."""
    def __init__(self):
        self.root = None

    def add_and_query(self, value, identifier, radius):
        found = []
        if self.root is None:
            self.root = [value, [identifier], {}]
            return found
        stack = [self.root]
        while stack:
            node = stack.pop()
            distance = (value ^ node[0]).bit_count()
            if distance <= radius:
                found.extend((other, distance) for other in node[1])
            stack.extend(child for edge, child in node[2].items()
                         if distance - radius <= edge <= distance + radius)
        node = self.root
        while True:
            distance = (value ^ node[0]).bit_count()
            if distance == 0:
                node[1].append(identifier)
                break
            if distance not in node[2]:
                node[2][distance] = [value, [identifier], {}]
                break
            node = node[2][distance]
        return found


def dhash(image) -> int:
    from PIL import Image
    small = image.convert("L").resize((9, 8), Image.Resampling.LANCZOS)
    pixels = list(small.getdata())
    value = 0
    for y in range(8):
        for x in range(8):
            value = (value << 1) | int(pixels[y * 9 + x] > pixels[y * 9 + x + 1])
    return value


def read_originals(cfg):
    raw_root = Path(cfg["raw_root"])
    by_id = defaultdict(list)
    inputs = []
    for split in OFFICIAL_SPLITS:
        path = raw_root / f"{split}.jsonl"
        inputs.append({"path": str(path.resolve()), "sha256": file_sha256(path), "kind": "original_fhm"})
        for line, raw in source_rows(path):
            if type(raw.get("label")) is not int or raw["label"] not in (0, 1):
                raise ValueError(f"Original binary FHM label missing/invalid: {path}:{line}")
            original_id = normal_id(raw["id"])
            image = str(raw["img"]).replace("\\", "/")
            safe_child(raw_root, image)
            by_id[original_id].append({"split": split, "raw": raw, "image": image,
                                       "source_file": str(path.resolve()), "line": line})
    rows, conflicts = {}, []
    for original_id, entries in sorted(by_id.items()):
        labels = {item["raw"]["label"] for item in entries}
        images = {item["image"] for item in entries}
        if len(labels) != 1 or len(images) != 1:
            conflicts.append({"id": f"fhm_{original_id}", "reason": "conflicting_original_labels_or_image_paths",
                              "source_entries": entries})
            continue
        selected = min(entries, key=lambda entry: OFFICIAL_SPLITS.index(entry["split"]))
        rows[original_id] = {
            "id": f"fhm_{original_id}", "original_id": original_id,
            "image": selected["image"], "text": selected["raw"].get("text", ""),
            "label": selected["raw"]["label"],
            "official_splits": sorted({entry["split"] for entry in entries}),
            "source_refs": [{"source_dataset": "FHM", "original_id": original_id,
                             "source_file": entry["source_file"], "row_or_key": entry["line"],
                             "original_split": entry["split"], "paper_url": PAPER,
                             "original_annotations": entry["raw"]} for entry in entries],
        }
    return rows, inputs, conflicts


def add_harmonised_provenance(rows, cfg, inputs, conflicts):
    """Retain source FG annotations; never use canonical/AI labels as targets."""
    path = Path(cfg["harmonised_file"])
    inputs.append({"path": str(path.resolve()), "sha256": file_sha256(path), "kind": "harmonised_fhm_enrichment"})
    excluded = set()
    for _, record in source_rows(path):
        normalized_id = str(record.get("id", ""))
        if not normalized_id.startswith("fhm_fhm_fg_"):
            raise ValueError("harmonised_file must be the Facebook-only FHM_FHM-FG JSONL")
        original_id = normal_id(normalized_id.rsplit("_", 1)[-1])
        if original_id not in rows:
            continue
        row = rows[original_id]
        row["harmonised_id"] = normalized_id
        row["source_refs"].extend(record.get("ref", []))
        for ref in record.get("ref", []):
            raw = ref.get("original_annotations", {})
            if "gold_hate" not in raw:
                continue
            gold = raw["gold_hate"]
            if gold not in (["hateful"], ["not_hateful"]):
                conflicts.append({"id": row["id"], "reason": "invalid_fine_grained_binary_label", "ref": ref})
                excluded.add(original_id)
            elif int(gold == ["hateful"]) != row["label"]:
                conflicts.append({"id": row["id"], "reason": "FHM_FG_disagrees_with_original_FHM",
                                  "original_FHM_label": row["label"], "FG_ref": ref,
                                  "resolution": "quarantined; original target is never overwritten"})
                excluded.add(original_id)
    return excluded


def audit_images(rows, config):
    exact = defaultdict(list)
    candidates = []
    tree = HammingTree()
    radius = int(config["data"].get("near_duplicate_hamming", 4))
    if not 0 <= radius <= 16:
        raise ValueError("near_duplicate_hamming must be between 0 and 16")
    failures = []
    for index, (original_id, row) in enumerate(sorted(rows.items()), 1):
        image = None
        try:
            from .audit_cache import image_stat
            path = safe_child(config["data"]["raw_root"], row["image"])
            before = image_stat(path)
            row["audit_file_stat"] = before
            image = load_image(row, config)
            row["image_sha256"] = pixel_sha256(image)
            row["image_file_sha256"] = file_sha256(safe_child(config["data"]["raw_root"], row["image"]))
            row["width"], row["height"] = image.size
            row["dhash"] = f"{dhash(image):016x}"
            if image_stat(path) != before:
                raise RuntimeError("Image changed while it was being audited; rerun when sources are stable")
            exact[row["image_sha256"]].append(original_id)
            for other, distance in tree.add_and_query(int(row["dhash"], 16), original_id, radius):
                if rows[other]["image_sha256"] != row["image_sha256"]:
                    candidates.append({"left_id": f"fhm_{other}", "right_id": row["id"], "distance": distance})
        except Exception as error:
            failures.append({"id": row["id"], "reason": "image_decode_or_read_failed", "error": str(error)})
        finally:
            if image is not None:
                image.close()
        if index % 250 == 0:
            print(f"Audited {index}/{len(rows)} original image IDs", flush=True)
    return exact, sorted(candidates, key=lambda pair: (pair["left_id"], pair["right_id"])), failures


def review_inputs(rows, candidates, fingerprint, cfg):
    """Return reviewed grouping edges, unresolved issues, and bound input hashes."""
    edges, issues, inputs = [], [], []
    path_value = cfg.get("near_duplicate_review_file")
    decisions = {}
    if path_value and Path(path_value).is_file():
        path = Path(path_value)
        inputs.append({"path": str(path.resolve()), "sha256": file_sha256(path)})
        with path.open(encoding="utf-8-sig", newline="") as stream:
            for line_number, row in enumerate(csv.DictReader(stream), 2):
                left, right = normal_id(row["left_id"]), normal_id(row["right_id"])
                key = tuple(sorted((left, right)))
                if key in decisions:
                    raise ValueError(f"Duplicate near-duplicate decision: {key}")
                if row.get("audit_fingerprint", "").strip() != fingerprint:
                    raise ValueError(f"{path}:{line_number}: audit fingerprint differs from the current audit; do not approve stale review rows")
                if row.get("decision", "").strip() not in ("", "uncertain") and not row.get("reviewer", "").strip():
                    raise ValueError(f"{path}:{line_number}: a completed decision needs a reviewer name")
                decisions[key] = row["decision"]
    expected = {tuple(sorted((normal_id(pair["left_id"]), normal_id(pair["right_id"])))) for pair in candidates}
    unexpected = set(decisions) - expected
    if unexpected:
        raise ValueError("Near-duplicate review contains pairs not in this frozen audit")
    for pair in sorted(expected):
        decision = decisions.get(pair)
        if decision in (None, "", "uncertain"):
            issues.append({"type": "unreviewed_near_duplicate", "ids": [f"fhm_{x}" for x in pair]})
        elif decision in ("same_meme", "same_template"):
            if decision == "same_meme" and rows[pair[0]]["label"] != rows[pair[1]]["label"]:
                issues.append({"type": "same_meme_label_conflict", "ids": [f"fhm_{x}" for x in pair]})
            else:
                edges.append(pair)
        elif decision != "different":
            raise ValueError(f"Unsupported near-duplicate decision {decision!r}")
    path_value = cfg.get("template_review_file")
    if not path_value or not Path(path_value).is_file():
        issues.append({"type": "template_family_review_required"})
    else:
        path = Path(path_value)
        review = json.loads(path.read_text(encoding="utf-8"))
        inputs.append({"path": str(path.resolve()), "sha256": file_sha256(path)})
        if (review.get("audit_fingerprint") != fingerprint or review.get("completed") is not True
                or review.get("scope") != "all_images_and_candidates"
                or not review.get("reviewer", "").strip() or not review.get("notes", "").strip()):
            issues.append({"type": "incomplete_or_stale_template_review"})
        else:
            for group in review.get("groups", []):
                members = [normal_id(value) for value in group["members"]]
                if not group.get("group_id") or not members or any(value not in rows for value in members):
                    raise ValueError("Template groups require known IDs and a nonempty group_id")
                edges.extend(zip(members, members[1:]))
    path_value = cfg.get("group_overrides_file")
    if path_value and Path(path_value).is_file():
        path = Path(path_value)
        inputs.append({"path": str(path.resolve()), "sha256": file_sha256(path)})
        groups = defaultdict(list)
        with path.open(encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream):
                member = normal_id(row["original_id"])
                if (member not in rows or row.get("audit_fingerprint") != fingerprint
                        or not row.get("reviewer", "").strip() or not row.get("reason", "").strip()
                        or not row.get("group_id", "").strip()):
                    raise ValueError("Invalid or stale group override; IDs/reviewer/reason/fingerprint are required")
                groups[row["group_id"]].append(member)
        for members in groups.values():
            edges.extend(zip(members, members[1:]))
    return edges, issues, inputs


def groupwise_train_validation(rows, fraction, seed):
    if not 0 < fraction < 0.5:
        raise ValueError("val_fraction must be greater than 0 and less than 0.5")
    by_group = defaultdict(list)
    for row in rows:
        by_group[row["group_id"]].append(row)
    groups = sorted(by_group)
    random.Random(seed).shuffle(groups)
    totals = Counter(row["label"] for row in rows)
    target = {label: totals[label] * fraction for label in (0, 1)}
    counts, selected = Counter(), set()
    error = lambda counter: sum((counter[label] - target[label]) ** 2 for label in (0, 1))
    for group in groups:
        next_counts = counts + Counter(row["label"] for row in by_group[group])
        if all(next_counts[label] < totals[label] for label in (0, 1)) and error(next_counts) < error(counts):
            selected.add(group)
            counts = next_counts
    train = [dict(row, split="train") for row in rows if row["group_id"] not in selected]
    val = [dict(row, split="val") for row in rows if row["group_id"] in selected]
    for name, subset in (("train", train), ("val", val)):
        if {row["label"] for row in subset} != {0, 1}:
            raise ValueError(f"Group split cannot provide both classes in {name}; review large families")
    return train, val


def balanced_sample(rows, size, seed):
    """Fix a class-balanced labelled budget; fail rather than silently shrink it."""
    if size < 2 or size > len(rows):
        raise ValueError(f"Requested sample {size} outside [2,{len(rows)}]")
    by_class = {label: sorted([row for row in rows if row["label"] == label], key=lambda row: row["id"])
                for label in (0, 1)}
    rng = random.Random(seed)
    for subset in by_class.values():
        rng.shuffle(subset)
    quotas = {0: size // 2, 1: size - size // 2}
    if any(len(by_class[label]) < quotas[label] for label in (0, 1)):
        raise ValueError("Insufficient class coverage for the requested balanced sample")
    return sorted(by_class[0][:quotas[0]] + by_class[1][:quotas[1]], key=lambda row: row["id"])


def proportional_sample(rows, size, seed):
    """Preserve source prevalence approximately in fixed evaluation samples."""
    if size < 2 or size > len(rows):
        raise ValueError(f"Requested sample {size} outside [2,{len(rows)}]")
    pools = {label: sorted((row for row in rows if row["label"] == label), key=lambda row: row["id"])
             for label in (0, 1)}
    if any(not pool for pool in pools.values()):
        raise ValueError("Evaluation samples require both original classes")
    n_positive = min(len(pools[1]), max(1, round(size * len(pools[1]) / len(rows))))
    n_negative = size - n_positive
    if n_negative > len(pools[0]):
        n_positive, n_negative = size - len(pools[0]), len(pools[0])
    if not n_negative:
        n_positive, n_negative = size - 1, 1
    rng = random.Random(seed)
    rng.shuffle(pools[0])
    rng.shuffle(pools[1])
    return sorted(pools[0][:n_negative] + pools[1][:n_positive], key=lambda row: row["id"])


def write_jsonl(path, rows):
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(stable_json(row) + "\n")


def prepare(config, mode="audit"):
    if mode not in ("audit", "freeze"):
        raise ValueError("mode must be audit or freeze")
    cfg = config["data"]
    protocol = cfg.get("split_protocol", "strict")
    if protocol not in ("strict", "official"):
        raise ValueError("split_protocol must be strict or official")
    output = Path(cfg["manifest_dir"]).resolve()
    from .common import validate_output_path
    validate_output_path(output, config["model"]["base_dir"])
    raw_root = Path(cfg["raw_root"]).resolve()
    if output == raw_root or raw_root in output.parents or output in raw_root.parents:
        raise ValueError("Prepared files must be separate from original raw data")
    # A ready folder is immutable, even if external files were subsequently lost.
    existing = output / "manifest.json"
    if existing.exists() and json.loads(existing.read_text(encoding="utf-8")).get("status") == "ready":
        raise FileExistsError("This manifest is already frozen. Choose a new manifest_dir for a different experiment.")
    rows, source_inputs, conflicts = read_originals(cfg)
    excluded = add_harmonised_provenance(rows, cfg, source_inputs, conflicts)
    if protocol == "official":
        # Benchmark labels come from their original release. Different FG
        # judgements remain evidence, not replacements for original targets.
        excluded = set()
        for conflict in conflicts:
            if conflict.get("reason") in ("FHM_FG_disagrees_with_original_FHM", "invalid_fine_grained_binary_label"):
                conflict["resolution"] = "Original FHM binary label retained as benchmark authority; FG discrepancy preserved"
    radius = int(cfg.get("near_duplicate_hamming", 4))
    if mode == "freeze":
        from .audit_cache import reuse_cache
        cache_dir = output if (output / "audit_cache.json").exists() else Path(cfg.get("audit_cache_dir") or output)
        exact, candidates, failures, fingerprint = reuse_cache(cache_dir, rows, source_inputs, radius, raw_root)
    else:
        exact, candidates, failures = audit_images(rows, config)
        fingerprint = digest({"source_inputs": source_inputs,
                              "images": [(key, row.get("image_sha256")) for key, row in sorted(rows.items())],
                              "near_duplicate_hamming": radius, "candidates": candidates})
        from .audit_cache import store_cache
        store_cache(output, rows, source_inputs, candidates, failures, fingerprint, radius)
    failed_ids = {normal_id(row["id"]) for row in failures}
    excluded.update(failed_ids)
    groups = Groups(rows)
    for members in exact.values():
        for other in members[1:]:
            groups.join(members[0], other)
        if len({rows[member]["label"] for member in members}) > 1:
            if protocol == "strict":
                excluded.update(members)
            conflicts.append({"ids": [rows[member]["id"] for member in members],
                              "reason": "identical_pixels_have_conflicting_original_labels",
                              "resolution": "quarantine all copies" if protocol == "strict" else "Keep released evaluation labels; exclude overlapping training/validation copies"})
    if protocol == "official":
        edges, issues, review_sources = [], [], []
    else:
        edges, issues, review_sources = review_inputs(rows, candidates, fingerprint, cfg)
    for left, right in edges:
        groups.join(left, right)
    group_members = groups.members()
    group_ids = {key: "fhm_group_" + digest(members)[:20] for key, members in group_members.items()}
    # Quarantine propagates through a visual/template family, so an ambiguous
    # original cannot leak into training through a reviewed related variant.
    quarantine_groups = {groups.find(member) for member in excluded}
    evaluation_groups = {groups.find(key) for key, row in rows.items()
                         if any(split != "train" for split in row["official_splits"])}
    prepared = []
    # Collapse exact pixel copies into one example, keeping every original ID
    # and annotation reference. Template relatives remain distinct examples.
    for members in exact.values():
        representative = min(members)
        group = groups.find(representative)
        if group in quarantine_groups:
            continue
        combined = dict(rows[representative])
        combined["alias_original_ids"] = sorted(members)
        combined["official_splits"] = sorted({split for member in members for split in rows[member]["official_splits"]})
        references = {stable_json(ref): ref for member in members for ref in rows[member]["source_refs"]}
        combined["source_refs"] = [references[key] for key in sorted(references)]
        combined["group_id"] = group_ids[group]
        combined["excluded_from_training_by_official_eval_overlap"] = group in evaluation_groups
        prepared.append(combined)
    eligible_train = [row for row in prepared if "train" in row["official_splits"]
                      and not row["excluded_from_training_by_official_eval_overlap"]]
    seed = int(cfg.get("seed", 42))
    train, val, test = [], [], []
    if protocol == "strict":
        train, val = groupwise_train_validation(eligible_train, float(cfg.get("val_fraction", .15)), seed)
        test = sorted([dict(row, split="test") for row in prepared if "test_unseen" in row["official_splits"]], key=lambda row: row["id"])
    official_exclusions = []
    if protocol == "official":
        # Preserve released evaluation rows/IDs. Shared template backgrounds are
        # not exact duplicates and are not grounds for exclusion in this arm.
        def released_row(row, release, split):
            result = dict(row, split=split, group_id=group_ids[groups.find(row["original_id"])])
            source = next(ref["original_annotations"] for ref in row["source_refs"]
                          if ref.get("source_dataset") == "FHM" and ref.get("original_split") == release)
            result.update(text=source.get("text", ""), label=source["label"])
            return result
        available = [row for key, row in rows.items() if key not in excluded and key not in failed_ids]
        test = sorted((released_row(row, "test_unseen", "test") for row in available if "test_unseen" in row["official_splits"]), key=lambda row: row["id"])
        test_groups = {row["group_id"] for row in test}
        val, train = [], []
        for row in available:
            group_id = group_ids[groups.find(row["original_id"])]
            if "dev_unseen" in row["official_splits"]:
                if group_id in test_groups:
                    official_exclusions.append({"id": row["id"], "official_split": "dev_unseen", "reason": "exact_image_overlap_with_final_test"})
                else:
                    val.append(released_row(row, "dev_unseen", "val"))
        evaluation_groups = test_groups | {row["group_id"] for row in val}
        for row in available:
            if "train" in row["official_splits"]:
                if group_ids[groups.find(row["original_id"])] in evaluation_groups:
                    official_exclusions.append({"id": row["id"], "official_split": "train", "reason": "exact_image_overlap_with_validation_or_final_test"})
                else:
                    train.append(released_row(row, "train", "train"))
        for name, subset in (("train", train), ("val", val), ("test", test)):
            if {row["label"] for row in subset} != {0, 1}:
                raise ValueError(f"Official {name} lacks both original binary classes after exclusions")
    # If a held-out template family contains multiple official release views,
    # those views are never used for tuning and stay outside the derived train.
    assert not ({row["group_id"] for row in train} & {row["group_id"] for row in val})
    assert not ({row["group_id"] for row in train + val} & {row["group_id"] for row in test})
    subsets = {
        "train": sorted(train, key=lambda row: row["id"]), "val": sorted(val, key=lambda row: row["id"]), "test": test,
        "pilot_train": balanced_sample(train, int(cfg.get("pilot_train_size", 256)), seed + 1),
        "baseline_val": proportional_sample(val, int(cfg.get("baseline_val_size", 128)), seed + 2),
        "baseline_test": proportional_sample(test, int(cfg.get("baseline_test_size", 200)), seed + 3),
    }
    subsets["matched_train"] = balanced_sample(subsets["pilot_train"], int(cfg.get("matched_train_size", 16)), seed + 4)
    demos = []
    negative = [row["id"] for row in subsets["matched_train"] if row["label"] == 0]
    positive = [row["id"] for row in subsets["matched_train"] if row["label"] == 1]
    pairs = [(left, right) for left in negative for right in positive]
    random.Random(seed + 10).shuffle(pairs)
    if len(pairs) < 3:
        raise ValueError("At least three distinct balanced demonstration pairs are required")
    for index, pair in enumerate(pairs[:3]):
        demos.append({"name": f"balanced_pair_{index + 1}", "ids": list(pair)})
    if failures:
        issues.append({"type": "image_failures_quarantined", "count": len(failures), "blocking": False})
    blocking = [issue for issue in issues if issue.get("blocking", True)]
    output.mkdir(parents=True, exist_ok=True)
    # Keep reviewed evidence inside the frozen bundle so moving it to cloud does
    # not require the laptop's absolute review paths to remain mounted.
    portable_reviews = []
    for index, entry in enumerate(review_sources):
        source = Path(entry["path"])
        destination = output / "review_evidence" / (str(index) + "_" + source.name)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(source.read_bytes())
        portable_reviews.append({"path": destination.relative_to(output).as_posix(),
                                 "sha256": file_sha256(destination), "original_path": str(source)})
    files = {}
    for name, subset in subsets.items():
        path = output / f"{name}.jsonl"
        write_jsonl(path, subset)
        files[name] = {"path": path.name, "sha256": file_sha256(path), "count": len(subset),
                       "class_counts": {str(label): sum(row["label"] == label for row in subset) for label in (0, 1)}}
    reports = {"conflicts": conflicts, "image_failures": failures, "review_issues": issues,
               "official_overlap_exclusions": official_exclusions,
               "groups": [{"group_id": group_ids[key], "members": [f"fhm_{member}" for member in members]}
                          for key, members in group_members.items()]}
    for name, report in reports.items():
        path = output / f"{name}.jsonl"
        write_jsonl(path, report)
        files[name] = {"path": path.name, "sha256": file_sha256(path), "count": len(report)}
    todo_path = output / "near_duplicate_review.todo.csv"
    with todo_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["left_id", "right_id", "distance", "decision", "reviewer", "notes", "audit_fingerprint"])
        writer.writeheader()
        for pair in candidates:
            writer.writerow({**pair, "decision": "", "reviewer": "", "notes": "", "audit_fingerprint": fingerprint})
    template_todo = {"audit_fingerprint": fingerprint, "completed": False,
                     "scope": "all_images_and_candidates", "reviewer": "", "notes": "", "groups": []}
    (output / "template_review.todo.json").write_text(json.dumps(template_todo, indent=2), encoding="utf-8")
    with (output / "image_audit.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["id", "image", "width", "height", "image_sha256", "dhash", "official_splits"])
        writer.writeheader()
        for row in rows.values():
            writer.writerow({key: row.get(key) for key in writer.fieldnames})
    manifest = {
        "version": "facebook_experiment_v1", "status": "needs_review" if blocking else "ready",
        "created_at": datetime.now(timezone.utc).isoformat(), "audit_fingerprint": fingerprint,
        "task": "original_FHM_binary", "label_mapping": {"0": "non-hateful", "1": "hateful"},
        "label_authority": "Original FHM raw label only; original contradictions quarantined; FG disagreements retained as provenance" if protocol == "official" else "Original FHM raw label only; source conflicts quarantined; no AI/canonical target substitution",
        "split_protocol": "official train/dev_unseen/test_unseen; exact overlap excluded from train and validation; no template holdout" if protocol == "official" else "derived groupwise validation from official train; untouched official test_unseen; all official-eval groups excluded from training and derived validation",
        "protocol_name": protocol,
        "review_policy": "Template/near-duplicate review not required for this original-partition baseline; candidate pairs are not automatically approved" if protocol == "official" else "Explicit near-duplicate and full template-family review required",
        "seed": seed, "data_settings": cfg, "files": files, "demo_sets": demos,
        "source_inputs": source_inputs, "review_inputs": portable_reviews,
        "preparation_mode": mode,
        "audit_reuse": {"used": mode == "freeze", "verification": "source annotation SHA256 and image size/mtime",
                        "limitation": "Fast freeze does not rehash image bytes. Size/mtime checks cannot detect edits preserving both; frozen pixel hashes are checked whenever images are consumed."},
        "quarantined_original_ids": sorted(f"fhm_{member}" for member in rows if groups.find(member) in quarantine_groups),
        "automatic_audit": {"decoded_pixel_hash": "SHA256(RGB dimensions + bytes)", "near_duplicates": "64-bit dHash candidates retained as evidence; no near-duplicate/template grouping in official protocol" if protocol == "official" else "64-bit dHash BK-tree candidates; reviewed decisions only",
                            "near_duplicate_hamming": cfg.get("near_duplicate_hamming", 4), "candidate_pairs": len(candidates), "full_image_scan": True},
        "limitations": ["Exact-copy checks do not establish absence of every near duplicate; near-duplicate/template review was not performed for this official-partition arm." if protocol == "official" else "Perceptual hashes cannot prove absence of every near duplicate or template; readiness records an explicit human/AI review protocol, not a mathematical guarantee.",
                        "This arm uses original release partitions with documented exact-overlap/image-read exclusions; any exclusions change the unmodified benchmark." if protocol == "official" else "This is a stricter template-grouped experimental protocol and may remove official training examples; it is not the unmodified official benchmark.",
                        "Pilot and matched training samples are balanced; evaluation samples preserve their partition prevalence approximately. Grouped exclusions still change the official benchmark; report sample and full final metrics separately.",
                        "Original official test labels are preserved as references and must never be supplied to model inputs, prompt selection, or training."],
    }
    existing.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Prepared {manifest['status']}: {output}", flush=True)
    print("No model inference or training was performed.", flush=True)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True, help="Experiment JSON configuration")
    parser.add_argument("--mode", choices=("audit", "freeze"), default="audit")
    parser.add_argument("--execute-preparation", action="store_true", help="Explicitly permit the image audit and creation of split files")
    args = parser.parse_args()
    if not args.execute_preparation:
        parser.error("No data preparation started. Add --execute-preparation when ready.")
    from .common import load_config
    config = load_config(args.config)
    prepare(config, mode=args.mode)


if __name__ == "__main__":
    main()
