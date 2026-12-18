"""Reuse full image audits at freeze; never decode images in this module.

Fast validation checks source-annotation hashes and image size/mtime, not fresh
image bytes. Later data.load_image still checks frozen pixel hashes whenever an
example is consumed. Metadata checks cannot detect content changes that retain
both size and modification time; this limitation is recorded in the manifest.
"""
from __future__ import annotations

from collections import defaultdict
import csv
from datetime import datetime
import json
from pathlib import Path

from .common import write_json
from .data import file_sha256, safe_child


def image_stat(path):
    try:
        value = Path(path).stat()
    except FileNotFoundError:
        return None
    return {"size": value.st_size, "mtime_ns": value.st_mtime_ns}


def store_cache(output, rows, sources, candidates, failures, fingerprint, radius):
    images = {}
    for key, row in rows.items():
        images[key] = {name: row.get(name) for name in (
            "image", "width", "height", "image_sha256", "image_file_sha256", "dhash", "audit_file_stat")}
    payload = {"version": 1, "source_inputs": sources, "images": images,
               "candidates": candidates, "failures": failures,
               "audit_fingerprint": fingerprint, "radius": radius}
    from .prepare import digest
    write_json(Path(output) / "audit_cache.json", {"payload": payload, "sha256": digest(payload)})


def _legacy_cache(output, rows, sources, radius, raw_root):
    """Recover previous completed audits by matching their original fingerprint."""
    from .prepare import HammingTree, digest, normal_id
    output = Path(output)
    manifest_path, table_path = output / "manifest.json", output / "image_audit.csv"
    if not manifest_path.exists() or not table_path.exists():
        raise RuntimeError("No completed audit cache found. Finish stage 1 audit first; freeze will not start a scan automatically.")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("version") != "facebook_experiment_v1" or manifest.get("automatic_audit", {}).get("full_image_scan") is not True:
        raise RuntimeError("Previous artifacts do not record a completed full image audit")
    if manifest.get("source_inputs") != sources or manifest.get("automatic_audit", {}).get("near_duplicate_hamming") != radius:
        raise RuntimeError("Original audit sources/settings changed; a fresh audit is required.")
    for entry in manifest["files"].values():
        if file_sha256(safe_child(output, entry["path"])) != entry["sha256"]:
            raise RuntimeError("Previous prepared artifacts changed; cannot recover their audit safely.")
    failures = []
    with safe_child(output, manifest["files"]["image_failures"]["path"]).open(encoding="utf-8") as stream:
        failures = [json.loads(line) for line in stream if line.strip()]
    failed_ids = {normal_id(value["id"]) for value in failures}
    cutoff_ns = int(datetime.fromisoformat(manifest["created_at"]).timestamp() * 1e9)
    images = {}
    with table_path.open(encoding="utf-8-sig", newline="") as stream:
        for value in csv.DictReader(stream):
            key = normal_id(value["id"])
            if key in images or key not in rows or value["image"] != rows[key]["image"]:
                raise RuntimeError("Saved audit IDs/image paths differ from original annotations")
            stat = image_stat(safe_child(raw_root, value["image"]))
            if key not in failed_ids and stat is None:
                raise RuntimeError(f"An audited image disappeared: {key}; audit again after resolving it")
            if stat is not None and stat["mtime_ns"] > cutoff_ns:
                raise RuntimeError(f"Image modified after the saved audit: {key}; a fresh audit is required")
            images[key] = {"image": value["image"], "width": int(value["width"]) if value.get("width") else None,
                           "height": int(value["height"]) if value.get("height") else None,
                           "image_sha256": value.get("image_sha256") or None,
                           "image_file_sha256": None, "dhash": value.get("dhash") or None,
                           "audit_file_stat": stat}
    if set(images) != set(rows):
        raise RuntimeError("Previous image audit is incomplete; finish a full audit first")
    candidates, tree = [], HammingTree()
    for key, value in sorted(images.items()):
        if key in failed_ids:
            continue
        if not value["image_sha256"] or not value["dhash"]:
            raise RuntimeError("Saved image fingerprints are incomplete")
        for other, distance in tree.add_and_query(int(value["dhash"], 16), key, radius):
            if images[other]["image_sha256"] != value["image_sha256"]:
                candidates.append({"left_id": "fhm_" + other, "right_id": "fhm_" + key, "distance": distance})
    candidates.sort(key=lambda pair: (pair["left_id"], pair["right_id"]))
    fingerprint = digest({"source_inputs": sources,
                          "images": [(key, value["image_sha256"]) for key, value in sorted(images.items())],
                          "near_duplicate_hamming": radius, "candidates": candidates})
    if fingerprint != manifest["audit_fingerprint"]:
        raise RuntimeError("Saved audit does not match its original fingerprint; refuse reuse")
    payload = {"version": 1, "source_inputs": sources, "images": images, "candidates": candidates,
               "failures": failures, "audit_fingerprint": fingerprint, "radius": radius,
               "legacy_recovery": True}
    write_json(output / "audit_cache.json", {"payload": payload, "sha256": digest(payload)})
    print("Recovered completed legacy audit; image contents were not reread.", flush=True)
    return payload


def reuse_cache(output, rows, sources, radius, raw_root):
    from .prepare import digest, normal_id
    location = Path(output) / "audit_cache.json"
    if location.exists():
        wrapper = json.loads(location.read_text(encoding="utf-8"))
        payload = wrapper["payload"]
        if wrapper["sha256"] != digest(payload) or payload.get("version") != 1:
            raise RuntimeError("Audit cache checksum/schema mismatch")
    else:
        payload = _legacy_cache(output, rows, sources, radius, raw_root)
    if payload["source_inputs"] != sources or payload["radius"] != radius:
        raise RuntimeError("Source annotations or audit settings changed; run a fresh audit")
    if set(payload["images"]) != set(rows):
        raise RuntimeError("Source population changed; run a fresh audit")
    failed_ids = {normal_id(value["id"]) for value in payload["failures"]}
    exact = defaultdict(list)
    for key, saved in payload["images"].items():
        if rows[key]["image"] != saved["image"]:
            raise RuntimeError("An original image path changed")
        if image_stat(safe_child(raw_root, saved["image"])) != saved["audit_file_stat"]:
            raise RuntimeError(f"Image size/mtime changed: {key}; run a fresh audit")
        rows[key].update({name: value for name, value in saved.items() if value is not None})
        if key not in failed_ids:
            exact[saved["image_sha256"]].append(key)
    for members in exact.values():
        members.sort()
    print(f"Reused {len(rows)} saved image audit entries; no image decode/content scan.", flush=True)
    return exact, payload["candidates"], payload["failures"], payload["audit_fingerprint"]
