"""Read a frozen Facebook experiment without changing the harmonised corpus.

Only ``prepare.py`` creates manifests. Importing this module performs no I/O and
does not load a model. Images are decoded on demand, from the original FHM raw
directory, and checked against the decoded-pixel hash frozen at preparation.
"""
from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path

SPLITS = ("train", "val", "test", "pilot_train", "matched_train", "baseline_val", "baseline_test")


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def pixel_sha256(image) -> str:
    """Hash displayed RGB pixels and dimensions, not PNG container metadata."""
    digest = hashlib.sha256(f"RGB:{image.width}:{image.height}:".encode("ascii"))
    digest.update(image.tobytes())
    return digest.hexdigest()


def safe_child(root: str | Path, relative: str) -> Path:
    base = Path(root).resolve()
    candidate = (base / relative).resolve()
    if not candidate.is_relative_to(base) or candidate == base:
        raise ValueError(f"Path escapes its expected directory: {relative!r}")
    return candidate


def load_manifest(directory: str | Path, require_ready: bool = True) -> dict:
    """Require reviewed grouping and intact frozen files before any experiment.

    ``needs_review`` manifests exist to support the image/template review, not
    model selection. A ready manifest is not proof that every conceivable near
    duplicate was discovered; its audit method and limitations remain explicit.
    """
    root = Path(directory).resolve()
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("version") != "facebook_experiment_v1":
        raise ValueError("Unsupported Facebook experiment manifest version")
    if require_ready and manifest.get("status") != "ready":
        raise RuntimeError("Splits need near-duplicate/template review. Complete the preparation review before inference or training.")
    for name, entry in manifest.get("files", {}).items():
        path = safe_child(root, entry["path"])
        if file_sha256(path) != entry["sha256"]:
            raise RuntimeError(f"Frozen experiment file changed: {name}")
    if require_ready and any(name not in manifest.get("files", {}) for name in SPLITS):
        raise ValueError("The ready manifest does not contain all required splits and samples")
    for entry in manifest.get("review_inputs", []):
        path = Path(entry["path"])
        if not path.is_absolute():
            path = safe_child(root, entry["path"])
        if file_sha256(path) != entry["sha256"]:
            raise RuntimeError(f"A review input changed after freezing: {path}")
    return manifest


def load_rows(directory: str | Path, split: str) -> list[dict]:
    """Read a verified subset; final-test access is gated by the caller's CLI."""
    if split not in SPLITS:
        raise ValueError(f"Unknown split {split!r}; use one of {SPLITS}")
    root = Path(directory).resolve()
    manifest = load_manifest(root)
    entry = manifest["files"][split]
    with safe_child(root, entry["path"]).open(encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream if line.strip()]
    if len(rows) != entry["count"]:
        raise ValueError(f"Frozen row count mismatch in {split}")
    ids = set()
    for row in rows:
        if type(row.get("label")) is not int or row["label"] not in (0, 1):
            raise ValueError("The experiment requires original FHM integer labels 0/1")
        if row["id"] in ids:
            raise ValueError(f"Repeated example ID in {split}: {row['id']}")
        ids.add(row["id"])
    return rows


def load_image(row: dict, config: dict):
    """Return actual PIL RGB image bytes, never a path passed as image content."""
    from PIL import Image, ImageOps

    path = safe_child(config["data"]["raw_root"], row["image"])
    raw = path.read_bytes()
    if row.get("image_file_sha256") and hashlib.sha256(raw).hexdigest() != row["image_file_sha256"]:
        raise RuntimeError(f"Image file changed after split preparation: {row['id']}")
    with Image.open(io.BytesIO(raw)) as original:
        image = ImageOps.exif_transpose(original).convert("RGB")
        image.load()
    if row.get("image_sha256") and pixel_sha256(image) != row["image_sha256"]:
        raise RuntimeError(f"Decoded image pixels changed: {row['id']}")
    return image
