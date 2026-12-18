"""Small, dependency-free I/O helpers. No model or data work happens on import."""
from __future__ import annotations

import hashlib
import json
import os
import platform
import re
import sys
import uuid
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
DEFAULT_CONFIG = HERE / "config.json"


def load_config(path=None):
    config_path = Path(path or DEFAULT_CONFIG).resolve()
    def read_layer(location, seen):
        location = location.resolve()
        if location in seen:
            raise ValueError("Configuration inheritance contains a cycle")
        layer = json.loads(location.read_text(encoding="utf-8"))
        parent = layer.pop("extends", None)
        if parent:
            inherited = read_layer(location.parent / parent, seen | {location})
            def merge(base, override):
                result = dict(base)
                for key, value in override.items():
                    result[key] = merge(result[key], value) if isinstance(value, dict) and isinstance(result.get(key), dict) else value
                return result
            layer = merge(inherited, layer)
        return layer
    config = read_layer(config_path, set())
    if config.get("schema_version") != 1:
        raise ValueError("Unsupported Facebook experiment configuration")
    for section in ("model", "data", "paths", "training", "baseline", "wsp"):
        if not isinstance(config.get(section), dict):
            raise ValueError(f"Configuration lacks {section}")
    # Relative paths resolve against the repository, independent of the shell cwd.
    for section, keys in {
        "model": ("base_dir", "local_cache_dir"),
        "data": ("raw_root", "harmonised_file", "manifest_dir", "template_review_file",
                 "near_duplicate_review_file", "group_overrides_file", "audit_cache_dir"),
        "paths": ("runs_root",),
    }.items():
        for key in keys:
            value = config[section].get(key)
            if value:
                if os.name != "nt" and re.match(r"^[A-Za-z]:[/\\]", value):
                    raise ValueError(f"{section}.{key} is a Windows Drive path; set a cloud-local path in your separate cloud configuration")
                location = Path(value).expanduser()
                if location.parts[:1] == ("data",) and os.getenv("MEME_DATA_ROOT"):
                    location = Path(os.environ["MEME_DATA_ROOT"]).expanduser().joinpath(*location.parts[1:])
                if not location.is_absolute():
                    location = REPO_ROOT / location
                config[section][key] = str(location.resolve())
    config["_config_path"] = str(config_path)
    config["_config_sha256"] = file_sha256(config_path)
    return config


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(2**20), b""):
            digest.update(block)
    return digest.hexdigest()


def object_sha256(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     separators=(",", ":")).encode("utf-8")).hexdigest()


def read_jsonl(path):
    with Path(path).open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            if line.strip():
                try:
                    yield json.loads(line)
                except json.JSONDecodeError as error:
                    raise ValueError(f"Invalid JSON in {path}:{number}") from error


def write_json(path, value):
    """Atomically replace only the requested JSON artifact, never a checkpoint."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(target.name + ".tmp." + uuid.uuid4().hex)
    try:
        temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2,
                                        allow_nan=False) + "\n", encoding="utf-8")
        os.replace(temporary, target)
    finally:
        if temporary.exists():
            temporary.unlink()


def write_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")


def validate_output_path(path, base_dir):
    output, base = Path(path).resolve(), Path(base_dir).resolve()
    if output == base or base in output.parents or output in base.parents:
        raise ValueError("Run outputs must be separate from the original base checkpoint")
    return output


def new_run(config, kind):
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", kind):
        raise ValueError("Use a simple experiment kind")
    root = validate_output_path(config["paths"]["runs_root"], config["model"]["base_dir"])
    anchor = Path(root.anchor)
    if not anchor.is_dir():
        raise FileNotFoundError(f"Storage mount unavailable: {anchor}")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run = root / kind / (stamp + "_" + uuid.uuid4().hex[:8])
    run.mkdir(parents=True, exist_ok=False)
    write_json(run / "config.json", config)
    return run


def require_execution(config, kind, explicit):
    """A CLI flag authorizes this invocation; no persistent setting is changed."""
    if not explicit:
        raise ValueError(f"No execution requested. Pass --execute-{kind} when ready.")


def environment_metadata():
    packages = {}
    for name in ("torch", "transformers", "peft", "accelerate", "bitsandbytes", "Pillow"):
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            packages[name] = None
    return {"python": sys.version, "platform": platform.platform(), "packages": packages,
            "recorded_utc": datetime.now(timezone.utc).isoformat()}
