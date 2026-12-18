"""Stage the pinned checkpoint on a local SSD without downloads or model loading."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import time

from .common import file_sha256, load_config, validate_output_path, write_json


def _expected(config):
    from model.finish_qwen_download import EXPECTED, REVISION
    if config["model"]["repo_id"] != "Qwen/Qwen3-VL-8B-Instruct" or config["model"]["revision"] != REVISION:
        raise ValueError("SSD staging is pinned to the verified Qwen checkpoint")
    return EXPECTED


def cache_location(config):
    value = config["model"].get("local_cache_dir")
    if not value:
        raise ValueError("Configure model.local_cache_dir before staging")
    cache = validate_output_path(value, config["model"]["base_dir"])
    # Drive's virtual filesystem is the source of the observed tensor-read
    # failure; the cache must actually be on a different filesystem volume.
    if cache.anchor.lower() == Path(config["model"]["base_dir"]).resolve().anchor.lower():
        raise ValueError("Choose an SSD cache on a different volume from the Drive checkpoint")
    return cache


def checkpoint_location(config):
    """Use the cache only after checksum verification; never silently stage it."""
    if not config["model"].get("local_cache_dir"):
        return Path(config["model"]["base_dir"])
    root = cache_location(config)
    marker = root / "verified_checkpoint.json"
    if not marker.is_file():
        raise FileNotFoundError("Local Qwen cache is not ready. First run: bash experiments/facebook/run_gitbash.sh cache-model")
    evidence = json.loads(marker.read_text(encoding="utf-8"))
    if evidence.get("repo_id") != config["model"]["repo_id"] or evidence.get("revision") != config["model"]["revision"]:
        raise ValueError("Local checkpoint verification belongs to a different model")
    expected = _expected(config)
    for name, (size, digest) in expected.items():
        entry = evidence.get("files", {}).get(name)
        if not entry or entry["size"] != size or entry["sha256"] != digest:
            raise ValueError("Local checkpoint lacks pinned shard verification")
    for name, entry in evidence.get("files", {}).items():
        if Path(name).name != name:
            raise ValueError("Invalid cached checkpoint filename")
        path = root / name
        stat = path.stat()
        if stat.st_size != entry["size"] or stat.st_mtime_ns != entry["mtime_ns"]:
            raise RuntimeError(f"Cached file changed: {name}; rerun cache-model for verification and diagnosis")
    return root


def copy_resumable(source, destination, expected_size, expected_sha, *, retries=4):
    """Sequential reads avoid tensor slicing on the virtual source filesystem."""
    source, destination = Path(source), Path(destination)
    if destination.is_file():
        if destination.stat().st_size == expected_size and file_sha256(destination) == expected_sha:
            print(f"Already verified: {destination.name}", flush=True)
            return
        raise RuntimeError(f"Existing SSD file failed verification: {destination}. It was preserved; move it aside before copying this shard again.")
    if source.stat().st_size != expected_size:
        raise RuntimeError(f"Source size differs from the pinned checkpoint: {source.name}; source was not modified")
    partial = destination.with_name(destination.name + ".partial")
    if partial.exists() and partial.stat().st_size > expected_size:
        raise RuntimeError(f"Local partial file is larger than expected: {partial}")
    for attempt in range(retries):
        offset = partial.stat().st_size if partial.exists() else 0
        try:
            with source.open("rb") as reader, partial.open("ab") as writer:
                reader.seek(offset)
                last_report = offset
                while offset < expected_size:
                    block = reader.read(min(4 * 1024**2, expected_size - offset))
                    if not block:
                        raise OSError("Unexpected end of checkpoint file")
                    if writer.write(block) != len(block):
                        raise OSError("Incomplete local SSD write")
                    offset += len(block)
                    if offset - last_report >= 64 * 1024**2 or offset == expected_size:
                        writer.flush()
                        print(f"{destination.name}: {offset / 1e9:.2f}/{expected_size / 1e9:.2f} GB ({offset / expected_size:.0%})", flush=True)
                        last_report = offset
            break
        except OSError as error:
            if attempt + 1 >= retries:
                raise RuntimeError(f"Drive read/copy failed; progress is saved at {partial}. Rerun cache-model to resume. Last error: {error}") from error
            print(f"Retrying sequential copy; saved prefix retained: {destination.name}: {error}", flush=True)
            time.sleep(2)
    print(f"Verifying SSD SHA256: {destination.name}", flush=True)
    if partial.stat().st_size != expected_size or file_sha256(partial) != expected_sha:
        raise RuntimeError(f"SSD copy checksum mismatch: {partial}. Source and partial were preserved. Move only this failed local partial aside before retrying; do not delete the Drive checkpoint.")
    partial.rename(destination)


def stage(config):
    source = Path(config["model"]["base_dir"])
    cache = cache_location(config)
    expected = _expected(config)
    try:
        ready = checkpoint_location(config)
    except (OSError, ValueError, RuntimeError, KeyError):
        ready = None
    if ready:
        print(f"Verified SSD checkpoint already available: {ready}", flush=True)
        return ready
    if not source.is_dir():
        raise FileNotFoundError("Original Drive checkpoint is unavailable; reconnect Drive")
    cache.mkdir(parents=True, exist_ok=True)
    remaining = 0
    for name, (size, _) in expected.items():
        if not (cache / name).exists():
            partial = cache / (name + ".partial")
            remaining += max(0, size - (partial.stat().st_size if partial.exists() else 0))
    if shutil.disk_usage(cache).free < remaining + 1024**3:
        raise RuntimeError(f"Not enough SSD space: need about {remaining / 1e9:.1f} GB plus 1 GB headroom")
    print(f"Copying existing Drive checkpoint to SSD: {cache}\nRemaining to copy: {remaining / 1e9:.2f} GB. No Hugging Face download or inference.", flush=True)
    files = {}
    for name, (size, digest) in expected.items():
        target = cache / name
        copy_resumable(source / name, target, size, digest)
        files[name] = {"size": size, "sha256": digest, "mtime_ns": target.stat().st_mtime_ns}
    # Native Qwen uses top-level tokenizer/processor/configuration files.
    for original in source.iterdir():
        if not original.is_file() or original.suffix not in (".json", ".txt", ".jinja", ".model"):
            continue
        if original.name == "verified_checkpoint.json":
            continue
        if original.name.endswith((".resume.json", ".partial.json")):
            continue
        target = cache / original.name
        checksum = file_sha256(original)
        copy_resumable(original, target, original.stat().st_size, checksum)
        files[original.name] = {"size": target.stat().st_size, "sha256": checksum,
                                "mtime_ns": target.stat().st_mtime_ns}
    for name in ("config.json", "model.safetensors.index.json", "preprocessor_config.json", "tokenizer_config.json"):
        if name not in files:
            raise RuntimeError(f"Source checkpoint is missing required metadata: {name}")
    write_json(cache / "verified_checkpoint.json", {"repo_id": config["model"]["repo_id"],
               "revision": config["model"]["revision"], "source": str(source), "files": files,
               "verification": "Every cached shard matched the pinned SHA256; cache files are checked by size/mtime at use."})
    print(f"SSD checkpoint verified. You can now rerun stage 2 quick.\n{cache}", flush=True)
    return cache


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="experiments/facebook/config.laptop.json")
    parser.add_argument("--execute-copy", action="store_true")
    args = parser.parse_args(argv)
    if not args.execute_copy:
        parser.error("Add --execute-copy to create/resume the local checkpoint copy")
    stage(load_config(args.config))


if __name__ == "__main__":
    main()
