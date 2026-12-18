"""Resume only the pinned Qwen download and verify its publisher SHA-256 hashes.

Uses the existing verified-chunk manifests on Drive. No training or inference.
"""
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import threading
import time
import urllib.request

REVISION = "0c351dd01ed87e9c1b53cbc748cba10e6187ff3b"
EXPECTED = {
    "model-00001-of-00004.safetensors": (4902275944, "d5d0aef0eb170fc7453a296c43c0849a56f510555d3588e4fd662bb35490aefa"),
    "model-00002-of-00004.safetensors": (4915962496, "8be88fb5501e4d5719a6d4cc212e6a13480330e74f3e8c77daa1a68f199106b5"),
    "model-00003-of-00004.safetensors": (4999831048, "83de00eafe6e0d57ccd009dbcf71c9974d74df2f016c27afb7e95aafd16b2192"),
    "model-00004-of-00004.safetensors": (2716270024, "0a88b98e9f96270973f567e6a2c103ede6ccdf915ca3075e21c755604d0377a5"),
}


def digest(path):
    result = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(16 * 1024 * 1024):
            result.update(block)
    return result.hexdigest()


def atomic_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value), encoding="utf-8")
    temporary.replace(path)


def main():
    config = json.loads((Path(__file__).parent / "settings.json").read_text(encoding="utf-8"))
    weights = Path(config["weights_root"]).resolve()
    root = weights / "base_models/qwen3_vl_8b" / REVISION
    if not root.resolve().is_relative_to(weights) or not root.is_dir():
        raise RuntimeError("Expected Qwen download directory unavailable")
    states, handles, locks, jobs = {}, {}, {}, []
    for name, (size, checksum) in EXPECTED.items():
        if (root / name).is_file():
            continue
        state_path = root / (name + ".resume.json")
        state = json.loads(state_path.read_text(encoding="utf-8"))
        if (state.get("method") != "verified_chunk_map" or state.get("sha256") != checksum
                or state.get("size") != size or state.get("revision") != REVISION):
            raise RuntimeError(f"Unexpected resume state: {name}")
        states[name], locks[name] = state, threading.Lock()
        handles[name] = (root / (name + ".partial")).open("r+b", buffering=0)
        intervals = sorted([(0, state["prefix"])] + [(int(k), v["end"]) for k, v in state["chunks"].items()])
        position = 0
        for start, end in intervals + [(size, size)]:
            if not 0 <= start <= end <= size:
                raise RuntimeError("Invalid range in resume state")
            if start > position:
                for a in range(position, start, 4 * 1024 * 1024):
                    jobs.append((name, a, min(a + 4 * 1024 * 1024, start)))
            position = max(position, end)
    remaining = sum(end - start for _, start, end in jobs)
    print(f"REMAINING_MB {remaining / 1e6:.1f}; REQUESTS {len(jobs)}", flush=True)
    stop = threading.Event()
    counter_lock = threading.Lock()

    def fetch(job):
        nonlocal remaining
        name, start, end = job
        for attempt in range(6):
            if stop.is_set():
                raise RuntimeError("Transfer stopped; resume state preserved")
            try:
                url = (f"https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct/resolve/{REVISION}/{name}"
                       f"?download=true&range_start={start}&attempt={attempt}&fresh={time.time_ns()}")
                request = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end-1}"})
                with urllib.request.urlopen(request, timeout=30) as response:
                    if response.status != 206 or not response.headers.get("Content-Range", "").startswith(f"bytes {start}-{end-1}/"):
                        raise RuntimeError("Unexpected server byte range")
                    data = response.read(end - start + 1)
                if len(data) != end - start:
                    raise RuntimeError("Incomplete range response")
                with locks[name]:
                    stream = handles[name]
                    stream.seek(start)
                    view = memoryview(data)
                    while view:
                        written = stream.write(view)
                        if not written:
                            raise OSError("Short checkpoint write")
                        view = view[written:]
                    states[name]["chunks"][str(start)] = {"end": end, "sha256": hashlib.sha256(data).hexdigest()}
                    atomic_json(root / (name + ".resume.json"), states[name])
                with counter_lock:
                    remaining -= len(data)
                    print(f"REMAINING_MB {remaining / 1e6:.1f}", flush=True)
                return
            except Exception as error:
                print("RETRY", name, start, attempt + 1, type(error).__name__, getattr(error, "code", ""), flush=True)
                if attempt == 5:
                    stop.set()
                    raise RuntimeError("Connection failed repeatedly; completed ranges are saved for resuming") from error
                stop.wait(min(2 ** attempt, 10))

    try:
        with ThreadPoolExecutor(max_workers=6) as executor:
            futures = [executor.submit(fetch, job) for job in jobs]
            try:
                for future in as_completed(futures):
                    future.result()
            except Exception:
                stop.set()
                for future in futures:
                    future.cancel()
                raise
    finally:
        for stream in handles.values():
            stream.close()
    for name, (size, checksum) in EXPECTED.items():
        final = root / name
        candidate = final if final.is_file() else root / (name + ".partial")
        print("VERIFYING", name, flush=True)
        if candidate.stat().st_size != size or digest(candidate) != checksum:
            raise RuntimeError(f"SHA-256 mismatch: {name}; not marked installed")
        if candidate != final:
            candidate.rename(final)
        (root / (name + ".resume.json")).unlink(missing_ok=True)
        print("SHA256_VERIFIED", name, flush=True)
    print("QWEN_COMPLETE_ALL_FOUR_SHA256_VERIFIED", flush=True)


if __name__ == "__main__":
    main()
