"""Resume pinned SmolVLM weights in independent byte ranges."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import sys
import shutil
import time
import requests
from huggingface_hub import snapshot_download
from .enrichment import CAPTIONER, REVISION, LOCAL

SHA = "74dea5904032e5ae99a2e0eef5179e6ac0f1dedc3ab0c7c2a5d4d387c843203e"
if __name__ == "__main__" and "--500m" in sys.argv:
    CAPTIONER = "HuggingFaceTB/SmolVLM-500M-Instruct"
    REVISION = "753c1752602b5e739af7a7fa6947a635051897a3"
    LOCAL = LOCAL.parent / REVISION
    SHA = "d05b567eeaf534e83d375551f068ed57b5f52d37c657197f644af5ef9db091a2"
URL = f"https://huggingface.co/{CAPTIONER}/resolve/{REVISION}/model.safetensors"


def main():
    LOCAL.mkdir(parents=True, exist_ok=True)
    checkpoint = LOCAL / "model.safetensors"
    if checkpoint.exists():
        with checkpoint.open("rb") as src:
            if hashlib.file_digest(src, "sha256").hexdigest() == SHA:
                print("Verified", LOCAL)
                return
    snapshot_download(CAPTIONER, revision=REVISION, local_dir=LOCAL,
                      allow_patterns=["*.json", "*.txt", "*.jinja"])
    size = int(requests.head(URL, timeout=30).headers["x-linked-size"])
    chunk = 4 * 1024**2
    print(size, flush=True)

    def download(start):
        end = min(start + chunk, size) - 1
        path = LOCAL / f"{start}.part"
        for attempt in range(6):
            offset = start + (path.stat().st_size if path.exists() else 0)
            if offset == end + 1:
                return path
            try:
                with requests.get(URL, headers={"Range": f"bytes={offset}-{end}"},
                                  stream=True, timeout=(15, 45)) as response:
                    response.raise_for_status()
                    if response.headers.get("Content-Range") != f"bytes {offset}-{end}/{size}":
                        raise ValueError(response.headers.get("Content-Range"))
                    with path.open("ab") as out:
                        for block in response.iter_content(65536):
                            out.write(block)
                if path.stat().st_size == end - start + 1:
                    print(start // chunk, flush=True)
                    return path
            except (requests.RequestException, ValueError) as err:
                print(start, type(err).__name__, flush=True)
                time.sleep(attempt + 1)
        raise RuntimeError(start)

    with ThreadPoolExecutor(6) as pool:
        parts = list(pool.map(download, range(0, size, chunk)))
    tmp = LOCAL / "assembled.tmp"
    with tmp.open("wb") as out:
        for path in parts:
            with path.open("rb") as src:
                shutil.copyfileobj(src, out)
    with tmp.open("rb") as src:
        if hashlib.file_digest(src, "sha256").hexdigest() != SHA:
            raise ValueError("Checkpoint SHA256 mismatch")
    tmp.replace(LOCAL / "model.safetensors")
    for path in parts:
        path.unlink()
    print("Verified", LOCAL)


if __name__ == "__main__":
    main()
