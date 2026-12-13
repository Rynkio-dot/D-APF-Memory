"""Download and SHA256-freeze cross-encoder/ms-marco-MiniLM-L-6-v2 (~91 MB, 22.7M params)
for D-APF-Memory V2.1.0 head-to-head Cross-Encoder Reranker benchmark.

Uses resumable chunked HTTP Range downloads via hf-mirror.com so transient EOF / throttling
never stalls the download. Zero conda modifications, zero numpy alongside torch.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
import shutil
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"
DEFAULT_CACHE_DIR = Path(os.environ.get("APF_CACHE_DIR", str(Path(tempfile.gettempdir()) / "d-apf-memory-cache")))
RERANKER_ID = "cross-encoder/ms-marco-MiniLM-L-6-v2"
BASE_URL = f"https://hf-mirror.com/{RERANKER_ID}/resolve/main"
FILES = [
    "config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.txt",
    "special_tokens_map.json",
    "model.safetensors",
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _download_small(url: str, dst: Path) -> None:
    if dst.exists() and dst.stat().st_size > 10:
        return
    for attempt in range(5):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "D-APF-Memory/2.1.0"})
            with urllib.request.urlopen(req, timeout=30) as resp:
                dst.write_bytes(resp.read())
            return
        except Exception:
            if attempt == 4:
                raise


def _download_range(url: str, start: int, end: int) -> bytes:
    for attempt in range(8):
        try:
            req = urllib.request.Request(
                url,
                headers={
                    "User-Agent": "D-APF-Memory/2.1.0",
                    "Range": f"bytes={start}-{end}",
                },
            )
            with urllib.request.urlopen(req, timeout=25) as resp:
                data = resp.read()
            if len(data) == (end - start + 1):
                return data
        except Exception:
            if attempt == 7:
                raise
    raise RuntimeError(f"Failed range {start}-{end}")


def download_large_resumable(url: str, dst: Path, chunk_mb: int = 4, workers: int = 4) -> None:
    # Probe total length via HEAD/GET range 0-0
    req = urllib.request.Request(url, headers={"User-Agent": "D-APF-Memory/2.1.0", "Range": "bytes=0-0"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        cr = resp.headers.get("Content-Range", "")
        total = int(cr.split("/")[-1])
    if dst.exists() and dst.stat().st_size == total:
        print(f"[OK] Cached {dst.name} ({total} bytes)", flush=True)
        return

    chunk_size = chunk_mb * 1024 * 1024
    ranges = [(s, min(total - 1, s + chunk_size - 1)) for s in range(0, total, chunk_size)]
    print(f"[INFO] Downloading {dst.name} ({total / 1e6:.1f} MB) in {len(ranges)} chunks ({workers} workers)...", flush=True)

    parts: dict[int, bytes] = {}
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(_download_range, url, s, e): idx for idx, (s, e) in enumerate(ranges)}
        done = 0
        for fut in futs:
            idx = futs[fut]
            parts[idx] = fut.result()
            done += 1
            if done % 4 == 0 or done == len(ranges):
                print(f"  chunk {done}/{len(ranges)} ({done * 100 // len(ranges)}%)", flush=True)

    tmp = dst.with_suffix(".part")
    with tmp.open("wb") as out:
        for idx in range(len(ranges)):
            out.write(parts[idx])
    tmp.replace(dst)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    args = parser.parse_args()

    # Clean old partial caches
    for stale in ("bge-reranker-base", "ms-marco-MiniLM-L-12-v2"):
        p = args.cache_dir / stale
        if p.exists():
            shutil.rmtree(p, ignore_errors=True)

    model_dir = args.cache_dir / "ms-marco-MiniLM-L-6-v2"
    model_dir.mkdir(parents=True, exist_ok=True)

    for fname in FILES:
        url = f"{BASE_URL}/{fname}"
        dst = model_dir / fname
        if fname == "model.safetensors":
            download_large_resumable(url, dst, chunk_mb=4, workers=4)
        else:
            _download_small(url, dst)
            print(f"[OK] {fname} ({dst.stat().st_size} bytes)", flush=True)

    weights = model_dir / "model.safetensors"
    manifest_path = RESULTS_DIR / "benchmark_manifest.json"
    manifest: dict[str, Any] = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["reranker"] = {
        "model_id": RERANKER_ID,
        "weights_file": weights.name,
        "weights_size_bytes": weights.stat().st_size,
        "weights_sha256": sha256_file(weights),
    }
    manifest["version"] = "D-APF-Memory V2.1.0"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"[OK] Reranker ready: {RERANKER_ID} ({weights.stat().st_size} bytes)", flush=True)


if __name__ == "__main__":
    main()
