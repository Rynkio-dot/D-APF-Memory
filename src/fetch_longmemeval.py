"""Download and SHA256-freeze LongMemEval (ICLR 2025, cleaned) via hf_hub_download + hf-mirror.

Fetches `longmemeval_oracle.json` (~15 MB) and `longmemeval_s_cleaned.json` (~277 MB)
with resume support and records SHA256 fingerprints into benchmark_manifest.json.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
import shutil
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[1]
EXP_DIR = Path(__file__).resolve().parents[1] / "results"
DEFAULT_CACHE_DIR = Path(os.environ.get("APF_CACHE_DIR", str(Path(tempfile.gettempdir()) / "d-apf-memory-cache")))
DATASET_REPO = "xiaowu0162/longmemeval-cleaned"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    parser.add_argument("--files", nargs="+", default=["longmemeval_oracle.json", "longmemeval_s_cleaned.json"])
    args = parser.parse_args()

    os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
    from huggingface_hub import hf_hub_download

    args.cache_dir.mkdir(parents=True, exist_ok=True)
    # Clean any stale .part file
    for stale in args.cache_dir.glob("longmemeval_*.part"):
        stale.unlink(missing_ok=True)

    manifest_path = EXP_DIR / "benchmark_manifest.json"
    manifest: dict[str, Any] = json.loads(manifest_path.read_text(encoding="utf-8"))

    for fname in args.files:
        dst = args.cache_dir / fname
        if not (dst.exists() and dst.stat().st_size > 100_000):
            print(f"[INFO] Downloading {fname} via {os.environ['HF_ENDPOINT']}...", flush=True)
            local_p = hf_hub_download(
                repo_id=DATASET_REPO,
                repo_type="dataset",
                filename=fname,
                local_dir=str(args.cache_dir),
            )
            if Path(local_p).resolve() != dst.resolve():
                shutil.copy2(local_p, dst)
        manifest["datasets"][fname.replace(".json", "")] = {
            "filename": fname,
            "source": f"{os.environ['HF_ENDPOINT']}/datasets/{DATASET_REPO}/resolve/main/{fname}",
            "size_bytes": dst.stat().st_size,
            "sha256": sha256_file(dst),
        }
        print(f"[OK] {fname} -> {dst.stat().st_size} bytes", flush=True)

    manifest["version"] = "D-APF-Memory V1.1.1"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    print("[OK] Updated benchmark_manifest.json", flush=True)


if __name__ == "__main__":
    main()
