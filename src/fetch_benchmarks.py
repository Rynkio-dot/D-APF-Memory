"""Download and SHA256-freeze public benchmarks and dense encoder for D-APF-Memory V0.1.0.

Zero modification to conda environment, zero numpy import alongside torch.
Downloads raw assets into a local cache directory (default: <APF_CACHE_DIR>)
and records a privacy-clean manifest (no absolute paths) in .
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
import urllib.request
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[1]
EXP_DIR = Path(__file__).resolve().parents[1] / "results"
DEFAULT_CACHE_DIR = Path(os.environ.get("APF_CACHE_DIR", str(Path(tempfile.gettempdir()) / "d-apf-memory-cache")))

DATASET_SOURCES: dict[str, list[str]] = {
    "locomo10.json": [
        "https://raw.githubusercontent.com/snap-research/locomo/main/data/locomo10.json",
        "https://ghfast.top/https://raw.githubusercontent.com/snap-research/locomo/main/data/locomo10.json",
        "https://hf-mirror.com/datasets/Percena/locomo-mc10/resolve/main/locomo10.json",
    ],
    "musique_full_v1.0_dev.jsonl": [
        "https://hf-mirror.com/datasets/bdsaglam/musique/resolve/main/musique_full_v1.0_dev.jsonl",
        "https://hf-mirror.com/datasets/dgslibisey/MuSiQue/resolve/main/musique_ans_v1.0_dev.jsonl",
    ],
}

HOTPOT_FALLBACK = (
    "hotpot_dev_distractor_v1.json",
    [
        "https://hf-mirror.com/datasets/namlh2004/hotpotqa/resolve/7e54db4/hotpot_dev_distractor_v1.json",
    ],
)

MODEL_ID = "BAAI/bge-small-en-v1.5"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def download_first_ok(urls: list[str], dst: Path, timeout: int = 60) -> str:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() and dst.stat().st_size > 1024:
        return "cached"
    last_err: Exception | None = None
    for url in urls:
        tmp = dst.with_suffix(dst.suffix + ".part")
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "D-APF-Memory-Bench/0.1.0"})
            with urllib.request.urlopen(req, timeout=timeout) as resp, tmp.open("wb") as out:
                while True:
                    buf = resp.read(1 << 16)
                    if not buf:
                        break
                    out.write(buf)
            if tmp.stat().st_size < 1024:
                raise RuntimeError(f"Downloaded file too small ({tmp.stat().st_size} bytes)")
            tmp.replace(dst)
            return url
        except Exception as exc:
            last_err = exc
            if tmp.exists():
                tmp.unlink(missing_ok=True)
    raise RuntimeError(f"All mirrors failed for {dst.name}: {last_err}")


def fetch_encoder(cache_dir: Path) -> dict[str, Any]:
    os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
    model_dir = cache_dir / "bge-small-en-v1.5"
    model_dir.mkdir(parents=True, exist_ok=True)
    from huggingface_hub import snapshot_download

    snapshot_download(
        repo_id=MODEL_ID,
        local_dir=str(model_dir),
        allow_patterns=["config.json", "tokenizer.json", "tokenizer_config.json", "vocab.txt", "special_tokens_map.json", "model.safetensors"],
    )
    weights = model_dir / "model.safetensors"
    if not weights.exists():
        raise FileNotFoundError(f"Missing model.safetensors in {model_dir.name}")
    return {
        "model_id": MODEL_ID,
        "weights_file": "model.safetensors",
        "weights_size_bytes": weights.stat().st_size,
        "weights_sha256": sha256_file(weights),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    args = parser.parse_args()
    cache_dir: Path = args.cache_dir
    cache_dir.mkdir(parents=True, exist_ok=True)

    manifest: dict[str, Any] = {
        "version": "D-APF-Memory V0.1.0",
        "datasets": {},
        "encoder": {},
    }

    # 1. LoCoMo (required primary)
    locomo_path = cache_dir / "locomo10.json"
    src_locomo = download_first_ok(DATASET_SOURCES["locomo10.json"], locomo_path)
    manifest["datasets"]["locomo"] = {
        "filename": locomo_path.name,
        "source": src_locomo,
        "size_bytes": locomo_path.stat().st_size,
        "sha256": sha256_file(locomo_path),
    }
    print(f"[OK] LoCoMo -> {locomo_path.name} ({locomo_path.stat().st_size} bytes)")

    # 2. MuSiQue (primary secondary), fallback to HotpotQA if unavailable
    musique_path = cache_dir / "musique_full_v1.0_dev.jsonl"
    try:
        src_ms = download_first_ok(DATASET_SOURCES["musique_full_v1.0_dev.jsonl"], musique_path)
        manifest["datasets"]["secondary_multihop"] = {
            "name": "MuSiQue-dev",
            "filename": musique_path.name,
            "source": src_ms,
            "size_bytes": musique_path.stat().st_size,
            "sha256": sha256_file(musique_path),
        }
        print(f"[OK] MuSiQue -> {musique_path.name} ({musique_path.stat().st_size} bytes)")
    except Exception as exc:
        print(f"[WARN] MuSiQue download failed ({exc}), trying HotpotQA fallback...")
        hp_name, hp_urls = HOTPOT_FALLBACK
        hp_path = cache_dir / hp_name
        src_hp = download_first_ok(hp_urls, hp_path)
        manifest["datasets"]["secondary_multihop"] = {
            "name": "HotpotQA-dev-distractor",
            "filename": hp_path.name,
            "source": src_hp,
            "size_bytes": hp_path.stat().st_size,
            "sha256": sha256_file(hp_path),
        }
        print(f"[OK] HotpotQA -> {hp_path.name} ({hp_path.stat().st_size} bytes)")

    # 3. Dense neural encoder (BAAI/bge-small-en-v1.5)
    enc_info = fetch_encoder(cache_dir)
    manifest["encoder"] = enc_info
    print(f"[OK] Encoder -> {enc_info['model_id']} ({enc_info['weights_size_bytes']} bytes)")

    manifest_path = EXP_DIR / "benchmark_manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"[OK] Manifest saved to {manifest_path.name}")


if __name__ == "__main__":
    main()
