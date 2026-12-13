"""Precompute frozen blind splits and BAAI/bge-small-en-v1.5 embeddings (pure PyTorch, zero numpy).

Strict rules:
- Zero numpy import (OMP conflict ban with torch).
- Deterministic fixed-seed stratified sampling (seed=20261213), zero peeking at test performance.
- Writes normalized float32 binary caches (.f32) + JSON indices into <APF_CACHE_DIR>/precomputed/
  so downstream SQLite/APF ablation scripts run in pure stdlib Python without torch/numpy.
"""

from __future__ import annotations

import argparse
import array
import json
import os
import tempfile
import random
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CACHE_DIR = Path(os.environ.get("APF_CACHE_DIR", str(Path(tempfile.gettempdir()) / "d-apf-memory-cache")))
SEED = 20261213
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


def load_locomo(path: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    convs: list[dict[str, Any]] = []
    all_qas_by_cat: dict[int, list[dict[str, Any]]] = {1: [], 2: [], 3: [], 4: []}

    for conv_idx, item in enumerate(raw):
        sample_id = str(item.get("sample_id", f"conv_{conv_idx}"))
        conv_data = item["conversation"]
        session_keys = sorted(
            [k for k in conv_data.keys() if k.startswith("session_") and not k.endswith("_date_time") and not k.endswith("_observation")],
            key=lambda s: int(s.split("_")[1]),
        )
        turns: list[dict[str, Any]] = []
        valid_dia_ids: set[str] = set()
        for sess_order, sk in enumerate(session_keys):
            sess_num = int(sk.split("_")[1])
            dt_str = str(conv_data.get(f"{sk}_date_time", ""))
            sess_turns = conv_data.get(sk, [])
            if not isinstance(sess_turns, list):
                continue
            for t_idx, turn in enumerate(sess_turns):
                dia_id = str(turn.get("dia_id", "")).strip()
                if not dia_id:
                    continue
                speaker = str(turn.get("speaker", "Unknown")).strip()
                text = str(turn.get("text", "")).strip()
                caption = str(turn.get("blip_caption", "")).strip()
                full_text = f"[{dt_str}] {speaker}: {text}" if dt_str else f"{speaker}: {text}"
                if caption:
                    full_text += f" [image: {caption}]"
                turns.append(
                    {
                        "node_id": dia_id,
                        "session_id": sk,
                        "session_num": sess_num,
                        "session_order": sess_order,
                        "turn_idx": t_idx,
                        "date_time": dt_str,
                        "speaker": speaker,
                        "raw_text": text,
                        "text": full_text,
                    }
                )
                valid_dia_ids.add(dia_id)

        convs.append(
            {
                "conv_idx": conv_idx,
                "sample_id": sample_id,
                "num_sessions": len(session_keys),
                "turns": turns,
            }
        )

        for qa_idx, qa in enumerate(item.get("qa", [])):
            cat = int(qa.get("category", -1))
            if cat not in all_qas_by_cat:
                continue
            raw_ev = qa.get("evidence", [])
            ev_ids: list[str] = []
            for e in raw_ev:
                # Some LoCoMo evidence entries combine IDs like "D1:3; D1:4"
                for part in str(e).replace(",", ";").split(";"):
                    p = part.strip()
                    if p and p in valid_dia_ids and p not in ev_ids:
                        ev_ids.append(p)
            if not ev_ids:
                continue
            all_qas_by_cat[cat].append(
                {
                    "qid": f"{sample_id}_q{qa_idx}",
                    "conv_idx": conv_idx,
                    "sample_id": sample_id,
                    "category": cat,
                    "question": str(qa["question"]).strip(),
                    "answer": str(qa.get("answer", "")),
                    "evidence": ev_ids,
                }
            )

    # Stratified sample of 500 questions across Cat 1 (Multi-hop), Cat 2 (Temporal), Cat 3 (Open-domain), Cat 4 (Single-hop)
    rng = random.Random(SEED)
    quotas = {1: 150, 2: 120, 3: 80, 4: 150}
    sampled: list[dict[str, Any]] = []
    for cat in (1, 2, 3, 4):
        pool = list(all_qas_by_cat[cat])
        rng.shuffle(pool)
        take = min(quotas[cat], len(pool))
        sampled.extend(pool[:take])
    # Deterministic order grouped by conv_idx, then earliest evidence order for stream-mode evaluation
    # (note: ordering uses only conv_idx and qid, never peeking at performance)
    sampled.sort(key=lambda q: (q["conv_idx"], q["qid"]))
    return convs, sampled


def load_musique(path: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    by_hop: dict[str, list[dict[str, Any]]] = {"2hop": [], "3hop": [], "4hop": []}
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            if not row.get("answerable", False):
                continue
            rid = str(row["id"])
            prefix = rid.split("__")[0]
            if prefix.startswith("2hop"):
                hop_bucket = "2hop"
            elif prefix.startswith("3hop"):
                hop_bucket = "3hop"
            elif prefix.startswith("4hop"):
                hop_bucket = "4hop"
            else:
                continue
            by_hop[hop_bucket].append(row)

    rng = random.Random(SEED + 1)
    quotas = {"2hop": 100, "3hop": 60, "4hop": 40}
    sampled_rows: list[dict[str, Any]] = []
    for bucket in ("2hop", "3hop", "4hop"):
        pool = list(by_hop[bucket])
        rng.shuffle(pool)
        sampled_rows.extend(pool[: quotas[bucket]])

    # Build both per-question paragraph list and deduplicated pooled corpus
    pooled_map: dict[tuple[str, str], str] = {}
    pooled_nodes: list[dict[str, Any]] = []
    questions: list[dict[str, Any]] = []

    for r in sampled_rows:
        rid = str(r["id"])
        hop_bucket = rid.split("__")[0][:4]
        local_ids: list[str] = []
        gold_ids: list[str] = []
        for p in r["paragraphs"]:
            title = str(p["title"]).strip()
            ptext = str(p["paragraph_text"]).strip()
            key = (title, ptext)
            if key not in pooled_map:
                pid = f"P{len(pooled_nodes):05d}"
                pooled_map[key] = pid
                pooled_nodes.append(
                    {
                        "node_id": pid,
                        "title": title,
                        "paragraph_text": ptext,
                        "text": f"{title}: {ptext}",
                    }
                )
            pid = pooled_map[key]
            local_ids.append(pid)
            if p.get("is_supporting", False):
                gold_ids.append(pid)
        questions.append(
            {
                "qid": rid,
                "hop_type": hop_bucket,
                "question": str(r["question"]).strip(),
                "answer": str(r.get("answer", "")),
                "candidate_ids": local_ids,
                "gold_ids": gold_ids,
            }
        )

    return pooled_nodes, questions


@torch.inference_mode()
def encode_texts(
    model: AutoModel,
    tokenizer: AutoTokenizer,
    texts: list[str],
    device: torch.device,
    batch_size: int = 128,
    max_length: int = 384,
) -> tuple[int, bytes]:
    all_floats = array.array("f")
    dim = 0
    for start in range(0, len(texts), batch_size):
        batch = texts[start : start + batch_size]
        enc = tokenizer(
            batch,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        enc = {k: v.to(device) for k, v in enc.items()}
        out = model(**enc)
        # BGE-small-en-v1.5 official pooling: CLS token + L2 normalization
        cls_emb = out.last_hidden_state[:, 0, :]
        cls_emb = F.normalize(cls_emb.float(), p=2, dim=-1)
        dim = int(cls_emb.shape[-1])
        flat = cls_emb.reshape(-1).cpu().tolist()
        all_floats.extend(flat)
    return dim, all_floats.tobytes()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    parser.add_argument("--batch-size", type=int, default=128)
    args = parser.parse_args()

    cache_dir: Path = args.cache_dir
    out_dir = cache_dir / "precomputed"
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model_dir = cache_dir / "bge-small-en-v1.5"
    t0 = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
    model = AutoModel.from_pretrained(str(model_dir), local_files_only=True).to(device)
    model.eval()
    print(f"[INFO] Loaded BGE encoder on {device} in {time.perf_counter() - t0:.2f}s")

    # 1. LoCoMo
    locomo_convs, locomo_qas = load_locomo(cache_dir / "locomo10.json")
    locomo_node_texts: list[str] = []
    locomo_node_keys: list[str] = []
    for conv in locomo_convs:
        cid = conv["conv_idx"]
        for t in conv["turns"]:
            locomo_node_keys.append(f"{cid}::{t['node_id']}")
            locomo_node_texts.append(t["text"])
    locomo_q_texts = [BGE_QUERY_PREFIX + q["question"] for q in locomo_qas]
    locomo_q_keys = [q["qid"] for q in locomo_qas]

    t1 = time.perf_counter()
    dim, node_bytes = encode_texts(model, tokenizer, locomo_node_texts, device, batch_size=args.batch_size)
    _, q_bytes = encode_texts(model, tokenizer, locomo_q_texts, device, batch_size=args.batch_size)
    (out_dir / "locomo_nodes.f32").write_bytes(node_bytes)
    (out_dir / "locomo_queries.f32").write_bytes(q_bytes)
    (out_dir / "locomo_data.json").write_text(
        json.dumps(
            {
                "seed": SEED,
                "dim": dim,
                "node_keys": locomo_node_keys,
                "query_keys": locomo_q_keys,
                "conversations": locomo_convs,
                "questions": locomo_qas,
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
        newline="\n",
    )
    print(
        f"[OK] LoCoMo precomputed: {len(locomo_node_texts)} turns + {len(locomo_qas)} QAs "
        f"(dim={dim}) in {time.perf_counter() - t1:.2f}s"
    )

    # 2. MuSiQue
    musique_nodes, musique_qas = load_musique(cache_dir / "musique_full_v1.0_dev.jsonl")
    ms_node_texts = [n["text"] for n in musique_nodes]
    ms_node_keys = [n["node_id"] for n in musique_nodes]
    ms_q_texts = [BGE_QUERY_PREFIX + q["question"] for q in musique_qas]
    ms_q_keys = [q["qid"] for q in musique_qas]

    t2 = time.perf_counter()
    dim2, ms_node_bytes = encode_texts(model, tokenizer, ms_node_texts, device, batch_size=args.batch_size)
    _, ms_q_bytes = encode_texts(model, tokenizer, ms_q_texts, device, batch_size=args.batch_size)
    (out_dir / "musique_nodes.f32").write_bytes(ms_node_bytes)
    (out_dir / "musique_queries.f32").write_bytes(ms_q_bytes)
    (out_dir / "musique_data.json").write_text(
        json.dumps(
            {
                "seed": SEED + 1,
                "dim": dim2,
                "node_keys": ms_node_keys,
                "query_keys": ms_q_keys,
                "nodes": musique_nodes,
                "questions": musique_qas,
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
        newline="\n",
    )
    print(
        f"[OK] MuSiQue precomputed: {len(musique_nodes)} unique paragraphs + {len(musique_qas)} QAs "
        f"(dim={dim2}) in {time.perf_counter() - t2:.2f}s"
    )


if __name__ == "__main__":
    main()
