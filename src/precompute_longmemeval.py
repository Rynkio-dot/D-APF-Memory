"""Precompute frozen LongMemEval (78 knowledge-update + 78 non-update control) BGE embeddings.

Pure PyTorch + transformers (ZERO numpy import, OMP safe).
Deduplicates identical (session_id, turn_idx, text) user turns across haystacks so GPU encoding
completes in ~25s while preserving exact per-question session dates and chronology.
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
        cls_emb = F.normalize(out.last_hidden_state[:, 0, :].float(), p=2, dim=-1)
        dim = int(cls_emb.shape[-1])
        all_floats.extend(cls_emb.reshape(-1).cpu().tolist())
    return dim, all_floats.tobytes()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    parser.add_argument("--batch-size", type=int, default=128)
    args = parser.parse_args()

    cache_dir: Path = args.cache_dir
    out_dir = cache_dir / "precomputed"
    out_dir.mkdir(parents=True, exist_ok=True)

    raw = json.loads((cache_dir / "longmemeval_s_cleaned.json").read_text(encoding="utf-8"))
    ku_items = [x for x in raw if x["question_type"] == "knowledge-update"]
    ssu_items = [x for x in raw if x["question_type"] == "single-session-user"]
    tmp_items = [x for x in raw if x["question_type"] == "temporal-reasoning"]

    rng = random.Random(SEED + 2)
    rng.shuffle(ssu_items)
    rng.shuffle(tmp_items)
    selected = ku_items + ssu_items[:40] + tmp_items[:38]

    # Deduplicate user turns across haystacks by (session_id, turn_idx, content)
    turn_pool_map: dict[tuple[str, int, str], int] = {}
    turn_texts: list[str] = []
    compact_questions: list[dict[str, Any]] = []

    for item in selected:
        qid = str(item["question_id"])
        qtype = str(item["question_type"])
        ans_sids = set(item["answer_session_ids"])
        # Sort sessions chronologically by haystack_dates (YYYY/MM/DD ...)
        sess_triples = list(
            zip(item["haystack_session_ids"], item["haystack_dates"], item["haystack_sessions"])
        )
        sess_triples.sort(key=lambda x: x[1])

        # Determine chronological old vs latest answer session for knowledge-update
        ans_chron = [(dt, sid) for sid, dt, _s in sess_triples if sid in ans_sids]
        ans_chron.sort(key=lambda x: x[0])
        old_sid = ans_chron[0][1] if len(ans_chron) >= 2 else None
        latest_sid = ans_chron[-1][1] if ans_chron else None

        q_turns: list[dict[str, Any]] = []
        for s_order, (sid, dt, turns) in enumerate(sess_triples):
            for t_idx, t in enumerate(turns):
                if t.get("role") != "user":
                    continue
                content = str(t.get("content", "")).strip()
                if not content:
                    continue
                key = (str(sid), t_idx, content)
                if key not in turn_pool_map:
                    turn_pool_map[key] = len(turn_texts)
                    turn_texts.append(f"[{dt}] User: {content}")
                vec_idx = turn_pool_map[key]
                q_turns.append(
                    {
                        "node_id": f"{sid}::u{t_idx}",
                        "session_id": str(sid),
                        "session_order": s_order,
                        "date": str(dt),
                        "turn_idx": t_idx,
                        "vec_idx": vec_idx,
                        "text": content,
                        "has_answer": bool(t.get("has_answer", False)),
                    }
                )

        compact_questions.append(
            {
                "qid": qid,
                "question_type": qtype,
                "question": str(item["question"]).strip(),
                "question_date": str(item.get("question_date", "")),
                "answer": str(item.get("answer", "")),
                "answer_session_ids": [sid for _dt, sid in ans_chron],
                "old_session_id": old_sid,
                "latest_session_id": latest_sid,
                "turns": q_turns,
            }
        )

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model_dir = cache_dir / "bge-small-en-v1.5"
    t0 = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
    model = AutoModel.from_pretrained(str(model_dir), local_files_only=True).to(device)
    model.eval()
    print(f"[INFO] Loaded BGE on {device}; encoding {len(turn_texts)} unique user turns + {len(compact_questions)} Qs...", flush=True)

    dim, t_bytes = encode_texts(model, tokenizer, turn_texts, device, batch_size=args.batch_size)
    q_texts = [BGE_QUERY_PREFIX + q["question"] for q in compact_questions]
    _, q_bytes = encode_texts(model, tokenizer, q_texts, device, batch_size=args.batch_size)

    (out_dir / "longmemeval_turns.f32").write_bytes(t_bytes)
    (out_dir / "longmemeval_queries.f32").write_bytes(q_bytes)
    (out_dir / "longmemeval_data.json").write_text(
        json.dumps(
            {
                "seed": SEED + 2,
                "dim": dim,
                "n_unique_turns": len(turn_texts),
                "n_questions": len(compact_questions),
                "questions": compact_questions,
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
        newline="\n",
    )
    print(f"[OK] LongMemEval precomputed in {time.perf_counter() - t0:.2f}s (dim={dim})", flush=True)


if __name__ == "__main__":
    main()
