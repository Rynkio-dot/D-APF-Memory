"""V2.1.0 Head-to-Head Benchmark: BGE + Cross-Encoder Reranker (BAAI/bge-reranker-base) vs D-APF-Memory.

Pure PyTorch + transformers (ZERO numpy import, OMP safe).
Evaluates on the EXACT SAME 856 frozen blind questions:
  1. BGE Top-20 -> BAAI/bge-reranker-base (standard 2-stage neural RAG)
  2. APF Top-20 -> BAAI/bge-reranker-base (APF + Cross-Encoder synergy check)
  3. Real single-query latency (Top-20 rerank) on BOTH GPU (fp16 + VRAM) and CPU (fp32)
     for apples-to-apples hardware budget comparison against D-APF-Memory's 2.79 ms CPU / 0 MB VRAM.
"""

from __future__ import annotations

import argparse
import json
import os
import tempfile
import sys
import time
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from run_public_ablation import (
    DEFAULT_CACHE_DIR,
    EXP_DIR,
    REPO_ROOT,
    aggregate_metrics,
    build_locomo_db,
    build_musique_db,
    compute_query_metrics,
    dot,
    extract_tokens,
    load_f32_matrix,
    _normalize_vec_scores,
)
from run_public_ablation_v020 import clear_naive_superseded
from run_public_ablation_v111 import RetrievalSuiteV111
from run_longmemeval_conflict import avg_dict, build_longmemeval_graph, eval_ctrl_metrics, eval_ku_metrics, run_apf_conflict


MODEL_CACHE = Path(os.environ.get("APF_CACHE_DIR", str(Path(tempfile.gettempdir()) / "d-apf-memory-cache"))) / "ms-marco-MiniLM-L-6-v2"
RERANKER_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"


class CrossEncoderReranker:
    def __init__(self, model_dir: Path, device: torch.device, use_fp16: bool = True) -> None:
        self.device = device
        self.tokenizer = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
        dtype = torch.float16 if (use_fp16 and device.type == "cuda") else torch.float32
        self.model = AutoModelForSequenceClassification.from_pretrained(
            str(model_dir), local_files_only=True, dtype=dtype
        ).to(device)
        self.model.eval()

    @torch.inference_mode()
    def score_pairs(self, pairs: list[tuple[str, str]], batch_size: int = 64, max_length: int = 384) -> list[float]:
        scores: list[float] = []
        for i in range(0, len(pairs), batch_size):
            batch = pairs[i : i + batch_size]
            qs = [p[0] for p in batch]
            ds = [p[1] for p in batch]
            enc = self.tokenizer(
                qs,
                ds,
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            )
            enc = {k: v.to(self.device) for k, v in enc.items()}
            logits = self.model(**enc).logits.squeeze(-1).float()
            if logits.ndim == 0:
                scores.append(float(logits.item()))
            else:
                scores.extend(logits.cpu().tolist())
        return scores


def rerank_candidates(
    reranker: CrossEncoderReranker,
    q_text: str,
    cand_ids: list[str],
    text_map: dict[str, str],
    top_k: int = 10,
) -> list[str]:
    pairs = [(q_text, text_map[nid]) for nid in cand_ids]
    sc = reranker.score_pairs(pairs, batch_size=len(pairs))
    order = sorted(zip(sc, cand_ids), key=lambda x: (-x[0], x[1]))
    return [nid for _s, nid in order[:top_k]]


def benchmark_reranker_latency(model_dir: Path, sample_pairs: list[tuple[str, str]]) -> dict[str, Any]:
    """Measure real single-query Top-20 reranking latency on GPU (fp16) and CPU (fp32)."""
    res: dict[str, Any] = {"n_pairs_per_query": len(sample_pairs)}

    # GPU fp16
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        gpu_rr = CrossEncoderReranker(model_dir, torch.device("cuda:0"), use_fp16=True)
        # Warmup
        for _ in range(3):
            gpu_rr.score_pairs(sample_pairs, batch_size=20)
        torch.cuda.synchronize()
        times_gpu: list[float] = []
        for _ in range(20):
            t0 = time.perf_counter()
            gpu_rr.score_pairs(sample_pairs, batch_size=20)
            torch.cuda.synchronize()
            times_gpu.append((time.perf_counter() - t0) * 1000.0)
        times_gpu.sort()
        vram_mb = torch.cuda.max_memory_allocated() / (1024 * 1024)
        res["gpu_fp16"] = {
            "mean_ms": round(sum(times_gpu) / len(times_gpu), 2),
            "p95_ms": round(times_gpu[int(0.95 * len(times_gpu))], 2),
            "peak_vram_mb": round(vram_mb, 1),
        }
        del gpu_rr
        torch.cuda.empty_cache()

    # CPU fp32 (apples-to-apples with APF's pure-CPU runtime!)
    cpu_rr = CrossEncoderReranker(model_dir, torch.device("cpu"), use_fp16=False)
    cpu_rr.score_pairs(sample_pairs, batch_size=20)  # warmup
    times_cpu: list[float] = []
    for _ in range(5):
        t0 = time.perf_counter()
        cpu_rr.score_pairs(sample_pairs, batch_size=20)
        times_cpu.append((time.perf_counter() - t0) * 1000.0)
    times_cpu.sort()
    res["cpu_fp32"] = {
        "trials": len(times_cpu),
        "mean_ms": round(sum(times_cpu) / len(times_cpu), 2),
        "max_ms": round(times_cpu[-1], 2),
    }
    del cpu_rr
    return res


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    parser.add_argument("--model-dir", type=Path, default=MODEL_CACHE)
    parser.add_argument("--top-m", type=int, default=20)
    args = parser.parse_args()

    t_all = time.perf_counter()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    reranker = CrossEncoderReranker(args.model_dir, device, use_fp16=True)
    print(f"[INFO] Loaded {RERANKER_NAME} on {device}", flush=True)

    # --- 1. LoCoMo (N=500 Independent) ---
    l_data = json.loads((args.cache_dir / "locomo_data.json").read_text(encoding="utf-8"))
    dim = int(l_data["dim"])
    l_vec = dict(zip(l_data["node_keys"], load_f32_matrix(args.cache_dir / "locomo_nodes.f32", dim)))
    l_qvec = dict(zip(l_data["query_keys"], load_f32_matrix(args.cache_dir / "locomo_queries.f32", dim)))

    l_dbs: dict[int, Any] = {}
    l_texts: dict[int, dict[str, str]] = {}
    l_suites: dict[int, RetrievalSuiteV111] = {}
    for conv in l_data["conversations"]:
        cid = conv["conv_idx"]
        db = build_locomo_db(conv, l_vec, cid)
        clear_naive_superseded(db)
        l_dbs[cid] = db
        l_texts[cid] = {t["node_id"]: t["text"] for t in conv["turns"]}
        l_suites[cid] = RetrievalSuiteV111(db)

    loc_bge_rr: list[dict[str, float]] = []
    loc_apf_rr: list[dict[str, float]] = []
    loc_bge_cs: list[dict[str, float]] = []
    loc_apf_cs: list[dict[str, float]] = []
    sample_lat_pairs: list[tuple[str, str]] = []

    for q in l_data["questions"]:
        cid = q["conv_idx"]
        db = l_dbs[cid]
        qv = l_qvec[q["qid"]]
        suite = l_suites[cid]
        suite.reset_state()
        raw_cos = {nid: dot(db.node_vecs[nid], qv) for nid in db.node_ids}
        bge_topm = sorted(db.node_ids, key=lambda x: (-raw_cos[x], x))[: args.top_m]
        apf_topm = suite.evaluate_query(q["question"], qv, use_stream_state=False, top_k=args.top_m)["apf_full"]
        if not sample_lat_pairs:
            sample_lat_pairs = [(q["question"], l_texts[cid][nid]) for nid in bge_topm[:20]]

        # Score union of candidates once for speed & exact fairness
        union_ids = list(dict.fromkeys(bge_topm + apf_topm))
        sc_list = reranker.score_pairs([(q["question"], l_texts[cid][nid]) for nid in union_ids], batch_size=64)
        sc_map = dict(zip(union_ids, sc_list))

        rk_bge = sorted(bge_topm, key=lambda x: (-sc_map[x], x))[:10]
        rk_apf = sorted(apf_topm, key=lambda x: (-sc_map[x], x))[:10]

        gold = q["evidence"]
        is_cs = len({db.node_meta[g][0] for g in gold if g in db.node_meta}) >= 2
        qm_b = compute_query_metrics(rk_bge, gold, ks=(3, 5, 10))
        qm_a = compute_query_metrics(rk_apf, gold, ks=(3, 5, 10))
        loc_bge_rr.append(qm_b)
        loc_apf_rr.append(qm_a)
        if is_cs:
            loc_bge_cs.append(qm_b)
            loc_apf_cs.append(qm_a)

    loc_out = {
        "bge_plus_reranker": {"overall": aggregate_metrics(loc_bge_rr), "cross_session": aggregate_metrics(loc_bge_cs)},
        "apf_plus_reranker": {"overall": aggregate_metrics(loc_apf_rr), "cross_session": aggregate_metrics(loc_apf_cs)},
    }
    print(f"\n=== [Cross-Encoder: {RERANKER_NAME}] LoCoMo (N=500) ===", flush=True)
    for k, v in loc_out.items():
        ov, cs = v["overall"], v["cross_session"]
        print(f"  {k:<20} | R@3={ov['recall@3']:.4f} R@5={ov['recall@5']:.4f} R@10={ov['recall@10']:.4f} MRR@10={ov['mrr@10']:.4f} | CS FullEv@5={cs['full_ev@5']:.4f} R@5={cs['recall@5']:.4f}", flush=True)

    # --- 2. MuSiQue (Official 20-Para & Pooled 3,265, N=200) ---
    m_data = json.loads((args.cache_dir / "musique_data.json").read_text(encoding="utf-8"))
    dim2 = int(m_data["dim"])
    m_vec = dict(zip(m_data["node_keys"], load_f32_matrix(args.cache_dir / "musique_nodes.f32", dim2)))
    m_qvec = dict(zip(m_data["query_keys"], load_f32_matrix(args.cache_dir / "musique_queries.f32", dim2)))
    node_by_id = {n["node_id"]: n for n in m_data["nodes"]}
    m_texts = {n["node_id"]: n["text"] for n in m_data["nodes"]}
    pooled_db = build_musique_db(m_data["nodes"], m_vec)
    pooled_suite = RetrievalSuiteV111(pooled_db)

    mus_out: dict[str, Any] = {}
    for setting in ("official_20para", "pooled_3265"):
        bge_list: list[dict[str, float]] = []
        apf_list: list[dict[str, float]] = []
        for q in m_data["questions"]:
            qv = m_qvec[q["qid"]]
            gold = q["gold_ids"]
            if setting == "official_20para":
                cands = q["candidate_ids"]
                sc_list = reranker.score_pairs([(q["question"], m_texts[nid]) for nid in cands], batch_size=32)
                rk = [nid for _s, nid in sorted(zip(sc_list, cands), key=lambda x: (-x[0], x[1]))[:10]]
                qm = compute_query_metrics(rk, gold, ks=(3, 5, 10))
                # In 20-para setting, all 20 are reranked identically for BGE and APF
                bge_list.append(qm)
                apf_list.append(qm)
            else:
                raw_cos = {nid: dot(pooled_db.node_vecs[nid], qv) for nid in pooled_db.node_ids}
                bge_topm = sorted(pooled_db.node_ids, key=lambda x: (-raw_cos[x], x))[: args.top_m]
                pooled_suite.reset_state()
                apf_topm = pooled_suite.evaluate_query(q["question"], qv, top_k=args.top_m)["apf_full"]
                union_ids = list(dict.fromkeys(bge_topm + apf_topm))
                sc_list = reranker.score_pairs([(q["question"], m_texts[nid]) for nid in union_ids], batch_size=64)
                sc_map = dict(zip(union_ids, sc_list))
                rk_b = sorted(bge_topm, key=lambda x: (-sc_map[x], x))[:10]
                rk_a = sorted(apf_topm, key=lambda x: (-sc_map[x], x))[:10]
                bge_list.append(compute_query_metrics(rk_b, gold, ks=(3, 5, 10)))
                apf_list.append(compute_query_metrics(rk_a, gold, ks=(3, 5, 10)))

        mus_out[setting] = {
            "bge_plus_reranker": aggregate_metrics(bge_list),
            "apf_plus_reranker": aggregate_metrics(apf_list),
        }
        print(f"\n=== [Cross-Encoder: {RERANKER_NAME}] MuSiQue ({setting}, N=200) ===", flush=True)
        for k, ov in mus_out[setting].items():
            print(f"  {k:<20} | R@3={ov['recall@3']:.4f} R@5={ov['recall@5']:.4f} R@10={ov['recall@10']:.4f} FullEv@5={ov['full_ev@5']:.4f} FullEv@10={ov['full_ev@10']:.4f} MRR@10={ov['mrr@10']:.4f}", flush=True)

    # --- 3. LongMemEval (78 KU + 78 Control) ---
    lme_data = json.loads((args.cache_dir / "longmemeval_data.json").read_text(encoding="utf-8"))
    dim3 = int(lme_data["dim"])
    t_vecs = load_f32_matrix(args.cache_dir / "longmemeval_turns.f32", dim3)
    q_vecs3 = load_f32_matrix(args.cache_dir / "longmemeval_queries.f32", dim3)

    ku_bge_rr: list[dict[str, float]] = []
    ku_apf_rr: list[dict[str, float]] = []
    ctrl_bge_rr: list[dict[str, float]] = []
    ctrl_apf_rr: list[dict[str, float]] = []
    ctrl_bge_early: list[dict[str, float]] = []

    for qi, q in enumerate(lme_data["questions"]):
        qv = q_vecs3[qi]
        db, unsup_sup, _osup, _audit = build_longmemeval_graph(q, t_vecs)
        texts = {t["_uid"]: t["text"] for t in q["turns"]}
        raw_cos = {nid: dot(db.node_vecs[nid], qv) for nid in db.node_ids}
        bge_topm = sorted(db.node_ids, key=lambda x: (-raw_cos[x], x))[: args.top_m]

        kw_hits = db.keyword_seed_hits(extract_tokens(q["question"]), limit_per_kw=25)
        vec_norm = _normalize_vec_scores(raw_cos)
        mh = {nid: 0.85 * vec_norm[nid] + 0.15 * kw_hits.get(nid, 0.0) for nid in db.node_ids}
        top1 = max(db.node_ids, key=lambda x: (mh[x], raw_cos[x]))
        apf_topm = run_apf_conflict(db, raw_cos, mh, db.node_meta[top1][0], unsup_sup, top_k=args.top_m)

        union_ids = list(dict.fromkeys(bge_topm + apf_topm))
        sc_list = reranker.score_pairs([(q["question"], texts[nid]) for nid in union_ids], batch_size=64)
        sc_map = dict(zip(union_ids, sc_list))

        rk_bge = sorted(bge_topm, key=lambda x: (-sc_map[x], x))
        # APF + Cross-Encoder: preserve APF conflict mountain penalty on reranker logits (additive shift)
        rk_apf = sorted(
            apf_topm,
            key=lambda x: (-(sc_map[x] - (4.0 if x in unsup_sup and any(v in apf_topm for v, _ in unsup_sup[x]) else 0.0)), x),
        )

        if q["question_type"] == "knowledge-update":
            ku_bge_rr.append(eval_ku_metrics(rk_bge, q["old_session_id"], q["latest_session_id"]))
            ku_apf_rr.append(eval_ku_metrics(rk_apf, q["old_session_id"], q["latest_session_id"]))
        else:
            cm_b = eval_ctrl_metrics(rk_bge, q["answer_session_ids"])
            cm_a = eval_ctrl_metrics(rk_apf, q["answer_session_ids"])
            ctrl_bge_rr.append(cm_b)
            ctrl_apf_rr.append(cm_a)
            max_s = max(int(t["session_order"]) for t in q["turns"]) or 1
            so = {t["session_id"]: int(t["session_order"]) for t in q["turns"]}
            avg_pos = sum(so.get(s, 0) / float(max_s) for s in q["answer_session_ids"]) / len(q["answer_session_ids"])
            if avg_pos < 0.5:
                ctrl_bge_early.append(cm_b)

    lme_out = {
        "knowledge_update": {
            "bge_plus_reranker": avg_dict(ku_bge_rr),
            "apf_conflict_plus_reranker": avg_dict(ku_apf_rr),
        },
        "non_update_control": {
            "bge_plus_reranker": avg_dict(ctrl_bge_rr),
            "apf_conflict_plus_reranker": avg_dict(ctrl_apf_rr),
            "bge_plus_reranker_early_half": avg_dict(ctrl_bge_early),
        },
    }
    print(f"\n=== [Cross-Encoder: {RERANKER_NAME}] LongMemEval (78 KU + 78 Control) ===", flush=True)
    for k in ("bge_plus_reranker", "apf_conflict_plus_reranker"):
        ku = lme_out["knowledge_update"][k]
        ct = lme_out["non_update_control"][k]
        print(
            f"  {k:<28} | KU Lat@1={ku['latest@1']:.4f} Trap@1={ku['outdated_trap@1']:.4f} MRR={ku['latest_mrr@10']:.4f} "
            f"| Ctrl R@1={ct['recall@1']:.4f} R@5={ct['recall@5']:.4f} MRR={ct['mrr@10']:.4f}",
            flush=True,
        )

    # Free GPU reranker before latency benchmark
    del reranker
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    lat = benchmark_reranker_latency(args.model_dir, sample_lat_pairs)
    print(f"\n=== [Latency] {RERANKER_NAME} (Top-20 per query) ===", flush=True)
    print(json.dumps(lat, indent=2), flush=True)

    rep = {
        "version": "D-APF-Memory V2.1.0 · Cross-Encoder Reranker Benchmark",
        "reranker": RERANKER_NAME,
        "top_m": args.top_m,
        "elapsed_sec": round(time.perf_counter() - t_all, 2),
        "latency": lat,
        "locomo": loc_out,
        "musique": mus_out,
        "longmemeval": lme_out,
    }
    out_path = EXP_DIR / "sota_reranker_results.json"
    out_path.write_text(json.dumps(rep, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"\n[OK] Saved Cross-Encoder benchmark results to {out_path.name} in {rep['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
