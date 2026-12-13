"""V2.1.0 SOTA Baseline Reproduction (Local Zero-LLM-API Budget):
  1. HippoRAG-v1-style (Entity/Concept-Seeded Bipartite PPR)
  2. HippoRAG-2-style (Joint Passage + Concept Bipartite PPR, damping=0.50, 15 power iters)
  3. Mem0-style Write-Time Destructive Overwrite/Prune + BGE Vector RAG (Unsupervised & Oracle)

Runs on the EXACT SAME 856 frozen blind questions & BAAI/bge-small-en-v1.5 vectors as D-APF-Memory:
  - LoCoMo Independent (N=500)
  - MuSiQue Official 20-Para (N=200) & Pooled 3,265 (N=200)
  - LongMemEval Knowledge-Update (N=78) & Non-Update Control (N=78)
"""

from __future__ import annotations

import argparse
import json
import math
import re
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from run_public_ablation import (
    DEFAULT_CACHE_DIR,
    EXP_DIR,
    BenchmarkGraphDB,
    aggregate_metrics,
    build_locomo_db,
    build_musique_db,
    compute_query_metrics,
    dot,
    extract_tokens,
    load_f32_matrix,
    paired_bootstrap_test,
    _normalize_vec_scores,
)
from run_public_ablation_v020 import clear_naive_superseded
from run_longmemeval_conflict import avg_dict, build_longmemeval_graph, eval_ctrl_metrics, eval_ku_metrics


PROPER_RE = re.compile(r"\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+){0,3}\b")


def extract_concepts(text: str, idf: dict[str, float], fallback_kws: set[str]) -> list[str]:
    """Unsupervised entity/concept extraction (proper noun phrases + top rare IDF terms)."""
    concepts: list[str] = []
    seen: set[str] = set()
    for m in PROPER_RE.finditer(text):
        ph = m.group(0).strip().lower()
        if len(ph) >= 3 and ph not in seen:
            seen.add(ph)
            concepts.append(f"ent::{ph}")
    # Also include top-8 highest-IDF content words as concept nodes
    top_terms = sorted(fallback_kws, key=lambda w: (-idf.get(w, 0.0), w))[:8]
    for w in top_terms:
        key = f"kw::{w}"
        if key not in seen:
            seen.add(key)
            concepts.append(key)
    return concepts


class HippoRAGPPR:
    """Faithful local reproduction of HippoRAG / HippoRAG-2 Bipartite Concept-Passage PPR."""

    def __init__(self, db: BenchmarkGraphDB, node_texts: dict[str, str]) -> None:
        self.db = db
        self.passage_ids = list(db.node_ids)
        self.passage_set = set(self.passage_ids)

        # Build bipartite Passage <-> Concept graph + Passage <-> Passage synonymy/bridge edges
        adj: dict[str, dict[str, float]] = defaultdict(dict)
        concept_df: Counter[str] = Counter()
        self.passage_concepts: dict[str, list[str]] = {}

        for pid in self.passage_ids:
            cs = extract_concepts(node_texts.get(pid, ""), db.idf, db.node_kws.get(pid, set()))
            self.passage_concepts[pid] = cs
            for c in cs:
                concept_df[c] += 1

        # Add bipartite edges (inverse-DF weighted so hub concepts don't drown specificity)
        n_p = max(1, len(self.passage_ids))
        self.concept_specificity: dict[str, float] = {}
        for c, df in concept_df.items():
            # Skip ultra-common concepts appearing in >35% of passages
            if df > max(8, int(0.35 * n_p)):
                continue
            spec = 1.0 / float(df)
            self.concept_specificity[c] = spec

        for pid in self.passage_ids:
            for c in self.passage_concepts[pid]:
                if c not in self.concept_specificity:
                    continue
                adj[pid][c] = 1.0
                adj[c][pid] = 1.0
            # Include corpus passage-passage synonymy/bridge edges (same budget as APF)
            for nb, w in db.adj.get(pid, ()):
                if nb in self.passage_set:
                    adj[pid][nb] = max(adj[pid].get(nb, 0.0), w)

        # Precompute column-stochastic transition weights out_norm[u] = [(v, prob), ...]
        self.all_nodes = list(adj.keys())
        self.trans: dict[str, list[tuple[str, float]]] = {}
        for u, nbs in adj.items():
            tot = sum(nbs.values())
            if tot > 0.0:
                self.trans[u] = [(v, w / tot) for v, w in nbs.items()]
            else:
                self.trans[u] = []

    def query_ppr(
        self,
        q_text: str,
        raw_cos: dict[str, float],
        *,
        mode: str = "hipporag2",
        alpha: float = 0.50,
        iters: int = 15,
        top_k: int = 20,
    ) -> list[str]:
        """Run Personalized PageRank to convergence.

        - mode='hipporag1': reset mass concentrated on query-matched entity/concept nodes
          weighted by specificity (1/df), plus tiny fallback passage prior if zero concepts match.
        - mode='hipporag2': joint reset mass on BOTH query-matched concepts (weighted by 1/df)
          AND top-20 dense passage anchors (HippoRAG 2 joint passage-entity PPR).
        """
        reset: dict[str, float] = defaultdict(float)

        # 1. Concept seed reset (specificity-weighted)
        q_toks = set(extract_tokens(q_text))
        q_concepts = extract_concepts(q_text, self.db.idf, q_toks)
        c_total = 0.0
        for c in q_concepts:
            spec = self.concept_specificity.get(c)
            if spec is not None:
                # Boost proper-noun entity matches 2x over plain keywords
                w = spec * (2.0 if c.startswith("ent::") else 1.0)
                reset[c] += w
                c_total += w

        if c_total > 0.0:
            for c in list(reset.keys()):
                reset[c] /= c_total

        # 2. Passage dense anchor reset
        vec_norm = _normalize_vec_scores(raw_cos)
        top_p = sorted(self.passage_ids, key=lambda x: (-raw_cos[x], x))[:20]
        p_weights = {pid: (vec_norm[pid] ** 2) for pid in top_p if vec_norm[pid] > 0.0}
        p_total = sum(p_weights.values())

        if mode == "hipporag1":
            if c_total == 0.0 and p_total > 0.0:
                for pid, pw in p_weights.items():
                    reset[pid] += pw / p_total
            elif p_total > 0.0:
                # 85% concept seeds + 15% top passage anchor tie-break
                for k in list(reset.keys()):
                    reset[k] *= 0.85
                for pid, pw in p_weights.items():
                    reset[pid] += 0.15 * (pw / p_total)
        else:
            # HippoRAG 2: 50% concept seeds + 50% dense passage seeds
            if c_total > 0.0 and p_total > 0.0:
                for k in list(reset.keys()):
                    reset[k] *= 0.50
                for pid, pw in p_weights.items():
                    reset[pid] += 0.50 * (pw / p_total)
            elif p_total > 0.0:
                for pid, pw in p_weights.items():
                    reset[pid] += pw / p_total

        # Power iteration PPR: r = alpha * reset + (1 - alpha) * P^T r
        r: dict[str, float] = dict(reset)
        for _ in range(iters):
            nxt: dict[str, float] = {k: alpha * v for k, v in reset.items()}
            one_m = 1.0 - alpha
            for u, mass in r.items():
                if mass < 1e-9:
                    continue
                for v, prob in self.trans.get(u, ()):
                    nxt[v] = nxt.get(v, 0.0) + one_m * mass * prob
            r = nxt

        ranked = sorted(self.passage_ids, key=lambda pid: (-r.get(pid, 0.0), -raw_cos[pid], pid))
        return ranked[:top_k]


def eval_locomo_hipporag(cache_dir: Path) -> dict[str, Any]:
    data = json.loads((cache_dir / "locomo_data.json").read_text(encoding="utf-8"))
    dim = int(data["dim"])
    vec_map = dict(zip(data["node_keys"], load_f32_matrix(cache_dir / "locomo_nodes.f32", dim)))
    q_vec_map = dict(zip(data["query_keys"], load_f32_matrix(cache_dir / "locomo_queries.f32", dim)))

    engines: dict[int, tuple[BenchmarkGraphDB, HippoRAGPPR]] = {}
    for conv in data["conversations"]:
        cid = conv["conv_idx"]
        db = build_locomo_db(conv, vec_map, cid)
        clear_naive_superseded(db)
        texts = {t["node_id"]: t["text"] for t in conv["turns"]}
        engines[cid] = (db, HippoRAGPPR(db, texts))

    arms = ("hipporag1_ppr", "hipporag2_ppr")
    per_all: dict[str, list[dict[str, float]]] = {a: [] for a in arms}
    per_cs: dict[str, list[dict[str, float]]] = {a: [] for a in arms}
    times_ms: list[float] = []

    for q in data["questions"]:
        cid = q["conv_idx"]
        db, hr = engines[cid]
        qv = q_vec_map[q["qid"]]
        raw_cos = {nid: dot(db.node_vecs[nid], qv) for nid in db.node_ids}
        gold = q["evidence"]
        is_cs = len({db.node_meta[g][0] for g in gold if g in db.node_meta}) >= 2

        r1 = hr.query_ppr(q["question"], raw_cos, mode="hipporag1", top_k=10)
        t0 = time.perf_counter()
        r2 = hr.query_ppr(q["question"], raw_cos, mode="hipporag2", top_k=10)
        times_ms.append((time.perf_counter() - t0) * 1000.0)

        for arm, rk in (("hipporag1_ppr", r1), ("hipporag2_ppr", r2)):
            qm = compute_query_metrics(rk, gold, ks=(3, 5, 10))
            per_all[arm].append(qm)
            if is_cs:
                per_cs[arm].append(qm)

    out = {
        "overall": {a: aggregate_metrics(per_all[a]) for a in arms},
        "cross_session": {a: aggregate_metrics(per_cs[a]) for a in arms},
        "hipporag2_mean_ms": round(sum(times_ms) / len(times_ms), 2),
    }
    print(f"\n=== [HippoRAG-PPR] LoCoMo (N=500, HippoRAG2 mean={out['hipporag2_mean_ms']}ms/q) ===")
    for a in arms:
        ov, cs = out["overall"][a], out["cross_session"][a]
        print(f"  {a:<16} | R@3={ov['recall@3']:.4f} R@5={ov['recall@5']:.4f} R@10={ov['recall@10']:.4f} MRR@10={ov['mrr@10']:.4f} | CS FullEv@5={cs['full_ev@5']:.4f} R@5={cs['recall@5']:.4f}")
    return out


def eval_musique_hipporag(cache_dir: Path) -> dict[str, Any]:
    data = json.loads((cache_dir / "musique_data.json").read_text(encoding="utf-8"))
    dim = int(data["dim"])
    vec_map = dict(zip(data["node_keys"], load_f32_matrix(cache_dir / "musique_nodes.f32", dim)))
    q_vec_map = dict(zip(data["query_keys"], load_f32_matrix(cache_dir / "musique_queries.f32", dim)))
    node_by_id = {n["node_id"]: n for n in data["nodes"]}
    all_texts = {n["node_id"]: n["text"] for n in data["nodes"]}

    pooled_db = build_musique_db(data["nodes"], vec_map)
    pooled_hr = HippoRAGPPR(pooled_db, all_texts)

    out: dict[str, Any] = {}
    arms = ("hipporag1_ppr", "hipporag2_ppr")
    for setting in ("official_20para", "pooled_3265"):
        per_all: dict[str, list[dict[str, float]]] = {a: [] for a in arms}
        times_ms: list[float] = []
        for q in data["questions"]:
            qv = q_vec_map[q["qid"]]
            gold = q["gold_ids"]
            if setting == "official_20para":
                lnodes = [node_by_id[pid] for pid in q["candidate_ids"]]
                ldb = build_musique_db(lnodes, vec_map)
                lhr = HippoRAGPPR(ldb, {n["node_id"]: n["text"] for n in lnodes})
                rc = {nid: dot(ldb.node_vecs[nid], qv) for nid in ldb.node_ids}
                r1 = lhr.query_ppr(q["question"], rc, mode="hipporag1", top_k=10)
                t0 = time.perf_counter()
                r2 = lhr.query_ppr(q["question"], rc, mode="hipporag2", top_k=10)
                times_ms.append((time.perf_counter() - t0) * 1000.0)
            else:
                rc = {nid: dot(pooled_db.node_vecs[nid], qv) for nid in pooled_db.node_ids}
                r1 = pooled_hr.query_ppr(q["question"], rc, mode="hipporag1", top_k=10)
                t0 = time.perf_counter()
                r2 = pooled_hr.query_ppr(q["question"], rc, mode="hipporag2", top_k=10)
                times_ms.append((time.perf_counter() - t0) * 1000.0)
            for arm, rk in (("hipporag1_ppr", r1), ("hipporag2_ppr", r2)):
                per_all[arm].append(compute_query_metrics(rk, gold, ks=(3, 5, 10)))

        out[setting] = {
            "overall": {a: aggregate_metrics(per_all[a]) for a in arms},
            "hipporag2_mean_ms": round(sum(times_ms) / len(times_ms), 2),
        }
        print(f"\n=== [HippoRAG-PPR] MuSiQue ({setting}, N=200, HippoRAG2 mean={out[setting]['hipporag2_mean_ms']}ms/q) ===")
        for a in arms:
            ov = out[setting]["overall"][a]
            print(f"  {a:<16} | R@3={ov['recall@3']:.4f} R@5={ov['recall@5']:.4f} R@10={ov['recall@10']:.4f} FullEv@5={ov['full_ev@5']:.4f} FullEv@10={ov['full_ev@10']:.4f} MRR@10={ov['mrr@10']:.4f}")
    return out


def eval_longmemeval_hipporag_and_mem0(cache_dir: Path) -> dict[str, Any]:
    data = json.loads((cache_dir / "longmemeval_data.json").read_text(encoding="utf-8"))
    dim = int(data["dim"])
    turn_vecs = load_f32_matrix(cache_dir / "longmemeval_turns.f32", dim)
    q_vecs = load_f32_matrix(cache_dir / "longmemeval_queries.f32", dim)

    arms = ("hipporag2_ppr", "mem0_unsup_prune", "mem0_oracle_prune")
    ku_rows: dict[str, list[dict[str, float]]] = {a: [] for a in arms}
    ctrl_rows: dict[str, list[dict[str, float]]] = {a: [] for a in arms}
    ctrl_early: dict[str, list[dict[str, float]]] = {a: [] for a in arms}
    ctrl_late: dict[str, list[dict[str, float]]] = {a: [] for a in arms}

    for q_idx, q in enumerate(data["questions"]):
        qv = q_vecs[q_idx]
        db, unsup_sup, oracle_sup, _audit = build_longmemeval_graph(q, turn_vecs)
        texts = {t["_uid"]: t["text"] for t in q["turns"]}
        hr = HippoRAGPPR(db, texts)
        raw_cos = {nid: dot(db.node_vecs[nid], qv) for nid in db.node_ids}

        # 1. HippoRAG-2 PPR
        rk_hr2 = hr.query_ppr(q["question"], raw_cos, mode="hipporag2", top_k=30)

        # 2. Mem0-style Write-Time Destructive Overwrite/Prune (Unsupervised detector)
        # Permanently deletes all turns flagged as superseded at write time, then runs pure BGE RAG
        kept_unsup = [nid for nid in db.node_ids if nid not in unsup_sup]
        rk_mem0_u = sorted(kept_unsup, key=lambda x: (-raw_cos[x], x))[:30]

        # 3. Mem0-style Write-Time Destructive Overwrite (Oracle LLM upper bound)
        kept_oracle = [nid for nid in db.node_ids if nid not in oracle_sup]
        rk_mem0_o = sorted(kept_oracle, key=lambda x: (-raw_cos[x], x))[:30]

        arm_res = {
            "hipporag2_ppr": rk_hr2,
            "mem0_unsup_prune": rk_mem0_u,
            "mem0_oracle_prune": rk_mem0_o,
        }

        if q["question_type"] == "knowledge-update":
            for a in arms:
                ku_rows[a].append(eval_ku_metrics(arm_res[a], q["old_session_id"], q["latest_session_id"]))
        else:
            max_s = max(int(t["session_order"]) for t in q["turns"]) or 1
            so = {t["session_id"]: int(t["session_order"]) for t in q["turns"]}
            avg_pos = sum(so.get(s, 0) / float(max_s) for s in q["answer_session_ids"]) / len(q["answer_session_ids"])
            for a in arms:
                cm = eval_ctrl_metrics(arm_res[a], q["answer_session_ids"])
                ctrl_rows[a].append(cm)
                if avg_pos < 0.5:
                    ctrl_early[a].append(cm)
                else:
                    ctrl_late[a].append(cm)

    out = {
        "knowledge_update": {a: avg_dict(ku_rows[a]) for a in arms},
        "non_update_control": {a: avg_dict(ctrl_rows[a]) for a in arms},
        "ctrl_early_half": {a: avg_dict(ctrl_early[a]) for a in arms},
        "ctrl_late_half": {a: avg_dict(ctrl_late[a]) for a in arms},
    }
    print("\n=== [HippoRAG-2 & Mem0-Style Write-Prune] LongMemEval (78 KU + 78 Control) ===")
    for a in arms:
        ku, ct, er = out["knowledge_update"][a], out["non_update_control"][a], out["ctrl_early_half"][a]
        print(
            f"  {a:<18} | KU Lat@1={ku['latest@1']:.4f} Trap@1={ku['outdated_trap@1']:.4f} MRR={ku['latest_mrr@10']:.4f} "
            f"| Ctrl R@1={ct['recall@1']:.4f} R@5={ct['recall@5']:.4f} MRR={ct['mrr@10']:.4f} | Early R@1={er['recall@1']:.4f}"
        )
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    args = parser.parse_args()

    t0 = time.perf_counter()
    loc = eval_locomo_hipporag(args.cache_dir)
    mus = eval_musique_hipporag(args.cache_dir)
    lme = eval_longmemeval_hipporag_and_mem0(args.cache_dir)

    rep = {
        "version": "D-APF-Memory V2.1.0 · HippoRAG-PPR & Mem0-Style Baselines",
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "locomo": loc,
        "musique": mus,
        "longmemeval": lme,
    }
    out_path = EXP_DIR / "sota_hipporag_mem0_results.json"
    out_path.write_text(json.dumps(rep, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"\n[OK] Saved HippoRAG/Mem0 baseline results to {out_path.name} in {rep['elapsed_sec']}s")


if __name__ == "__main__":
    main()
