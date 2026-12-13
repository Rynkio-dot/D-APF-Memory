"""TODO 1 & TODO 2: Public Benchmark Blind Test + Strict 4-Way Ablation (D-APF-Memory V0.1.0).

Benchmarks (frozen fixed-seed splits, zero test-set tuning, zero label leakage):
  1. LoCoMo (ACL 2024): 500 stratified questions across 10 multi-session dialogues
     (150 Multi-hop, 120 Temporal, 80 Open-domain, 150 Single-hop), evaluated in both
     Independent QA Mode and Sequential Stream Mode.
  2. MuSiQue-dev: 200 stratified multi-hop questions (100 2-hop, 60 3-hop, 40 4-hop),
     evaluated in both Official 20-Paragraph Distractor Mode and Pooled 3,265-Paragraph Corpus Mode.

4 Core Ablation Arms (+ 2 Diagnostic Controls) on identical BAAI/bge-small-en-v1.5 vectors & SQLite DB:
  - Baseline A: Pure Vector RAG (BGE cosine Top-K)
  - Baseline A+ (control): Vector + IDF-Keyword Hybrid RAG (no graph, no APF)
  - Baseline B: Static Graph Spreading Activation (same attraction, no repulsion/pass/warmth)
  - Ours (No Mountain Pass): Dynamic APF with bridge_relief=0.0
  - Ours (Full Dynamic APF): Dynamic APF + Mountain Pass (bridge_relief ON) + Constrained Multi-Ball
  - Ours (Full · Pure-Vec, control): Full APF with 0% lexical attraction weight
"""

from __future__ import annotations

import argparse
import array
import json
import math
import os
import tempfile
import random
import re
import sqlite3
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[1]
EXP_DIR = Path(__file__).resolve().parents[1] / "results"
DEFAULT_CACHE_DIR = Path(os.environ.get("APF_CACHE_DIR", str(Path(tempfile.gettempdir()) / "d-apf-memory-cache"))) / "precomputed"

TOKEN_RE = re.compile(r"[A-Za-z][A-Za-z0-9'-]{2,}")
STOPWORDS = frozenset(
    {
        "the", "and", "for", "that", "this", "with", "from", "have", "has", "had",
        "was", "were", "are", "but", "not", "you", "your", "his", "her", "she", "him",
        "they", "them", "their", "our", "out", "about", "what", "when", "where", "who",
        "why", "how", "which", "will", "would", "could", "should", "can", "did", "does",
        "doing", "done", "been", "being", "into", "over", "after", "before", "then",
        "than", "also", "just", "very", "really", "some", "more", "most", "much", "many",
        "like", "just", "know", "think", "going", "got", "get", "make", "made", "take",
        "took", "come", "came", "want", "good", "great", "nice", "well", "yeah", "yes",
        "hey", "lol", "haha", "wow", "thanks", "thank", "sure", "okay", "right", "there",
        "here", "all", "any", "one", "two", "still", "even", "back", "now", "day", "time",
        "people", "way", "see", "look", "feel", "because", "through", "during", "while",
        "since", "until", "between", "under", "again", "both", "each", "few", "other",
        "such", "only", "own", "same", "too", "its", "it's", "i'm", "don't", "didn't",
        "can't", "won't", "that's", "there's", "wasn't", "isn't", "aren't", "i've", "we're",
        "they're", "you're", "he's", "she's", "let's", "going", "thing", "things", "something",
    }
)


def extract_tokens(text: str) -> list[str]:
    toks = [m.group(0).lower() for m in TOKEN_RE.finditer(text)]
    return [t for t in toks if t not in STOPWORDS and len(t) >= 3]


def load_f32_matrix(path: Path, dim: int) -> list[list[float]]:
    raw = array.array("f")
    raw.frombytes(path.read_bytes())
    n = len(raw) // dim
    return [list(raw[i * dim : (i + 1) * dim]) for i in range(n)]


def dot(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


# ------------------------------------------------------------------ SQLite Graph Store


class BenchmarkGraphDB:
    """Strictly unsupervised, query-blind SQLite memory graph (shared across all 4 arms)."""

    def __init__(self) -> None:
        self.conn = sqlite3.connect(":memory:")
        self.conn.executescript(
            """
            CREATE TABLE nodes (
                node_id TEXT PRIMARY KEY,
                category TEXT NOT NULL,
                salience REAL NOT NULL,
                age_days REAL NOT NULL,
                superseded_by TEXT
            );
            CREATE TABLE node_keywords (
                keyword TEXT NOT NULL,
                node_id TEXT NOT NULL,
                PRIMARY KEY (keyword, node_id)
            ) WITHOUT ROWID;
            CREATE TABLE synapses (
                src TEXT NOT NULL,
                dst TEXT NOT NULL,
                weight REAL NOT NULL,
                age_days REAL NOT NULL,
                edge_type TEXT NOT NULL,
                PRIMARY KEY (src, dst)
            ) WITHOUT ROWID;
            CREATE INDEX idx_syn_src ON synapses(src, weight DESC);
            CREATE INDEX idx_nodes_cat ON nodes(category);
            """
        )
        self.node_ids: list[str] = []
        self.node_meta: dict[str, tuple[str, float, float, str | None]] = {}
        self.node_vecs: dict[str, list[float]] = {}
        self.node_kws: dict[str, set[str]] = {}
        self.idf: dict[str, float] = {}
        self.adj: dict[str, list[tuple[str, float]]] = {}
        self.stats: dict[str, Any] = {}

    def finalize_memory_index(self, half_life_days: float = 45.0, prune_floor: float = 0.15) -> None:
        """Read back effective adjacency from SQLite (single pass, shared by B / C / D)."""
        self.adj = {nid: [] for nid in self.node_ids}
        for src, dst, w, age in self.conn.execute("SELECT src, dst, weight, age_days FROM synapses"):
            eff = w * (0.5 ** (age / half_life_days)) if age > 0 else w
            if eff >= prune_floor:
                self.adj[src].append((dst, eff))
        for nid in self.adj:
            self.adj[nid].sort(key=lambda kv: (-kv[1], kv[0]))

    def keyword_seed_hits(self, q_tokens: list[str], limit_per_kw: int = 25) -> dict[str, float]:
        """SQLite inverted index lookup returning IDF-weighted keyword hits."""
        hits: dict[str, float] = defaultdict(float)
        total_idf = 0.0
        uniq = list(dict.fromkeys(q_tokens))
        for kw in uniq:
            w_idf = self.idf.get(kw, 0.0)
            if w_idf <= 0.0:
                continue
            total_idf += w_idf
            rows = self.conn.execute(
                "SELECT node_id FROM node_keywords WHERE keyword=? LIMIT ?",
                (kw, limit_per_kw),
            ).fetchall()
            for (nid,) in rows:
                hits[nid] += w_idf
        if total_idf > 0.0:
            for nid in list(hits.keys()):
                hits[nid] = min(1.0, hits[nid] / total_idf)
        return dict(hits)


def build_locomo_db(
    conv: dict[str, Any],
    vec_map: dict[str, list[float]],
    conv_idx: int,
) -> BenchmarkGraphDB:
    db = BenchmarkGraphDB()
    turns = conv["turns"]
    n_turns = len(turns)
    max_sess = max((t["session_order"] for t in turns), default=0)

    # 1. Compute unsupervised IDF across conversation turns
    doc_tokens: list[list[str]] = []
    df: Counter[str] = Counter()
    for t in turns:
        toks = list(dict.fromkeys(extract_tokens(t["raw_text"])))
        doc_tokens.append(toks)
        for tok in toks:
            df[tok] += 1

    idf = {tok: math.log((n_turns + 1.0) / (c + 1.0)) + 1.0 for tok, c in df.items()}
    db.idf = idf

    # 2. Populate nodes + top-12 IDF keywords
    inv_map: dict[str, list[str]] = defaultdict(list)
    node_sess: dict[str, int] = {}
    node_speaker: dict[str, str] = {}
    node_toksets: dict[str, set[str]] = {}

    for t, toks in zip(turns, doc_tokens):
        nid = t["node_id"]
        cat = t["session_id"]
        age_days = float((max_sess - t["session_order"]) * 3.0)
        sal = round(min(1.0, 0.35 + 0.65 * min(1.0, len(toks) / 22.0)), 3)
        top_kws = sorted(toks, key=lambda w: (-idf[w], w))[:12]
        db.node_ids.append(nid)
        db.node_vecs[nid] = vec_map[f"{conv_idx}::{nid}"]
        db.node_kws[nid] = set(top_kws)
        node_sess[nid] = t["session_order"]
        node_speaker[nid] = t["speaker"]
        node_toksets[nid] = set(toks)
        for kw in top_kws:
            inv_map[kw].append(nid)

    # 3. Unsupervised superseded-fact heuristic & cross-session semantic bridges
    superseded: dict[str, str] = {}
    edges: dict[tuple[str, str], tuple[float, float, str]] = {}

    def add_undirected(u: str, v: str, w: float, age: float, etype: str) -> None:
        if u == v:
            return
        for a, b in ((u, v), (v, u)):
            prev = edges.get((a, b))
            if prev is None or w > prev[0]:
                edges[(a, b)] = (w, age, etype)

    # 3a. Intra-session temporal/discourse adjacency
    by_sess: dict[int, list[str]] = defaultdict(list)
    for t in turns:
        by_sess[t["session_order"]].append(t["node_id"])
    for s_ord, nids in by_sess.items():
        age = float((max_sess - s_ord) * 3.0)
        for i in range(len(nids)):
            if i + 1 < len(nids):
                add_undirected(nids[i], nids[i + 1], 0.78, age * 0.25, "temporal_adj1")
            if i + 2 < len(nids):
                add_undirected(nids[i], nids[i + 2], 0.48, age * 0.25, "temporal_adj2")

    # 3b. Cross-session shared rare-keyword bridges
    for nid in db.node_ids:
        cand_scores: dict[str, float] = defaultdict(float)
        cand_counts: dict[str, int] = defaultdict(int)
        s_u = node_sess[nid]
        for kw in db.node_kws[nid]:
            posting = inv_map[kw]
            if len(posting) > 40:
                continue
            w_idf = idf[kw]
            for other in posting:
                if other != nid and node_sess[other] != s_u:
                    cand_scores[other] += w_idf
                    cand_counts[other] += 1
        top_lex = sorted(
            ((sc, other) for other, sc in cand_scores.items() if cand_counts[other] >= 2),
            reverse=True,
        )[:3]
        for sc, other in top_lex:
            w = min(0.88, 0.45 + 0.06 * sc)
            add_undirected(nid, other, round(w, 3), 0.0, "cross_lex")

    # 3c. Cross-session semantic bridges + unsupervised recency update detection
    n_nids = len(db.node_ids)
    vecs_list = [db.node_vecs[nid] for nid in db.node_ids]
    for i in range(n_nids):
        u = db.node_ids[i]
        vi = vecs_list[i]
        su = node_sess[u]
        spk_u = node_speaker[u]
        best_sem: list[tuple[float, str]] = []
        for j in range(n_nids):
            if i == j:
                continue
            v = db.node_ids[j]
            sv = node_sess[v]
            if sv == su:
                continue
            c = dot(vi, vecs_list[j])
            if c >= 0.72:
                best_sem.append((c, v))
                # Unsupervised potential knowledge update: same speaker, later session, high sim, distinct text
                if sv > su and node_speaker[v] == spk_u and c >= 0.84:
                    tu, tv = node_toksets[u], node_toksets[v]
                    union = len(tu | tv)
                    jacc = (len(tu & tv) / union) if union else 1.0
                    if 0.15 <= jacc <= 0.72:
                        superseded[u] = v
        best_sem.sort(reverse=True)
        for c, v in best_sem[:3]:
            add_undirected(u, v, round(min(0.95, c), 3), 0.0, "cross_sem")

    # 4. Write into SQLite
    for t, toks in zip(turns, doc_tokens):
        nid = t["node_id"]
        cat = t["session_id"]
        age_days = float((max_sess - t["session_order"]) * 3.0)
        sal = round(min(1.0, 0.35 + 0.65 * min(1.0, len(toks) / 22.0)), 3)
        sup = superseded.get(nid)
        db.node_meta[nid] = (cat, sal, age_days, sup)
        db.conn.execute("INSERT INTO nodes VALUES (?,?,?,?,?)", (nid, cat, sal, age_days, sup))
        for kw in db.node_kws[nid]:
            db.conn.execute("INSERT OR IGNORE INTO node_keywords VALUES (?,?)", (kw, nid))

    db.conn.executemany(
        "INSERT INTO synapses VALUES (?,?,?,?,?)",
        [(a, b, w, age, et) for (a, b), (w, age, et) in edges.items()],
    )
    db.conn.commit()
    db.finalize_memory_index(half_life_days=60.0, prune_floor=0.15)
    db.stats = {
        "nodes": len(db.node_ids),
        "directed_edges": len(edges),
        "superseded_flagged": len(superseded),
    }
    return db


def build_musique_db(
    nodes: list[dict[str, Any]],
    vec_map: dict[str, list[float]],
) -> BenchmarkGraphDB:
    """Unsupervised multi-hop Wikipedia graph: title-mention bridges + rare-IDF + semantic bridges."""
    db = BenchmarkGraphDB()
    n_nodes = len(nodes)

    doc_tokens: list[list[str]] = []
    df: Counter[str] = Counter()
    for nd in nodes:
        toks = list(dict.fromkeys(extract_tokens(nd["text"])))
        doc_tokens.append(toks)
        for tok in toks:
            df[tok] += 1
    idf = {tok: math.log((n_nodes + 1.0) / (c + 1.0)) + 1.0 for tok, c in df.items()}
    db.idf = idf

    inv_map: dict[str, list[str]] = defaultdict(list)
    title_by_id: dict[str, str] = {}
    text_lower_by_id: dict[str, str] = {}
    title_to_ids: dict[str, list[str]] = defaultdict(list)

    for nd, toks in zip(nodes, doc_tokens):
        nid = nd["node_id"]
        title = nd["title"]
        sal = round(min(1.0, 0.45 + 0.55 * min(1.0, len(toks) / 35.0)), 3)
        top_kws = sorted(toks, key=lambda w: (-idf[w], w))[:14]
        db.node_ids.append(nid)
        db.node_vecs[nid] = vec_map[nid]
        db.node_kws[nid] = set(top_kws)
        db.node_meta[nid] = (title, sal, 0.0, None)
        title_by_id[nid] = title
        text_lower_by_id[nid] = nd["paragraph_text"].lower()
        t_low = title.lower().strip()
        if len(t_low) >= 4:
            title_to_ids[t_low].append(nid)
        for kw in top_kws:
            inv_map[kw].append(nid)

    edges: dict[tuple[str, str], tuple[float, float, str]] = {}

    def add_undirected(u: str, v: str, w: float, etype: str) -> None:
        if u == v:
            return
        for a, b in ((u, v), (v, u)):
            prev = edges.get((a, b))
            if prev is None or w > prev[0]:
                edges[(a, b)] = (w, 0.0, etype)

    # 1. Title-mention bridge (unsupervised Wikipedia hyperlink proxy via inverted first-token filter)
    first_tok_titles: dict[str, list[tuple[str, list[str]]]] = defaultdict(list)
    for t_low, tids in title_to_ids.items():
        t_toks = extract_tokens(t_low)
        key_tok = max(t_toks, key=lambda w: idf.get(w, 0.0)) if t_toks else t_low.split()[0]
        first_tok_titles[key_tok].append((t_low, tids))

    for nd, toks in zip(nodes, doc_tokens):
        u = nd["node_id"]
        u_title_low = nd["title"].lower().strip()
        txt_low = text_lower_by_id[u]
        checked: set[str] = set()
        for tok in toks:
            for t_low, tids in first_tok_titles.get(tok, ()):
                if t_low == u_title_low or t_low in checked:
                    continue
                checked.add(t_low)
                if t_low in txt_low:
                    for v in tids:
                        add_undirected(u, v, 0.92, "title_bridge")

    # 2. Cross-title rare-IDF lexical bridges (top-3)
    for nid in db.node_ids:
        u_title = title_by_id[nid]
        cand_sc: dict[str, float] = defaultdict(float)
        cand_cnt: dict[str, int] = defaultdict(int)
        for kw in db.node_kws[nid]:
            posting = inv_map[kw]
            if len(posting) > 60:
                continue
            w_idf = idf[kw]
            for other in posting:
                if other != nid and title_by_id[other] != u_title:
                    cand_sc[other] += w_idf
                    cand_cnt[other] += 1
        top_lex = sorted(
            ((sc, other) for other, sc in cand_sc.items() if cand_cnt[other] >= 2),
            reverse=True,
        )[:3]
        for sc, other in top_lex:
            w = min(0.84, 0.42 + 0.05 * sc)
            add_undirected(nid, other, round(w, 3), "rare_lex")

    # 3. Cross-title semantic bridges (only top-2 if cos >= 0.78; for large pooled corpus check top lexical/title + sampled/all)
    # For N <= 3500, compute exact semantic bridges cleanly only if N <= 600; for pooled 3265, use fast candidate shortlist via keywords
    if n_nodes <= 600:
        for i in range(n_nodes):
            u = db.node_ids[i]
            vi = db.node_vecs[u]
            tu = title_by_id[u]
            best: list[tuple[float, str]] = []
            for j in range(n_nodes):
                if i == j:
                    continue
                v = db.node_ids[j]
                if title_by_id[v] == tu:
                    continue
                c = dot(vi, db.node_vecs[v])
                if c >= 0.76:
                    best.append((c, v))
            best.sort(reverse=True)
            for c, v in best[:2]:
                add_undirected(u, v, round(min(0.92, c), 3), "cross_sem")
    else:
        # Candidate-gated semantic bridge for 3,265 pooled nodes (zero O(N^2) blowup in pure Python)
        for nid in db.node_ids:
            u_title = title_by_id[nid]
            vi = db.node_vecs[nid]
            cands: set[str] = set()
            for kw in db.node_kws[nid]:
                posting = inv_map[kw]
                if len(posting) <= 80:
                    cands.update(posting)
            best = []
            for other in sorted(cands):
                if other == nid or title_by_id[other] == u_title:
                    continue
                c = dot(vi, db.node_vecs[other])
                if c >= 0.76:
                    best.append((c, other))
            best.sort(reverse=True)
            for c, v in best[:2]:
                add_undirected(nid, v, round(min(0.92, c), 3), "cross_sem")

    for nid in db.node_ids:
        cat, sal, age, sup = db.node_meta[nid]
        db.conn.execute("INSERT INTO nodes VALUES (?,?,?,?,?)", (nid, cat, sal, age, sup))
        for kw in db.node_kws[nid]:
            db.conn.execute("INSERT OR IGNORE INTO node_keywords VALUES (?,?)", (kw, nid))
    db.conn.executemany(
        "INSERT INTO synapses VALUES (?,?,?,?,?)",
        [(a, b, w, age, et) for (a, b), (w, age, et) in edges.items()],
    )
    db.conn.commit()
    db.finalize_memory_index(half_life_days=3650.0, prune_floor=0.15)
    db.stats = {
        "nodes": len(db.node_ids),
        "directed_edges": len(edges),
        "title_bridges": sum(1 for (_, _, et) in edges.values() if et == "title_bridge"),
    }
    return db


# ------------------------------------------------------------------ 4-Way Retrieval Algorithms (Frozen A Priori)


def _normalize_vec_scores(raw_scores: dict[str, float]) -> dict[str, float]:
    """Per-query monotonic normalization removing BGE cosine floor bias (~0.45)."""
    if not raw_scores:
        return {}
    vals = sorted(raw_scores.values())
    floor = vals[len(vals) // 4]  # 25th percentile floor
    vmax = vals[-1]
    denom = max(1e-4, vmax - floor)
    return {nid: max(0.0, min(1.0, (v - floor) / denom)) for nid, v in raw_scores.items()}


class RetrievalSuite:
    """Runs all 4 ablation arms + 2 diagnostic controls on the same DB & query."""

    def __init__(self, db: BenchmarkGraphDB) -> None:
        self.db = db
        # Frozen a priori APF hyperparameters (directly inherited from Toy MVP, ZERO test tuning)
        self.w_attr = 2.2
        self.w_syn = 1.35
        self.w_rep = 1.8
        self.lam_warm = 0.35
        self.cooldown_penalty = 0.85
        self.superseded_penalty = 1.20
        self.reset_state()

    def reset_state(self) -> None:
        self.state_no_pass: tuple[dict[str, float], set[str]] = ({}, set())
        self.state_full: tuple[dict[str, float], set[str]] = ({}, set())
        self.state_full_pure: tuple[dict[str, float], set[str]] = ({}, set())

    def _select_subgraph(
        self,
        raw_cos: dict[str, float],
        kw_hits: dict[str, float],
        prev_pot: dict[str, float],
        cand_ids: list[str],
        max_sub: int = 240,
    ) -> set[str]:
        if len(cand_ids) <= max_sub:
            return set(cand_ids)
        # 3-way local drop: top-40 dense anchors U top-30 SQLite inverted keyword hits U warm pool
        seeds: set[str] = set()
        top_vec = sorted(cand_ids, key=lambda nid: -raw_cos[nid])[:40]
        seeds.update(top_vec)
        top_kw = sorted(kw_hits.keys(), key=lambda nid: -kw_hits[nid])[:30]
        seeds.update(nid for nid in top_kw if nid in raw_cos)
        if prev_pot:
            warm_top = sorted(prev_pot.items(), key=lambda kv: kv[1])[:12]
            seeds.update(nid for nid, u in warm_top if u < -0.2 and nid in raw_cos)

        sub = set(seeds)
        frontier = sorted(seeds, key=lambda nid: (-raw_cos[nid], nid))
        for hop_cap in (8, 4):
            nxt: list[str] = []
            for u in frontier:
                for nb, _w in self.db.adj.get(u, ())[:hop_cap]:
                    if nb in raw_cos and nb not in sub:
                        sub.add(nb)
                        nxt.append(nb)
                        if len(sub) >= max_sub:
                            return sub
            frontier = nxt
        return sub

    def _run_apf_variant(
        self,
        sub: set[str],
        base_match: dict[str, float],
        query_cat: str,
        prev_pot: dict[str, float],
        last_recalled: set[str],
        *,
        use_mountain_pass: bool,
        use_stream_state: bool,
        top_k: int = 10,
        max_steps: int = 5,
    ) -> tuple[list[str], dict[str, float], set[str]]:
        # Step 2: Dynamic Potential Field U(v, t)
        # Fan-out-normalized synapse pull (prevents hub drowning at scale)
        potentials: dict[str, float] = {}
        syn_pulls: dict[str, float] = {}

        # First pass: 1-hop synapse pull from matched neighbors
        for nid in sub:
            pull = 0.0
            nbs = self.db.adj.get(nid, ())
            for nb, w in nbs:
                if nb not in base_match:
                    continue
                deg_nb = max(1, len(self.db.adj.get(nb, ())))
                norm_w = w / math.sqrt(deg_nb)
                nb_warm = max(0.0, -prev_pot.get(nb, 0.0)) if use_stream_state else 0.0
                # Threshold prevents low-level background noise from accumulating
                nb_sig = max(0.0, base_match[nb] - 0.15) + 0.20 * nb_warm
                pull += norm_w * nb_sig
            syn_pulls[nid] = pull

        # Second pass: 2-hop relay signal (crucial for 3-hop/4-hop multi-hop chains)
        syn_pulls_2: dict[str, float] = {}
        for nid in sub:
            p2 = syn_pulls[nid]
            for nb, w in self.db.adj.get(nid, ()):
                if nb in syn_pulls:
                    deg_nb = max(1, len(self.db.adj.get(nb, ())))
                    p2 += 0.45 * (w / math.sqrt(deg_nb)) * syn_pulls[nb]
            syn_pulls_2[nid] = p2

        for nid in sub:
            cat, sal, _age, sup = self.db.node_meta[nid]
            m = base_match[nid]
            attr = self.w_attr * m * (0.75 + 0.25 * sal)

            sp = syn_pulls_2[nid]
            syn = self.w_syn * min(1.8, sp * 1.4)

            # Mountain Pass (surgical ablation toggle!)
            bridge_relief = min(0.85, sp * 1.35) if use_mountain_pass else 0.0
            mismatch = max(0.0, 1.0 - m) * (0.55 if cat != query_cat else 0.15)
            rep = self.w_rep * mismatch * (1.0 - bridge_relief)

            # Conflict (superseded) & stream cooldown repulsion
            if sup is not None and sup in sub:
                rep += self.superseded_penalty
            if use_stream_state and nid in last_recalled:
                rep += self.cooldown_penalty

            prev_u = prev_pot.get(nid, 0.0) if use_stream_state else 0.0
            warm = (
                0.0
                if (sup is not None or (use_stream_state and nid in last_recalled))
                else self.lam_warm * max(-2.5, min(2.5, prev_u))
            )
            potentials[nid] = -attr - syn + rep + warm

        # Step 3: Constrained Multi-Ball APF Gradient Descent
        # Release points strictly constrained to top anchors + warm pool + 1-hop neighbors (Toy MVP finding #2)
        anchors = sorted(sub, key=lambda nid: -base_match[nid])[:5]
        release_points: list[str] = list(anchors)
        rp_set = set(release_points)
        if use_stream_state and prev_pot:
            for nid, _u in sorted(prev_pot.items(), key=lambda kv: kv[1])[:2]:
                if nid in potentials and nid not in rp_set:
                    release_points.append(nid)
                    rp_set.add(nid)
        # Add top-1 strongest 1-hop neighbor of top-2 anchors so multi-hop balls can explore across bridges
        for anc in anchors[:2]:
            for nb, _w in self.db.adj.get(anc, ())[:2]:
                if nb in potentials and nb not in rp_set:
                    release_points.append(nb)
                    rp_set.add(nb)

        valley_votes: dict[str, float] = defaultdict(float)
        for start in release_points:
            cur = start
            visited = {cur}
            path = [cur]
            for _ in range(max_steps):
                nbs = [
                    (nb, w)
                    for nb, w in self.db.adj.get(cur, ())
                    if nb in potentials and nb not in visited
                ]
                if not nbs:
                    break
                best_nb = min(nbs, key=lambda pair: potentials[pair[0]] - 0.15 * pair[1])[0]
                if potentials[best_nb] < potentials[cur] - 1e-4:
                    cur = best_nb
                    visited.add(cur)
                    path.append(cur)
                else:
                    break
            last_idx = len(path) - 1
            for idx, nid in enumerate(path):
                bonus = 1.0 if idx == last_idx else 0.35
                valley_votes[nid] += bonus * max(0.05, -potentials[nid] + 0.5)

        ranked = sorted(
            sub,
            key=lambda nid: (potentials[nid] - 0.16 * valley_votes.get(nid, 0.0), -base_match[nid], nid),
        )
        new_warm = dict(sorted(potentials.items(), key=lambda kv: kv[1])[:96])
        return ranked[:top_k], new_warm, set(ranked[:3])

    def evaluate_query(
        self,
        q_text: str,
        q_vec: list[float],
        cand_ids: list[str] | None = None,
        *,
        use_stream_state: bool = False,
        top_k: int = 10,
    ) -> dict[str, list[str]]:
        pool = cand_ids if cand_ids is not None else self.db.node_ids
        raw_cos = {nid: dot(self.db.node_vecs[nid], q_vec) for nid in pool}
        q_tokens = extract_tokens(q_text)
        kw_hits_all = self.db.keyword_seed_hits(q_tokens, limit_per_kw=30)
        kw_hits = {nid: sc for nid, sc in kw_hits_all.items() if nid in raw_cos}

        # --- Arm 1: Baseline A (Pure Vector RAG) ---
        ranked_a = sorted(pool, key=lambda nid: (-raw_cos[nid], nid))[:top_k]

        # Normalized query-relative vector score (preserves exact rank of Baseline A)
        vec_norm = _normalize_vec_scores(raw_cos)
        match_hybrid = {nid: 0.85 * vec_norm[nid] + 0.15 * kw_hits.get(nid, 0.0) for nid in pool}

        # --- Diagnostic Control A+: Vector + Keyword Hybrid RAG (no graph, no APF) ---
        ranked_a_plus = sorted(pool, key=lambda nid: (-match_hybrid[nid], -raw_cos[nid], nid))[:top_k]

        # --- Arm 2: Baseline B (Static Graph Spreading Activation, 2-hop positive diffusion) ---
        act = dict(match_hybrid)
        pool_set = set(pool)
        for _hop in range(2):
            nxt = dict(act)
            for u, val in act.items():
                if val <= 0.15:
                    continue
                nbs = self.db.adj.get(u, ())
                if not nbs:
                    continue
                inv_deg = 1.0 / math.sqrt(len(nbs))
                for nb, w in nbs:
                    if nb in pool_set:
                        nxt[nb] = nxt.get(nb, 0.0) + 0.45 * val * w * inv_deg
            act = nxt
        ranked_b = sorted(pool, key=lambda nid: (-act[nid], -raw_cos[nid], nid))[:top_k]

        # Unsupervised active category inferred from top-1 anchor (zero query-label cheating!)
        top1_anchor = ranked_a_plus[0]
        query_cat = self.db.node_meta[top1_anchor][0]

        # --- Arm 3: Ours (No Mountain Pass) ---
        prev_c, rec_c = self.state_no_pass if use_stream_state else ({}, set())
        sub_c = self._select_subgraph(raw_cos, kw_hits, prev_c, pool)
        bm_c = {nid: match_hybrid[nid] for nid in sub_c}
        ranked_c, new_warm_c, new_rec_c = self._run_apf_variant(
            sub_c, bm_c, query_cat, prev_c, rec_c,
            use_mountain_pass=False, use_stream_state=use_stream_state, top_k=top_k,
        )
        if use_stream_state:
            self.state_no_pass = (new_warm_c, new_rec_c)

        # --- Arm 4: Ours (Full Dynamic APF + Mountain Pass) ---
        prev_d, rec_d = self.state_full if use_stream_state else ({}, set())
        sub_d = self._select_subgraph(raw_cos, kw_hits, prev_d, pool)
        bm_d = {nid: match_hybrid[nid] for nid in sub_d}
        ranked_d, new_warm_d, new_rec_d = self._run_apf_variant(
            sub_d, bm_d, query_cat, prev_d, rec_d,
            use_mountain_pass=True, use_stream_state=use_stream_state, top_k=top_k,
        )
        if use_stream_state:
            self.state_full = (new_warm_d, new_rec_d)

        # --- Diagnostic Control D_pure: Full APF with 0% lexical attraction ---
        top1_pure = ranked_a[0]
        qcat_pure = self.db.node_meta[top1_pure][0]
        prev_p, rec_p = self.state_full_pure if use_stream_state else ({}, set())
        sub_p = self._select_subgraph(raw_cos, {}, prev_p, pool)
        bm_p = {nid: vec_norm[nid] for nid in sub_p}
        ranked_d_pure, new_warm_p, new_rec_p = self._run_apf_variant(
            sub_p, bm_p, qcat_pure, prev_p, rec_p,
            use_mountain_pass=True, use_stream_state=use_stream_state, top_k=top_k,
        )
        if use_stream_state:
            self.state_full_pure = (new_warm_p, new_rec_p)

        return {
            "baseline_a": ranked_a,
            "baseline_a_plus": ranked_a_plus,
            "baseline_b": ranked_b,
            "apf_no_pass": ranked_c,
            "apf_full": ranked_d,
            "apf_full_pure_vec": ranked_d_pure,
        }


# ------------------------------------------------------------------ Metrics & Paired Bootstrap


def compute_query_metrics(ranked: list[str], gold: list[str], ks: tuple[int, ...] = (3, 5, 10)) -> dict[str, float]:
    gold_set = set(gold)
    m: dict[str, float] = {}
    for k in ks:
        top = ranked[:k]
        hits = sum(1 for x in top if x in gold_set)
        m[f"recall@{k}"] = hits / len(gold_set)
        m[f"full_ev@{k}"] = 1.0 if hits == len(gold_set) else 0.0
    # MRR@10
    mrr = 0.0
    for idx, x in enumerate(ranked[:10], start=1):
        if x in gold_set:
            mrr = 1.0 / idx
            break
    m["mrr@10"] = mrr
    # NDCG@10
    dcg = sum(1.0 / math.log2(idx + 1) for idx, x in enumerate(ranked[:10], start=1) if x in gold_set)
    idcg = sum(1.0 / math.log2(idx + 1) for idx in range(1, min(10, len(gold_set)) + 1))
    m["ndcg@10"] = (dcg / idcg) if idcg > 0 else 0.0
    return m


def aggregate_metrics(per_q: list[dict[str, float]]) -> dict[str, float]:
    if not per_q:
        return {}
    keys = per_q[0].keys()
    return {k: round(sum(r[k] for r in per_q) / len(per_q), 4) for k in keys}


def paired_bootstrap_test(
    vals_ours: list[float],
    vals_base: list[float],
    n_resamples: int = 2000,
    seed: int = 20261213,
) -> dict[str, float]:
    n = len(vals_ours)
    diffs = [a - b for a, b in zip(vals_ours, vals_base)]
    obs = sum(diffs) / n
    rng = random.Random(seed)
    boot = []
    ge_zero = 0
    le_zero = 0
    for _ in range(n_resamples):
        s = sum(diffs[rng.randrange(n)] for _ in range(n)) / n
        boot.append(s)
        if s >= 0.0:
            ge_zero += 1
        if s <= 0.0:
            le_zero += 1
    boot.sort()
    p_two = min(1.0, 2.0 * min(ge_zero, le_zero) / n_resamples)
    return {
        "delta": round(obs, 4),
        "ci95_low": round(boot[int(0.025 * n_resamples)], 4),
        "ci95_high": round(boot[int(0.975 * n_resamples)], 4),
        "p_value": round(p_two, 4),
    }


ARMS = (
    "baseline_a",
    "baseline_a_plus",
    "baseline_b",
    "apf_no_pass",
    "apf_full",
    "apf_full_pure_vec",
)


def run_locomo_eval(cache_dir: Path) -> dict[str, Any]:
    data = json.loads((cache_dir / "locomo_data.json").read_text(encoding="utf-8"))
    dim = int(data["dim"])
    node_vecs_mat = load_f32_matrix(cache_dir / "locomo_nodes.f32", dim)
    q_vecs_mat = load_f32_matrix(cache_dir / "locomo_queries.f32", dim)
    vec_map = dict(zip(data["node_keys"], node_vecs_mat))
    q_vec_map = dict(zip(data["query_keys"], q_vecs_mat))

    # Build 10 conversation SQLite DBs once
    dbs: dict[int, BenchmarkGraphDB] = {}
    graph_stats: list[dict[str, Any]] = []
    t0 = time.perf_counter()
    for conv in data["conversations"]:
        cid = conv["conv_idx"]
        db = build_locomo_db(conv, vec_map, cid)
        dbs[cid] = db
        graph_stats.append({"sample_id": conv["sample_id"], **db.stats})
    build_s = time.perf_counter() - t0
    print(f"[INFO] Built 10 LoCoMo SQLite graphs in {build_s:.2f}s (total superseded flagged={sum(s['superseded_flagged'] for s in graph_stats)})")

    out: dict[str, Any] = {"graph_stats": graph_stats, "modes": {}}
    cat_names = {1: "multi_hop", 2: "temporal", 3: "open_domain", 4: "single_hop"}

    for mode_name, stream_flag in (("independent", False), ("stream", True)):
        per_arm_all: dict[str, list[dict[str, float]]] = {a: [] for a in ARMS}
        per_arm_cat: dict[str, dict[str, list[dict[str, float]]]] = {
            a: {cn: [] for cn in cat_names.values()} for a in ARMS
        }
        per_arm_multi_ev: dict[str, list[dict[str, float]]] = {a: [] for a in ARMS}
        per_arm_cross_sess: dict[str, list[dict[str, float]]] = {a: [] for a in ARMS}

        suites = {cid: RetrievalSuite(db) for cid, db in dbs.items()}
        for q in data["questions"]:
            cid = q["conv_idx"]
            suite = suites[cid]
            if not stream_flag:
                suite.reset_state()
            res = suite.evaluate_query(q["question"], q_vec_map[q["qid"]], use_stream_state=stream_flag, top_k=10)
            gold = q["evidence"]
            cn = cat_names[q["category"]]
            # Check if evidence spans multiple sessions (true cross-session multi-hop!)
            gold_sessions = {dbs[cid].node_meta[g][0] for g in gold if g in dbs[cid].node_meta}
            is_cross_sess = len(gold_sessions) >= 2
            is_multi_ev = len(gold) >= 2

            for arm in ARMS:
                qm = compute_query_metrics(res[arm], gold, ks=(3, 5, 10))
                per_arm_all[arm].append(qm)
                per_arm_cat[arm][cn].append(qm)
                if is_multi_ev:
                    per_arm_multi_ev[arm].append(qm)
                if is_cross_sess:
                    per_arm_cross_sess[arm].append(qm)

        # Significance tests on Recall@5 and MRR@10
        sig: dict[str, Any] = {}
        for ref in ("baseline_a", "baseline_a_plus", "baseline_b", "apf_no_pass"):
            sig[f"apf_full_vs_{ref}"] = {
                "recall@5": paired_bootstrap_test(
                    [r["recall@5"] for r in per_arm_all["apf_full"]],
                    [r["recall@5"] for r in per_arm_all[ref]],
                ),
                "mrr@10": paired_bootstrap_test(
                    [r["mrr@10"] for r in per_arm_all["apf_full"]],
                    [r["mrr@10"] for r in per_arm_all[ref]],
                ),
                "multi_ev_full_ev@5": paired_bootstrap_test(
                    [r["full_ev@5"] for r in per_arm_multi_ev["apf_full"]],
                    [r["full_ev@5"] for r in per_arm_multi_ev[ref]],
                ),
            }

        out["modes"][mode_name] = {
            "n_questions": len(data["questions"]),
            "n_multi_evidence": len(per_arm_multi_ev["apf_full"]),
            "n_cross_session_evidence": len(per_arm_cross_sess["apf_full"]),
            "overall": {a: aggregate_metrics(per_arm_all[a]) for a in ARMS},
            "by_category": {
                cn: {a: aggregate_metrics(per_arm_cat[a][cn]) for a in ARMS}
                for cn in cat_names.values()
            },
            "multi_evidence_subset": {a: aggregate_metrics(per_arm_multi_ev[a]) for a in ARMS},
            "cross_session_subset": {a: aggregate_metrics(per_arm_cross_sess[a]) for a in ARMS},
            "significance": sig,
        }
        print(f"\n=== LoCoMo ({mode_name}, N={len(data['questions'])}, multi_ev={len(per_arm_multi_ev['apf_full'])}, cross_sess={len(per_arm_cross_sess['apf_full'])}) ===")
        for a in ARMS:
            ov = out["modes"][mode_name]["overall"][a]
            cs = out["modes"][mode_name]["cross_session_subset"][a]
            print(
                f"  {a:<18} | R@3={ov['recall@3']:.4f} R@5={ov['recall@5']:.4f} R@10={ov['recall@10']:.4f} "
                f"MRR@10={ov['mrr@10']:.4f} | CrossSess FullEv@5={cs['full_ev@5']:.4f} R@5={cs['recall@5']:.4f}"
            )
    return out


def run_musique_eval(cache_dir: Path) -> dict[str, Any]:
    data = json.loads((cache_dir / "musique_data.json").read_text(encoding="utf-8"))
    dim = int(data["dim"])
    node_vecs_mat = load_f32_matrix(cache_dir / "musique_nodes.f32", dim)
    q_vecs_mat = load_f32_matrix(cache_dir / "musique_queries.f32", dim)
    vec_map = dict(zip(data["node_keys"], node_vecs_mat))
    q_vec_map = dict(zip(data["query_keys"], q_vecs_mat))
    node_by_id = {n["node_id"]: n for n in data["nodes"]}

    t0 = time.perf_counter()
    pooled_db = build_musique_db(data["nodes"], vec_map)
    print(f"\n[INFO] Built MuSiQue Pooled SQLite graph in {time.perf_counter() - t0:.2f}s: {pooled_db.stats}")

    out: dict[str, Any] = {"pooled_graph_stats": pooled_db.stats, "settings": {}}

    # Setting 1: Official 20-Paragraph Distractor Setting (graph built per question from its 20 paragraphs only)
    # Setting 2: Pooled 3,265-Paragraph Hard Corpus Setting
    for setting_name in ("official_20para", "pooled_3265"):
        per_arm_all: dict[str, list[dict[str, float]]] = {a: [] for a in ARMS}
        per_arm_hop: dict[str, dict[str, list[dict[str, float]]]] = {
            a: {"2hop": [], "3hop": [], "4hop": []} for a in ARMS
        }
        pooled_suite = RetrievalSuite(pooled_db) if setting_name == "pooled_3265" else None

        for q in data["questions"]:
            gold = q["gold_ids"]
            ht = q["hop_type"]
            if setting_name == "official_20para":
                local_nodes = [node_by_id[pid] for pid in q["candidate_ids"]]
                local_db = build_musique_db(local_nodes, vec_map)
                suite = RetrievalSuite(local_db)
                res = suite.evaluate_query(q["question"], q_vec_map[q["qid"]], use_stream_state=False, top_k=10)
            else:
                assert pooled_suite is not None
                pooled_suite.reset_state()
                res = pooled_suite.evaluate_query(q["question"], q_vec_map[q["qid"]], use_stream_state=False, top_k=10)

            for arm in ARMS:
                qm = compute_query_metrics(res[arm], gold, ks=(3, 5, 10))
                per_arm_all[arm].append(qm)
                per_arm_hop[arm][ht].append(qm)

        sig: dict[str, Any] = {}
        for ref in ("baseline_a", "baseline_a_plus", "baseline_b", "apf_no_pass"):
            sig[f"apf_full_vs_{ref}"] = {
                "recall@5": paired_bootstrap_test(
                    [r["recall@5"] for r in per_arm_all["apf_full"]],
                    [r["recall@5"] for r in per_arm_all[ref]],
                ),
                "full_ev@5": paired_bootstrap_test(
                    [r["full_ev@5"] for r in per_arm_all["apf_full"]],
                    [r["full_ev@5"] for r in per_arm_all[ref]],
                ),
                "mrr@10": paired_bootstrap_test(
                    [r["mrr@10"] for r in per_arm_all["apf_full"]],
                    [r["mrr@10"] for r in per_arm_all[ref]],
                ),
            }

        out["settings"][setting_name] = {
            "n_questions": len(data["questions"]),
            "overall": {a: aggregate_metrics(per_arm_all[a]) for a in ARMS},
            "by_hop": {
                ht: {a: aggregate_metrics(per_arm_hop[a][ht]) for a in ARMS}
                for ht in ("2hop", "3hop", "4hop")
            },
            "significance": sig,
        }
        print(f"\n=== MuSiQue ({setting_name}, N={len(data['questions'])}) ===")
        for a in ARMS:
            ov = out["settings"][setting_name]["overall"][a]
            print(
                f"  {a:<18} | R@3={ov['recall@3']:.4f} R@5={ov['recall@5']:.4f} R@10={ov['recall@10']:.4f} "
                f"FullEv@5={ov['full_ev@5']:.4f} FullEv@10={ov['full_ev@10']:.4f} MRR@10={ov['mrr@10']:.4f}"
            )
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    args = parser.parse_args()

    t0 = time.perf_counter()
    locomo_res = run_locomo_eval(args.cache_dir)
    musique_res = run_musique_eval(args.cache_dir)

    report = {
        "version": "D-APF-Memory V0.1.0",
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "locomo": locomo_res,
        "musique": musique_res,
    }
    out_path = EXP_DIR / "ablation_v010_results.json"
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"\n[OK] Saved full ablation results to {out_path.name} in {report['elapsed_sec']}s")


if __name__ == "__main__":
    main()
