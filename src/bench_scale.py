"""TODO 3: 10k - 100k Node Disk-Backed SQLite WAL CPU Latency Benchmark for D-APF-Memory V0.1.0.

Tests end-to-end single-turn CPU latency across 10k / 25k / 50k / 100k nodes
(avg degree ~10, up to ~1M directed synapse rows, Zipf keywords, 64-d vectors)
using real disk-backed SQLite WAL (no :memory: shortcut) and pure Python stdlib.
"""

from __future__ import annotations

import argparse
import array
import json
import math
import os
import tempfile
import random
import sqlite3
import struct
import time
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[1]
EXP_DIR = Path(__file__).resolve().parents[1] / "results"
DEFAULT_DB_DIR = Path(os.environ.get("APF_CACHE_DIR", str(Path(tempfile.gettempdir()) / "d-apf-memory-cache"))) / "scale_db"

SEED = 20261213
VEC_DIM = 64
NUM_CATS = 50
NUM_TYPES = 4
VOCAB_SIZE = 20000


def _quant_mood_bucket(v: float, a: float) -> int:
    bv = max(0, min(7, int((v + 1.0) * 4.0)))
    ba = max(0, min(7, int((a + 1.0) * 4.0)))
    return bv * 8 + ba


def _make_unit_vec(rng: random.Random, center: list[float], noise: float = 0.35) -> bytes:
    vec = [c + rng.gauss(0.0, noise) for c in center]
    norm = math.sqrt(sum(x * x for x in vec)) or 1.0
    arr = array.array("f", (x / norm for x in vec))
    return arr.tobytes()


def _dot_bytes(a_bytes: bytes, q_vec: list[float]) -> float:
    arr = array.array("f")
    arr.frombytes(a_bytes)
    s = 0.0
    for x, y in zip(arr, q_vec):
        s += x * y
    return s


def build_scale_db(db_path: Path, n_nodes: int, avg_degree: int = 10) -> dict[str, Any]:
    if db_path.exists():
        db_path.unlink()
    for suffix in ("-wal", "-shm"):
        p = Path(str(db_path) + suffix)
        if p.exists():
            p.unlink()

    t0 = time.perf_counter()
    rng = random.Random(SEED + n_nodes)
    conn = sqlite3.connect(str(db_path))
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA synchronous=NORMAL;")
    conn.execute("PRAGMA temp_store=MEMORY;")
    conn.execute("PRAGMA cache_size=-65536;")  # 64 MB page cache

    conn.executescript(
        """
        CREATE TABLE nodes (
            node_id INTEGER PRIMARY KEY,
            category INTEGER NOT NULL,
            node_type INTEGER NOT NULL,
            salience REAL NOT NULL,
            age_days REAL NOT NULL,
            mood_v REAL NOT NULL,
            mood_a REAL NOT NULL,
            mood_bucket INTEGER NOT NULL,
            superseded_by INTEGER,
            vec BLOB NOT NULL
        );
        CREATE TABLE node_keywords (
            keyword INTEGER NOT NULL,
            node_id INTEGER NOT NULL,
            PRIMARY KEY (keyword, node_id)
        ) WITHOUT ROWID;
        CREATE TABLE keyword_df (
            keyword INTEGER PRIMARY KEY,
            df INTEGER NOT NULL
        );
        CREATE TABLE synapses (
            src INTEGER NOT NULL,
            dst INTEGER NOT NULL,
            weight REAL NOT NULL,
            age_days REAL NOT NULL,
            PRIMARY KEY (src, dst)
        ) WITHOUT ROWID;
        """
    )

    # Category prototype vectors for realistic semantic clustering
    cat_centers: list[list[float]] = []
    for _ in range(NUM_CATS):
        c = [rng.gauss(0.0, 1.0) for _ in range(VEC_DIM)]
        norm = math.sqrt(sum(x * x for x in c)) or 1.0
        cat_centers.append([x / norm for x in c])

    # Zipf CDF table for keywords (alpha ~ 1.05)
    weights = [1.0 / ((i + 1) ** 1.05) for i in range(VOCAB_SIZE)]
    total_w = sum(weights)
    cdf: list[float] = []
    acc = 0.0
    for w in weights:
        acc += w / total_w
        cdf.append(acc)

    import bisect

    def sample_kw(cat: int) -> int:
        # 50% category-affiliated terms, 50% global Zipf terms
        if rng.random() < 0.5:
            base = (cat * (VOCAB_SIZE // NUM_CATS)) % VOCAB_SIZE
            span = max(20, VOCAB_SIZE // NUM_CATS)
            return base + int((rng.random() ** 2.2) * span) % span
        u = rng.random()
        return bisect.bisect_left(cdf, u) % VOCAB_SIZE

    node_rows: list[tuple[Any, ...]] = []
    kw_rows: list[tuple[int, int]] = []
    kw_df: dict[int, int] = {}
    cat_members: list[list[int]] = [[] for _ in range(NUM_CATS)]

    for nid in range(n_nodes):
        cat = nid % NUM_CATS
        cat_members[cat].append(nid)
        ntype = rng.randrange(NUM_TYPES)
        sal = round(0.35 + 0.65 * rng.random(), 3)
        age = round(rng.expovariate(1.0 / 18.0), 2)
        mv = round(rng.uniform(-1.0, 1.0), 3)
        ma = round(rng.uniform(-1.0, 1.0), 3)
        mb = _quant_mood_bucket(mv, ma)
        sup = (nid + 1) if (rng.random() < 0.04 and nid + 1 < n_nodes) else None
        vec = _make_unit_vec(rng, cat_centers[cat], noise=0.45)
        node_rows.append((nid, cat, ntype, sal, age, mv, ma, mb, sup, vec))

        kws: set[int] = set()
        target_k = rng.randint(5, 9)
        while len(kws) < target_k:
            kws.add(sample_kw(cat))
        for kw in kws:
            kw_rows.append((kw, nid))
            kw_df[kw] = kw_df.get(kw, 0) + 1

        if len(node_rows) >= 10000:
            conn.executemany("INSERT INTO nodes VALUES (?,?,?,?,?,?,?,?,?,?)", node_rows)
            conn.executemany("INSERT OR IGNORE INTO node_keywords VALUES (?,?)", kw_rows)
            node_rows.clear()
            kw_rows.clear()

    if node_rows:
        conn.executemany("INSERT INTO nodes VALUES (?,?,?,?,?,?,?,?,?,?)", node_rows)
        conn.executemany("INSERT OR IGNORE INTO node_keywords VALUES (?,?)", kw_rows)
    conn.executemany("INSERT INTO keyword_df VALUES (?,?)", kw_df.items())

    # Power-law / small-world synapses: ~avg_degree/2 undirected edges per node -> ~avg_degree directed rows
    # 70% intra-category, 30% cross-category bridges (including hub nodes)
    syn_batch: list[tuple[int, int, float, float]] = []
    undirected_per_node = max(2, avg_degree // 2)
    hub_pool = [rng.randrange(n_nodes) for _ in range(max(50, n_nodes // 200))]
    edge_count = 0

    for u in range(n_nodes):
        cat = u % NUM_CATS
        members = cat_members[cat]
        seen: set[int] = {u}
        for _ in range(undirected_per_node):
            r = rng.random()
            if r < 0.65:
                v = members[rng.randrange(len(members))]
            elif r < 0.85:
                v = rng.randrange(n_nodes)
            else:
                v = hub_pool[rng.randrange(len(hub_pool))]
            if v in seen:
                continue
            seen.add(v)
            w = round(0.35 + 0.60 * rng.random(), 3)
            age = round(rng.uniform(0.0, 28.0), 2)
            syn_batch.append((u, v, w, age))
            syn_batch.append((v, u, w, age))
            edge_count += 2
        if len(syn_batch) >= 50000:
            conn.executemany("INSERT OR IGNORE INTO synapses VALUES (?,?,?,?)", syn_batch)
            syn_batch.clear()

    if syn_batch:
        conn.executemany("INSERT OR IGNORE INTO synapses VALUES (?,?,?,?)", syn_batch)

    # Covering indexes for sub-millisecond seed & bounded neighbor expansion
    conn.executescript(
        """
        CREATE INDEX idx_nodes_cat_mood ON nodes(category, mood_bucket, salience DESC);
        CREATE INDEX idx_nodes_mood ON nodes(mood_bucket, salience DESC);
        CREATE INDEX idx_syn_src_w ON synapses(src, weight DESC, dst, age_days);
        ANALYZE;
        """
    )
    conn.commit()
    actual_syn = conn.execute("SELECT COUNT(*) FROM synapses").fetchone()[0]
    conn.close()

    build_s = time.perf_counter() - t0
    db_size_mb = db_path.stat().st_size / (1024 * 1024)
    return {
        "n_nodes": n_nodes,
        "directed_synapses": int(actual_syn),
        "db_size_mb": round(db_size_mb, 2),
        "build_sec": round(build_s, 2),
        "cat_centers": cat_centers,
    }


class ScaledDynamicAPF:
    """Production-oriented disk-backed SQLite WAL + bounded local-subgraph APF engine."""

    def __init__(
        self,
        db_path: Path,
        *,
        algo: str = "v010",
        max_seeds: int = 72,
        max_subgraph: int = 320,
        fanout_hop1: int = 8,
        fanout_hop2: int = 4,
        half_life_days: float = 21.0,
        prune_floor: float = 0.15,
    ) -> None:
        self.conn = sqlite3.connect(str(db_path))
        self.conn.execute("PRAGMA journal_mode=WAL;")
        self.conn.execute("PRAGMA synchronous=NORMAL;")
        self.conn.execute("PRAGMA cache_size=-65536;")
        self.conn.execute("PRAGMA mmap_size=268435456;")
        self.algo = algo
        self.max_seeds = max_seeds
        self.max_subgraph = max_subgraph
        self.fanout_hop1 = fanout_hop1
        self.fanout_hop2 = fanout_hop2
        self.half_life_days = half_life_days
        self.prune_floor = prune_floor

        # Fixed frozen APF parameters
        if algo in ("v020", "v111"):
            self.w_attr = 2.40
            self.w_syn = 1.15
            self.w_rep = 0.85
            self.anchor_gate = 0.55
            self.cooldown_penalty = 0.70
            self.superseded_penalty = 1.65 if algo == "v111" else 1.50
        else:
            self.w_attr = 2.2
            self.w_syn = 1.35
            self.w_rep = 1.8
            self.anchor_gate = 0.0
            self.cooldown_penalty = 1.6
            self.superseded_penalty = 2.4
        self.lam_warm = 0.35

        self.prev_potential: dict[int, float] = {}
        self.last_recalled: set[int] = set()
        self.prev_q_vec: list[float] | None = None

    def close(self) -> None:
        self.conn.close()

    def _batch_top_neighbors(self, frontier: list[int], per_node_cap: int) -> dict[int, list[tuple[int, float]]]:
        """Single-query (chunked) batched neighbor expansion with per-node fanout cap."""
        if not frontier:
            return {}
        out: dict[int, list[tuple[int, float]]] = {}
        # Use SQLite window function or ordered scan via covering index idx_syn_src_w
        # Note: per-node LIMIT via prepared single-key lookups on covering index is often faster
        # than sorting a large IN-set in SQLite; we test direct indexed cursor reuse here.
        cur = self.conn.cursor()
        hl = self.half_life_days
        pf = self.prune_floor
        # Fetch slight headroom (per_node_cap + 2) in case a few edges decay below prune_floor
        lim = per_node_cap + 2
        for u in frontier:
            rows = cur.execute(
                "SELECT dst, weight, age_days FROM synapses WHERE src=? ORDER BY weight DESC LIMIT ?",
                (u, lim),
            ).fetchall()
            nbs: list[tuple[int, float]] = []
            for dst, w, age in rows:
                eff = w * (0.5 ** (age / hl))
                if eff >= pf:
                    nbs.append((dst, eff))
                    if len(nbs) >= per_node_cap:
                        break
            if nbs:
                out[u] = nbs
        return out

    def query(
        self,
        keywords: list[int],
        category: int,
        node_type: int,
        mood: tuple[float, float],
        q_vec: list[float],
        top_k: int = 5,
        max_steps: int = 5,
        writeback: bool = True,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        cur = self.conn.cursor()

        # --- Stage 1: Bounded 3-way Seed Selection (SQLite inverted + mood/cat + warm pool) ---
        seed_kw_hits: dict[int, int] = {}
        if keywords:
            # Order query keywords by rarest DF first so rare anchors dominate the seed cap
            ph = ",".join("?" for _ in keywords)
            df_rows = cur.execute(
                f"SELECT keyword, df FROM keyword_df WHERE keyword IN ({ph}) ORDER BY df ASC",
                keywords,
            ).fetchall()
            per_kw_lim = max(12, self.max_seeds // max(1, len(df_rows)))
            for kw, _df in df_rows:
                for (nid,) in cur.execute(
                    "SELECT node_id FROM node_keywords WHERE keyword=? LIMIT ?",
                    (kw, per_kw_lim),
                ).fetchall():
                    seed_kw_hits[nid] = seed_kw_hits.get(nid, 0) + 1

        seeds: list[int] = [
            nid for nid, _ in sorted(seed_kw_hits.items(), key=lambda kv: (-kv[1], kv[0]))[: self.max_seeds // 2]
        ]
        seed_set: set[int] = set(seeds)

        # Category + mood bucket indexed coarse lookup (zero full-table scan!)
        mb = _quant_mood_bucket(mood[0], mood[1])
        for (nid,) in cur.execute(
            "SELECT node_id FROM nodes WHERE category=? AND mood_bucket=? ORDER BY salience DESC LIMIT 16",
            (category, mb),
        ).fetchall():
            if nid not in seed_set and len(seeds) < self.max_seeds:
                seed_set.add(nid)
                seeds.append(nid)
        for (nid,) in cur.execute(
            "SELECT node_id FROM nodes WHERE mood_bucket=? ORDER BY salience DESC LIMIT 12",
            (mb,),
        ).fetchall():
            if nid not in seed_set and len(seeds) < self.max_seeds:
                seed_set.add(nid)
                seeds.append(nid)

        # Warm pool seeds (in-memory O(W log W), W <= 320)
        if self.prev_potential:
            warm_top = sorted(self.prev_potential.items(), key=lambda kv: kv[1])[:12]
            for nid, u in warm_top:
                if u < -0.2 and nid not in seed_set and len(seeds) < self.max_seeds:
                    seed_set.add(nid)
                    seeds.append(nid)

        t1 = time.perf_counter()

        # --- Stage 2: Bounded 1-2 Hop Subgraph Expansion + Batched Node Load ---
        sub_set: set[int] = set(seeds)
        adj: dict[int, list[tuple[int, float]]] = {}

        # Hop 1
        hop1_map = self._batch_top_neighbors(seeds, self.fanout_hop1)
        hop1_new: list[int] = []
        for u, nbs in hop1_map.items():
            adj[u] = nbs
            for nb, _w in nbs:
                if nb not in sub_set and len(sub_set) < self.max_subgraph:
                    sub_set.add(nb)
                    hop1_new.append(nb)

        # Hop 2 (only if subgraph budget remains)
        if hop1_new and len(sub_set) < self.max_subgraph:
            # Prioritize top-48 hop1 frontier nodes for hop2 expansion
            hop2_map = self._batch_top_neighbors(hop1_new[:48], self.fanout_hop2)
            for u, nbs in hop2_map.items():
                adj[u] = nbs
                for nb, _w in nbs:
                    if nb not in sub_set and len(sub_set) < self.max_subgraph:
                        sub_set.add(nb)

        # Symmetrize induced adjacency within sub_set in memory (no extra SQL needed!)
        ind_adj: dict[int, dict[int, float]] = {nid: {} for nid in sub_set}
        for u, nbs in adj.items():
            if u not in sub_set:
                continue
            for v, w in nbs:
                if v in sub_set:
                    if w > ind_adj[u].get(v, 0.0):
                        ind_adj[u][v] = w
                    if w > ind_adj[v].get(u, 0.0):
                        ind_adj[v][u] = w

        sub_list = list(sub_set)
        node_info: dict[int, tuple[int, int, float, float, float, int | None, bytes]] = {}
        # Fetch all subgraph nodes in a single SQLite IN-query
        if sub_list:
            ph = ",".join("?" for _ in sub_list)
            for row in cur.execute(
                f"SELECT node_id, category, node_type, salience, mood_v, mood_a, superseded_by, vec "
                f"FROM nodes WHERE node_id IN ({ph})",
                sub_list,
            ).fetchall():
                node_info[row[0]] = (row[1], row[2], row[3], row[4], row[5], row[6], row[7])

        t2 = time.perf_counter()

        # --- Stage 3: In-Memory Dynamic Potential Field U(v, t) ---
        base_match: dict[int, float] = {}
        n_qkw = max(1, len(keywords))
        mv_q, ma_q = mood
        inv_2sig2 = 1.0 / (2.0 * 0.75 * 0.75)

        for nid in sub_list:
            info = node_info.get(nid)
            if info is None:
                continue
            cat, ntype, sal, mv, ma, sup, vec_blob = info
            cos_sim = max(0.0, _dot_bytes(vec_blob, q_vec))
            kw_score = min(1.0, seed_kw_hits.get(nid, 0) / n_qkw)
            cat_score = 1.0 if cat == category else 0.0
            type_score = 1.0 if ntype == node_type else 0.0
            d2 = (mv - mv_q) ** 2 + (ma - ma_q) ** 2
            mood_score = math.exp(-d2 * inv_2sig2)
            base_match[nid] = 0.50 * cos_sim + 0.25 * kw_score + 0.10 * cat_score + 0.05 * type_score + 0.10 * mood_score

        potentials: dict[int, float] = {}
        if self.algo in ("v020", "v111"):
            cont_gate = 0.0
            if self.prev_q_vec is not None:
                q_sim = sum(a * b for a, b in zip(q_vec, self.prev_q_vec))
                cont_gate = max(0.0, min(1.0, (q_sim - 0.55) / 0.45))
            lam_eff = self.lam_warm * cont_gate
            gate = self.anchor_gate
            inv_span = 1.0 / max(1e-4, 1.0 - gate)
            log_deg = {nid: math.log2(2.0 + len(ind_adj[nid])) for nid in base_match}
            is_v111 = self.algo == "v111"
            if is_v111:
                top_m = sorted(base_match.values(), reverse=True)
                top_margin = (top_m[0] - top_m[1]) if len(top_m) >= 2 else 0.0
                amb_gate = 1.0 - 0.45 * max(0.0, min(1.0, (top_margin - 0.02) / 0.06))
                attr_map = {nid: self.w_attr * m * (0.85 + 0.15 * node_info[nid][2]) for nid, m in base_match.items()}
                top1_id = max(base_match.keys(), key=lambda x: attr_map[x])
                top1_attr = attr_map[top1_id]
            else:
                amb_gate = 1.0
                attr_map = {}
                top1_id = -1
                top1_attr = 0.0
            pull1: dict[int, float] = {}
            pass_pull1: dict[int, float] = {}
            for nid in base_match:
                bp1 = 0.0
                bpp1 = 0.0
                ld = log_deg[nid]
                for nb, w in ind_adj[nid].items():
                    m_nb = base_match.get(nb, 0.0)
                    if m_nb <= gate:
                        continue
                    cand = (w * (m_nb - gate) * inv_span) / ld
                    if cand > bp1:
                        bp1 = cand
                    if is_v111 and w >= 0.65 and cand > bpp1:
                        bpp1 = cand
                pull1[nid] = bp1
                if is_v111:
                    pass_pull1[nid] = bpp1
            pull2: dict[int, float] = {}
            pass_pull2: dict[int, float] = {}
            for nid in base_match:
                bp2 = pull1[nid]
                bpp2 = pass_pull1.get(nid, 0.0)
                ld = log_deg[nid]
                for nb, w in ind_adj[nid].items():
                    p1_nb = pull1.get(nb, 0.0)
                    if p1_nb <= 0.0:
                        continue
                    cand = 0.70 * (w * p1_nb) / ld
                    if cand > bp2:
                        bp2 = cand
                    if is_v111 and w >= 0.65:
                        cp = 0.70 * (w * pass_pull1.get(nb, 0.0)) / ld
                        if cp > bpp2:
                            bpp2 = cp
                pull2[nid] = bp2
                if is_v111:
                    pass_pull2[nid] = bpp2
            for nid, m in base_match.items():
                cat, _ntype, sal, _mv, _ma, sup, _vec = node_info[nid]
                attr = attr_map[nid] if is_v111 else self.w_attr * m * (0.85 + 0.15 * sal)
                sp = pull2[nid]
                raw_syn = self.w_syn * min(1.0, sp * 2.2)
                if is_v111 and nid != top1_id and m < 0.65 and raw_syn > 0.0:
                    syn = max(0.0, min(raw_syn, max(attr, top1_attr - 0.15) - attr))
                else:
                    syn = raw_syn
                bridge_relief = min(0.92, (pass_pull2[nid] if is_v111 else sp) * 2.6 * amb_gate)
                mismatch = max(0.0, 1.0 - m) * (0.65 if cat != category else 0.10)
                rep = self.w_rep * mismatch * (1.0 - bridge_relief)
                if sup is not None and (not is_v111 or sup in base_match):
                    rep += self.superseded_penalty
                if cont_gate > 0.0 and nid in self.last_recalled:
                    rep += self.cooldown_penalty * cont_gate
                prev_u = self.prev_potential.get(nid, 0.0) if lam_eff > 0.0 else 0.0
                warm = (
                    0.0
                    if (sup is not None or (cont_gate > 0.0 and nid in self.last_recalled))
                    else lam_eff * max(-2.5, min(2.5, prev_u))
                )
                potentials[nid] = -attr - syn + rep + warm
        else:
            for nid, m in base_match.items():
                cat, _ntype, sal, _mv, _ma, sup, _vec = node_info[nid]
                attr = self.w_attr * m * (0.65 + 0.35 * sal)

                syn_pull = 0.0
                nbs = ind_adj[nid]
                for nb, w in nbs.items():
                    nb_m = base_match.get(nb, 0.0)
                    nb_warm = max(0.0, -self.prev_potential.get(nb, 0.0))
                    syn_pull += w * (nb_m + 0.25 * nb_warm)
                syn = self.w_syn * min(1.8, syn_pull)

                # Mountain Pass relief
                bridge_relief = min(0.85, syn_pull * 0.9)
                mismatch = max(0.0, 1.0 - m) * (0.55 if cat != category else 0.15)
                rep = self.w_rep * mismatch * (1.0 - bridge_relief)
                if sup is not None:
                    rep += self.superseded_penalty
                if nid in self.last_recalled:
                    rep += self.cooldown_penalty

                prev_u = self.prev_potential.get(nid, 0.0)
                warm = 0.0 if (sup is not None or nid in self.last_recalled) else self.lam_warm * max(-2.5, min(2.5, prev_u))
                potentials[nid] = -attr - syn + rep + warm

        t3 = time.perf_counter()

        # --- Stage 4: Constrained Multi-Ball APF Gradient Descent (Pure In-Memory) ---
        # Release points constrained to top anchors + warm pool + 1-hop neighbors (Toy MVP finding #2)
        anchor_seeds = sorted(base_match.keys(), key=lambda x: -base_match[x])[:4]
        release_points: list[int] = list(anchor_seeds)
        rp_set = set(release_points)
        for nid in sorted(self.prev_potential.keys(), key=lambda x: self.prev_potential[x])[:2]:
            if nid in potentials and nid not in rp_set:
                release_points.append(nid)
                rp_set.add(nid)

        valley_votes: dict[int, float] = {}
        for start in release_points:
            cur_n = start
            visited = {cur_n}
            path = [cur_n]
            for _ in range(max_steps):
                nbs = ind_adj.get(cur_n)
                if not nbs:
                    break
                best_nb = -1
                best_score = potentials[cur_n] - 1e-4
                for nb, w in nbs.items():
                    if nb in visited:
                        continue
                    sc = potentials[nb] - 0.15 * w
                    if sc < best_score:
                        best_score = sc
                        best_nb = nb
                if best_nb != -1 and potentials[best_nb] < potentials[cur_n] - 1e-4:
                    cur_n = best_nb
                    visited.add(cur_n)
                    path.append(cur_n)
                else:
                    break
            last_idx = len(path) - 1
            for idx, nid in enumerate(path):
                bonus = 1.0 if idx == last_idx else 0.35
                valley_votes[nid] = valley_votes.get(nid, 0.0) + bonus * max(0.05, -potentials[nid] + 0.5)

        ranked = sorted(
            potentials.keys(),
            key=lambda nid: (potentials[nid] - 0.18 * valley_votes.get(nid, 0.0), nid),
        )
        recalled = ranked[:top_k]

        t4 = time.perf_counter()

        # --- Stage 5: Real SQLite WAL Synapse Reinforcement Writeback ---
        if writeback and len(recalled) >= 2:
            pairs = []
            for i in range(len(recalled)):
                for j in range(i + 1, len(recalled)):
                    a, b = recalled[i], recalled[j]
                    if b in ind_adj.get(a, {}):
                        pairs.append((0.03, a, b))
                        pairs.append((0.03, b, a))
            if pairs:
                cur.executemany(
                    "UPDATE synapses SET weight = MIN(1.0, weight + ?), age_days = 0.0 WHERE src=? AND dst=?",
                    pairs,
                )
                self.conn.commit()

        # Keep warm pool bounded (only top-128 deepest valleys)
        top_warm = sorted(potentials.items(), key=lambda kv: kv[1])[:128]
        self.prev_potential = dict(top_warm)
        self.last_recalled = set(recalled)
        self.prev_q_vec = q_vec

        t5 = time.perf_counter()
        return {
            "recalled": recalled,
            "subgraph_size": len(potentials),
            "ms_total": (t5 - t0) * 1000.0,
            "ms_seed": (t1 - t0) * 1000.0,
            "ms_expand": (t2 - t1) * 1000.0,
            "ms_potential": (t3 - t2) * 1000.0,
            "ms_roll": (t4 - t3) * 1000.0,
            "ms_writeback": (t5 - t4) * 1000.0,
        }


def benchmark_bruteforce_cosine(db_path: Path, q_vecs: list[list[float]], n_trials: int = 20) -> dict[str, float]:
    """Baseline A reference: full-table CPU cosine scan over all N nodes stored in SQLite."""
    conn = sqlite3.connect(str(db_path))
    # Preload vectors in RAM (optimistic upper bound for brute-force pure Python baseline)
    rows = conn.execute("SELECT node_id, vec FROM nodes").fetchall()
    conn.close()
    vecs = [(nid, array.array("f", blob)) for nid, blob in rows]

    times_ms: list[float] = []
    for i in range(min(n_trials, len(q_vecs))):
        q = q_vecs[i]
        t0 = time.perf_counter()
        best = sorted(
            ((sum(a * b for a, b in zip(v, q)), nid) for nid, v in vecs),
            reverse=True,
        )[:5]
        _ = best
        times_ms.append((time.perf_counter() - t0) * 1000.0)
    times_ms.sort()
    return {
        "trials": len(times_ms),
        "mean_ms": round(sum(times_ms) / len(times_ms), 2),
        "p99_ms": round(times_ms[min(len(times_ms) - 1, int(len(times_ms) * 0.99))], 2),
    }


def percentile(vals: list[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(math.ceil(p * len(s))) - 1))
    return s[idx]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--db-dir", type=Path, default=DEFAULT_DB_DIR)
    parser.add_argument("--algo", choices=["v010", "v020", "v111"], default="v010")
    parser.add_argument("--scales", type=int, nargs="+", default=[10000, 25000, 50000, 100000])
    parser.add_argument("--queries", type=int, default=200)
    parser.add_argument("--warmup", type=int, default=15)
    args = parser.parse_args()

    args.db_dir.mkdir(parents=True, exist_ok=True)
    ver_map = {"v010": "D-APF-Memory V0.1.0", "v020": "D-APF-Memory V0.2.0", "v111": "D-APF-Memory V1.1.1"}
    ver_str = ver_map[args.algo]
    report: dict[str, Any] = {
        "version": ver_str,
        "config": {
            "algo": args.algo,
            "scales": args.scales,
            "queries_per_scale": args.queries,
            "warmup_queries": args.warmup,
            "avg_degree": 10,
            "vec_dim": VEC_DIM,
            "max_subgraph": 320,
            "storage": "disk-backed SQLite WAL",
            "target_p99_ms": 50.0,
        },
        "results": [],
    }

    for n_nodes in args.scales:
        db_path = args.db_dir / f"apf_scale_{n_nodes}.sqlite"
        meta = build_scale_db(db_path, n_nodes=n_nodes, avg_degree=10)
        cat_centers = meta.pop("cat_centers")

        rng = random.Random(SEED + 999 + n_nodes)
        # Generate realistic multi-turn query stream (topic shifts every 3 turns)
        q_stream = []
        cur_cat = 0
        for qi in range(args.warmup + args.queries):
            if qi % 3 == 0:
                cur_cat = rng.randrange(NUM_CATS)
            base = (cur_cat * (VOCAB_SIZE // NUM_CATS)) % VOCAB_SIZE
            span = max(20, VOCAB_SIZE // NUM_CATS)
            kws = [base + int((rng.random() ** 2.2) * span) % span for _ in range(3)]
            q_vec = [c + rng.gauss(0.0, 0.3) for c in cat_centers[cur_cat]]
            norm = math.sqrt(sum(x * x for x in q_vec)) or 1.0
            q_vec = [x / norm for x in q_vec]
            q_stream.append(
                (
                    kws,
                    cur_cat,
                    rng.randrange(NUM_TYPES),
                    (rng.uniform(-1.0, 1.0), rng.uniform(-1.0, 1.0)),
                    q_vec,
                )
            )

        engine = ScaledDynamicAPF(db_path, algo=args.algo)
        cold_first_ms = 0.0
        traces: list[dict[str, Any]] = []
        for idx, (kws, cat, ntype, mood, qv) in enumerate(q_stream):
            res = engine.query(kws, cat, ntype, mood, qv, top_k=5, writeback=True)
            if idx == 0:
                cold_first_ms = res["ms_total"]
            if idx >= args.warmup:
                traces.append(res)
        engine.close()

        totals = [r["ms_total"] for r in traces]
        sub_sizes = [r["subgraph_size"] for r in traces]

        # Pure-Python brute-force full-table cosine reference (5-15 trials depending on scale)
        bf_trials = 10 if n_nodes <= 50000 else 5
        bf_stats = benchmark_bruteforce_cosine(db_path, [q[4] for q in q_stream[:bf_trials]], n_trials=bf_trials)

        row = {
            **meta,
            "cold_first_ms": round(cold_first_ms, 3),
            "mean_ms": round(sum(totals) / len(totals), 3),
            "p50_ms": round(percentile(totals, 0.50), 3),
            "p95_ms": round(percentile(totals, 0.95), 3),
            "p99_ms": round(percentile(totals, 0.99), 3),
            "max_ms": round(max(totals), 3),
            "avg_subgraph_size": round(sum(sub_sizes) / len(sub_sizes), 1),
            "stage_mean_ms": {
                "seed": round(sum(r["ms_seed"] for r in traces) / len(traces), 3),
                "expand": round(sum(r["ms_expand"] for r in traces) / len(traces), 3),
                "potential": round(sum(r["ms_potential"] for r in traces) / len(traces), 3),
                "roll": round(sum(r["ms_roll"] for r in traces) / len(traces), 3),
                "writeback": round(sum(r["ms_writeback"] for r in traces) / len(traces), 3),
            },
            "bruteforce_cosine_ref": bf_stats,
            "pass_p99_lt_50ms": percentile(totals, 0.99) < 50.0,
        }
        report["results"].append(row)
        print(
            f"[N={n_nodes:>6}] db={row['db_size_mb']:>6.1f}MB syn={row['directed_synapses']:>7} | "
            f"mean={row['mean_ms']:>6.2f}ms p50={row['p50_ms']:>6.2f}ms p95={row['p95_ms']:>6.2f}ms "
            f"p99={row['p99_ms']:>6.2f}ms max={row['max_ms']:>6.2f}ms | "
            f"sub={row['avg_subgraph_size']:>5.1f} | bf_mean={bf_stats['mean_ms']:>7.1f}ms | "
            f"{'PASS' if row['pass_p99_lt_50ms'] else 'FAIL'}"
        )

        # Clean up large temporary sqlite files after measurement to save disk space
        for suffix in ("", "-wal", "-shm"):
            p = Path(str(db_path) + suffix)
            if p.exists():
                p.unlink()

    out_map = {
        "v010": "scale_benchmark_results.json",
        "v020": "scale_benchmark_v020_results.json",
        "v111": "scale_benchmark_v111_results.json",
    }
    out_path = EXP_DIR / out_map[args.algo]
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"[OK] Saved scale benchmark results to {out_path.name}")


if __name__ == "__main__":
    main()
