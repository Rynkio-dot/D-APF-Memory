"""D-APF-Memory V1.1.1 (Puzzle B) · LongMemEval Conflict/Superseded Repulsion Blind Test.

Evaluates Conflict Repulsion Mountains on official ICLR 2025 LongMemEval (cleaned):
  - Target set: ALL 78 `knowledge-update` questions (each has 2 chronological evidence sessions:
    earlier OUTDATED fact session vs later UPDATED fact session, embedded in ~40-50 distractor sessions).
  - Negative-Control set: 78 non-update questions (40 `single-session-user` + 38 `temporal-reasoning`,
    fixed seed) to verify ZERO false-positive degradation (preventing blanket recency-bias cheating).

5 Controlled Arms on identical BAAI/bge-small-en-v1.5 vectors & SQLite graph:
  1. Baseline A: Pure BGE Vector RAG
  2. Baseline B: Symmetric-Laplacian Static Graph Diffusion
  3. APF (No Conflict): V1.1.1 APF with conflict repulsion disabled
  4. APF (Unsupervised Conflict): V1.1.1 APF + strictly query-blind unsupervised supersede detector
  5. APF (Oracle Conflict Bound, diagnostic): V1.1.1 APF with gold (old->new) edge to separate
     detector recall from APF potential-field physics ceiling.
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
    dot,
    extract_tokens,
    load_f32_matrix,
    paired_bootstrap_test,
    _normalize_vec_scores,
)


NUM_RE = re.compile(r"\b\d+(?:[:.,/-]\d+)*\b")
UPDATE_CUES = frozenset(
    {
        "now", "recently", "switched", "changed", "updated", "update", "moved", "new",
        "anymore", "instead", "actually", "beat", "improved", "upgraded", "started",
        "stopped", "quit", "promoted", "bought", "another", "again", "decided",
        "increased", "decreased", "dropped", "raised", "joined", "left", "replaced",
        "sold", "adopted", "finished", "completed", "currently", "lately", "latest",
        "yesterday", "just", "ended", "canceled", "cancelled", "rescheduled", "shifted",
    }
)
UPDATE_PHRASES = (
    "no longer",
    "used to",
    "got a new",
    "bought a new",
    "this week",
    "last week",
    "went from",
    "changed my",
    "switched to",
    "moved to",
)


def has_update_cue(text_lower: str, toks: set[str]) -> bool:
    if toks & UPDATE_CUES:
        return True
    return any(p in text_lower for p in UPDATE_PHRASES)


def build_longmemeval_graph(
    q_item: dict[str, Any],
    turn_vecs: list[list[float]],
) -> tuple[BenchmarkGraphDB, dict[str, list[tuple[str, float]]], dict[str, list[tuple[str, float]]], dict[str, Any]]:
    """Build strictly unsupervised SQLite graph + unsupervised supersede edges for one haystack."""
    db = BenchmarkGraphDB()
    turns = q_item["turns"]
    n_turns = len(turns)

    doc_tokens: list[list[str]] = []
    df: Counter[str] = Counter()
    for t in turns:
        toks = list(dict.fromkeys(extract_tokens(t["text"])))
        doc_tokens.append(toks)
        for tok in toks:
            df[tok] += 1
    idf = {tok: math.log((n_turns + 1.0) / (c + 1.0)) + 1.0 for tok, c in df.items()}
    db.idf = idf

    inv_map: dict[str, list[str]] = defaultdict(list)
    node_sess_order: dict[str, int] = {}
    node_sid: dict[str, str] = {}
    node_toksets: dict[str, set[str]] = {}
    node_nums: dict[str, set[str]] = {}
    node_cue: dict[str, bool] = {}

    for t_pos, (t, toks) in enumerate(zip(turns, doc_tokens)):
        sid = t["session_id"]
        nid = f"{sid}::s{t['session_order']}::u{t['turn_idx']}::{t_pos}"
        t["_uid"] = nid
        sal = round(min(1.0, 0.35 + 0.65 * min(1.0, len(toks) / 25.0)), 3)
        top_kws = sorted(toks, key=lambda w: (-idf[w], w))[:12]
        db.node_ids.append(nid)
        db.node_vecs[nid] = turn_vecs[t["vec_idx"]]
        db.node_kws[nid] = set(top_kws)
        db.node_meta[nid] = (sid, sal, float(t["session_order"]), None)
        node_sess_order[nid] = int(t["session_order"])
        node_sid[nid] = sid
        tokset = set(toks)
        node_toksets[nid] = tokset
        tl = t["text"].lower()
        node_nums[nid] = set(NUM_RE.findall(tl))
        node_cue[nid] = has_update_cue(tl, tokset)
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

    # 1. Intra-session temporal adjacency
    by_sid: dict[tuple[str, int], list[str]] = defaultdict(list)
    for t in turns:
        by_sid[(t["session_id"], int(t["session_order"]))].append(t["_uid"])
    for _sk, nids in by_sid.items():
        for i in range(len(nids)):
            if i + 1 < len(nids):
                add_undirected(nids[i], nids[i + 1], 0.78, "temporal_adj1")
            if i + 2 < len(nids):
                add_undirected(nids[i], nids[i + 2], 0.48, "temporal_adj2")

    # 2. Cross-session semantic & lexical bridges + STRICTLY UNSUPERVISED supersede detection
    # unsup_supersedes[old_nid] = [(new_nid, confidence), ...]
    unsup_supersedes: dict[str, list[tuple[str, float]]] = defaultdict(list)

    for i in range(n_turns):
        u = db.node_ids[i]
        vi = db.node_vecs[u]
        su = node_sess_order[u]
        tu = node_toksets[u]
        nu = node_nums[u]
        best_sem: list[tuple[float, str]] = []
        for j in range(n_turns):
            if i == j:
                continue
            v = db.node_ids[j]
            sv = node_sess_order[v]
            if sv == su:
                continue
            c = dot(vi, db.node_vecs[v])
            if c >= 0.70:
                best_sem.append((c, v))
                # Check strictly unsupervised supersede condition ONLY for strictly later session sv > su
                if sv > su and c >= 0.72:
                    tv = node_toksets[v]
                    shared = tu & tv
                    shared_idf = sum(idf[w] for w in shared)
                    union = len(tu | tv)
                    jacc = (len(shared) / union) if union else 1.0
                    # Must share factual core (not empty, not verbatim duplicate)
                    if len(shared) >= 2 and shared_idf >= 5.0 and jacc < 0.82:
                        num_mutation = bool(nu and node_nums[v] and nu != node_nums[v] and c >= 0.76)
                        cue_update = bool(node_cue[v] and c >= 0.73)
                        if num_mutation or cue_update:
                            conf = min(1.0, (c - 0.65) / 0.25) * (1.0 if num_mutation else 0.85)
                            unsup_supersedes[u].append((v, round(conf, 3)))
        best_sem.sort(reverse=True)
        for c, v in best_sem[:3]:
            add_undirected(u, v, round(min(0.95, c), 3), "cross_sem")

    # Keep only top-2 strongest superseding successors per node
    for u in list(unsup_supersedes.keys()):
        unsup_supersedes[u].sort(key=lambda kv: (-kv[1], kv[0]))
        unsup_supersedes[u] = unsup_supersedes[u][:2]

    # Diagnostic Oracle supersede edges (ONLY for Arm 5 physics-ceiling check, NEVER used by Arms 1-4!)
    oracle_supersedes: dict[str, list[tuple[str, float]]] = defaultdict(list)
    if q_item["question_type"] == "knowledge-update" and q_item["old_session_id"] and q_item["latest_session_id"]:
        old_sid = q_item["old_session_id"]
        new_sid = q_item["latest_session_id"]
        old_ans = [t["_uid"] for t in turns if t["session_id"] == old_sid and t["has_answer"]]
        new_ans = [t["_uid"] for t in turns if t["session_id"] == new_sid and t["has_answer"]]
        if not old_ans:
            old_ans = [t["_uid"] for t in turns if t["session_id"] == old_sid]
        if not new_ans:
            new_ans = [t["_uid"] for t in turns if t["session_id"] == new_sid]
        for u in old_ans:
            for v in new_ans:
                oracle_supersedes[u].append((v, 1.0))

    # Populate SQLite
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

    # Audit detector recall/FP transparently
    det_audit = {
        "n_turns": n_turns,
        "unsup_flagged_nodes": len(unsup_supersedes),
        "caught_true_ku_pair": False,
        "false_flagged_gold_turn": False,
    }
    if q_item["question_type"] == "knowledge-update":
        old_sid = q_item["old_session_id"]
        new_sid = q_item["latest_session_id"]
        for u, targets in unsup_supersedes.items():
            if node_sid[u] == old_sid and any(node_sid[v] == new_sid for v, _ in targets):
                det_audit["caught_true_ku_pair"] = True
                break
    else:
        gold_nids = {t["_uid"] for t in turns if t["has_answer"]}
        if any(g in unsup_supersedes for g in gold_nids):
            det_audit["false_flagged_gold_turn"] = True

    return db, dict(unsup_supersedes), dict(oracle_supersedes), det_audit


def run_apf_conflict(
    db: BenchmarkGraphDB,
    raw_cos: dict[str, float],
    match_hybrid: dict[str, float],
    query_cat: str,
    supersedes_map: dict[str, list[tuple[str, float]]] | None,
    *,
    superseded_penalty: float = 1.65,
    redirect_gain: float = 0.65,
    top_k: int = 20,
) -> list[str]:
    """V1.1.1 APF + Co-Activated Conflict Repulsion Mountain & Directed Update Transfer."""
    pool = db.node_ids
    sub = set(pool)  # Haystack has ~180-300 user turns, fits directly inside V_sub budget (<=320)
    if len(sub) > 320:
        seeds = set(sorted(pool, key=lambda x: -raw_cos[x])[:80])
        sub = set(seeds)
        for u in sorted(seeds, key=lambda x: (-raw_cos[x], x)):
            for nb, _w in db.adj.get(u, ())[:6]:
                sub.add(nb)
                if len(sub) >= 320:
                    break
            if len(sub) >= 320:
                break

    w_attr = 2.40
    w_syn = 1.15
    w_rep = 0.85
    gate = 0.55
    inv_span = 1.0 / (1.0 - gate)
    pass_w_floor = 0.65
    log_deg = {nid: math.log2(2.0 + len(db.adj.get(nid, ()))) for nid in sub}

    top_raw = sorted((raw_cos[nid] for nid in sub), reverse=True)
    top_margin = (top_raw[0] - top_raw[1]) if len(top_raw) >= 2 else 0.0
    ambiguity_gate = 1.0 - 0.45 * max(0.0, min(1.0, (top_margin - 0.02) / 0.06))

    attr_map = {nid: w_attr * match_hybrid[nid] * (0.85 + 0.15 * db.node_meta[nid][1]) for nid in sub}

    # Standard V1.1.1 Pull_1 / Pull_2
    pull1: dict[str, float] = {}
    pull1_src: dict[str, str | None] = {}
    pass_pull1: dict[str, float] = {}
    for nid in sub:
        bp1, bsrc, bpass = 0.0, None, 0.0
        ld = log_deg[nid]
        for nb, w in db.adj.get(nid, ()):
            m_nb = match_hybrid.get(nb, 0.0)
            if m_nb <= gate:
                continue
            cand = (w * (m_nb - gate) * inv_span) / ld
            if cand > bp1:
                bp1, bsrc = cand, nb
            if w >= pass_w_floor and cand > bpass:
                bpass = cand
        pull1[nid], pull1_src[nid], pass_pull1[nid] = bp1, bsrc, bpass

    pull2: dict[str, float] = {}
    pull2_root: dict[str, float] = {}
    pass_pull2: dict[str, float] = {}
    for nid in sub:
        bp2 = pull1[nid]
        root_a = attr_map[pull1_src[nid]] if pull1_src[nid] is not None else 0.0
        bpass2 = pass_pull1[nid]
        ld = log_deg[nid]
        for nb, w in db.adj.get(nid, ()):
            p1_nb = pull1.get(nb, 0.0)
            if p1_nb <= 0.0:
                continue
            cand = 0.70 * (w * p1_nb) / ld
            if cand > bp2:
                bp2 = cand
                su = pull1_src.get(nb)
                root_a = attr_map[su] if su is not None else attr_map.get(nb, 0.0)
            if w >= pass_w_floor:
                cp = 0.70 * (w * pass_pull1.get(nb, 0.0)) / ld
                if cp > bpass2:
                    bpass2 = cp
        pull2[nid], pull2_root[nid], pass_pull2[nid] = bp2, root_a, bpass2

    # Co-Activated Conflict Repulsion + Directed Update Transfer (ONLY when both u and v are active in V_sub!)
    conflict_rep: dict[str, float] = defaultdict(float)
    update_boost: dict[str, float] = defaultdict(float)
    if supersedes_map:
        for u, succs in supersedes_map.items():
            if u not in sub:
                continue
            mu = match_hybrid[u]
            for v, conf in succs:
                if v not in sub:
                    continue
                mv = match_hybrid[v]
                # Co-activation gate: at least one end is actively matched to the current query
                if max(mu, mv) >= 0.45 and min(mu, mv) >= 0.20:
                    conflict_rep[u] = max(conflict_rep[u], superseded_penalty * conf)
                    # Redirect u's attraction down-gradient into the updated valley v
                    update_boost[v] = max(update_boost[v], redirect_gain * conf * max(mu, mv))

    top1_id = max(sub, key=lambda x: (attr_map[x], raw_cos[x]))
    top1_attr = attr_map[top1_id]

    potentials: dict[str, float] = {}
    for nid in sub:
        cat = db.node_meta[nid][0]
        m = match_hybrid[nid]
        attr = attr_map[nid]
        raw_syn = w_syn * min(1.0, pull2[nid] * 2.2)
        if nid != top1_id and m < 0.65 and raw_syn > 0.0 and conflict_rep.get(top1_id, 0.0) == 0.0:
            ceiling = max(attr, min(top1_attr, max(attr, pull2_root[nid])) - 0.15)
            syn = max(0.0, min(raw_syn, ceiling - attr))
        else:
            syn = raw_syn

        bridge_relief = min(0.92, pass_pull2[nid] * 2.6 * ambiguity_gate)
        mismatch = max(0.0, 1.0 - m) * (0.65 if cat != query_cat else 0.10)
        rep = w_rep * mismatch * (1.0 - bridge_relief) + conflict_rep.get(nid, 0.0)
        potentials[nid] = -attr - syn - update_boost.get(nid, 0.0) + rep

    # Multi-ball APF rolling
    anchors = sorted(sub, key=lambda x: -match_hybrid[x])[:5]
    valley_votes: dict[str, float] = defaultdict(float)
    for start in anchors:
        cur = start
        visited = {cur}
        path = [cur]
        for _ in range(5):
            nbs = [(nb, w) for nb, w in db.adj.get(cur, ()) if nb in potentials and nb not in visited]
            if not nbs:
                break
            best_nb = min(nbs, key=lambda pair: potentials[pair[0]] - 0.10 * pair[1])[0]
            if potentials[best_nb] < potentials[cur] - 1e-4:
                cur = best_nb
                visited.add(cur)
                path.append(cur)
            else:
                break
        last_idx = len(path) - 1
        for idx, nid in enumerate(path):
            bonus = 1.0 if idx == last_idx else 0.35
            valley_votes[nid] += bonus * max(0.05, -potentials[nid] + 0.3)

    ranked = sorted(
        sub,
        key=lambda nid: (potentials[nid] - 0.06 * min(3.0, valley_votes.get(nid, 0.0)), -match_hybrid[nid], nid),
    )
    return ranked[:top_k]


def turns_to_sessions(ranked_turns: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for nid in ranked_turns:
        sid = nid.split("::")[0]
        if sid not in seen:
            seen.add(sid)
            out.append(sid)
    return out


def eval_ku_metrics(ranked_turns: list[str], old_sid: str, new_sid: str) -> dict[str, float]:
    sess_rank = turns_to_sessions(ranked_turns)
    pos_new = sess_rank.index(new_sid) + 1 if new_sid in sess_rank else 999
    pos_old = sess_rank.index(old_sid) + 1 if old_sid in sess_rank else 999
    return {
        "latest@1": 1.0 if pos_new == 1 else 0.0,
        "latest@3": 1.0 if pos_new <= 3 else 0.0,
        "latest@5": 1.0 if pos_new <= 5 else 0.0,
        "outdated_trap@1": 1.0 if pos_old == 1 else 0.0,
        "update_win": 1.0 if pos_new < pos_old else 0.0,
        "latest_mrr@10": (1.0 / pos_new) if pos_new <= 10 else 0.0,
    }


def eval_ctrl_metrics(ranked_turns: list[str], gold_sids: list[str]) -> dict[str, float]:
    sess_rank = turns_to_sessions(ranked_turns)
    gset = set(gold_sids)
    r1 = sum(1 for s in sess_rank[:1] if s in gset) / len(gset)
    r3 = sum(1 for s in sess_rank[:3] if s in gset) / len(gset)
    r5 = sum(1 for s in sess_rank[:5] if s in gset) / len(gset)
    mrr = 0.0
    for idx, s in enumerate(sess_rank[:10], start=1):
        if s in gset:
            mrr = 1.0 / idx
            break
    return {"recall@1": r1, "recall@3": r3, "recall@5": r5, "mrr@10": mrr}


def avg_dict(rows: list[dict[str, float]]) -> dict[str, float]:
    if not rows:
        return {}
    return {k: round(sum(r[k] for r in rows) / len(rows), 4) for k in rows[0]}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    args = parser.parse_args()

    t0 = time.perf_counter()
    data = json.loads((args.cache_dir / "longmemeval_data.json").read_text(encoding="utf-8"))
    dim = int(data["dim"])
    turn_vecs = load_f32_matrix(args.cache_dir / "longmemeval_turns.f32", dim)
    q_vecs = load_f32_matrix(args.cache_dir / "longmemeval_queries.f32", dim)

    arms = ("baseline_a", "baseline_b", "apf_no_conflict", "apf_unsup_conflict", "apf_oracle_bound")
    ku_rows: dict[str, list[dict[str, float]]] = {a: [] for a in arms}
    ctrl_rows: dict[str, list[dict[str, float]]] = {a: [] for a in arms}

    ku_caught = 0
    ku_total = 0
    ctrl_fp = 0
    ctrl_total = 0
    total_flagged_ratio: list[float] = []

    for q_idx, q in enumerate(data["questions"]):
        qv = q_vecs[q_idx]
        db, unsup_sup, oracle_sup, audit = build_longmemeval_graph(q, turn_vecs)
        total_flagged_ratio.append(audit["unsup_flagged_nodes"] / max(1, audit["n_turns"]))

        pool = db.node_ids
        pool_set = set(pool)
        raw_cos = {nid: dot(db.node_vecs[nid], qv) for nid in pool}
        q_tokens = extract_tokens(q["question"])
        kw_hits = db.keyword_seed_hits(q_tokens, limit_per_kw=25)
        vec_norm = _normalize_vec_scores(raw_cos)
        match_hybrid = {nid: 0.85 * vec_norm[nid] + 0.15 * kw_hits.get(nid, 0.0) for nid in pool}

        # Arm 1: Baseline A (Pure BGE RAG)
        ranked_a = sorted(pool, key=lambda x: (-raw_cos[x], x))[:30]

        # Arm 2: Baseline B (Symmetric-Laplacian Static Graph Diffusion)
        w_deg = {u: max(1e-6, sum(w for nb, w in db.adj.get(u, ()) if nb in pool_set)) for u in pool}
        act = dict(match_hybrid)
        for _ in range(2):
            nxt = {}
            for v in pool:
                inv_sv = 1.0 / math.sqrt(w_deg[v])
                prop = sum((w * inv_sv / math.sqrt(w_deg[u])) * act[u] for u, w in db.adj.get(v, ()) if u in pool_set)
                nxt[v] = 0.70 * match_hybrid[v] + 0.30 * prop
            act = nxt
        ranked_b = sorted(pool, key=lambda x: (-act[x], -raw_cos[x], x))[:30]

        top1 = max(pool, key=lambda x: (match_hybrid[x], raw_cos[x]))
        q_cat = db.node_meta[top1][0]

        # Arm 3: APF No-Conflict
        ranked_nc = run_apf_conflict(db, raw_cos, match_hybrid, q_cat, None, top_k=30)
        # Arm 4: APF Unsupervised Conflict Mountain
        ranked_uc = run_apf_conflict(db, raw_cos, match_hybrid, q_cat, unsup_sup, top_k=30)
        # Arm 5: APF Oracle Conflict Upper Bound (diagnostic)
        ranked_oc = run_apf_conflict(db, raw_cos, match_hybrid, q_cat, oracle_sup, top_k=30)

        arm_res = {
            "baseline_a": ranked_a,
            "baseline_b": ranked_b,
            "apf_no_conflict": ranked_nc,
            "apf_unsup_conflict": ranked_uc,
            "apf_oracle_bound": ranked_oc,
        }

        if q["question_type"] == "knowledge-update":
            ku_total += 1
            if audit["caught_true_ku_pair"]:
                ku_caught += 1
            for a in arms:
                ku_rows[a].append(eval_ku_metrics(arm_res[a], q["old_session_id"], q["latest_session_id"]))
        else:
            ctrl_total += 1
            if audit["false_flagged_gold_turn"]:
                ctrl_fp += 1
            for a in arms:
                ctrl_rows[a].append(eval_ctrl_metrics(arm_res[a], q["answer_session_ids"]))

    # Paired bootstrap significance on KU and Control
    ku_sig = {}
    for ref in ("baseline_a", "baseline_b", "apf_no_conflict"):
        ku_sig[f"apf_unsup_vs_{ref}"] = {
            "latest@1": paired_bootstrap_test([r["latest@1"] for r in ku_rows["apf_unsup_conflict"]], [r["latest@1"] for r in ku_rows[ref]]),
            "outdated_trap@1": paired_bootstrap_test([r["outdated_trap@1"] for r in ku_rows["apf_unsup_conflict"]], [r["outdated_trap@1"] for r in ku_rows[ref]]),
            "update_win": paired_bootstrap_test([r["update_win"] for r in ku_rows["apf_unsup_conflict"]], [r["update_win"] for r in ku_rows[ref]]),
            "latest_mrr@10": paired_bootstrap_test([r["latest_mrr@10"] for r in ku_rows["apf_unsup_conflict"]], [r["latest_mrr@10"] for r in ku_rows[ref]]),
        }
    ctrl_sig = {
        "apf_unsup_vs_apf_no_conflict": {
            "recall@5": paired_bootstrap_test([r["recall@5"] for r in ctrl_rows["apf_unsup_conflict"]], [r["recall@5"] for r in ctrl_rows["apf_no_conflict"]]),
            "mrr@10": paired_bootstrap_test([r["mrr@10"] for r in ctrl_rows["apf_unsup_conflict"]], [r["mrr@10"] for r in ctrl_rows["apf_no_conflict"]]),
        },
        "apf_unsup_vs_baseline_a": {
            "recall@5": paired_bootstrap_test([r["recall@5"] for r in ctrl_rows["apf_unsup_conflict"]], [r["recall@5"] for r in ctrl_rows["baseline_a"]]),
            "mrr@10": paired_bootstrap_test([r["mrr@10"] for r in ctrl_rows["apf_unsup_conflict"]], [r["mrr@10"] for r in ctrl_rows["baseline_a"]]),
        },
    }

    report = {
        "version": "D-APF-Memory V1.1.1",
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "detector_audit": {
            "ku_questions": ku_total,
            "ku_true_pair_recall": round(ku_caught / max(1, ku_total), 4),
            "ku_caught_count": ku_caught,
            "ctrl_questions": ctrl_total,
            "ctrl_gold_false_positive_rate": round(ctrl_fp / max(1, ctrl_total), 4),
            "ctrl_false_flagged_count": ctrl_fp,
            "avg_flagged_turn_ratio": round(sum(total_flagged_ratio) / len(total_flagged_ratio), 4),
        },
        "knowledge_update": {
            "n_questions": ku_total,
            "summary": {a: avg_dict(ku_rows[a]) for a in arms},
            "significance": ku_sig,
        },
        "non_update_control": {
            "n_questions": ctrl_total,
            "summary": {a: avg_dict(ctrl_rows[a]) for a in arms},
            "significance": ctrl_sig,
        },
    }

    print(f"\n=== Unsupervised Supersede Detector Audit ===")
    print(json.dumps(report["detector_audit"], indent=2))
    print(f"\n=== LongMemEval Knowledge-Update (N={ku_total}) ===")
    for a in arms:
        s = report["knowledge_update"]["summary"][a]
        print(
            f"  {a:<20} | Latest@1={s['latest@1']:.4f} Latest@3={s['latest@3']:.4f} Latest@5={s['latest@5']:.4f} "
            f"| OutdatedTrap@1={s['outdated_trap@1']:.4f} | UpdateWin={s['update_win']:.4f} | LatestMRR@10={s['latest_mrr@10']:.4f}"
        )
    print(f"\n=== LongMemEval Non-Update Control (N={ctrl_total}: 40 single-session-user + 38 temporal) ===")
    for a in arms:
        s = report["non_update_control"]["summary"][a]
        print(f"  {a:<20} | R@1={s['recall@1']:.4f} R@3={s['recall@3']:.4f} R@5={s['recall@5']:.4f} MRR@10={s['mrr@10']:.4f}")

    out_path = EXP_DIR / "longmemeval_conflict_v111_results.json"
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"\n[OK] Saved LongMemEval conflict results to {out_path.name} in {report['elapsed_sec']}s")


if __name__ == "__main__":
    main()
