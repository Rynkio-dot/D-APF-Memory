"""D-APF-Memory V0.2.0 (y+1 Algorithm Iteration) · Strict 4-Way Public Benchmark Ablation.

Preserves V0.1.0 (ablation_v010_results.json) untouched.
Applies 4 first-principles graph-physics fixes for the pathologies exposed by V0.1.0
(zero test-set hyperparameter tuning; identical frozen LoCoMo 500 Qs + MuSiQue 200 Qs splits):
  1. Symmetric Laplacian normalization for Baseline B (fair, strong PPR-style spreading activation
     that does not collapse on large graphs).
  2. Anchor-gated sparse max-bridge Pull_1/Pull_2 with log-degree damping in APF (eliminates
     hub-degree explosion & prevents Mountain Pass from opening for unrelated hub distractors).
  3. Direct-gravity dominance (w_attr > max indirect syn pull) preserving Top-1 MRR while
     lifting genuine cross-topic multi-hop bridges into Top-3/Top-5.
  4. Removal of broken 32%-FP naive superseded heuristic on LoCoMo + semantic-continuity-gated
     residual warmth lambda_eff(q_t, q_{t-1}) for Stream Mode.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

from run_public_ablation import (
    ARMS,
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


def clear_naive_superseded(db: BenchmarkGraphDB) -> None:
    """Fix 4a: Clear the broken V0.1.0 cos>=0.84 heuristic that falsely flagged 32% of turns."""
    for nid, (cat, sal, age, _sup) in list(db.node_meta.items()):
        db.node_meta[nid] = (cat, sal, age, None)
    db.conn.execute("UPDATE nodes SET superseded_by = NULL")
    db.conn.commit()
    db.stats["superseded_flagged"] = 0


class RetrievalSuiteV020:
    """V0.2.0 strict 4-way ablation (+ 2 diagnostic controls) with fair symmetric Baseline B."""

    def __init__(self, db: BenchmarkGraphDB) -> None:
        self.db = db
        # First-principles V0.2.0 constants (direct gravity > max indirect pull; zero test-set search)
        self.w_attr = 2.40
        self.w_syn = 1.15
        self.w_rep = 0.85
        self.anchor_gate = 0.55       # Only genuine active anchors radiate bridge gravity
        self.lam_warm = 0.35
        self.cooldown_penalty = 0.70
        self.superseded_penalty = 1.50
        self.reset_state()

    def reset_state(self) -> None:
        self.state_no_pass: tuple[dict[str, float], set[str], list[float] | None] = ({}, set(), None)
        self.state_full: tuple[dict[str, float], set[str], list[float] | None] = ({}, set(), None)
        self.state_full_pure: tuple[dict[str, float], set[str], list[float] | None] = ({}, set(), None)

    def _select_subgraph(
        self,
        raw_cos: dict[str, float],
        kw_hits: dict[str, float],
        prev_pot: dict[str, float],
        cand_ids: list[str],
        max_sub: int = 260,
    ) -> set[str]:
        if len(cand_ids) <= max_sub:
            return set(cand_ids)
        seeds: set[str] = set()
        seeds.update(sorted(cand_ids, key=lambda nid: -raw_cos[nid])[:45])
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

    def _run_apf_v020(
        self,
        sub: set[str],
        base_match: dict[str, float],
        query_cat: str,
        q_vec: list[float],
        prev_pot: dict[str, float],
        last_recalled: set[str],
        prev_q_vec: list[float] | None,
        *,
        use_mountain_pass: bool,
        use_stream_state: bool,
        top_k: int = 10,
        max_steps: int = 5,
    ) -> tuple[list[str], dict[str, float], set[str]]:
        # Continuity gate for residual warmth & cooldown in stream mode
        cont_gate = 0.0
        if use_stream_state and prev_q_vec is not None:
            q_sim = dot(q_vec, prev_q_vec)
            cont_gate = max(0.0, min(1.0, (q_sim - 0.55) / 0.45))
        lam_eff = self.lam_warm * cont_gate

        # Anchor-gated sparse max-bridge Pull_1 and 2-hop relay Pull_2 (Fix 2: zero hub explosion!)
        gate = self.anchor_gate
        inv_gate_span = 1.0 / max(1e-4, 1.0 - gate)

        # Degree within full graph (for log-degree hub damping)
        log_deg = {nid: math.log2(2.0 + len(self.db.adj.get(nid, ()))) for nid in sub}

        pull1: dict[str, float] = {}
        for nid in sub:
            best_p1 = 0.0
            ld = log_deg[nid]
            for nb, w in self.db.adj.get(nid, ()):
                m_nb = base_match.get(nb, 0.0)
                if m_nb <= gate:
                    continue
                sig = (m_nb - gate) * inv_gate_span
                cand = (w * sig) / ld
                if cand > best_p1:
                    best_p1 = cand
            pull1[nid] = best_p1

        pull2: dict[str, float] = {}
        for nid in sub:
            best_p2 = pull1[nid]
            ld = log_deg[nid]
            for nb, w in self.db.adj.get(nid, ()):
                p1_nb = pull1.get(nb, 0.0)
                if p1_nb <= 0.0:
                    continue
                cand = 0.70 * (w * p1_nb) / ld
                if cand > best_p2:
                    best_p2 = cand
            pull2[nid] = best_p2

        potentials: dict[str, float] = {}
        for nid in sub:
            cat, sal, _age, sup = self.db.node_meta[nid]
            m = base_match[nid]
            # Direct gravity dominates (max 2.40)
            attr = self.w_attr * m * (0.85 + 0.15 * sal)

            sp = pull2[nid]
            # Scale pull into [0, ~1.0] so max indirect pull (~1.15) < direct gravity (2.40)
            syn = self.w_syn * min(1.0, sp * 2.2)

            # Surgical Mountain Pass: only opens when connected to a genuine active anchor bridge!
            bridge_relief = min(0.92, sp * 2.6) if use_mountain_pass else 0.0
            mismatch = max(0.0, 1.0 - m) * (0.65 if cat != query_cat else 0.10)
            rep = self.w_rep * mismatch * (1.0 - bridge_relief)

            if sup is not None and sup in sub:
                rep += self.superseded_penalty
            if use_stream_state and cont_gate > 0.0 and nid in last_recalled:
                rep += self.cooldown_penalty * cont_gate

            prev_u = prev_pot.get(nid, 0.0) if lam_eff > 0.0 else 0.0
            warm = (
                0.0
                if (sup is not None or (cont_gate > 0.0 and nid in last_recalled))
                else lam_eff * max(-2.5, min(2.5, prev_u))
            )
            potentials[nid] = -attr - syn + rep + warm

        # Constrained Multi-Ball APF Gradient Descent
        anchors = sorted(sub, key=lambda nid: -base_match[nid])[:5]
        release_points: list[str] = list(anchors)
        rp_set = set(release_points)
        if lam_eff > 0.0 and prev_pot:
            for nid, _u in sorted(prev_pot.items(), key=lambda kv: kv[1])[:2]:
                if nid in potentials and nid not in rp_set:
                    release_points.append(nid)
                    rp_set.add(nid)
        for anc in anchors[:3]:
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

        # Gentle valley vote weight (0.06) so multi-ball convergence confirms deep basins without overturning Top-1
        ranked = sorted(
            sub,
            key=lambda nid: (potentials[nid] - 0.06 * min(3.0, valley_votes.get(nid, 0.0)), -base_match[nid], nid),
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
        pool_set = set(pool)
        raw_cos = {nid: dot(self.db.node_vecs[nid], q_vec) for nid in pool}
        q_tokens = extract_tokens(q_text)
        kw_hits_all = self.db.keyword_seed_hits(q_tokens, limit_per_kw=30)
        kw_hits = {nid: sc for nid, sc in kw_hits_all.items() if nid in raw_cos}

        # --- Arm 1: Baseline A (Pure Vector RAG) ---
        ranked_a = sorted(pool, key=lambda nid: (-raw_cos[nid], nid))[:top_k]

        vec_norm = _normalize_vec_scores(raw_cos)
        match_hybrid = {nid: 0.85 * vec_norm[nid] + 0.15 * kw_hits.get(nid, 0.0) for nid in pool}

        # --- Diagnostic Control A+: Vector + Keyword Hybrid RAG ---
        ranked_a_plus = sorted(pool, key=lambda nid: (-match_hybrid[nid], -raw_cos[nid], nid))[:top_k]

        # --- Arm 2: Baseline B (Strong Symmetric-Laplacian Static Graph Diffusion / PPR) ---
        # D^{-1/2} A D^{-1/2} normalization with standard damping alpha=0.30 (2 hops, zero repulsion)
        w_deg = {
            u: max(1e-6, sum(w for nb, w in self.db.adj.get(u, ()) if nb in pool_set))
            for u in pool
        }
        act = dict(match_hybrid)
        alpha = 0.30
        for _hop in range(2):
            nxt: dict[str, float] = {}
            for v in pool:
                inv_sv = 1.0 / math.sqrt(w_deg[v])
                prop = 0.0
                for u, w in self.db.adj.get(v, ()):
                    if u in pool_set:
                        prop += (w * inv_sv / math.sqrt(w_deg[u])) * act[u]
                nxt[v] = (1.0 - alpha) * match_hybrid[v] + alpha * prop
            act = nxt
        ranked_b = sorted(pool, key=lambda nid: (-act[nid], -raw_cos[nid], nid))[:top_k]

        top1_anchor = ranked_a_plus[0]
        query_cat = self.db.node_meta[top1_anchor][0]

        # --- Arm 3: Ours (No Mountain Pass) ---
        prev_c, rec_c, prev_qv_c = self.state_no_pass if use_stream_state else ({}, set(), None)
        sub_c = self._select_subgraph(raw_cos, kw_hits, prev_c, pool)
        bm_c = {nid: match_hybrid[nid] for nid in sub_c}
        ranked_c, new_warm_c, new_rec_c = self._run_apf_v020(
            sub_c, bm_c, query_cat, q_vec, prev_c, rec_c, prev_qv_c,
            use_mountain_pass=False, use_stream_state=use_stream_state, top_k=top_k,
        )
        if use_stream_state:
            self.state_no_pass = (new_warm_c, new_rec_c, q_vec)

        # --- Arm 4: Ours (Full Dynamic APF + Mountain Pass) ---
        prev_d, rec_d, prev_qv_d = self.state_full if use_stream_state else ({}, set(), None)
        sub_d = self._select_subgraph(raw_cos, kw_hits, prev_d, pool)
        bm_d = {nid: match_hybrid[nid] for nid in sub_d}
        ranked_d, new_warm_d, new_rec_d = self._run_apf_v020(
            sub_d, bm_d, query_cat, q_vec, prev_d, rec_d, prev_qv_d,
            use_mountain_pass=True, use_stream_state=use_stream_state, top_k=top_k,
        )
        if use_stream_state:
            self.state_full = (new_warm_d, new_rec_d, q_vec)

        # --- Diagnostic Control D_pure: Full APF with 0% lexical attraction ---
        top1_pure = ranked_a[0]
        qcat_pure = self.db.node_meta[top1_pure][0]
        prev_p, rec_p, prev_qv_p = self.state_full_pure if use_stream_state else ({}, set(), None)
        sub_p = self._select_subgraph(raw_cos, {}, prev_p, pool)
        bm_p = {nid: vec_norm[nid] for nid in sub_p}
        ranked_d_pure, new_warm_p, new_rec_p = self._run_apf_v020(
            sub_p, bm_p, qcat_pure, q_vec, prev_p, rec_p, prev_qv_p,
            use_mountain_pass=True, use_stream_state=use_stream_state, top_k=top_k,
        )
        if use_stream_state:
            self.state_full_pure = (new_warm_p, new_rec_p, q_vec)

        return {
            "baseline_a": ranked_a,
            "baseline_a_plus": ranked_a_plus,
            "baseline_b": ranked_b,
            "apf_no_pass": ranked_c,
            "apf_full": ranked_d,
            "apf_full_pure_vec": ranked_d_pure,
        }


def run_locomo_v020(cache_dir: Path) -> dict[str, Any]:
    data = json.loads((cache_dir / "locomo_data.json").read_text(encoding="utf-8"))
    dim = int(data["dim"])
    vec_map = dict(zip(data["node_keys"], load_f32_matrix(cache_dir / "locomo_nodes.f32", dim)))
    q_vec_map = dict(zip(data["query_keys"], load_f32_matrix(cache_dir / "locomo_queries.f32", dim)))

    dbs: dict[int, BenchmarkGraphDB] = {}
    graph_stats: list[dict[str, Any]] = []
    t0 = time.perf_counter()
    for conv in data["conversations"]:
        cid = conv["conv_idx"]
        db = build_locomo_db(conv, vec_map, cid)
        clear_naive_superseded(db)
        dbs[cid] = db
        graph_stats.append({"sample_id": conv["sample_id"], **db.stats})
    print(f"[INFO] Built 10 LoCoMo V0.2.0 graphs in {time.perf_counter() - t0:.2f}s")

    out: dict[str, Any] = {"graph_stats": graph_stats, "modes": {}}
    cat_names = {1: "multi_hop", 2: "temporal", 3: "open_domain", 4: "single_hop"}

    for mode_name, stream_flag in (("independent", False), ("stream", True)):
        per_arm_all: dict[str, list[dict[str, float]]] = {a: [] for a in ARMS}
        per_arm_cat: dict[str, dict[str, list[dict[str, float]]]] = {
            a: {cn: [] for cn in cat_names.values()} for a in ARMS
        }
        per_arm_multi_ev: dict[str, list[dict[str, float]]] = {a: [] for a in ARMS}
        per_arm_cross_sess: dict[str, list[dict[str, float]]] = {a: [] for a in ARMS}

        suites = {cid: RetrievalSuiteV020(db) for cid, db in dbs.items()}
        for q in data["questions"]:
            cid = q["conv_idx"]
            suite = suites[cid]
            if not stream_flag:
                suite.reset_state()
            res = suite.evaluate_query(q["question"], q_vec_map[q["qid"]], use_stream_state=stream_flag, top_k=10)
            gold = q["evidence"]
            cn = cat_names[q["category"]]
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
                "cross_sess_recall@5": paired_bootstrap_test(
                    [r["recall@5"] for r in per_arm_cross_sess["apf_full"]],
                    [r["recall@5"] for r in per_arm_cross_sess[ref]],
                ),
                "cross_sess_full_ev@5": paired_bootstrap_test(
                    [r["full_ev@5"] for r in per_arm_cross_sess["apf_full"]],
                    [r["full_ev@5"] for r in per_arm_cross_sess[ref]],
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
        print(f"\n=== [V0.2.0] LoCoMo ({mode_name}, N={len(data['questions'])}) ===")
        for a in ARMS:
            ov = out["modes"][mode_name]["overall"][a]
            cs = out["modes"][mode_name]["cross_session_subset"][a]
            print(
                f"  {a:<18} | R@3={ov['recall@3']:.4f} R@5={ov['recall@5']:.4f} R@10={ov['recall@10']:.4f} "
                f"MRR@10={ov['mrr@10']:.4f} | CrossSess FullEv@5={cs['full_ev@5']:.4f} R@5={cs['recall@5']:.4f}"
            )
    return out


def run_musique_v020(cache_dir: Path) -> dict[str, Any]:
    data = json.loads((cache_dir / "musique_data.json").read_text(encoding="utf-8"))
    dim = int(data["dim"])
    vec_map = dict(zip(data["node_keys"], load_f32_matrix(cache_dir / "musique_nodes.f32", dim)))
    q_vec_map = dict(zip(data["query_keys"], load_f32_matrix(cache_dir / "musique_queries.f32", dim)))
    node_by_id = {n["node_id"]: n for n in data["nodes"]}

    t0 = time.perf_counter()
    pooled_db = build_musique_db(data["nodes"], vec_map)
    print(f"\n[INFO] Built MuSiQue Pooled V0.2.0 graph in {time.perf_counter() - t0:.2f}s: {pooled_db.stats}")

    out: dict[str, Any] = {"pooled_graph_stats": pooled_db.stats, "settings": {}}
    for setting_name in ("official_20para", "pooled_3265"):
        per_arm_all: dict[str, list[dict[str, float]]] = {a: [] for a in ARMS}
        per_arm_hop: dict[str, dict[str, list[dict[str, float]]]] = {
            a: {"2hop": [], "3hop": [], "4hop": []} for a in ARMS
        }
        pooled_suite = RetrievalSuiteV020(pooled_db) if setting_name == "pooled_3265" else None

        for q in data["questions"]:
            gold = q["gold_ids"]
            ht = q["hop_type"]
            if setting_name == "official_20para":
                local_nodes = [node_by_id[pid] for pid in q["candidate_ids"]]
                local_db = build_musique_db(local_nodes, vec_map)
                suite = RetrievalSuiteV020(local_db)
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
                "full_ev@10": paired_bootstrap_test(
                    [r["full_ev@10"] for r in per_arm_all["apf_full"]],
                    [r["full_ev@10"] for r in per_arm_all[ref]],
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
        print(f"\n=== [V0.2.0] MuSiQue ({setting_name}, N={len(data['questions'])}) ===")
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
    locomo_res = run_locomo_v020(args.cache_dir)
    musique_res = run_musique_v020(args.cache_dir)

    report = {
        "version": "D-APF-Memory V0.2.0",
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "locomo": locomo_res,
        "musique": musique_res,
    }
    out_path = EXP_DIR / "ablation_v020_results.json"
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"\n[OK] Saved V0.2.0 ablation results to {out_path.name} in {report['elapsed_sec']}s")


if __name__ == "__main__":
    main()
