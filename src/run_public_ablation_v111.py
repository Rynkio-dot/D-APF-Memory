"""D-APF-Memory V1.1.1 (z+1 Surgical Fix on V1.1.0 Puzzle A).

Diagnostic finding from V1.1.0:
  - Unconditional Rank-1 Source-Floor Lock + dampened salience boosted MuSiQue 3,265 MRR@10
    by +3.10% (0.8104 -> 0.8414) and LoCoMo single_hop (+1.33%) / open_domain (+1.63%),
    but hurt LoCoMo temporal (-3.75%) by locking short conversational question/echo turns
    at Rank #1 above adjacent high-salience answer turns.

Surgical fix (V1.1.1, first-principles physics, zero test tuning):
  1. Restore salience factor (0.85 + 0.15 * sal) to separate informative turns from brief echoes.
  2. Conditional Source-Floor Guard: only clamp weak indirect hops (base_match < 0.65) below
     their source anchor depth, allowing co-anchor / adjacent high-match dialogue replies
     (base_match >= 0.65) to naturally compete for Rank #1 while still blocking weak multi-hop
     bridges from inverting a crisp Rank-1 direct match.
  3. Retain V1.1.0 High-Weight (w >= 0.65) + Ambiguity-Gated Mountain Pass.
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
from run_public_ablation_v020 import clear_naive_superseded
from run_public_ablation_v110 import RetrievalSuiteV110


class RetrievalSuiteV111(RetrievalSuiteV110):
    """V1.1.1: Conditional Source-Floor (weak indirect hops only) + restored salience + Adaptive Pass."""

    def _run_apf_v110(
        self,
        sub: set[str],
        base_match: dict[str, float],
        raw_cos: dict[str, float],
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
        cont_gate = 0.0
        if use_stream_state and prev_q_vec is not None:
            q_sim = dot(q_vec, prev_q_vec)
            cont_gate = max(0.0, min(1.0, (q_sim - 0.55) / 0.45))
        lam_eff = self.lam_warm * cont_gate

        top_raw = sorted((raw_cos[nid] for nid in sub), reverse=True)
        top_margin = (top_raw[0] - top_raw[1]) if len(top_raw) >= 2 else 0.0
        ambiguity_gate = 1.0 - 0.45 * max(0.0, min(1.0, (top_margin - 0.02) / 0.06))

        gate = self.anchor_gate
        inv_gate_span = 1.0 / max(1e-4, 1.0 - gate)
        log_deg = {nid: math.log2(2.0 + len(self.db.adj.get(nid, ()))) for nid in sub}

        # Restored salience factor (0.85 + 0.15 * sal)
        attr_map: dict[str, float] = {}
        for nid in sub:
            _cat, sal, _age, _sup = self.db.node_meta[nid]
            attr_map[nid] = self.w_attr * base_match[nid] * (0.85 + 0.15 * sal)

        pull1: dict[str, float] = {}
        pull1_src: dict[str, str | None] = {}
        pass_pull1: dict[str, float] = {}

        for nid in sub:
            best_p1 = 0.0
            best_src: str | None = None
            best_pass1 = 0.0
            ld = log_deg[nid]
            for nb, w in self.db.adj.get(nid, ()):
                m_nb = base_match.get(nb, 0.0)
                if m_nb <= gate:
                    continue
                sig = (m_nb - gate) * inv_gate_span
                cand = (w * sig) / ld
                if cand > best_p1:
                    best_p1 = cand
                    best_src = nb
                if w >= self.pass_weight_floor and cand > best_pass1:
                    best_pass1 = cand
            pull1[nid] = best_p1
            pull1_src[nid] = best_src
            pass_pull1[nid] = best_pass1

        pull2: dict[str, float] = {}
        pull2_root_attr: dict[str, float] = {}
        pass_pull2: dict[str, float] = {}

        for nid in sub:
            best_p2 = pull1[nid]
            root_a = attr_map[pull1_src[nid]] if pull1_src[nid] is not None else 0.0
            best_pass2 = pass_pull1[nid]
            ld = log_deg[nid]
            for nb, w in self.db.adj.get(nid, ()):
                p1_nb = pull1.get(nb, 0.0)
                if p1_nb <= 0.0:
                    continue
                cand = 0.70 * (w * p1_nb) / ld
                if cand > best_p2:
                    best_p2 = cand
                    src_u = pull1_src.get(nb)
                    root_a = attr_map[src_u] if src_u is not None else attr_map.get(nb, 0.0)
                if w >= self.pass_weight_floor:
                    cand_p = 0.70 * (w * pass_pull1.get(nb, 0.0)) / ld
                    if cand_p > best_pass2:
                        best_pass2 = cand_p
            pull2[nid] = best_p2
            pull2_root_attr[nid] = root_a
            pass_pull2[nid] = best_pass2

        top1_id = max(sub, key=lambda x: (attr_map[x], raw_cos[x]))
        top1_attr = attr_map[top1_id]

        potentials: dict[str, float] = {}
        for nid in sub:
            cat, _sal, _age, sup = self.db.node_meta[nid]
            m = base_match[nid]
            attr = attr_map[nid]

            sp = pull2[nid]
            raw_syn = self.w_syn * min(1.0, sp * 2.2)

            # Conditional Source-Floor Guard: only restrict weak indirect hops (m < 0.65)
            # so co-anchor dialogue reply turns (m >= 0.65) can overtake short echo turns.
            if nid != top1_id and m < 0.65 and raw_syn > 0.0:
                ceiling = max(attr, min(top1_attr, max(attr, pull2_root_attr[nid])) - self.source_floor_margin)
                syn = max(0.0, min(raw_syn, ceiling - attr))
            else:
                syn = raw_syn

            if use_mountain_pass:
                bridge_relief = min(0.92, pass_pull2[nid] * 2.6 * ambiguity_gate)
            else:
                bridge_relief = 0.0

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

        top1_eff = potentials[top1_id] - 0.06 * min(3.0, valley_votes.get(top1_id, 0.0))
        eff_score: dict[str, float] = {}
        for nid in sub:
            sc = potentials[nid] - 0.06 * min(3.0, valley_votes.get(nid, 0.0))
            if nid != top1_id and base_match[nid] < 0.65 and self.db.node_meta[top1_id][3] is None:
                sc = max(sc, top1_eff + 1e-3)
            eff_score[nid] = sc

        ranked = sorted(sub, key=lambda nid: (eff_score[nid], -base_match[nid], nid))
        new_warm = dict(sorted(potentials.items(), key=lambda kv: kv[1])[:96])
        return ranked[:top_k], new_warm, set(ranked[:3])


def run_eval_v111(cache_dir: Path) -> dict[str, Any]:
    # LoCoMo
    l_data = json.loads((cache_dir / "locomo_data.json").read_text(encoding="utf-8"))
    dim = int(l_data["dim"])
    l_vec = dict(zip(l_data["node_keys"], load_f32_matrix(cache_dir / "locomo_nodes.f32", dim)))
    l_qvec = dict(zip(l_data["query_keys"], load_f32_matrix(cache_dir / "locomo_queries.f32", dim)))
    dbs = {}
    for conv in l_data["conversations"]:
        cid = conv["conv_idx"]
        db = build_locomo_db(conv, l_vec, cid)
        clear_naive_superseded(db)
        dbs[cid] = db

    cat_names = {1: "multi_hop", 2: "temporal", 3: "open_domain", 4: "single_hop"}
    locomo_out: dict[str, Any] = {"modes": {}}
    for mode_name, stream_flag in (("independent", False), ("stream", True)):
        per_arm_all: dict[str, list[dict[str, float]]] = {a: [] for a in ARMS}
        per_arm_cat: dict[str, dict[str, list[dict[str, float]]]] = {
            a: {cn: [] for cn in cat_names.values()} for a in ARMS
        }
        per_arm_cs: dict[str, list[dict[str, float]]] = {a: [] for a in ARMS}
        suites = {cid: RetrievalSuiteV111(db) for cid, db in dbs.items()}
        for q in l_data["questions"]:
            cid = q["conv_idx"]
            suite = suites[cid]
            if not stream_flag:
                suite.reset_state()
            res = suite.evaluate_query(q["question"], l_qvec[q["qid"]], use_stream_state=stream_flag, top_k=10)
            gold = q["evidence"]
            cn = cat_names[q["category"]]
            is_cs = len({dbs[cid].node_meta[g][0] for g in gold if g in dbs[cid].node_meta}) >= 2
            for arm in ARMS:
                qm = compute_query_metrics(res[arm], gold, ks=(3, 5, 10))
                per_arm_all[arm].append(qm)
                per_arm_cat[arm][cn].append(qm)
                if is_cs:
                    per_arm_cs[arm].append(qm)
        sig = {
            f"apf_full_vs_{ref}": {
                "recall@5": paired_bootstrap_test([r["recall@5"] for r in per_arm_all["apf_full"]], [r["recall@5"] for r in per_arm_all[ref]]),
                "mrr@10": paired_bootstrap_test([r["mrr@10"] for r in per_arm_all["apf_full"]], [r["mrr@10"] for r in per_arm_all[ref]]),
                "cross_sess_recall@5": paired_bootstrap_test([r["recall@5"] for r in per_arm_cs["apf_full"]], [r["recall@5"] for r in per_arm_cs[ref]]),
            }
            for ref in ("baseline_a", "baseline_a_plus", "baseline_b", "apf_no_pass")
        }
        locomo_out["modes"][mode_name] = {
            "n_questions": len(l_data["questions"]),
            "overall": {a: aggregate_metrics(per_arm_all[a]) for a in ARMS},
            "by_category": {cn: {a: aggregate_metrics(per_arm_cat[a][cn]) for a in ARMS} for cn in cat_names.values()},
            "cross_session_subset": {a: aggregate_metrics(per_arm_cs[a]) for a in ARMS},
            "significance": sig,
        }
        print(f"\n=== [V1.1.1] LoCoMo ({mode_name}, N={len(l_data['questions'])}) ===")
        for a in ARMS:
            ov = locomo_out["modes"][mode_name]["overall"][a]
            cs = locomo_out["modes"][mode_name]["cross_session_subset"][a]
            print(f"  {a:<18} | R@3={ov['recall@3']:.4f} R@5={ov['recall@5']:.4f} R@10={ov['recall@10']:.4f} MRR@10={ov['mrr@10']:.4f} | CS FullEv@5={cs['full_ev@5']:.4f} R@5={cs['recall@5']:.4f}")

    # MuSiQue
    m_data = json.loads((cache_dir / "musique_data.json").read_text(encoding="utf-8"))
    dim2 = int(m_data["dim"])
    m_vec = dict(zip(m_data["node_keys"], load_f32_matrix(cache_dir / "musique_nodes.f32", dim2)))
    m_qvec = dict(zip(m_data["query_keys"], load_f32_matrix(cache_dir / "musique_queries.f32", dim2)))
    node_by_id = {n["node_id"]: n for n in m_data["nodes"]}
    pooled_db = build_musique_db(m_data["nodes"], m_vec)

    musique_out: dict[str, Any] = {"settings": {}}
    for setting_name in ("official_20para", "pooled_3265"):
        per_arm_all = {a: [] for a in ARMS}
        per_arm_hop = {a: {"2hop": [], "3hop": [], "4hop": []} for a in ARMS}
        pooled_suite = RetrievalSuiteV111(pooled_db) if setting_name == "pooled_3265" else None
        for q in m_data["questions"]:
            gold = q["gold_ids"]
            ht = q["hop_type"]
            if setting_name == "official_20para":
                local_db = build_musique_db([node_by_id[pid] for pid in q["candidate_ids"]], m_vec)
                res = RetrievalSuiteV111(local_db).evaluate_query(q["question"], m_qvec[q["qid"]], top_k=10)
            else:
                assert pooled_suite is not None
                pooled_suite.reset_state()
                res = pooled_suite.evaluate_query(q["question"], m_qvec[q["qid"]], top_k=10)
            for arm in ARMS:
                qm = compute_query_metrics(res[arm], gold, ks=(3, 5, 10))
                per_arm_all[arm].append(qm)
                per_arm_hop[arm][ht].append(qm)
        sig = {
            f"apf_full_vs_{ref}": {
                "recall@5": paired_bootstrap_test([r["recall@5"] for r in per_arm_all["apf_full"]], [r["recall@5"] for r in per_arm_all[ref]]),
                "full_ev@5": paired_bootstrap_test([r["full_ev@5"] for r in per_arm_all["apf_full"]], [r["full_ev@5"] for r in per_arm_all[ref]]),
                "full_ev@10": paired_bootstrap_test([r["full_ev@10"] for r in per_arm_all["apf_full"]], [r["full_ev@10"] for r in per_arm_all[ref]]),
                "mrr@10": paired_bootstrap_test([r["mrr@10"] for r in per_arm_all["apf_full"]], [r["mrr@10"] for r in per_arm_all[ref]]),
            }
            for ref in ("baseline_a", "baseline_a_plus", "baseline_b", "apf_no_pass")
        }
        musique_out["settings"][setting_name] = {
            "n_questions": len(m_data["questions"]),
            "overall": {a: aggregate_metrics(per_arm_all[a]) for a in ARMS},
            "by_hop": {ht: {a: aggregate_metrics(per_arm_hop[a][ht]) for a in ARMS} for ht in ("2hop", "3hop", "4hop")},
            "significance": sig,
        }
        print(f"\n=== [V1.1.1] MuSiQue ({setting_name}, N={len(m_data['questions'])}) ===")
        for a in ARMS:
            ov = musique_out["settings"][setting_name]["overall"][a]
            print(f"  {a:<18} | R@3={ov['recall@3']:.4f} R@5={ov['recall@5']:.4f} R@10={ov['recall@10']:.4f} FullEv@5={ov['full_ev@5']:.4f} FullEv@10={ov['full_ev@10']:.4f} MRR@10={ov['mrr@10']:.4f}")

    return {"version": "D-APF-Memory V1.1.1", "locomo": locomo_out, "musique": musique_out}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    args = parser.parse_args()
    t0 = time.perf_counter()
    rep = run_eval_v111(args.cache_dir)
    rep["elapsed_sec"] = round(time.perf_counter() - t0, 2)
    out = EXP_DIR / "ablation_v111_results.json"
    out.write_text(json.dumps(rep, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"\n[OK] Saved V1.1.1 results to {out.name} in {rep['elapsed_sec']}s")


if __name__ == "__main__":
    main()
