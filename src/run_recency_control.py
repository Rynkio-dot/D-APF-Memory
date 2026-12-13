"""Skeptical Control Experiment: RAG + Time Recency Weighting vs D-APF-Memory V1.1.1 / V2.0.0.

Directly tests whether the dramatic LongMemEval knowledge-update jump (47.44% -> 84.62%)
can be replicated trivially by `RAG + Recency` weighting, and quantifies the exact Pareto
trade-off on:
  1. LongMemEval `knowledge-update` (N=78)
  2. LongMemEval Non-Update Control (N=78: 40 single-session-user + 38 temporal-reasoning,
     plus early-half vs late-half session breakdown)
  3. LoCoMo Independent (N=500, multi-session dialogue memory)

Also audits the raw BGE cosine gap distribution `cos(new) - cos(old)` across the 78 KU pairs
so the user sees the exact underlying geometry with zero spin.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from datetime import datetime
from pathlib import Path
from typing import Any

from run_public_ablation import (
    DEFAULT_CACHE_DIR,
    EXP_DIR,
    aggregate_metrics,
    compute_query_metrics,
    dot,
    load_f32_matrix,
    paired_bootstrap_test,
)
from run_longmemeval_conflict import avg_dict, eval_ctrl_metrics, eval_ku_metrics, turns_to_sessions


def parse_lme_date(dt_str: str) -> float:
    """Parse '2023/05/23 (Tue) 13:01' into epoch days (fallback 0.0)."""
    try:
        head = dt_str.split("(")[0].strip()
        return datetime.strptime(head, "%Y/%m/%d").timestamp() / 86400.0
    except Exception:
        return 0.0


def run_longmemeval_recency(cache_dir: Path) -> dict[str, Any]:
    data = json.loads((cache_dir / "longmemeval_data.json").read_text(encoding="utf-8"))
    dim = int(data["dim"])
    turn_vecs = load_f32_matrix(cache_dir / "longmemeval_turns.f32", dim)
    q_vecs = load_f32_matrix(cache_dir / "longmemeval_queries.f32", dim)

    # Load frozen APF V1.1.1 results for direct side-by-side comparison
    apf_prev = json.loads((EXP_DIR / "longmemeval_conflict_v111_results.json").read_text(encoding="utf-8"))

    linear_betas = (0.0, 0.01, 0.02, 0.03, 0.05, 0.08, 0.12, 0.20)
    exp_configs = ((0.03, 14.0), (0.05, 14.0), (0.08, 14.0), (0.05, 30.0), (0.10, 30.0))
    # Production tie-breaker: within top-5 cosine candidates, prefer newer if within cosine delta
    tie_deltas = (0.02, 0.05, 0.10)

    methods: list[str] = (
        [f"rag_lin_b{b:.2f}" for b in linear_betas]
        + [f"rag_exp_b{b:.2f}_t{int(tau)}" for b, tau in exp_configs]
        + [f"rag_top5tie_d{d:.2f}" for d in tie_deltas]
    )

    ku_rows: dict[str, list[dict[str, float]]] = {m: [] for m in methods}
    ctrl_rows: dict[str, list[dict[str, float]]] = {m: [] for m in methods}
    ctrl_early_rows: dict[str, list[dict[str, float]]] = {m: [] for m in methods}
    ctrl_late_rows: dict[str, list[dict[str, float]]] = {m: [] for m in methods}
    ctrl_ssu_rows: dict[str, list[dict[str, float]]] = {m: [] for m in methods}
    ctrl_tmp_rows: dict[str, list[dict[str, float]]] = {m: [] for m in methods}

    cos_gaps: list[float] = []  # best_cos(new_session) - best_cos(old_session)
    date_gaps_days: list[float] = []

    for q_idx, q in enumerate(data["questions"]):
        qv = q_vecs[q_idx]
        turns = q["turns"]
        max_s = max((int(t["session_order"]) for t in turns), default=1) or 1
        turn_days = [parse_lme_date(t["date"]) for t in turns]
        max_day = max(turn_days) if turn_days else 0.0

        # Compute raw cosine & unique turn IDs
        scored_base: list[tuple[str, float, float, float, str]] = []
        sess_best_cos: dict[str, float] = {}
        sess_day: dict[str, float] = {}
        for pos, t in enumerate(turns):
            sid = t["session_id"]
            uid = f"{sid}::s{t['session_order']}::u{t['turn_idx']}::{pos}"
            c = dot(turn_vecs[t["vec_idx"]], qv)
            lin_rec = float(t["session_order"]) / float(max_s)
            age_d = max(0.0, max_day - turn_days[pos])
            scored_base.append((uid, c, lin_rec, age_d, sid))
            if c > sess_best_cos.get(sid, -9.0):
                sess_best_cos[sid] = c
            sess_day[sid] = turn_days[pos]

        if q["question_type"] == "knowledge-update":
            old_sid = q["old_session_id"]
            new_sid = q["latest_session_id"]
            cos_gaps.append(sess_best_cos.get(new_sid, 0.0) - sess_best_cos.get(old_sid, 0.0))
            date_gaps_days.append(max(0.0, sess_day.get(new_sid, 0.0) - sess_day.get(old_sid, 0.0)))

        # Pre-sort by pure cosine for top5 tie-breaker
        by_cos = sorted(scored_base, key=lambda x: (-x[1], x[0]))

        # Evaluate all recency variants
        for b in linear_betas:
            m = f"rag_lin_b{b:.2f}"
            if b == 0.0:
                ranked = [x[0] for x in by_cos[:30]]
            else:
                ranked = [x[0] for x in sorted(scored_base, key=lambda x: (-(x[1] + b * x[2]), x[0]))[:30]]
            _record(q, ranked, m, max_s, ku_rows, ctrl_rows, ctrl_early_rows, ctrl_late_rows, ctrl_ssu_rows, ctrl_tmp_rows)

        for b, tau in exp_configs:
            m = f"rag_exp_b{b:.2f}_t{int(tau)}"
            ranked = [
                x[0]
                for x in sorted(scored_base, key=lambda x: (-(x[1] + b * math.exp(-x[3] / tau)), x[0]))[:30]
            ]
            _record(q, ranked, m, max_s, ku_rows, ctrl_rows, ctrl_early_rows, ctrl_late_rows, ctrl_ssu_rows, ctrl_tmp_rows)

        for d in tie_deltas:
            m = f"rag_top5tie_d{d:.2f}"
            # Take top-5 distinct sessions by cosine; among those within `d` of top-1 cosine, sort by recency desc
            top_cands: list[tuple[str, float, float, str]] = []
            seen_s: set[str] = set()
            for uid, c, lin_rec, _age, sid in by_cos:
                if sid not in seen_s:
                    seen_s.add(sid)
                    top_cands.append((uid, c, lin_rec, sid))
                    if len(top_cands) >= 10:
                        break
            top1_c = top_cands[0][1]
            near = [x for x in top_cands[:5] if top1_c - x[1] <= d]
            far = [x for x in top_cands[:5] if top1_c - x[1] > d]
            near.sort(key=lambda x: (-x[2], -x[1]))
            reordered = near + far + top_cands[5:]
            ranked = [x[0] for x in reordered]
            _record(q, ranked, m, max_s, ku_rows, ctrl_rows, ctrl_early_rows, ctrl_late_rows, ctrl_ssu_rows, ctrl_tmp_rows)

    cos_gaps_sorted = sorted(cos_gaps)
    n_g = len(cos_gaps_sorted)
    gap_stats = {
        "n": n_g,
        "mean_cos_new_minus_old": round(sum(cos_gaps) / n_g, 4),
        "p25": round(cos_gaps_sorted[n_g // 4], 4),
        "median": round(cos_gaps_sorted[n_g // 2], 4),
        "p75": round(cos_gaps_sorted[(3 * n_g) // 4], 4),
        "frac_new_gt_old": round(sum(1 for g in cos_gaps if g > 0) / n_g, 4),
        "frac_abs_gap_lt_005": round(sum(1 for g in cos_gaps if abs(g) < 0.05) / n_g, 4),
        "frac_old_beats_new_by_gt_005": round(sum(1 for g in cos_gaps if g < -0.05) / n_g, 4),
        "mean_date_gap_days": round(sum(date_gaps_days) / len(date_gaps_days), 2),
    }

    out = {
        "cos_gap_audit": gap_stats,
        "apf_v111_reference": {
            "knowledge_update": apf_prev["knowledge_update"]["summary"],
            "non_update_control": apf_prev["non_update_control"]["summary"],
        },
        "recency_baselines": {
            m: {
                "knowledge_update": avg_dict(ku_rows[m]),
                "non_update_control": avg_dict(ctrl_rows[m]),
                "ctrl_early_half": avg_dict(ctrl_early_rows[m]),
                "ctrl_late_half": avg_dict(ctrl_late_rows[m]),
                "ctrl_ssu": avg_dict(ctrl_ssu_rows[m]),
                "ctrl_temporal": avg_dict(ctrl_tmp_rows[m]),
            }
            for m in methods
        },
        "counts": {
            "ku": len(ku_rows[methods[0]]),
            "ctrl_total": len(ctrl_rows[methods[0]]),
            "ctrl_early_half": len(ctrl_early_rows[methods[0]]),
            "ctrl_late_half": len(ctrl_late_rows[methods[0]]),
            "ctrl_ssu": len(ctrl_ssu_rows[methods[0]]),
            "ctrl_temporal": len(ctrl_tmp_rows[methods[0]]),
        },
    }

    print("=== LongMemEval KU Raw Cosine Gap Audit (cos_new - cos_old) ===")
    print(json.dumps(gap_stats, indent=2))
    print("\n=== LongMemEval: RAG + Time Recency Sweep vs D-APF-Memory V1.1.1 ===")
    print(
        f"{'Method':<22} | {'KU Lat@1':>8} {'KU Trap@1':>9} {'KU Win':>7} {'KU MRR':>7} | "
        f"{'Ctrl R@1':>8} {'Ctrl R@5':>8} {'Ctrl MRR':>8} | {'Early R@1':>9} {'Late R@1':>8}"
    )
    print("-" * 116)
    for m in methods:
        ku = out["recency_baselines"][m]["knowledge_update"]
        ct = out["recency_baselines"][m]["non_update_control"]
        er = out["recency_baselines"][m]["ctrl_early_half"]
        lt = out["recency_baselines"][m]["ctrl_late_half"]
        print(
            f"{m:<22} | {ku['latest@1']:>8.4f} {ku['outdated_trap@1']:>9.4f} {ku['update_win']:>7.4f} {ku['latest_mrr@10']:>7.4f} | "
            f"{ct['recall@1']:>8.4f} {ct['recall@5']:>8.4f} {ct['mrr@10']:>8.4f} | {er['recall@1']:>9.4f} {lt['recall@1']:>8.4f}"
        )
    print("-" * 116)
    for a in ("apf_no_conflict", "apf_unsup_conflict", "apf_oracle_bound"):
        ku = apf_prev["knowledge_update"]["summary"][a]
        ct = apf_prev["non_update_control"]["summary"][a]
        print(
            f"{a:<22} | {ku['latest@1']:>8.4f} {ku['outdated_trap@1']:>9.4f} {ku['update_win']:>7.4f} {ku['latest_mrr@10']:>7.4f} | "
            f"{ct['recall@1']:>8.4f} {ct['recall@5']:>8.4f} {ct['mrr@10']:>8.4f} | {'(see rep)':>9} {'(see rep)':>8}"
        )
    return out


def _record(
    q: dict[str, Any],
    ranked: list[str],
    m: str,
    max_s: int,
    ku_rows: dict[str, list[dict[str, float]]],
    ctrl_rows: dict[str, list[dict[str, float]]],
    ctrl_early_rows: dict[str, list[dict[str, float]]],
    ctrl_late_rows: dict[str, list[dict[str, float]]],
    ctrl_ssu_rows: dict[str, list[dict[str, float]]],
    ctrl_tmp_rows: dict[str, list[dict[str, float]]],
) -> None:
    if q["question_type"] == "knowledge-update":
        ku_rows[m].append(eval_ku_metrics(ranked, q["old_session_id"], q["latest_session_id"]))
    else:
        cm = eval_ctrl_metrics(ranked, q["answer_session_ids"])
        ctrl_rows[m].append(cm)
        if q["question_type"] == "single-session-user":
            ctrl_ssu_rows[m].append(cm)
        else:
            ctrl_tmp_rows[m].append(cm)
        # Check average chronological position of gold sessions (early half vs late half of memory)
        sid_orders = {t["session_id"]: int(t["session_order"]) for t in q["turns"]}
        gold_pos = [sid_orders.get(s, 0) / float(max_s) for s in q["answer_session_ids"]]
        avg_pos = sum(gold_pos) / max(1, len(gold_pos))
        if avg_pos < 0.5:
            ctrl_early_rows[m].append(cm)
        else:
            ctrl_late_rows[m].append(cm)


def run_locomo_recency(cache_dir: Path) -> dict[str, Any]:
    data = json.loads((cache_dir / "locomo_data.json").read_text(encoding="utf-8"))
    dim = int(data["dim"])
    vec_map = dict(zip(data["node_keys"], load_f32_matrix(cache_dir / "locomo_nodes.f32", dim)))
    q_vec_map = dict(zip(data["query_keys"], load_f32_matrix(cache_dir / "locomo_queries.f32", dim)))

    conv_turns: dict[int, list[tuple[str, list[float], float]]] = {}
    for conv in data["conversations"]:
        cid = conv["conv_idx"]
        turns = conv["turns"]
        max_s = max((int(t["session_order"]) for t in turns), default=1) or 1
        conv_turns[cid] = [
            (t["node_id"], vec_map[f"{cid}::{t['node_id']}"], float(t["session_order"]) / float(max_s))
            for t in turns
        ]

    betas = (0.0, 0.02, 0.03, 0.05, 0.08, 0.12, 0.20)
    per_b: dict[str, list[dict[str, float]]] = {f"rag_lin_b{b:.2f}": [] for b in betas}

    for q in data["questions"]:
        cid = q["conv_idx"]
        qv = q_vec_map[q["qid"]]
        gold = q["evidence"]
        scored = [(nid, dot(v, qv), rec) for nid, v, rec in conv_turns[cid]]
        for b in betas:
            key = f"rag_lin_b{b:.2f}"
            ranked = [nid for nid, _c, _r in sorted(scored, key=lambda x: (-(x[1] + b * x[2]), x[0]))[:10]]
            per_b[key].append(compute_query_metrics(ranked, gold, ks=(3, 5, 10)))

    v111 = json.loads((EXP_DIR / "ablation_v111_results.json").read_text(encoding="utf-8"))
    apf_ref = v111["locomo"]["modes"]["independent"]["overall"]["apf_full"]

    print("\n=== LoCoMo (N=500 Independent): RAG + Time Recency vs D-APF-Memory V1.1.1 ===")
    out = {"recency": {}, "apf_v111_ref": apf_ref}
    for b in betas:
        key = f"rag_lin_b{b:.2f}"
        agg = aggregate_metrics(per_b[key])
        out["recency"][key] = agg
        print(f"  {key:<18} | R@3={agg['recall@3']:.4f} R@5={agg['recall@5']:.4f} R@10={agg['recall@10']:.4f} MRR@10={agg['mrr@10']:.4f}")
    print(f"  {'apf_full (V1.1.1)':<18} | R@3={apf_ref['recall@3']:.4f} R@5={apf_ref['recall@5']:.4f} R@10={apf_ref['recall@10']:.4f} MRR@10={apf_ref['mrr@10']:.4f}")
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    args = parser.parse_args()
    t0 = time.perf_counter()
    lme = run_longmemeval_recency(args.cache_dir)
    loc = run_locomo_recency(args.cache_dir)
    report = {
        "version": "D-APF-Memory V2.0.0 · Skeptical Recency Control",
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "longmemeval": lme,
        "locomo": loc,
    }
    out_path = EXP_DIR / "recency_control_results.json"
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"\n[OK] Saved recency control results to {out_path.name} in {report['elapsed_sec']}s")


if __name__ == "__main__":
    main()
