# D-APF-Memory: Dynamic Artificial Potential Field Memory for Multi-Hop Recall and Non-Destructive Conflict Resolution

**English** | [简体中文](README_zh.md)

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25149544.svg)](https://doi.org/10.5281/zenodo.25149544)
[![ORCID](https://img.shields.io/badge/ORCID-0009--0002--6723--7988-A6CE39.svg)](https://orcid.org/0009-0002-6723-7988)
[![Version](https://img.shields.io/badge/artifact-V2.1.0-blue.svg)](version/CHANGELOG.md)
[![Preprint](https://img.shields.io/badge/preprint-v1-informational.svg)](paper/paper.pdf)
[![Runtime](https://img.shields.io/badge/runtime-Pure%20Python%20%2B%20SQLite%20WAL-green.svg)](GUIDE.md)
[![Scale](https://img.shields.io/badge/100k%20Nodes%20CPU%20P99-3.54%20ms-brightgreen.svg)](reports/eval-report-v200-20261213.md)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)

**D-APF-Memory** is a lightweight, single-file, pure-CPU associative memory retrieval architecture that combines **symbolic inverted indexing**, **dynamic Artificial Potential Fields (APF)** from robot motion planning, and **hippocampal synaptic pruning**.

Instead of relying on static vector Top-K retrieval, heavy global PageRank over massive graphs, or destructive write-time LLM rewrites, D-APF-Memory extracts a bounded local subgraph from a disk-backed SQLite WAL database and computes a **dynamic energy landscape** $U(v, t)$ in memory—carving **gravity valleys** for active anchors, raising **repulsion mountains** over off-topic noise and co-activated outdated conflicts, and opening **Mountain Passes** along strong cross-topic bridges.

> **Preprint / Technical Paper**: [`paper/paper.pdf`](paper/paper.pdf) (Zenodo-ready PDF; LaTeX source in [`paper/paper.tex`](paper/paper.tex))
> **Technical & Algorithm Guide**: [English (`GUIDE.md`)](GUIDE.md) | [简体中文 (`GUIDE_zh.md`)](GUIDE_zh.md)

---

## Key Empirical Highlights (856 Blind Questions Across 3 Public Benchmarks + 100k Scale Test)

All benchmarks use frozen fixed-seed splits, strictly unsupervised query-blind graph construction (zero label leakage, zero test-set tuning), and unified `BAAI/bge-small-en-v1.5` (384-d) dense embeddings:

| Evaluation Axis | Public Benchmark | Pure BGE RAG | Symmetric Static Diffusion | HippoRAG-2 (PPR) | BGE + Cross-Encoder (`MiniLM-L6`) | **D-APF-Memory (Pure CPU, 0 MB VRAM)** | **APF + Cross-Encoder (Synergy)** |
| --- | --- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Multi-Session Dialogue** | LoCoMo (500 Qs) `R@5 / MRR@10` | `0.4314 / 0.3907` | `0.4298 / 0.3952` | `0.4745 / 0.4128` | `0.5492 / 0.5231` | **`0.4772 / 0.4211`** (`p<0.0005` vs RAG) | **`0.5698 / 0.5368`** (`R@10 0.6358`) |
| **Multi-Hop (20-Para)** | MuSiQue-dev (200 Qs) `FullEv@5 / MRR` | `37.0% / 0.8853` | `39.0% / 0.8868` | `35.5% / 0.8835` | `27.0% / 0.8931` | **`44.5% / 0.8909`** (`+17.5%` vs Reranker) | — |
| **Hard Multi-Hop Pool** | MuSiQue Pooled 3,265 (200 Qs) `FullEv@5` | `22.5%` | `18.5%` | `21.0%` (`323.8 ms/q`) | `26.0%` | **`34.0%`** (`V0.2`) / **`33.0%`** (`V1.1.0`, `MRR 0.8414`) | `27.5%` (`MRR 0.8789`) |
| **Knowledge Updates** | LongMemEval `knowledge-update` (78 Qs) `Latest@1 / Trap@1` | `47.4% / 50.0%` | `51.3% / 44.9%` | `37.2% / 50.0%` | `56.4% / 42.3%` | **`84.6% / 10.3%`** (`+37.2%, p<0.0005`) | `79.5% / 18.0%` |
| **Non-Update Fidelity** | LongMemEval Control (78 Qs) `Early R@1 / R@5` | `68.2% / 91.5%` | `— / 91.5%` | `62.5% / 95.7%` | `71.4% / 94.0%` | **`68.2% / 90.4%`** (No-Conflict: `71.4% / 92.5%`) | `— / 92.3%` (`MRR 0.9513`) |
| **CPU Latency (100k)** | 100k Nodes / 998,530 Synapses (Disk SQLite WAL) | `236.7 ms` (brute) | — | `>10,000 ms` (est.) | `336.6 ms` (Top-20 CPU) | **Mean `2.79 ms` / P99 `3.54 ms`** (`0 MB VRAM`) | `2.8 ms` CPU + `15.4 ms` GPU |

### Why Not Just `RAG + Time Recency` or `Mem0` Write-Time Deletion?
- **vs 16 `RAG + Time Recency` Variants** ([`reports/eval-recency-control-20261213.md`](reports/eval-recency-control-20261213.md)): In 28.2% of LongMemEval knowledge-update questions, the outdated fact beats the new fact by `> 0.05` cosine similarity. Cranking recency up (`beta=0.20` or Top-5 tie-break `delta=0.10`) still only reaches `73.1%–78.2%` `Latest@1` (below APF's `84.6%`) while **destroying un-updated early memories** (`Early R@1` collapses `68.2% → 34.4%`, LoCoMo `R@5` collapses `43.1% → 22.6%`). APF's localized **Co-Activated Conflict Repulsion Mountain** achieves `84.6%` with **0.0% loss on `Early R@1` (`68.2%`)**.
- **vs Write-Time Destructive Overwrite (`Mem0`-Style)** ([`reports/eval-sota-comparison-v210-20261213.md`](reports/eval-sota-comparison-v210-20261213.md)): Using the exact same unsupervised conflict detector, destructive write-time deletion permanently erases `15.2%` of normal non-update memories (`Ctrl R@5: 91.5% → 76.3%`) while scoring `10.3%` lower on knowledge updates (`74.4% vs 84.6%`).

---

## Repository Layout

```text
D-APF-Memory/
├─ README.md / README_zh.md         # Bilingual project overview & reproduction commands
├─ GUIDE.md / GUIDE_zh.md           # Bilingual technical stack, full math & determinism guide
├─ LICENSE / CITATION.cff           # Apache-2.0 License & Zenodo/GitHub citation metadata
├─ requirements.txt                 # Offline encoding deps (online runtime = Python stdlib only)
├─ paper/                           # Zenodo-ready paper.pdf & LaTeX source paper.tex
├─ src/                             # Benchmark fetchers, zero-leakage ablation, SOTA & 100k scale scripts
├─ results/                         # SHA256 benchmark manifest & raw JSON evaluation evidence
├─ reports/                         # Detailed milestone & control reports (V1.0.0 – V2.1.0)
└─ version/                         # Milestone CHANGELOG.md & SHA256 registry (V0.1.0 – V2.1.0)
```

---

## Quick Reproduction

Online retrieval and the 100k scale benchmark require **Python 3.10+ standard library only** (`sqlite3`, `math`, `array`). Set `APF_CACHE_DIR` (defaults to `<system_temp>/d-apf-memory-cache`) if you want a custom cache path.

```bash
# 1. Fetch & SHA256-verify public benchmarks (LoCoMo, MuSiQue, LongMemEval) and BGE/Cross-Encoder
python -B src/fetch_benchmarks.py
python -B src/fetch_longmemeval.py
python -B src/fetch_reranker.py

# 2. Precompute 384-d BGE embeddings (pure PyTorch, zero numpy to avoid OMP conflicts)
python -B src/precompute_embeddings.py
python -B src/precompute_longmemeval.py

# 3. Run strict 4-way ablations, LongMemEval conflict test, recency control & SOTA baselines
python -B src/run_public_ablation_v111.py
python -B src/run_longmemeval_conflict.py
python -B src/run_recency_control.py
python -B src/run_hipporag_mem0_baselines.py
python -B src/run_reranker_benchmark.py

# 4. Run 10k-100k disk-backed SQLite WAL CPU latency benchmark
python -B src/bench_scale.py --algo v111
```

---

## Acknowledgments

- This research concept was originally inspired during exploratory work on edge continuous cognitive architectures (**Project Elysia**).
- Code implementation, ablation engineering, and documentation polishing received AI assistance (**Gemini**). All experimental hypotheses, evaluation protocols, honest failure audits, and scientific conclusions were validated through reproducible public benchmarks.
