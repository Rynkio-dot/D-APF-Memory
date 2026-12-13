# D-APF-Memory: Technical Stack, Core Algorithms, and Reproducibility Guide

**English** | [简体中文](GUIDE_zh.md)

> **Purpose**: This guide provides a complete engineering and mathematical specification of **D-APF-Memory** (Dynamic Artificial Potential Field Memory), covering its storage stack, strictly unsupervised zero-leakage graph construction, full potential-field equations, SOTA comparison protocols, and reproducibility boundaries.
> **Version**: **`D-APF-Memory V2.1.0`** · Overview: [`README.md`](README.md) · Changelog: [`version/CHANGELOG.md`](version/CHANGELOG.md)

---

## 1. Engineering Stack and Design Constraints

D-APF-Memory is designed for **consumer single-machine edge deployment (8 GB VRAM budget, sub-5 ms pure-CPU online retrieval, zero external vector or graph servers)**:

| Layer | Technology | Rationale & Hard Constraints |
| --- | --- | --- |
| **Storage & Graph Store** | Python stdlib `sqlite3` (single-file disk-backed **WAL mode**) | Zero Neo4j / Milvus / Qdrant dependency; `PRAGMA journal_mode=WAL`, `mmap_size=256MB`, `cache_size=64MB` deliver low-latency concurrent reads/writes |
| **Inverted & Adjacency Indexes** | `WITHOUT ROWID` clustered tables + covering index `idx_syn_src_w(src, weight DESC, dst, age_days)` | `node_keywords(keyword, node_id)` enables B-Tree clustered posting scans; bi-directional edge storage eliminates `UNION ALL` and supports Index-Only Top-$d$ neighbor scans |
| **Dense Encoder (Offline)** | `BAAI/bge-small-en-v1.5` (33M params, 384-d, CLS + L2 norm) | Strong modern neural baseline for RAG; used offline/per-query only (`0 MB` VRAM required by the APF retrieval layer) |
| **Optional Neural Reranker** | `cross-encoder/ms-marco-MiniLM-L-6-v2` (22.7M params, 90.9 MB) | Evaluated both as a standalone 2-stage SOTA competitor and as an optional synergy stage (`15.4 ms` GPU fp16 / `73 MB` VRAM) |
| **Vector Cache Format** | Raw little-endian `float32` binary (`.f32`, read via stdlib `array('f')`) | Decouples PyTorch encoding from pure-Python retrieval; scripts importing `torch` strictly avoid importing `numpy` to prevent OpenMP runtime collisions on Windows |
| **Online Retrieval Engine** | Pure Python 3.10+ standard library (`math`, `sqlite3`, `array`, `re`, `collections`) | Zero runtime third-party dependencies; portable across platforms and directly embeddable |

---

## 2. Zero-Leakage Unsupervised Graph Construction

To eliminate any possibility of answer leakage, all benchmark memory graphs are built **offline from corpus text alone, completely blind to questions and gold labels**:

### 2.1 Unsupervised IDF Keyword Extraction
- Tokenize each memory node via `[A-Za-z][A-Za-z0-9'-]{2,}`, remove standard English stopwords, and compute corpus IDF:
  $$\text{IDF}(w) = \ln\!\left(\frac{N + 1}{\text{df}(w) + 1}\right) + 1$$
- Index the top-12/14 highest-IDF tokens per node into `node_keywords`, and compute normalized information density `salience` to separate informative turns from short conversational echoes.

### 2.2 Three Unsupervised Synapse Types
1. **Temporal / Discourse Adjacency** (LoCoMo / LongMemEval): intra-session edges $(t_i, t_{i+1})$ ($w=0.78$) and $(t_i, t_{i+2})$ ($w=0.48$) capturing Q&A and elaboration continuity.
2. **Structural & Lexical Bridges**:
   - Encyclopedic multi-hop (MuSiQue): unsupervised Wikipedia title-mention bridge ($w=0.92$) whenever paragraph $A$ mentions paragraph $B$'s title ($\text{len} \ge 4$);
   - Cross-session / cross-title rare-IDF bridges: top-3 cross-category pairs sharing $\ge 2$ high-IDF tokens ($w \in [0.42, 0.88]$).
3. **Cross-Category Semantic Bridges**: top-2/3 cross-session/cross-title neighbors with BGE cosine $\ge 0.70\text{–}0.76$ ($w = \cos$).

### 2.3 Read-Time Half-Life Synaptic Pruning
Effective edge weights decay dynamically at read time:
$$w_{\text{eff}}(u,v) = w_{uv} \cdot 2^{-\Delta t / T_{1/2}}$$
Edges falling below `prune_floor = 0.15` are pruned automatically.

### 2.4 Unsupervised Conflict / Supersede Detector (LongMemEval)
For strictly later cross-session turn pairs $(u, v)$ ($\text{session}(v) > \text{session}(u)$), a directed supersede candidate $u \xrightarrow{\text{supersedes}} v$ is created only when:
1. **Shared Factual Core**: $\cos(\mathbf{e}_u, \mathbf{e}_v) \ge 0.72$, $\ge 2$ shared content tokens with total IDF $\ge 5.0$, and non-duplicate text ($\text{Jaccard} < 0.82$);
2. **State-Change Cue or Quantitative Mutation**: turn $v$ contains universal English update cues (`now`, `switched`, `changed`, `updated`, `no longer`, `beat`, etc.) **or** both turns contain differing numeric quantities ($\cos \ge 0.76$).

---

## 3. Mathematical Specification of D-APF-Memory (`V0.1.0 → V2.1.0`)

### 3.1 Step 1: Bounded 3-Way Local Subgraph Extraction ($V_{\text{sub}}$)
To guarantee sub-5 ms CPU latency at 100,000 nodes, retrieval never scans the full table. A bounded local subgraph ($|V_{\text{sub}}| \le 260\text{–}320$) is assembled via the union of:
1. **SQLite Inverted Seed Drop** (ordered rarest `df ASC` first);
2. **Semantic / Mood-Bucket Coarse Anchors** (indexed `nodes(category, mood_bucket, salience DESC)` at 100k scale—zero $O(N)$ scan);
3. **Residual Warmth Pool** (top-12 deepest valleys from `prev_potential`).

Seeds are deterministically ordered by `(-raw_cos[nid], nid)` and expanded for at most 2 bounded hops (top-8 neighbors at hop-1, top-4 at hop-2, hard-capped at $|V_{\text{sub}}|$), then fetched into memory in a single batched SQLite `IN` query.

### 3.2 Step 2: Query-Relative Cosine Normalization
Because `bge-small-en-v1.5` assigns unrelated pairs a floor cosine of `~0.45–0.55`, raw cosine is monotonically rescaled per query relative to the 25th-percentile floor $\mu_{25}$:
$$s_{\text{vec}}(v, q) = \text{clamp}_{[0,1]}\!\left(\frac{\cos(\mathbf{e}_v, \mathbf{e}_q) - \mu_{25}}{\max(\epsilon,\; s_{\max} - \mu_{25})}\right)$$
Hybrid attraction: $m(v, q) = 0.85\,s_{\text{vec}}(v, q) + 0.15\,s_{\text{kw}}(v, q)$ (all ablations also report pure-vector $w_{\text{kw}}=0$ controls). Active query category $c_q$ is inferred unsupervised from the Top-1 anchor.

### 3.3 Step 3: Anchor-Gated Sparse Max-Bridge Pull (Solving Hub Explosion)
Unnormalized neighbor summation (`V0.1.0`) suffers severe hub drowning in large graphs. From `V0.2.0` onward, only high-confidence active anchors ($m(u) > \tau_a = 0.55$) radiate sparse max-bridge gravity with log-degree hub damping:
$$\text{Pull}_1(v) = \max_{u \in N(v)}\left( w_{uv}\,\frac{\max(0,\, m(u) - \tau_a)}{1 - \tau_a}\,\frac{1}{\log_2(2 + \deg(v))} \right)$$
$$\text{Pull}_2(v) = \max\!\left(\text{Pull}_1(v),\; 0.70 \max_{u \in N(v)} \frac{w_{uv}\,\text{Pull}_1(u)}{\log_2(2 + \deg(v))}\right)$$
A strong-bridge counterpart $\text{PassPull}_2(v)$ restricts edges to $w_{uv} \ge 0.65$ for surgical Mountain Pass opening.

### 3.4 Step 4: Five-Term Dynamic Potential Field $U(v, t)$
Lower potential = deeper gravity valley (recalled); higher potential = repulsion mountain (suppressed):
$$U(v, t) = -\text{Attr}(v) - \text{Syn}(v) - \text{UpdateBoost}(v) + \text{Rep}(v) + \text{Warm}(v, t-1)$$

1. **Direct Gravity Valley**: $\text{Attr}(v) = w_{\text{attr}}\, m(v, q)\, (0.85 + 0.15\,\text{sal}(v))$, with $w_{\text{attr}} = 2.40 > w_{\text{syn}} = 1.15$.
2. **Synapse Pull + Source-Floor Monotonicity Guard**:
   - Raw pull: $\text{Syn}_{\text{raw}}(v) = w_{\text{syn}}\,\min(1.0,\; 2.2\,\text{Pull}_2(v))$;
   - **Source-Floor Guard**: prevents an indirectly pulled neighbor from exceeding its source anchor's direct depth $\text{Attr}(u) - 0.15$:
     - *Strict mode (`V1.1.0`, encyclopedic corpora)*: guards all non-Top-1 nodes (`+3.10%` MRR@10 on MuSiQue 3,265);
     - *Conditional mode (`V1.1.1`, conversational memory)*: guards weak indirect hops ($m < 0.65$) while allowing adjacent high-match dialogue reply turns to overtake short question/echo turns.
3. **Off-Topic Repulsion Mountain + Ambiguity-Gated Mountain Pass**:
   - Query ambiguity gate from top-2 raw cosine margin $\Delta_{\text{top}} = \cos_1 - \cos_2$:
     $$g_{\text{amb}} = 1.0 - 0.45\,\text{clamp}_{[0,1]}\!\left(\frac{\Delta_{\text{top}} - 0.02}{0.06}\right)$$
   - Mountain Pass relief: $\text{bridge\_relief}(v) = \min\!\big(0.92,\; 2.6\,\text{PassPull}_2(v)\,g_{\text{amb}}\big)$;
   - Mismatch repulsion: $\text{Rep}_{\text{mis}}(v) = w_{\text{rep}}\,(1 - m(v,q))\,c_{\text{cat}}\,(1 - \text{bridge\_relief}(v))$ ($c_{\text{cat}}=0.65$ cross-category, $0.10$ same-category).
4. **Co-Activated Conflict Repulsion Mountain + Directed Update Transfer**:
   - Fires **only** when both ends of $u \xrightarrow{\text{supersedes}} v$ co-activate inside $V_{\text{sub}}$ ($\max(m_u,m_v)\ge 0.45$, $\min(m_u,m_v)\ge 0.20$):
     $$\text{Rep}_{\text{conf}}(u) = 1.65\cdot\text{conf}_{uv},\quad \text{UpdateBoost}(v) = 0.65\cdot\text{conf}_{uv}\cdot\max(m_u,m_v)$$
   - Unlike global time-recency tilting, un-updated early memories remain completely flat and undamaged (`Early R@1 = 68.23%`, 0.0% loss vs pure RAG).
5. **Continuity-Gated Cross-Turn Warmth**:
   $$g_{\text{cont}} = \text{clamp}_{[0,1]}\!\left(\frac{\cos(\mathbf{e}_{q_t}, \mathbf{e}_{q_{t-1}}) - 0.55}{0.45}\right),\quad \lambda_{\text{eff}} = \lambda_{\text{warm}}\,g_{\text{cont}}$$
   Carries context across continuous dialogue turns while automatically zeroing out on unrelated topic jumps.

### 3.5 Step 5: Constrained Multi-Ball APF Gradient Descent
Search balls are released strictly from `Top-5 anchors ∪ Top-2 warm valleys ∪ 1-hop anchor neighbors`, rolling greedily along edges maximizing potential descent $U(nb) - 0.10\,w_{cur,nb}$ for up to 5 steps (strict decrease $U(nb) < U(cur) - 10^{-4}$). Final ranking combines basin depth with multi-ball convergence votes $U(v) - 0.06\,\min(3.0, \text{votes}(v))$, followed by co-recall synapse reinforcement (`+0.03`) in SQLite WAL.

---

## 4. Baselines, Ablations, and Statistical Testing

- **Core 4-Way Ablation + 2 Controls**: Pure BGE RAG (`A`), Hybrid Vector+IDF RAG (`A+`), Symmetric-Laplacian Static Diffusion (`B`, $D^{-1/2} A D^{-1/2}$, $\alpha=0.30$), APF No-Mountain-Pass, APF Full, and APF Full Pure-Vec (`0%` lexical weight).
- **16-Arm Skeptical Recency Control**: Linear recency (`beta = 0.00..0.20`), exponential date decay (`tau = 14d/30d`), and Top-5 cosine tie-breakers (`delta = 0.02/0.05/0.10`).
- **SOTA Comparisons (`V2.1.0`)**: `cross-encoder/ms-marco-MiniLM-L-6-v2` (both `BGE + Reranker` and `APF + Reranker`), HippoRAG-v1/v2 Bipartite Concept-Passage PPR ($\alpha=0.50$, 15 power iterations), and Mem0-style write-time destructive pruning.
- **Significance**: Two-sided paired Bootstrap (2,000 resamples, `seed=20261213`) reporting $\Delta$, 95% CI, and $p$-value.

---

## 5. Reproducibility Audit & Honest Boundaries

- **Determinism**: All dataset/model files are SHA256-frozen in [`results/benchmark_manifest.json`](results/benchmark_manifest.json); all seeds are fixed (`20261213+`); all set traversals before subgraph capping are deterministically sorted (`BIT_EXACT=True` verified across `PYTHONHASHSEED=1` vs `999`).
- **3 Honest Boundaries**:
  1. Fresh reproduction requires downloading public datasets and HuggingFace model weights (verify SHA256 against manifest);
  2. Minor `~1e-6` float32 drift can occur between CUDA GPU and CPU during offline embedding encoding (once `.f32` caches are fixed, downstream Python evaluation is 100% bit-exact);
  3. Absolute CPU milliseconds (`100k P99 = 3.54 ms`) depend on host CPU/SSD speed, while sub-linear $O(1)$ scaling from 10k to 100k is architectural.

---

## Acknowledgments

This architecture was originally inspired during exploratory research on edge continuous cognitive architectures (**Project Elysia**). Implementation, ablation engineering, and documentation polishing received AI assistance (**Gemini**).
