# D-APF-Memory 独立科研迭代日志（CHANGELOG）

> 版本号规则（`V<x>.<y>.<z>`）：
> - `z + 1`：小版本 / 缺陷外科修复
> - `y + 1`：算法大迭代 / 物理机制更新
> - `x + 1`：一次完整验证里程碑结果归档
>
> 各版本里程碑制品的 SHA256 校验清单见 [`VERSION_INDEX.json`](VERSION_INDEX.json)；对应脚本、原始数据与报告分别归档于 [`../src/`](../src/)、[`../results/`](../results/) 与 [`../reports/`](../reports/)。

---

## V2.1.0 · 2026-12-13（`y+1` · SOTA 强基线正面交锋：`Cross-Encoder` / `HippoRAG-PPR` / `Mem0`）

- **动因**：将 `D-APF-Memory` 置于三大主流外部 SOTA 范式下全量真跑实测（856 道冻结盲测题 + 真实 CPU/GPU 时延与显存对比），诚实厘清各自边界与正交互补关系。
- **新增脚本与证据**：`src/fetch_reranker.py`、`src/run_reranker_benchmark.py`（`cross-encoder/ms-marco-MiniLM-L-6-v2`）、`src/run_hipporag_mem0_baselines.py`、`results/sota_reranker_results.json`、`results/sota_hipporag_mem0_results.json`。
- **核心发现**：
  1. **vs Cross-Encoder**：单跳精读 Cross-Encoder 占优（LoCoMo `R@5 0.5492 vs 0.4772`），但纯 CPU 耗时 **`336.6 ms`**（慢 APF 120 倍）；多跳完整性与冲突更新 APF 反杀（MuSiQue 20 段落 `FullEv@5 44.5% vs 27.0%`、3,265 全池 `34.0% vs 26.0%`、LongMemEval `Latest@1 84.6% vs 56.4%`）；**`APF + Cross-Encoder` 协同达全场最高**（LoCoMo `R@5=0.5698 / R@10=0.6358`、LongMemEval 负对照 `Ctrl R@1=71.37% / MRR=0.9513`）。
  2. **vs HippoRAG-v1/v2 PPR**：小图互有胜负；MuSiQue 3,265 大图上全局 PPR 被概念枢纽稀释跌至 `FullEv@5 21.0%`（落后 APF `12%–13%`）且耗时 `323.8 ms`，LongMemEval 知识更新仅 `37.2%`。
  3. **vs Mem0 式写时覆盖**：同检测器下写时破坏性删旧仅达 `KU Latest@1 74.4%` 却将负对照 `Ctrl R@5` 永久删崩至 `76.3%`（`-15.2%`）；APF 无损共激活斥力同时拿下 `84.6%` 与 `90.4%`。
- **主报告**：[`../reports/eval-sota-comparison-v210-20261213.md`](../reports/eval-sota-comparison-v210-20261213.md)。

---

## V2.0.1 · 2026-12-13（`z+1` · 反质疑对照：`RAG + 时间新近度加权` 帕累托审计）

- **动因**：回应核心科研质疑——检验 LongMemEval `knowledge-update` 的 `47.44% → 84.62%` 跃升能否被极简 `RAG + 时间新近度加权` 复刻。
- **对照覆盖**：16 组 `RAG + Recency`（线性 `beta=0.01..0.20` + 指数衰减 `tau=14d/30d` + 生产级 Top-5 余弦平手破冰 `delta=0.02..0.10`）横扫 LongMemEval（含前半段早年记忆 `Early R@1` 拆解）与 LoCoMo 500 题。
- **关键结果**：
  - 28.2% 知识更新题旧事实余弦领先新事实超过 `0.05`；
  - `RAG + Recency` 拉到极端（`beta=0.20` / `top5tie d=0.10`）仅达 `73.08% / 78.21%`（仍落后 APF `84.62%` 达 `6.4%–11.5%`），同时将早年记忆 `Early R@1` 从 `68.23%` 砸穿至 `38.54% / 34.38%`，将 LoCoMo `R@5` 从 `43.14%` 腰斩至 `22.64%`；
  - `APF + 无监督冲突山峰` 拿下 `84.62%` 的同时保持 `Early R@1 = 68.23%`（零损）与 LoCoMo `47.72%`。
- **主报告**：[`../reports/eval-recency-control-20261213.md`](../reports/eval-recency-control-20261213.md)。

---

## V2.0.0 · 2026-12-13（`x+1` · 第二完整验证里程碑）

- **定位**：跨 **3 大独立公开基准（LoCoMo 500 + MuSiQue 200 × 2 + LongMemEval 156 = 856 题）** + **100k 落盘 SQLite WAL CPU 时延** 的全支柱闭环里程碑。
- **主报告**：[`../reports/eval-report-v200-20261213.md`](../reports/eval-report-v200-20261213.md)。
- **关键结果**：
  - LongMemEval `knowledge-update`（78 题）：无监督冲突斥力山峰将 `Latest@1` 由纯 BGE RAG 的 `47.44%` 提升至 **`84.62%`（`+37.18%, p<0.0005`）**，`OutdatedTrap@1` 由 `50.00%` 降至 **`10.26%`（`-39.74%`）**；
  - LongMemEval 非更新负对照（78 题）：无冲突 APF 全线领先 RAG（`MRR@10 0.9092 vs 0.8887`），无监督冲突版 `MRR@10=0.8926` 无显著退化（`p=0.869`），同时诚实暴露词法检测器 22% 标定率折损；
  - 100k 节点 / 998,530 突触落盘 WAL：端到端 CPU 均值 `2.79 ms` / **P99 `3.54 ms`**（PASS `< 50 ms`）。

---

## V1.1.1 · 2026-12-13（`z+1` · 条件源点保底外科修复 + LongMemEval 冲突盲测）

- **动因**：修复 `V1.1.0` 无条件锁定 Rank #1 导致 LoCoMo `temporal` 回撤 `-3.75%` 的对话回声轮误锁问题。
- **算法变更**：
  1. 将源点保底单调性收紧为**仅约束弱间接跳（`base_match < 0.65`）**，放行高匹配相邻对话答复轮竞争 Rank #1；
  2. 恢复对话显著度权重 `0.85 + 0.15 * sal`；
  3. 落地「共激活冲突斥力山峰 + 定向更新分流」并完成 LongMemEval 156 题盲测与 100k 时延回归。
- **关键结果**：LoCoMo Indep `R@5` 创新高 `0.4772`，Stream `R@5=0.4764` / 跨会话 `FullEv@5=0.1264`；MuSiQue 20 段落 `MRR@10` 达全场最高 **`0.8909`**；100k P99 `3.54 ms`。

---

## V1.1.0 · 2026-12-13（`y+1` · 源点保底单调性 + 查询裕量自适应峡谷通道）

- **动因**：针对 `V1.0.0` 在 MuSiQue 3,265 全池 `MRR@10` 略低与 LoCoMo `single_hop` 轻微折中，引入第一性原理物理约束。
- **算法变更**：
  1. 严格源点保底单调性（间接牵引不可令非 Rank-1 节点深度超过源锚点 `attr(u) - 0.15`）；
  2. 强桥门槛（$w \ge 0.65$）+ 基于 Top-2 原始余弦裕量的 `ambiguity_gate` 自适应调节峡谷宽度。
- **关键结果**：MuSiQue 3,265 全池 **`MRR@10` 暴涨 `+3.10%`（`0.8104 → 0.8414`，反超纯 RAG）**、`R@3` 升至 `0.5283`、`FullEv@5` 峡谷净增扩至 `+4.0%`；LoCoMo `single_hop (+1.33%)` / `open_domain (+1.63%)` 提升，但暴露对话 `temporal` 锁死回声轮问题（由 `V1.1.1` 修复）。

---

## V1.0.0 · 2026-12-13（`x+1` · 首版 3 项 TODO 完整验证里程碑）

- **定位**：基于 `V0.2.0` 算法完整闭环 `README.md` 全部 3 项 TODO（LoCoMo 500 题 + MuSiQue 200 题 × 2 + 10k–100k SQLite WAL 压测），冻结首份完整科研报告 [`../reports/eval-report-v100-20261213.md`](../reports/eval-report-v100-20261213.md)。
- **关键结果**：LoCoMo `R@5 0.4762 (+4.47%, p<0.0005)`；MuSiQue 3,265 全池 `FullEv@5 0.3400 (+11.50%, p<0.0005)`；100k P99 `3.45 ms`。

---

## V0.2.0 · 2026-12-13（`y+1` · 图物理第一性原理算法升级）

- **动因**：解决 `V0.1.0` 在真实大图上暴露的 3 类结构性缺陷（无测试集调参）。
- **算法变更**：① 对称拉普拉斯归一化修复 Baseline B 强对照；② 锚点门控（$\tau_a=0.55$）稀疏最大桥 `Pull_1 / Pull_2` + 对数度阻尼，消除枢纽吞没与峡谷误开；③ 直接引力主导约束 $w_{\text{attr}} > w_{\text{syn}}$；④ 移除 32% 误伤 `superseded` 启发式并增加语义连续性门控余温 $\lambda_{\text{eff}}(q_t, q_{t-1})$。

---

## V0.1.0 · 2026-12-13（首版公开盲测与 100k 时延基线）

- **内容**：搭建 LoCoMo 500 + MuSiQue 200 + `bge-small-en-v1.5` 零泄漏盲测框架与 10k–100k 落盘 SQLite WAL 压测；直承 Toy MVP 势能公式首跑。
- **诚实记录**：TODO 3 100k P99 `8.14 ms` PASS；MuSiQue 20 段落小图召回已领先（`FullEv@10 0.7000 vs 0.6050`），但大图下暴露枢纽爆炸、32% 误标 `superseded` 与无门控流式余温污染三大缺陷。
