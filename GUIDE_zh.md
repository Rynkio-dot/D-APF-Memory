# `D-APF-Memory` 技术栈、核心算法与完全复现指南

[English](GUIDE.md) | **简体中文**

> **文档定位**：本指导文件面向需要理解、复现或将 **Dynamic APF Memory（动态人工势场类海马体记忆引擎）** 迁移到端侧连续认知智能体或个人知识库系统的开发者与研究者，系统说明本项目所用的**工程技术栈、无监督构图方法、完整数学算法、SOTA 强基线对照与统计检验方法，以及严格复现边界**。
> 对应版本：**`D-APF-Memory V2.1.0`** · 主入口：[`README_zh.md`](README_zh.md) · 版本日志：[`version/CHANGELOG.md`](version/CHANGELOG.md)

---

## 一、技术栈与底层工程选型

整个验证工程遵循“**单机 8 GB 消费级硬件友好、纯 CPU 毫秒级在线检索、零外部向量库/图数据库依赖**”原则：

| 层次 | 采用技术 | 选型理由与硬约束 |
| --- | --- | --- |
| **持久化与图存储** | Python 标准库 `sqlite3`（**单文件落盘 WAL 模式**） | 无需部署 Neo4j / Milvus / Qdrant；`PRAGMA journal_mode=WAL` + `mmap_size=256MB` + `cache_size=64MB` 兼顾并发读写与低延迟 |
| **倒排与邻接索引** | `WITHOUT ROWID` 聚簇主键表 + 覆盖索引 `idx_syn_src_w(src, weight DESC, dst, age_days)` | 倒排表 `node_keywords(keyword, node_id)` 直接按 B-Tree 聚簇扫描；突触边双写 `(src, dst)` 与 `(dst, src)`，消除 `UNION ALL` 并实现 Top-$d$ 强邻纯索引扫描（Index-Only Scan） |
| **稠密语义编码器** | `BAAI/bge-small-en-v1.5`（33M 参数，384 维，CLS 池化 + L2 归一化） | 业界公认的轻量强神经检索编码器，使 Baseline A 成为真实的现代稠密向量 RAG；仅离线预计算时使用 GPU，在线检索 0 MB 显存 |
| **可选神经精排器** | `cross-encoder/ms-marco-MiniLM-L-6-v2`（22.7M 参数，90.9 MB） | 作为 `V2.1.0` 强基线对照与可选二阶段协同插件（GPU fp16 `15.4 ms` / `73 MB` 显存） |
| **向量缓存格式** | 原始小端 `float32` 二进制文件（`.f32`，标准库 `array('f')` 读写） | 彻底隔离 `torch` 与下游检索进程；含 `import torch` 脚本**严禁 `import numpy`**（规避 Windows OpenMP `Error #15` 冲突） |
| **在线检索引擎** | 纯 Python 标准库（`math` / `sqlite3` / `array` / `re` / `collections`） | 零第三方运行时依赖，便于跨平台复现与直接嵌入任意端侧 Agent 引擎 |

---

## 二、零泄漏无监督构图算法（Offline Graph Construction）

为杜绝“用金标准答案偷建图”的作弊嫌疑，所有公开基准的记忆图谱均在**完全不可见任何问题与答案标注**的前提下自动构建：

### 2.1 文本词元与 IDF 倒排提取
- 对每条记忆节点执行正则分词（`[A-Za-z][A-Za-z0-9'-]{2,}`），过滤英文停用词，计算语料内逆文档频率：
  $$\text{IDF}(w) = \ln\!\left(\frac{N + 1}{\text{df}(w) + 1}\right) + 1$$
- 每条节点取 IDF 最高的 Top-12/14 个词元写入 `node_keywords` 倒排表；同时记录 `salience`（基于去重实词密度的归一化信息量，区分信息密集答复轮与简短附和轮）。

### 2.2 三类无监督突触边（`synapses`）
1. **时序/话语邻接边（对话类基准 LoCoMo / LongMemEval）**：同一会话内连接相邻轮次 $(t_i, t_{i+1})$（权 `0.78`）与隔一轮 $(t_i, t_{i+2})$（权 `0.48`），捕获问答对与连续陈述上下文。
2. **结构/实体桥接边**：
   - 百科多跳基准（MuSiQue）：若段落 $A$ 正文提及另一段落 $B$ 的维基标题 `title`（忽略大小写，长度 $\ge 4$），建立无监督标题桥（权 `0.92`）；
   - 跨会话/跨标题稀有词桥：共享 $\ge 2$ 个高 IDF 词元且非高频词的跨类节点对，取 Top-3 建边（权 `0.42–0.88`）。
3. **跨类语义近邻边**：对不同会话/不同标题的节点，若 BGE 余弦相似度超过阈值（`0.70–0.76`），取 Top-2/3 建边（权 $= \cos$）。

### 2.3 读时半衰期突触修剪（Synaptic Pruning）
- 突触不写死静态永久连接，读时按时间差 $\Delta t$ 现算有效权重：
  $$w_{\text{eff}}(u,v) = w_{uv} \cdot 2^{-\Delta t / T_{1/2}}$$
  低于修剪底线 `prune_floor = 0.15` 时自动断连，模拟海马体遗忘与突触修剪。

### 2.4 无监督冲突覆盖边检测器（LongMemEval 专项）
仅对**严格更晚会话**（$\text{session}(v) > \text{session}(u)$）且跨会话语义相近的节点对 $(u, v)$ 检测覆盖关系 $u \xrightarrow{\text{supersedes}} v$，须同时满足：
1. **同事实核心**：$\cos(\mathbf{e}_u, \mathbf{e}_v) \ge 0.72$，共享 $\ge 2$ 个实词且共享 IDF 之和 $\ge 5.0$，且非逐字重复（Jaccard $< 0.82$）；
2. **显式状态变更或数值变异**：后轮 $v$ 含通用英语状态变更词（如 `now` / `switched` / `changed` / `updated` / `no longer` / `beat` 等）**或**两轮均含数值且数值集合发生变化（如 `27:15 → 25:50`，$\cos \ge 0.76$）。

---

## 三、`D-APF-Memory` 核心算法数学全解（`V0.1.0 → V2.1.0`）

### 3.1 Step 1：亚线性三路空投有界局部子图 $V_{\text{sub}}$
为保证 10 万节点下纯 CPU `< 5 ms`，在线检索绝不扫描全表，而是通过 3 路种子并集框出固定上限局部子图（$|V_{\text{sub}}| \le 260\text{–}320$）：
1. **路 1（SQLite 倒排空投）**：按查询关键词稀有度（`df ASC`）优先拉取高 IDF 倒排命中节点；
2. **路 2（语义/心境桶粗筛）**：取向量 Top-K 锚点（在 100k 规模压测中采用 `nodes(category, mood_bucket, salience DESC)` 联合索引桶化粗筛，零全表扫描）；
3. **路 3（上轮余温池）**：取内存 `prev_potential` 中最深谷底 Top-12 节点（支持跨话题意识流接力）。

随后按确定性排序 `sorted(seeds, key=lambda nid: (-raw_cos[nid], nid))` 进行 **有界 1–2 跳扩展**（1 跳每点最多取 Top-8 强邻、2 跳每点最多取 Top-4 强邻，触达 $|V_{\text{sub}}|$ 上限即停），将局部诱导子图与属性一次性批量载入内存。

### 3.2 Step 2：查询相对向量归一化与混合引力
`BAAI/bge-small-en-v1.5` 的无关句对余弦底噪约 `0.45–0.55`。直接输入势场会让无关节点产生伪引力，故先在候选集内做严格保序的每查询相对归一化（以 25 分位数为底噪 $\mu_{25}$）：
$$s_{\text{vec}}(v, q) = \text{clamp}_{[0,1]}\!\left(\frac{\cos(\mathbf{e}_v, \mathbf{e}_q) - \mu_{25}}{\max(\epsilon,\; s_{\max} - \mu_{25})}\right)$$
混合匹配度：$m(v, q) = 0.85\,s_{\text{vec}}(v, q) + 0.15\,s_{\text{kw}}(v, q)$（同时在消融中保留 $w_{\text{kw}}=0$ 纯向量对照以排除词面混淆）。查询活跃分类 $c_q$ 完全无监督地取自 Top-1 锚点所属分类。

### 3.3 Step 3：锚点门控稀疏最大桥牵引（解决大图枢纽爆炸）
`V0.1.0` 曾对所有邻居求和导致高入度枢纽吞没真目标；`V0.2.0` 起改为**仅由高置信锚点（$m(u) > \tau_a = 0.55$）激发的 1–2 跳最大单桥牵引 + 对数度阻尼**：
$$\text{Pull}_1(v) = \max_{u \in N(v)}\left( w_{uv}\,\frac{\max(0,\, m(u) - \tau_a)}{1 - \tau_a}\,\frac{1}{\log_2(2 + \deg(v))} \right)$$
$$\text{Pull}_2(v) = \max\!\left(\text{Pull}_1(v),\; 0.70 \max_{u \in N(v)} \frac{w_{uv}\,\text{Pull}_1(u)}{\log_2(2 + \deg(v))}\right)$$
同时为峡谷通道单独计算仅经过强桥（$w_{uv} \ge 0.65$）的 $\text{PassPull}_2(v)$。

### 3.4 Step 4：五项合一动态势能场 $U(v, t)$
在 $V_{\text{sub}}$ 上内存现算每个节点的动态势能（**势能越低 = 引力深谷 = 越易被回忆；势能越高 = 斥力山峰 = 越被排斥**）：
$$U(v, t) = -\underbrace{\text{Attr}(v)}_{\text{直接引力深谷}} - \underbrace{\text{Syn}(v)}_{\text{多跳突触牵引}} - \underbrace{\text{UpdateBoost}(v)}_{\text{定向更新分流}} + \underbrace{\text{Rep}(v)}_{\text{跨类/冲突/冷却斥力峰}} + \underbrace{\text{Warm}(v, t-1)}_{\text{连续性门控余温}}$$

各项精确定义如下：
1. **直接引力深谷**：$\text{Attr}(v) = w_{\text{attr}}\, m(v, q)\, (0.85 + 0.15\,\text{sal}(v))$，其中 $w_{\text{attr}} = 2.40 > w_{\text{syn}} = 1.15$ 保证直接引力主导。
2. **多跳突触牵引 + 源点保底单调性（Source-Floor Guard）**：
   - 原始牵引 $\text{Syn}_{\text{raw}}(v) = w_{\text{syn}}\,\min(1.0,\; 2.2\,\text{Pull}_2(v))$；
   - **源点保底物理约束**：被源锚点 $u$ 牵引的节点深度不可超越其源锚点自身势阱 $\text{Attr}(u) - \delta_{\text{floor}}$（$\delta_{\text{floor}}=0.15$）：
     - **严格版（`V1.1.0`，适用百科知识库）**：对所有非 Top-1 节点生效（MuSiQue 3,265 全池 `MRR@10 +3.10%`）；
     - **条件版（`V1.1.1`，适用对话活记忆）**：仅约束弱间接跳（$m(v,q) < 0.65$），允许相邻高匹配答复轮超越短问句/回声轮（LoCoMo 流式 `R@5=0.4764`、MuSiQue 20 段落 `MRR@10=0.8909`）。
3. **跨类斥力山峰 + 查询裕量自适应峡谷通道（Mountain Pass）**：
   - 由 Top-2 原始余弦裕量 $\Delta_{\text{top}} = \cos_1 - \cos_2$ 现算查询模糊度门控：
     $$g_{\text{amb}} = 1.0 - 0.45\,\text{clamp}_{[0,1]}\!\left(\frac{\Delta_{\text{top}} - 0.02}{0.06}\right)$$
   - 峡谷衰减系数：$\text{bridge\_relief}(v) = \min\!\big(0.92,\; 2.6\,\text{PassPull}_2(v)\,g_{\text{amb}}\big)$；
   - 跨类/无关斥力：$\text{Rep}_{\text{mis}}(v) = w_{\text{rep}}\,(1 - m(v,q))\,c_{\text{cat}}\,(1 - \text{bridge\_relief}(v))$（跨类 $c_{\text{cat}}=0.65$，同类 $0.10$）。
4. **共激活冲突斥力山峰 + 定向更新分流（Conflict Repulsion）**：
   - 仅当覆盖边 $u \xrightarrow{\text{supersedes}} v$ 的**两端同时落入活跃子图 $V_{\text{sub}}$** 且满足共激活条件（$\max(m_u,m_v)\ge 0.45$ 且 $\min(m_u,m_v)\ge 0.20$）时触发：
     - 旧节点 $u$ 隆起局部斥力峰：$\text{Rep}_{\text{conf}}(u) = 1.65 \cdot \text{conf}_{uv}$；
     - 新节点 $v$ 承接定向能量分流：$\text{UpdateBoost}(v) = 0.65 \cdot \text{conf}_{uv} \cdot \max(m_u, m_v)$。
5. **语义连续性门控跨轮余温（Continuity-Gated Warmth）**：
   - 根据前后轮查询余弦相似度自动调节余温惯性与防复读冷却：
     $$g_{\text{cont}} = \text{clamp}_{[0,1]}\!\left(\frac{\cos(\mathbf{e}_{q_t}, \mathbf{e}_{q_{t-1}}) - 0.55}{0.45}\right),\quad \lambda_{\text{eff}} = \lambda_{\text{warm}}\,g_{\text{cont}}$$

### 3.5 Step 5：约束起点多球 APF 梯度滚落与共现突触强化
- **受控释放点**：只在 `Top-5 锚点 ∪ 上轮余温 Top-2 ∪ 核心锚点 1 跳强邻` 释放多个搜索小球。
- **图梯度滚落**：每颗小球沿有效邻接边向综合下降最陡的邻居 $nb = \arg\min(U(nb) - 0.10\,w_{cur,nb})$ 滚落，最多 5 步且严格要求势能下降 $U(nb) < U(cur) - 10^{-4}$。
- **最终排序与在线学习**：综合谷底深度与多球汇集投票 $U(v) - 0.06\,\min(3.0, \text{votes}(v))$ 输出 Top-K，并在 SQLite WAL 中对共现召回的突触对执行小幅权重强化（`weight = MIN(1.0, weight + 0.03)`）。

---

## 四、对照组、消融体系与统计检验方法

1. **Baseline A / A+**：纯 BGE 384 维余弦 Top-K / 同混合引力无图无势场对照。
2. **Baseline B（对称拉普拉斯静态图扩散）**：2 步对称归一化扩散 $a^{(t+1)} = 0.70\,a^{(0)} + 0.30\,D^{-1/2} A D^{-1/2} a^{(t)}$。
3. **16 组 `RAG + 时间新近度` 反质疑对照**：8 档线性新近度（`beta = 0.00..0.20`）+ 5 档真实日期指数衰减（`tau = 14d/30d`）+ 3 档 Top-5 余弦平手破冰（`delta = 0.02/0.05/0.10`）。
4. **SOTA 强基线对照（`V2.1.0`）**：`cross-encoder/ms-marco-MiniLM-L-6-v2`（`BGE + Reranker` 与 `APF + Reranker` 协同）、HippoRAG-v1/v2 二分图概念-段落 PPR（阻尼 0.50，15 步幂迭代）、Mem0 式写时破坏性覆盖剪枝 + BGE RAG。
5. **统计显著性**：全量采用**配对 Bootstrap 双侧检验**（固定种子 `seed=20261213`，2,000 次重采样，报告 $\Delta$、95% CI 与双侧 $p$ 值）。

---

## 五、完全可复现性审计与诚实边界声明

### 5.1 已通过的确定性验证
- **数据与模型指纹冻结**：[`results/benchmark_manifest.json`](results/benchmark_manifest.json) 记录全部 4 份公开基准文件、编码器与重排器权重的 SHA256。
- **消除 `PYTHONHASHSEED` 漂移**：全量种子排序与子图扩展均采用确定性键排序，实测 `PYTHONHASHSEED=1` vs `PYTHONHASHSEED=999` 跨进程完全 **`BIT_EXACT=True`**。

### 5.2 3 条诚实复现边界
1. **外部网络下载依赖**：全新机器复现需联网拉取公开数据集与模型权重并核对 SHA256。
2. **跨设备浮点微差**：CUDA GPU 与纯 CPU 预计算的 `float32` 向量可能有 `~1e-6` 微差；复用同一 `.f32` 缓存时下游全套 Python 评测 **100% Bit-Exact**。
3. **硬件相关 CPU 时延**：`100k P99 = 3.54 ms` 对应消费级多核笔记本 CPU 与 NVMe SSD 环境；换机绝对毫秒数会有正常浮动，但 `10k → 100k` 亚线性 $O(1)$ 扩展规律是架构无关的。

---

## 致谢

本项目核心构想源于 **Project Elysia** 端侧连续认知架构探索过程；工程实现、消融脚本与文档整理获得了 AI 辅助实现（**Gemini**）。
