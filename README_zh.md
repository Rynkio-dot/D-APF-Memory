# D-APF-Memory：面向多跳联想与无损冲突消解的动态人工势场记忆架构

[English](README.md) | **简体中文**

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25149544.svg)](https://doi.org/10.5281/zenodo.25149544)
[![ORCID](https://img.shields.io/badge/ORCID-0009--0002--6723--7988-A6CE39.svg)](https://orcid.org/0009-0002-6723-7988)
[![Version](https://img.shields.io/badge/artifact-V2.1.0-blue.svg)](version/CHANGELOG.md)
[![Preprint](https://img.shields.io/badge/preprint-v1-informational.svg)](paper/paper.pdf)
[![Runtime](https://img.shields.io/badge/runtime-Pure%20Python%20%2B%20SQLite%20WAL-green.svg)](GUIDE_zh.md)
[![Scale](https://img.shields.io/badge/100k%20Nodes%20CPU%20P99-3.54%20ms-brightgreen.svg)](reports/eval-report-v200-20261213.md)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)

**D-APF-Memory（Dynamic Artificial Potential Field Memory）** 是一套轻量、单文件、纯 CPU 毫秒级运行的类海马体联想记忆检索架构，融合了**符号倒排索引**、源自机器人路径规划的**动态人工势场（APF）**以及**突触半衰期修剪**机制。

不同于静态向量 Top-K 检索、全图高开销 PageRank 或写时破坏性 LLM 覆写，D-APF-Memory 从落盘 SQLite WAL 数据库中按三路种子空投有界局部子图，在内存现算**动态势能地形** $U(v, t)$：为活跃锚点向下凹陷形成**引力深谷**，在无关噪声与共激活的过时旧事实上隆起**斥力山峰**，并沿高权重跨类强突触桥凿开**峡谷通道（Mountain Pass）**，随后释放受控多球沿势能梯度滚落完成联想召回。

> **学术预印本 PDF**：[`paper/paper.pdf`](paper/paper.pdf)（可直接上传 Zenodo；LaTeX 源码见 [`paper/paper.tex`](paper/paper.tex)）
> **技术栈与算法指导手册**：[English (`GUIDE.md`)](GUIDE.md) | [简体中文 (`GUIDE_zh.md`)](GUIDE_zh.md)

---

## 核心实证结果（3 大公开基准 856 道盲测题 + 10 万节点 CPU 时延压测）

全部实验采用固定种子冻结划分、严格无监督零泄漏构图（零测试集调参），统一使用 `BAAI/bge-small-en-v1.5`（384 维）神经句向量：

| 验证维度 | 公开基准与规模 | 纯 BGE RAG | 对称静态扩散 | HippoRAG-2 (PPR) | BGE + Cross-Encoder (`MiniLM-L6`) | **D-APF-Memory（纯 CPU / 0 MB 显存）** | **APF + Cross-Encoder（协同）** |
| --- | --- | :---: | :---: | :---: | :---: | :---: | :---: |
| **多会话长对话记忆** | LoCoMo（500 题）`R@5 / MRR@10` | `0.4314 / 0.3907` | `0.4298 / 0.3952` | `0.4745 / 0.4128` | `0.5492 / 0.5231` | **`0.4772 / 0.4211`**（`p<0.0005` vs RAG） | **`0.5698 / 0.5368`**（`R@10 0.6358`） |
| **20 段多跳干扰** | MuSiQue-dev（200 题）`FullEv@5 / MRR` | `37.0% / 0.8853` | `39.0% / 0.8868` | `35.5% / 0.8835` | `27.0% / 0.8931` | **`44.5% / 0.8909`**（反杀重排器 `+17.5%`） | — |
| **大规模硬核多跳池** | MuSiQue 3,265 全池（200 题）`FullEv@5` | `22.5%` | `18.5%` | `21.0%`（`323.8 ms/q`） | `26.0%` | **`34.0%`**（`V0.2`） / **`33.0%`**（`V1.1.0`, `MRR 0.8414`） | `27.5%`（`MRR 0.8789`） |
| **知识更新压旧事实** | LongMemEval `knowledge-update`（78 题）`Latest@1 / Trap@1` | `47.4% / 50.0%` | `51.3% / 44.9%` | `37.2% / 50.0%` | `56.4% / 42.3%` | **`84.6% / 10.3%`**（`+37.2%, p<0.0005`） | `79.5% / 18.0%` |
| **非更新历史保真** | LongMemEval 负对照（78 题）`Early R@1 / R@5` | `68.2% / 91.5%` | `— / 91.5%` | `62.5% / 95.7%` | `71.4% / 94.0%` | **`68.2% / 90.4%`**（无冲突：`71.4% / 92.5%`） | `— / 92.3%`（`MRR 0.9513`） |
| **10 万节点 CPU 时延** | 100k 节点 / 998,530 突触落盘 SQLite WAL | 暴力 `236.7 ms` | — | 估算 `>10,000 ms` | CPU `336.6 ms`（Top-20） | **均值 `2.79 ms` / P99 `3.54 ms`**（`0 MB` 显存） | `2.8 ms` CPU + `15.4 ms` GPU |

### 为什么不是简单的 `RAG + 时间加权` 或 `Mem0` 式写时删旧？
- **对比 16 组 `RAG + 时间新近度加权`**（[`reports/eval-recency-control-20261213.md`](reports/eval-recency-control-20261213.md)）：LongMemEval 知识更新题中有 28.2% 旧事实余弦领先新事实超过 `0.05`。即便把时间加权拉到极端（`beta=0.20` 或 Top-5 平手破冰 `delta=0.10`），`Latest@1` 仍仅 `73.1%–78.2%`（落后 APF `84.6%`），却把**早年正常记忆 `Early R@1` 从 `68.2%` 砸穿至 `34.4%`**、把 **LoCoMo `R@5` 从 `43.1%` 腰斩至 `22.6%`**。APF 的局部**共激活冲突斥力山峰**在不倾斜全局时间平面的前提下实现 `84.6%` 且 **`Early R@1 = 68.2%` 零损**。
- **对比写时破坏性覆盖（`Mem0` 范式）**（[`reports/eval-sota-comparison-v210-20261213.md`](reports/eval-sota-comparison-v210-20261213.md)）：使用完全相同的无监督冲突检测器时，写时直接删旧导致非更新负对照 **`Ctrl R@5` 永久删崩 `-15.2%`（`91.5% → 76.3%`）**，且知识更新 `Latest@1` 低 `10.3%`（`74.4% vs 84.6%`）。

---

## 仓库目录结构

```text
D-APF-Memory/
├─ README.md / README_zh.md         # 中英文项目总览与一键复跑命令
├─ GUIDE.md / GUIDE_zh.md           # 中英文技术栈、数学算法全解与确定性复现手册
├─ LICENSE / CITATION.cff           # Apache-2.0 开源协议与 Zenodo/GitHub 引用元数据
├─ requirements.txt                 # 离线编码依赖（在线运行时仅需 Python 3.10+ 标准库）
├─ paper/                           # Zenodo 预印本 paper.pdf 与 LaTeX 源码 paper.tex
├─ src/                             # 公开基准拉取、严格消融、SOTA 强基线与 100k 压测脚本
├─ results/                         # SHA256 冻结清单与全部原始评测 JSON 证据
├─ reports/                         # V1.0.0 – V2.1.0 完整科研报告与反质疑对照报告
└─ version/                         # V0.1.0 – V2.1.0 里程碑日志 CHANGELOG.md 与 SHA256 索引清单
```

---

## 一键复跑命令

在线检索与 100k 时延压测仅依赖 **Python 3.10+ 标准库**（`sqlite3` / `math` / `array`）。可通过环境变量 `APF_CACHE_DIR` 指定缓存目录（默认落系统临时目录 `<tmp>/d-apf-memory-cache`）。

```bash
# 1. 拉取并 SHA256 冻结公开基准（LoCoMo / MuSiQue / LongMemEval）与编码/重排模型
python -B src/fetch_benchmarks.py
python -B src/fetch_longmemeval.py
python -B src/fetch_reranker.py

# 2. 纯 PyTorch（零 numpy）预计算 384 维 BGE 句向量缓存
python -B src/precompute_embeddings.py
python -B src/precompute_longmemeval.py

# 3. 复跑四组严格消融、LongMemEval 冲突斥力、时间新近度对照与 SOTA 强基线
python -B src/run_public_ablation_v111.py
python -B src/run_longmemeval_conflict.py
python -B src/run_recency_control.py
python -B src/run_hipporag_mem0_baselines.py
python -B src/run_reranker_benchmark.py

# 4. 复跑 10k-100k 落盘 SQLite WAL CPU 时延压测
python -B src/bench_scale.py --algo v111
```

---

## 致谢（Acknowledgments）

- 本项目的核心构想源于端侧连续认知架构探索项目 **Project Elysia** 过程中的灵感启发。
- 本仓库的部分工程代码实现、自动化消融脚本与文档整理获得了 AI 辅助实现（**Gemini**）。全部核心算法假设、第三方盲测口径、失败案例剖析与统计显著性结论均由公开基准实测验证。
