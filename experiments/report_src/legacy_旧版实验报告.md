# dsh-memo 检索算法对比实验报告

**日期**：2026-12-17　**实验对象**：dsh-memo 0.3.4 的本地检索层 `retrieval.js`（`hybridPath`，文件头标注 v0.3.3）　**评测规模**：603 条旧记忆、224 个查询批次、16 种打分方法　**代码与原始结果**：`experiments/`

---

## 1. 核心结论

- **逐条排序**：`dsh-hybrid` 的 nDCG@10 = **0.688**（95% bootstrap CI 0.655–0.719），在 16 种方法中排第 8。它显著低于 `rrf(bm25, dense)`（0.754，Δ=+0.066，Holm p=3.1e-13）、`dense+rec(0.95)`（0.732）、`dense`（0.729）、`bm25-char`（0.721）和 `bm25+rec(0.95)`（0.710）；仅比旧版 `classic`（0.679）略高，且差异处于边界（Δ=−0.009，CI 跨 0，Holm p=0.045）。
- **交付质量**：`dsh-hybrid` 原生管线的 bundle@16 goldRecall = **0.745**、primaryHit = **0.820**，低于 `dense+rec(0.95)`（0.856 / 0.950）、`bm25+rec(0.95)`（0.848 / 0.930）、`dense`（0.843 / 0.945）、`rrf(bm25, dense)`（0.823 / 0.920）和 `bm25-char`（0.790 / 0.860）。但主题分 + 带出/邻域机制本身有效：同一套 `bundleSelect` 让 hybrid 的 goldRecall 从 flat top-16 的 0.537 提到 0.745（+0.208），且把同一选择器套在 BM25 / dense 分数上可到 0.79–0.86。**瓶颈在内容相关分的判别力，而不在主题带出机制。**
- **语义泛化是最大短板**：hybrid 在 paraphrase 查询上 nDCG@10 仅 0.357、PrimaryRecall@16 仅 0.571；`dense` 为 0.539 / 0.800。在残余词面重合度 <0.05 的 15 条硬改写上，hybrid 只有 0.074 / 0.133，dense 为 0.403 / 0.600。在重合度 ≥0.05 的 20 条改写上，hybrid 升到 0.570 / 0.900，说明当前 paraphrase 题里超过一半仍可靠字面重合解决。
- **时间项几乎失效**：纯时间衰减 nDCG@10 = 0.009；把时间项当等权专家做 RRF 或 GA 式 min-max 0.5 融合会崩（如 `dense+rec(0.5)` 0.183、`rrf(bm25,rec)` 0.167）。默认 α=0.95 避免了崩溃，但 α=0.90 在不损失 nDCG（0.688）的前提下把 bundle goldRecall 从 0.745 提到 **0.804**、primaryHit 从 0.820 提到 **0.895**。此外 **`halfLifeDays` 在 hybrid 路径中完全不起作用**：3/7/14/30/60/90/180 天的所有指标逐位相同，原因是 `rec` 先转成了批内秩，任何单调变换都不改变秩。
- **无相关内容查询（novel）会带满噪声**：24 个 novel 查询上所有方法平均带出 15.3–16.0 条；hybrid 的 `maxRel<0.02` 绝对门在 24/24 个查询上都没触发（maxRel 均值 0.0501），100% 装满 16 条、平均选中 5.79 个主题。
- **效率**：原生 `pickRelated` 32.14 ms/query（N=603），其中每次重算全部旧条目的 contentBasis/IDF 占大头；若缓存旧条目 basis 的镜像只需 6.71 ms。零依赖的 `bm25-char` 为 2.12 ms。BGE 稠密检索扫描只要 0.76 ms，但模型 91.4 MB、加载 14.09 s、GPU 单条编码 78.96 ms（批量 32 条时 1.09 ms/条），并引入 Python/PyTorch 依赖，与插件“零依赖、纯本地”的定位冲突。

---

## 2. 研究对象：dsh-memo 检索层

### 2.1 算法流程

dsh-memo 是 DeepSeek Harness 的本地长期记忆插件。每轮整理时，`index.js` 把「新条目」交给 `pickRelated`（`retrieval.js`），由它从历史记忆中挑出「相关旧主题与旧条目」，再与主题视图一起送给模型做归并/改口检测。默认 `algorithm='hybrid'`，其打分与选条流程为：

1. **n-gram 表示**：去空白与标点后取字符 2–3 gram，按总频次归一化成相对频率 `contentBasis`。
2. **内容分（IDF 加权覆盖率）**：`rel = Σ_g idf(g)·min(old_g, new_g) / Σ_g idf(g)·old_g ∈ [0,1]`，分母是旧条目自己的 IDF 总量，因此对旧条目长度做了覆盖归一，但新条目侧不惩罚短查询。
3. **新鲜度分**：`rec = 2^(−ageDays / halfLifeDays)`，解析失败给 0.5。
4. **批内分档 + 秩变换**：只对 `rel > 0` 的条目分档，前 1% 量化到 [0.85, 1.00]、前 10% 到 [0.55, 0.70]、其余到 [0.25, 0.40]，档内按 rel 相对秩给 ±0.15 微调；若整批 `maxRel < 0.02` 则全部视为 0。`rec` 则在全部候选上做 0–1 批内秩。
5. **秩融合**：`W = α·relRank + (1−α)·recRank`，默认 α=0.95。失效条目（status 以“失效”开头）再乘 0.5；`W < minWeight(0.05)` 的条目丢弃。
6. **主题分与带出**：主题分 = 该主题合格条目 W 的前 `topicTopK=4` 均值；按主题分取前 `relatedTopics=8` 个主题。每个选中主题带出 `W` 前 `carryTopN=12` 条 ∪ 最近 `carryRecentN=3` 条 ∪ 时间相邻 `±neighborK=4` 条；≤2 条的碎主题不参与打分、整组带走；最终截断到 `relatedOldMax`（评测中对齐 merge 阶段预算取 16）。

默认参数（`index.js` 0.3.4）：`alpha=0.95`、`halfLifeDays=30`、`relatedTopics=8`、`relatedOldMax=60`、`minWeight=0.05`、`topicTopK=4`、`carryTopN=12`、`carryRecentN=3`、`neighborK=4`。评测时 merge 批次将 `relatedOldMax` 压到 16，与插件 merge 阶段一致。

### 2.2 已发现的文档漂移

- `算法说明-检索.md` 仍在描述 0.2.x 的公式与默认值：`rel = coh^relSharpness`、α=0.65、halfLifeDays=14，并写“默认 14 天是拍脑袋值，这是最值得用真实数据 A/B 的参数”。但 0.3.4 源码实际默认 α=0.95、halfLifeDays=30，且已换成 IDF 加权覆盖率 + 批内分位分档 + 秩融合，`relSharpness` 根本不在 hybrid 路径里。README 仍引导读者去读这份文档。
- `retrieval.js` 文件头写 v0.3.3，package/README 为 0.3.4；代码注释里仍残留“前 8 条”等旧参数描述，实际 `carryTopN=12`。
- README 第 140 行称“经多轮对比实验验证，这套本地筛选打分算法在精准召回与上下文压缩上非常高效，实验数据表现很好看”，但随包 zip 里没有评测脚本、黄金集或实验数据，该说法不可复现；本报告用公开脚本提供了可复现的第三方对照。

---

## 3. 相关工作与对比方法

围绕“记忆/文档检索 + 时间衰减 + 多路融合”选取了四类主流做法：

- **时间感知记忆检索**：Generative Agents 将 recency（指数衰减）、relevance（embedding 余弦）、importance 各自 min-max 归一后线性加权求和（Park et al., UIST 2023）；MemoryBank 采用艾宾浩斯遗忘曲线 `R=e^(−t/S)` 更新记忆强度（Zhong et al., 2024）。本报告用 `bm25 + rec` / `dense + rec` 的 min-max 加权（0.5 等权、0.95 偏内容）复现这一族做法，其中 recency 统一采用插件的 `2^(−age/30天)` 衰减。
- **稀疏词面检索**：TF-IDF 余弦与 BM25（k1=1.5、b=0.75，char 2–3 gram 与 jieba 词两种切分；Robertson & Zaragoza, 2009）。BM25 的 TF 饱和与长度归一正是 dsh-memo 覆盖率分数缺少的部分。
- **稠密语义检索**：`BAAI/bge-small-zh-v1.5`（512 维、CLS pooling、L2 归一化，查询侧取各新条目句向量均值并归一化），零样本、未加指令前缀。
- **时间感知排序与秩融合**：`bm25 * rec` 对应时间感知排序里“相关分 × 时间衰减因子”的乘性做法（Li & Croft, 2003；Efron et al., CIKM 2013）；`rrf(bm25, rec)`、`rrf(bm25, dense)`、加权 RRF、三路 RRF 对应 RankFusion/RRF 家族（k=60，Cormack et al., SIGIR 2009），也是 dsh-memo “两路先转秩再融合”的思想来源。
- **实用记忆系统**：Mem0 采用 semantic + BM25 + 实体图混合检索，并把 recency 作为小权重乘性增益（约 0.3×–1.5×），与本实验中“recency 只能做轻微扰动、不能当等权专家”的结论方向一致（Mem0 官方博客）。

---

## 4. 评测集与实验设置

### 4.1 合成受控评测集

当前机器 `C:\Users\R9000P\.dsh` 下没有真实 dsh-memo 记忆库，zip 内也没有作者使用的 182 对改口黄金集，因此用 `experiments/gen_benchmark.py`（seed=20261217）构造了受控评测集 `benchmark.json`：

| 组成 | 内容 |
|---|---|
| 旧记忆 | 603 条，38 个主题：26 个大主题（7×18、7×21、6×24、6×27 条）+ 12 个碎主题（各 2 条） |
| 线索结构 | 每个大主题 4 条线索，每条线索含 1 条决策（grade=2）+ 3 条后续（grade=1）；另有每主题 2/5/8/11 条旁支干扰 |
| 时间与状态 | 时间跨度 2026-10-12 至 2026-12-17，评估时刻固定为 2026-12-17 10:00 +08:00；52 条（8.6%）为失效状态；gold 平均年龄 29.8–41.1 天、最大 58.7 天 |
| 查询（224） | continuation 104、revision 35、paraphrase 35、ambiguous 26（共 200 个含 gold）、novel 24（无 gold） |
| 规模与标签 | 200 个含 gold 查询平均 4.52 条 gold（grade=2 共 226 条、grade=1 共 678 条）；174 个单条新条目、26 个两条新条目批次；continuation/ambiguous 为同一决策的延续或换壳，revision 是“改口”，paraphrase 是低词面重合改写，novel 是与旧库无关的新话题 |

**难度校准**（查询对新条目池对主 gold 的字符 2-gram 覆盖率，图 8 左）：continuation 均值 0.974、ambiguous 0.940、revision 0.185、paraphrase 0.069。也就是说 continuation/ambiguous 本质是近词面匹配题，真正考验泛化的是 revision 与 paraphrase；paraphrase 内部再按覆盖率 0.05 分成低重合 n=15 与高重合 n=20。

### 4.2 指标与口径

- **逐条排序**（把 603 条旧记忆按各方法得分降序）：nDCG@10（`2^rel−1` 折扣累计）、MRR@20、Hit@1、PrimaryRecall@16（任一 grade=2 是否进前 16）、Recall@10（全部 gold 条目进前 10 的比例）。
- **交付**：预算 16 条。`flat@16` 直接取分数最高 16 条（hybrid 带 `minWeight=0.05` 门，其余方法无门）；`bundle@16` 对方法得分套同一套主题 top-4 均值、top-8 主题、carryTop12 ∪ recent3 ∪ ±neighbor4 选择器。指标为 goldRecall（交付中 gold 条目数 / 该查询全部 gold 条目数）、primaryHit（至少命中一条 grade=2 的查询比例）、precision。碎主题在评测中从可选项剔除（插件中它们总是额外整组带走，不受预算约束）。
- **一致性校验**：hybrid 镜像打分 + `bundleSelect` 与直接调用插件 `pickRelated` 的选条结果在 224 个查询上 **Jaccard=1、224/224 完全一致**；因此镜像可用于逐条排序和消融。`classic` 原生路径是“按主题整组带出”，与统一逐条选择器不同，表中带 † 的 classic 数值取自原生插件，其余排序/flat 指标来自统一口径。
- **公共处理**：所有方法对失效条目一律 ×0.5；查询侧多条新条目的文本拼接/取均值规则在同一族内一致。
- **统计检验**：以 200 个含 gold 查询为配对样本，双侧 Wilcoxon signed-rank（零差值由 scipy 丢弃）+ 10,000 次配对 bootstrap 95% CI；nDCG@10 与 PrimaryRecall@16 各 11 组对比、bundle goldRecall 10 组对比分别做 Holm 校正。属于探索性检验，不宣称确证性。
- **运行环境**：Windows 11、Node v22.23.2、Anaconda Python 3.12（scipy 1.18 / numpy 2.5）、RTX 5060 Laptop 8GB；所有时延为同一进程内 warm 微基准，单次计时噪声不可忽略。

---

## 5. 主结果

### 5.1 总体对比

表中 nDCG@10 / Hit@1 / MRR@20 / P-Rec@16 / R@10 为逐条排序；flat G-Rec 与 bundle G-Rec / bundle PrimHit 为 16 条交付口径；novel↓ 为 24 个无相关查询的平均带出条数（越低越好）；「打分 ms」为清空基础分缓存后单查询的完整 JS 检索耗时（不含分词与句向量编码），「原生 ms」为直接调用插件 `pickRelated` 的耗时。

| 方法 | nDCG@10 | Hit@1 | MRR@20 | P-Rec@16 | R@10 | flat G-Rec | bundle G-Rec | bundle PrimHit | novel↓ | 打分 ms | 原生 ms |
|---|---|---|---|---|---|---|---|---|---|---|---|
| rrf(bm25, dense) k=60 | **0.754** | 0.875 | **0.897** | 0.950 | **0.588** | **0.632** | 0.823 | 0.920 | 16.0 | 3.28 | - |
| dense + rec (minmax 0.95) | 0.732 | 0.855 | 0.886 | 0.950 | 0.546 | 0.604 | **0.856** | **0.950** | 16.0 | 2.39 | - |
| dense bge-small-zh | 0.729 | **0.865** | 0.892 | 0.950 | 0.536 | 0.592 | 0.843 | 0.945 | 16.0 | 0.76 | - |
| bm25-char | 0.721 | 0.825 | 0.863 | 0.920 | 0.561 | 0.619 | 0.790 | 0.860 | 15.8 | 2.12 | - |
| tfidf-cos (char) | 0.718 | 0.840 | 0.868 | 0.920 | 0.551 | 0.612 | 0.792 | 0.870 | 15.8 | 3.77 | - |
| bm25-word (jieba) | 0.717 | 0.840 | 0.863 | 0.920 | 0.542 | 0.599 | 0.802 | 0.890 | 16.0 | 1.44 | - |
| bm25 + rec (minmax 0.95) | 0.710 | 0.820 | 0.859 | 0.920 | 0.536 | 0.595 | 0.848 | 0.930 | 16.0 | 3.49 | - |
| **dsh-hybrid (0.3.3)** | **0.688** | **0.840** | **0.863** | **0.910** | **0.484** | **0.537** | **0.745** | **0.820** | **16.0** | **6.71** | **32.14** |
| bm25 * rec | 0.687 | 0.765 | 0.808 | 0.910 | 0.551 | 0.608 | 0.767 | 0.840 | 15.8 | 3.56 | - |
| classic (dsh) | 0.679 | 0.850 | 0.877 | 0.930 | 0.442 | 0.473 | 0.645† | 0.880† | 15.3† | 1.55 | 11.77 |
| rrf(bm25, rec) w=0.95/0.05 | 0.677 | 0.680 | 0.787 | 0.920 | 0.541 | 0.585 | 0.782 | 0.860 | 16.0 | 4.12 | - |
| bm25 + rec (minmax 0.5) | 0.580 | 0.760 | 0.797 | 0.865 | 0.321 | 0.352 | 0.713 | 0.815 | 16.0 | 4.01 | - |
| rrf(bm25, dense, rec) k=60 | 0.519 | 0.125 | 0.402 | 0.940 | 0.576 | 0.623 | 0.818 | 0.895 | 16.0 | 5.09 | - |
| dense + rec (minmax 0.5) | 0.183 | 0.120 | 0.160 | 0.295 | 0.200 | 0.239 | 0.404 | 0.410 | 16.0 | 2.56 | - |
| rrf(bm25, rec) k=60 | 0.167 | 0.000 | 0.091 | 0.810 | 0.317 | 0.510 | 0.578 | 0.625 | 16.0 | 3.88 | - |
| recency (dsh) | 0.009 | 0.000 | 0.000 | 0.000 | 0.021 | 0.036 | 0.031† | 0.030† | 16.0† | 1.35 | 1.95 |

† classic 与 recency 的 bundle 指标来自原生 `pickRelated`（classic 整主题带出、recency 有独立路径）。若把统一 `bundleSelect` 套在经典逐条分数上，classic 的 bundle G-Rec / PrimHit / precision 为 0.779 / 0.870 / 0.223。hybrid 的原生与镜像结果一致。

![图1 主对比](experiments/figures/fig1_main_comparison.png)

**读表要点**

1. 内容分越强并不是越复杂越好：char 2–3 gram 的 `bm25-char` / `tfidf`、jieba 的 `bm25-word`、零样本 BGE 都在 nDCG@10 上高于 hybrid 约 0.03–0.04；`rrf(bm25, dense)` 把词面与语义两路秩融合做到 0.754，是全场最高，比 hybrid 高 0.066。
2. hybrid 的 nDCG@10 只比 classic 高 0.009，但把同一套 `bundleSelect` 用于两者的逐条分数时，classic 从 flat 0.473 升到 0.779，hybrid 从 0.537 升到 0.745；在原生管线上 hybrid 的 goldRecall（0.745）高于 classic（0.645），但 primaryHit 反而更低（0.820 vs 0.880），说明逐条分数把部分主决策挤出了前 16。
3. `bundle` 机制对每个方法都带来 +0.20～+0.25 的 goldRecall 增益（bm25-word 0.599→0.802、dense 0.592→0.843、hybrid 0.537→0.745），说明“主题均值 + 限量带出 + 最近条目”的设计是有效且可复用的一层；但在同一 bundle 机制下其他内容分仍然更高，因此当前 hybrid 的天花板由内容分决定。

### 5.2 显著性检验（相对 dsh-hybrid）

Δ = 对比方法 − dsh-hybrid（正值表示对比方法更好）；CI 为 10,000 次配对 bootstrap 95% CI；p 为 Holm 校正后的 Wilcoxon p。

| 指标 | 对比方法 | Δ | 95% CI | Holm p | 结论 |
|---|---|---|---|---|---|
| nDCG@10 | rrf(bm25, dense) | +0.066 | [+0.046, +0.087] | 3.1e-13 | 显著优于 hybrid |
| nDCG@10 | dense + rec (0.95) | +0.044 | [+0.016, +0.072] | 0.0032 | 显著优于 hybrid |
| nDCG@10 | dense | +0.041 | [+0.013, +0.070] | 0.0092 | 显著优于 hybrid |
| nDCG@10 | bm25-char | +0.033 | [+0.023, +0.043] | 1.5e-11 | 显著优于 hybrid |
| nDCG@10 | bm25 + rec (0.95) | +0.022 | [+0.012, +0.031] | 2.7e-7 | 显著优于 hybrid |
| nDCG@10 | classic (dsh) | −0.009 | [−0.020, +0.003] | 0.045 | 边界；hybrid 数值略高但 CI 跨 0 |
| bundle goldRecall | dense + rec (0.95) | +0.111 | [+0.064, +0.161] | 2.8e-4 | 显著优于 hybrid |
| bundle goldRecall | bm25 + rec (0.95) | +0.103 | [+0.063, +0.146] | 1.3e-4 | 显著优于 hybrid |
| bundle goldRecall | dense | +0.098 | [+0.049, +0.148] | 0.0011 | 显著优于 hybrid |
| bundle goldRecall | rrf(bm25, dense) | +0.078 | [+0.030, +0.127] | 0.0126 | 显著优于 hybrid |
| bundle goldRecall | bm25-char | +0.045 | [+0.018, +0.074] | 0.0077 | 显著优于 hybrid |

PrimaryRecall@16 呈现天花板效应：hybrid 0.91，dense / rrf 0.95，bm25-char 0.92；dense 相对 hybrid 的差值 +0.04 只在未校正时显著（raw p=0.033，Holm p=0.325），校正后没有任何基线显著优于 hybrid——因为绝大多数方法在 top-16 都能带回主 gold，差异主要发生在排序位次和“所有 gold 条目能否进 16 条预算”。

### 5.3 分题型结果

![图2 分题型 nDCG@10](experiments/figures/fig2_category_ndcg.png)

![图3 分题型 PrimaryRecall@16](experiments/figures/fig2_category_pr16.png)

| 方法 | cont | rev | para | amb | cont P-Rec16 | rev P-Rec16 | para P-Rec16 | amb P-Rec16 |
|---|---|---|---|---|---|---|---|---|
| dsh-hybrid | 0.790 | 0.666 | 0.357 | 0.754 | 1.000 | 0.914 | 0.571 | 1.000 |
| classic (dsh) | 0.768 | 0.679 | 0.390 | 0.710 | 1.000 | 0.914 | 0.686 | 1.000 |
| bm25-char | 0.823 | 0.692 | 0.381 | 0.808 | 1.000 | 0.914 | 0.629 | 1.000 |
| dense | 0.793 | 0.695 | 0.539 | 0.779 | 1.000 | 0.914 | 0.800 | 1.000 |
| rrf(bm25, dense) | 0.827 | 0.738 | 0.504 | 0.821 | 1.000 | 0.971 | 0.743 | 1.000 |

- continuation（均值覆盖度 0.974）和 ambiguous（0.940）上所有正常方法 P-Rec16 饱和在 1.0，区分度只在 nDCG 的排序细节；hybrid 在 ambiguous 上 0.754，低于 BM25-char（0.808）与 RRF（0.821）。
- revision（改口）上各方法 P-Rec16 都在 0.886–0.971，nDCG 最好的是 rrf(bm25, dense) 0.738，hybrid 0.666；改口句往往和旧决策共享“14 天/30 天”等关键词，词面方法已能命中。
- paraphrase 是断层：hybrid 0.357 / 0.571，低于 classic 0.390 / 0.686（纯秩展开的 hybrid 反而比滑窗计数更差），dense 0.539 / 0.800。原因见 5.4。

### 5.4 paraphrase 与互补性

![图8 词面重合度与 paraphrase 分层](experiments/figures/fig8_paraphrase_strata.png)

| 方法 | 低重合(<0.05, n=15) nDCG | 低重合 P-Rec16 | 低重合 bundle G-Rec | 高重合(≥0.05, n=20) nDCG | 高重合 P-Rec16 | 高重合 bundle G-Rec |
|---|---|---|---|---|---|---|
| dsh-hybrid | 0.074 | 0.133 | 0.233 | 0.570 | 0.900 | 0.287 |
| bm25-char | 0.101 | 0.133 | 0.283 | 0.592 | 1.000 | 0.362 |
| dense | **0.403** | **0.600** | **0.583** | **0.640** | 0.950 | **0.775** |
| dense + rec (0.95) | **0.408** | **0.600** | **0.617** | 0.624 | 0.950 | **0.787** |
| rrf(bm25, dense) | 0.218 | 0.467 | 0.633 | **0.718** | 0.950 | 0.762 |

在真正低重合的 15 条硬改写上，hybrid 与 bm25-char 几乎失效（nDCG 0.074 / 0.101、P-Rec16 均 0.133），dense 为 0.403 / 0.600；剩下的 20 条 paraphrase 仍保留 ≥0.05 的字面重合，hybrid 可到 0.570 / 0.900，与 bm25 同档。这说明：(1) 合成集中的 paraphrase 有残余词面线索，0.357 的均值不能全归因于“词面法完全不行”；(2) 在真正需要同义改写泛化的子集上，char n-gram 覆盖率存在结构性天花板，BGE 类语义向量是当前唯一有实质提升的路线。

![图9 hybrid 与 dense 的命中互补性](experiments/figures/fig9_complementarity.png)

互补性（主 gold 是否进各自 top-16，200 个含 gold 查询）：hybrid 0.910、dense 0.950，两者都命中 179 条、仅 hybrid 命中 3 条、仅 dense 命中 11 条、都未命中 7 条，并集 0.965。分题型看，paraphrase 35 条中两者都命中 19、仅 hybrid 1、仅 dense 9、都未命中 6；revision 仅 hybrid 2、仅 dense 2、都未命中 1。即 hybrid 的独有贡献只有 3/200 个查询，而 dense 能补上 hybrid 漏掉的 11 个；若考虑引入编码模型，RRF 或 dense 第二路比继续调 char 权重更划算。

---

## 6. 消融实验

### 6.1 α（内容权重）

![图4 α 与 rel 模式消融](experiments/figures/fig4_ablation_alpha_mode.png)

| α | nDCG@10 | Hit@1 | P-Rec@16 | bundle G-Rec | bundle PrimHit | novel↓ | rawlinear 中 rec 项占比 |
|---|---|---|---|---|---|---|---|
| 0.00 | 0.009 | 0.000 | 0.000 | 0.031 | 0.030 | 16.0 | 1.00 |
| 0.50 | 0.323 | 0.175 | 0.695 | 0.604 | 0.660 | 16.0 | 0.99 |
| 0.65 | 0.575 | 0.495 | 0.885 | 0.772 | 0.845 | 16.0 | 0.99 |
| 0.80 | 0.673 | 0.800 | 0.900 | 0.797 | 0.885 | 16.0 | 0.98 |
| 0.90 | 0.688 | 0.840 | 0.910 | **0.804** | **0.895** | 16.0 | 0.96 |
| 0.95（默认） | 0.688 | 0.840 | 0.910 | 0.745 | 0.820 | 16.0 | 0.93 |
| 1.00 | 0.685 | 0.840 | 0.910 | 0.741 | 0.820 | 15.8 | 0.00 |

α 从 0 到 0.65 单调上升、0.8 之后进入平台；α=0.90 与 0.95 的 nDCG 完全相同，但 bundle goldRecall 高 0.059、primaryHit 高 0.075。**建议把默认 α 从 0.95 调到 0.90**（在真实数据上复验后再改）。α=1.0 与 0.95 几乎无差，说明默认设置里 5% 的时间项只贡献了边际收益。

`rawlinear 中 rec 项占比` 一列同时解释了 0.2.0 原始值线性混合为何失败：在 40 个查询 × 603 条上统计，理论上 `W=α·rel+(1−α)·rec` 得分质量中 rec 占 0.93（α=0.95 时），因为绝大多数条目 rel=0 或很小而 rec≈0.9；因此若直接用原始值线性混合，α 旋钮无法把内容权重提起来。dsh-memo 改成秩融合后量级被拉平，α=0.95 才能真正体现内容主导。

### 6.2 内容分量构造（relMode）

| 模式 | nDCG@10 | Hit@1 | P-Rec@16 | bundle G-Rec | bundle PrimHit | bundle Prec | novel↓ |
|---|---|---|---|---|---|---|---|
| tier（默认，分位分档+档内秩） | 0.688 | 0.840 | 0.910 | 0.745 | 0.820 | 0.215 | 16.0 |
| plain（全体正 rel 均匀秩） | 0.569 | 0.375 | 0.910 | 0.648 | 0.720 | 0.191 | 16.0 |
| rawlinear（原始 rel/rec 加权） | 0.665 | 0.805 | 0.885 | 0.766 | 0.860 | 0.220 | 14.7 |
| noidf（去掉 IDF 权重） | 0.686 | 0.820 | 0.915 | 0.735 | 0.815 | 0.212 | 15.6 |

- **分档是关键**：plain 把上百个正 rel 条目均匀铺在 0–1 上，相邻条目的秩间距只有约 1/(n_pos)≈0.01 以下；0.05 的 recency 秩扰动就能把排名翻转，Hit@1 从 0.840 掉到 0.375。分档后顶层只有少数条目，档内秩间距（0.15/(m−1)）远大于时间扰动，因此保护了 top-1/top-10 排序。
- **rawlinear 在本基准未崩**：nDCG 0.665（与 tier 差 0.023），bundle goldRecall 0.766 甚至略高、novel 14.7 更少。原因是本基准中 continuation/ambiguous 类查询覆盖率高达 0.8–1.0，0.95×rel 可达 0.8 量级，足以压过 0.05×rec；而 0.2.0 文档描述的崩溃场景是 rel 只有 0.002–0.007（旧条目远长于新条目）。这提示 rank fusion 的主要价值是**跨数据规模/长度分布的鲁棒性**（不依赖 rel 的绝对量级），而非在本分布上天然比线性混合高多少。
- **IDF 几乎无影响**：noidf 的 nDCG 只低 0.002、P-Rec16 略高 0.005，bundle goldRecall 低 0.010；在本集上分档后的相对顺序主要由覆盖率的分子结构决定，IDF 权重带来的变化有限。

### 6.3 halfLifeDays：hybrid 路径中的“死参数”

| halfLifeDays | 3 | 7 | 14 | 30 | 60 | 90 | 180 |
|---|---|---|---|---|---|---|---|
| nDCG@10 | 0.6878 | 0.6878 | 0.6878 | 0.6878 | 0.6878 | 0.6878 | 0.6878 |
| P-Rec@16 | 0.9100 | 0.9100 | 0.9100 | 0.9100 | 0.9100 | 0.9100 | 0.9100 |
| bundle G-Rec | 0.7450 | 0.7450 | 0.7450 | 0.7450 | 0.7450 | 0.7450 | 0.7450 |
| bundle PrimHit | 0.8200 | 0.8200 | 0.8200 | 0.8200 | 0.8200 | 0.8200 | 0.8200 |

全部指标逐位相同。数学原因很直接：hybrid 路径中时间项进入打分前经过 `rankValues(rec)`，而 `rec=2^(−age/halfLifeDays)` 对任意 halfLifeDays>0 都是按 age 单调递减，转秩后排序完全一致；只有并列或数值下溢才可能改变秩，本数据中均不存在。因此：

- `算法说明-检索.md` 中“默认 14 天，最值得用真实数据 A/B”的参数在 0.3.4 的默认 hybrid 路径里**根本没有效果**；面板上的半衰期滑块同样只对 `recency` 路径（以及 `recencyPath` 的绝对门槛）有效。
- 若希望半衰期在 hybrid 中真正生效，需要让时间分量不再只依赖排序，例如对 age 设绝对天级分档（如 7 天内/30 天内/90 天内/更早）再融合，或改用经校准的指数项与内容分量相加/相乘，而不是纯批内秩。

### 6.4 neighborK 与交付预算

![图5 neighborK 与预算](experiments/figures/fig5_neighbor_budget.png)

| neighborK | bundle G-Rec | bundle PrimHit | bundle Prec | novel↓ |
|---|---|---|---|---|
| 0 | 0.753 | **0.925** | 0.216 | **14.1** |
| 2 | **0.763** | 0.865 | 0.220 | 15.7 |
| 4（默认） | 0.745 | 0.820 | 0.215 | 16.0 |
| 8 | 0.743 | 0.820 | 0.215 | 16.0 |

邻域扩张在合成集上对 goldRecall 的增益出现在 k=2（0.753→0.763），k=4 反而略降到 0.745，且 primaryHit 从 k=0 的 0.925 一路降到 0.820；邻域扩张带入的相邻非 gold 条目挤占 16 条预算，并让 novel 带出从 14.1 升到 16。作者在 182 对改口黄金集上观察到邻域扩张能把成对带回从 109/182 提到 95→109（k=4 有帮助），本基准的线索邻接结构与作者黄金集不同（干扰条目穿插、主题规模固定 18–27）；因此**neighborK 的收益高度依赖真实改口在时间序列上的邻接分布**，建议在真实记忆库上单独复验 k=2 vs 4，而不是直接删掉。

| relatedOldMax | bundle G-Rec | bundle PrimHit | bundle Prec | novel↓ |
|---|---|---|---|---|
| 8 | 0.596 | 0.805 | **0.342** | 8.0 |
| 16（评测口径） | 0.745 | 0.820 | 0.215 | 16.0 |
| 32 | 0.886 | 0.905 | 0.127 | 30.1 |
| 60 | **0.956** | **0.960** | 0.072 | 50.6 |

本集中大主题有 18–27 条记忆，16 条预算只能覆盖单个主题的大半；即使排序完美，goldRecall 在预算 16 下也天然受限。预算提到 32 可把 goldRecall 从 0.745 提到 0.886、primaryHit 提到 0.905，但上下文长度约翻倍、precision 砍半，且 novel 噪声同步放大到 30 条。默认 16 是“上下文压缩”与召回的折中，评测显示其代价是约 1/4 的 gold 条目被截断。

### 6.5 novel 噪声诊断

![图6 novel 噪声](experiments/figures/fig6_novel_noise.png)

24 个 novel 查询上，16 个方法中 15 个平均带出 ≥15.7 条，唯一略低的是 classic 原生 15.3 条——**预算全部被无关旧记忆塞满**。对 dsh-hybrid 进一步诊断：

- `maxRel`（查询对全部旧条目的最大 IDF 覆盖率）均值 **0.0501**，24/24 个查询都 ≥0.02，因此代码里的 `_maxRel < 0.02 → 全部归零` 绝对门一次都没触发；
- 触发后按分位档，前 1% / 前 10% 总能把一些“沾边”条目的 rel 抬到 0.85 / 0.55 档，再叠加 minWeight=0.05 的过滤，结果是 delivered=16.0、`fullCarryFrac=1.0`、平均选中 5.79 个主题。

原因是分位分档是**批内相对量**，只要极小的字面重合（如“继续”“记录”“更新”等通用 2–3 gram）存在且 maxRel 刚过 0.02，就一定会有条目进入高档；而中文短文本在 603 条池子上 maxRel 超过 0.02 几乎必然。实际 merge 时这 16 条无关旧记忆会被送进模型，浪费上下文并有误导归并/改口判断的风险，属于当前实现最值得修的工程问题之一。

---

## 7. 效率与规模扩展性

![图7 时延与规模](experiments/figures/fig7_efficiency.png)

**单查询时延（N=603，Windows/Node 22，RTX 5060 Laptop）**

| 阶段 | 耗时 | 说明 |
|---|---|---|
| dsh-hybrid 原生 `pickRelated` | 32.14 ms | 每次调用为全部 603 条旧记忆重算 contentBasis、IDF、rel、rec |
| dsh-hybrid 缓存 basis 镜像 | 6.71 ms | 预计算旧条目 basis 与 IDF 后的同一套打分（离线评估实现） |
| classic 原生 `pickRelated` | 11.77 ms | 旧滑窗计数 + 整主题带出 |
| bm25-char | 2.12 ms | 256 维 char 倒排；不含建索引（一次性 31.14 ms） |
| bm25-word (jieba) | 1.44 ms | 不含 jieba 分词；实测 jieba 分词 0.36 ms/条文本 |
| tfidf-cos (char) | 3.77 ms | 稀疏向量点积 |
| bm25 + rec (minmax 0.95) | 3.49 ms | 含 bm25-char 打分 + 归一化融合 |
| rrf(bm25, dense) | 3.28 ms | 含 bm25-char 与 dense 扫描/排序，**不含** BGE 查询编码 |
| dense 向量扫描 | 0.76 ms | 603×512 点积；不含模型加载与查询编码 |
| BGE 查询编码（GPU，bs=1） | 78.96 ms/条 | 单条编码受 kernel launch/拷贝开销主导 |
| BGE 查询编码（GPU，bs=8 / 32） | 3.02 / 1.09 ms/条 | 批量吞吐；模型加载 14.09 s，权重 91.4 MB，需 Python+PyTorch |

- **性能最大低垂果实是缓存旧条目 basis 与 IDF**：原生 32.14 ms 降到 6.71 ms（约 4.8×），完全不改变算法行为，只需在记忆条目变更时增量更新缓存；对本地桌面插件 25 ms 的差距虽然用户无感，但在批量回放/整理上百条时会线性放大。
- **稠密检索的代价不只在打分**：向量扫描 0.76 ms 很便宜，但单条新记忆编码要 ~79 ms（GPU 批 32 条才摊到 1.09 ms/条），还要加载 14 s、91 MB 权重与 PyTorch 运行时，且需 Python 子进程/服务常驻；与插件 README 主打的“零依赖、纯本地、离线”安装形态冲突。若只把 BGE 作为可选增强（缺少模型时优雅回退），其收益是 nDCG +0.041、paraphrase +0.18、bundle goldRecall +0.098。
- **规模扩展**（克隆条目合成 603→2412→6030 条，24 个查询的微基准；均值为近似值，dense 在 2412 处出现低于 603 的抖动，反映小规模计时噪声）：

| N | dsh-hybrid 镜像 | bm25-char | dense 扫描 | bm25 索引构建（一次性） |
|---|---|---|---|---|
| 603 | 9.04 ms | 5.18 ms | 4.89 ms | 31.14 ms |
| 2412 | 31.20 ms | 18.81 ms | 3.15 ms | 88.83 ms |
| 6030 | 84.81 ms | 28.56 ms | 5.22 ms | 134.49 ms |

hybrid 随 N 近似线性（603→6030 增 10 倍，耗时增 9.4 倍），主要开销是每条旧记忆的 rel 与批内排序；到 6000 条时单查询 85 ms，若每次整理都重算尚有可用性，但缓存/增量更新后可压到接近 bm25-char 的量级。BM25 建索引一次性 31–134 ms 可接受，也可持久化。

---

## 8. 讨论与建议

### 8.1 与相关工作对比的结论

1. **秩融合方向正确，但需要两路都强**：等权 RRF 把 recency 当独立专家（`rrf(bm25, rec)`）会崩到 nDCG 0.167，GA 式 min-max 等权（0.5）也把 dense 从 0.729 拉到 0.183；dsh-hybrid 用 α=0.95 把时间项压成轻微扰动，避免了这一坑，这与 Mem0 把 recency 当小增益（0.3×–1.5×）的工程经验一致。另一方面，`rrf(bm25, dense)` 告诉我们：只有当两路都是高精度内容检索器时，rank fusion 才能带来 0.754 的最好结果；dsh-hybrid 的第二路（或内容路）不够强，所以融合收益受限。
2. **时间项不是召回主贡献，乘性衰减会伤旧决策**：`bm25 * rec`（类似时间感知 BM25 的乘性衰减）nDCG 0.687、Hit@1 0.765，低于纯 bm25-char 的 0.721/0.825，因为 30–58 天前的旧决策被时间因子打折，让更新的弱相关内容排上来。对“长期决定/改口”这种以旧决策为 gold 的任务，recency 只适合做平局打破（tie-breaker），不适合做主相关性。
3. **覆盖率不是检索分数的好替代**：`relScoreIdf` 用“旧条目被新条目覆盖的比例”衡量相关，对长旧条目有归一，但缺少查询侧 IDF 权重、TF 饱和与文档长度联合归一；它在混合主题时对“旧条目里一小段被完整复述”给高分，对“整条旧条目被部分改写”给低分，与 BM25 的排序行为不同。BM25-char 的 nDCG 0.721 说明仅靠同样的 2–3 gram 特征、换成标准 BM25 公式就能明显更好，这是最值得优先验证的替换/融合方向。

### 8.2 文档与实现不一致（建议在开源前修正）

- `算法说明-检索.md` 全篇仍是 0.2.x 的 `rel = coh^relSharpness`、α=0.65、halfLifeDays=14，未提及 IDF 加权覆盖率、分位分档、秩融合；README 第 146 行把读者引向该文档。若按文档调参（例如把 α 调回 0.65），在本评测中 nDCG 会从 0.688 掉到 0.575、bundle goldRecall 从 0.745 掉到 0.772（primaryHit 0.845）。建议按 `retrieval.js` 现行实现重写该文档，并标注 0.3.3/0.3.4 的默认值。
- README 第 140 行声称“经多轮对比实验验证……实验数据表现很好看”，但仓库未包含任何评测脚本、基准数据或结果；建议要么在仓库新增 `benchmark/` 复现实验（可参考本报告 `experiments/`），要么把表述改为“基于团队内部真实记忆的离线回放（数据未随包发布）”，避免开源后被质疑不可复现。
- “halfLifeDays 最值得 A/B”在 hybrid 路径中不成立（见 6.3）：要么在 UI/文档中明确它只对 `recency` 模式生效，要么把时间分量改成对 halfLife 敏感的形式后再宣传可调。
- 文件头 v0.3.3 与包版本 0.3.4 不一致，`retrieval.js` 注释里 `carryTopN` 仍写“前 8 条”与实际默认 12 不一致，建议统一。

### 8.3 对 dsh-memo 的改进建议（按优先级）

| 优先级 | 问题 | 建议 | 预期依据 |
|---|---|---|---|
| P0 | 原生 `pickRelated` 每次重算全部旧条目 basis/IDF，32.14 ms/query | 在插件内缓存每条旧记忆的 `contentBasis` 与整库 IDF，条目/状态变化时失效；只在新增/修改时增量更新 | 同算法镜像缓存后 6.71 ms（4.8×），不改行为 |
| P0 | 内容分判别力低于标准 BM25/TF-IDF | 在零依赖 JS 内把 `relScoreIdf` 换成带 TF 饱和与长度归一的 BM25-char 分数（再走现有分档/秩融合/bundle），或与现有覆盖率做两路融合；离线先在本报告基准验证 | bm25-char nDCG 0.721 / bundle G-Rec 0.790 vs hybrid 0.688 / 0.745；同为 char 2–3 gram，无需新依赖 |
| P1 | α=0.95 时时间项边际收益低，α=0.90 在交付上更好 | 默认 α 试改为 0.90（nDCG 不变，bundle goldRecall +0.059，primaryHit +0.075）；用真实记忆回放做最终确认 | 表 6.1 |
| P1 | halfLifeDays 在 hybrid 中是死参数，文档却称最值得 A/B | 二选一：(a) UI 仅对 recency 模式展示该参数并修文档；(b) 时间分量改为绝对天级分档或校准后的指数加权，让半衰期真正影响排序 | 表 6.3；3–180 天指标完全相同 |
| P1 | novel 查询仍带满 16 条无关旧记忆 | 提高绝对门限并加相对检查：如 `maxRel < 0.08` 或 `maxRel < 3×中位 rel` 时不走分位分档，直接返回空/仅碎主题；同时把 `maxRel<0.02` 的缺陷写进单测 | novelDiag：maxRel 均值 0.0501，24/24 过 0.02 门，delivered 16/16，平均 5.79 主题 |
| P2 | neighborK=4 在本基准略伤 goldRecall 与 primaryHit | 在真实记忆库上复验 k=2 与 k=4；若真实改口邻接收益成立再保留 4，否则降到 2 | k=0/2/4/8 bundle G-Rec 0.753/0.763/0.745/0.743，primaryHit 0.925/0.865/0.820/0.820 |
| P2 | 16 条预算截断约 1/4 gold；32 条可到 0.886 | 若 merge 上下文允许，可按主题规模动态分配预算（如单主题 carry 12→16、总预算 24），或只对 novel 低置信度时收缩 | 表 6.4：16→32 时 G-Rec 0.745→0.886，precision 0.215→0.127 |
| P2 | 若允许可选稠密通道 | 提供可选 BGE 第二路，与 BM25-char 做 RRF（权重偏向内容），缺模型时回退现有纯 JS 路径 | rrf(bm25, dense) nDCG 0.754 / paraphrase 0.504；但需权衡 91.4 MB 模型、14 s 加载与 Python 依赖 |

---

## 9. 局限与威胁

1. **合成基准的外部效度有限**：评测集由模板生成（主题词表 + 线索模板），continuation/ambiguous 与旧记忆词面重合度 >0.94，天然偏向词面方法；paraphrase 子集只有 35 条，其中低重合仅 15 条，置信区间较宽（如 dense 低重合 nDCG 0.403 的标准误会较大）。作者团队的 182 对真实改口黄金集与真实记忆日志不在包内，本报告结论应理解为“可复现的第三方压力测试”，不能直接替代真实数据上的 A/B。
2. **对比方法未做超参搜索**：BM25 用常用默认 k1=1.5、b=0.75；TF-IDF 为标准 log-TF 余弦；dense 用零样本 BGE-small-zh 的 CLS 向量且未加检索指令前缀；RRF 固定 k=60；未对每种方法做网格搜索。因此“最优基线”未必最优，但已足以说明 dsh-hybrid 相对标准方法没有优势。bundle 选择器对非 hybrid 方法 gate=0，对 hybrid gate=0.05，这一差异略偏向基线（允许更低分条目进入），但不改变量级。
3. **指标与预算口径**：交付评测以 `mergeOldCap=16` 为统一预算，且剔除了插件中无条件带走的碎主题条目；线上真实 merge 的预算、模型上下文窗口、以及模型对旧条目的实际利用效率未纳入（没有调用 LLM 评估最终归并/改口准确率）。precision 的分母固定 16、而平均 gold 只有 4.52 条，因此 precision 绝对值偏低是定义使然，应主要横向比较。
4. **时延测量**：为 JS 微基准，未测磁盘 I/O、插件主进程调度与模型调用；单查询 BGE 编码 78.96 ms 是 GPU bs=1 warm 结果，批量场景见 1.09 ms/条；jieba 0.36 ms/条仅覆盖单条短文本；规模实验用克隆条目，可能受 JIT 与缓存抖动影响（dense 2412 条耗时低于 603 条即为噪声），只能看数量级与线性趋势。
5. **dsh-memo 内部逻辑边界**：本报告针对的是 `retrieval.js` 的检索选条层，不包含后续 LLM 归并、改口判定、JEV 判断与主题归纳效果；即便选条指标落后于外部基线，实际归并准确率还取决于模型对这些旧条目的使用方式，需要端到端实验才能回答。

---

## 10. 复现说明

所有文件位于 `experiments/`，报告内图片位于 `experiments/figures/`：

| 文件 | 作用 |
|---|---|
| `gen_benchmark.py` → `benchmark.json` | 生成 603 条旧记忆、224 个查询批次与 gold 标签（seed=20261217） |
| `bench_stats.py` | 难度校准统计（覆盖率分布、gold 年龄、失效条目等） |
| `prep_features.py` → `tokens.json` / `embeddings.json` | jieba 分词；BGE-small-zh CLS 句向量（853 条文本，dim 512） |
| `eval_retrieval.mjs` → `results.json` / `per_query.json` | 16 种方法逐查询打分、bundle/flat 交付、消融、规模时延；hybrid 镜像与原生插件一致性校验 |
| `bench_encode_latency.py` → `latency_dense.json` | jieba 分词与 BGE 查询编码时延 |
| `analyze_results.py` → `analysis.json` + `figures/*.png` | Wilcoxon/bootstrap 检验、paraphrase 分层、互补性分析、9 张图 |

复现命令（PowerShell，在 `experiments` 目录下；注意 PATH 中的 `python` 是沙箱 runtime，需用 Anaconda 的 Python）：

```powershell
& "C:\Users\R9000P\anaconda3\python.exe" .\gen_benchmark.py
& "C:\Users\R9000P\anaconda3\python.exe" .\bench_stats.py
$env:HF_HUB_OFFLINE="1"; $env:TRANSFORMERS_OFFLINE="1"
& "C:\Users\R9000P\anaconda3\python.exe" .\prep_features.py
& "C:\Users\R9000P\anaconda3\python.exe" .\bench_encode_latency.py
node .\eval_retrieval.mjs
& "C:\Users\R9000P\anaconda3\python.exe" .\analyze_results.py
```

源码位于 `dsh-memo\dsh-memo\`（由 `dsh-memo-0.3.4(1).zip` 解压）；本实验未修改插件源码，评测导入其 `retrieval.js` 的 `pickRelated`、`contentBasis`、`relScoreIdf`、`buildIdf`、`recScore`、`rankValues` 等函数。

---

## 参考文献

1. Park J S, O'Brien J C, Cai C J, et al. Generative Agents: Interactive Simulacra of Human Behavior. UIST 2023. https://dl.acm.org/doi/fullHtml/10.1145/3586183.3606763
2. Zhong W, Guo L, Gao Q, et al. MemoryBank: Enhancing Large Language Models with Long-Term Memory. AAAI 2024. https://arxiv.org/pdf/2305.10250v3.pdf
3. Cormack G V, Clarke C L A, Büttcher S. Reciprocal Rank Fusion Outperforms Condorcet and Individual Rank Learning Methods. SIGIR 2009. https://cormack.uwaterloo.ca/cormack/cormacksigir09-rrf.pdf
4. Robertson S, Zaragoza H. The Probabilistic Relevance Framework: BM25 and Beyond. Foundations and Trends in Information Retrieval, 2009. http://www.shturl.cc/5709cbe34a3424585775f49355b107e615
5. Li X, Croft W B. Time-Based Language Models. SIGIR 2003；Efron M 等. Time-aware retrieval（CIKM 2013，BM25 与时间衰减因子结合）. https://cs.ucr.edu/~vagelis/publications/timelyqueriesCIKM2013.pdf
6. Mem0. AI Memory Management for LLMs and Agents. https://mem0.ai/blog/ai-memory-management-for-llms-and-agents ；Memory Retrieval Strategies. https://mem0.ai/library/context-engineering/memory-retrieval-strategies-for-ai-agents
7. dsh-memo 源码包：`retrieval.js`、`index.js`、`README.md`、`算法说明-检索.md`（v0.3.4 zip，本地阅读）。