# -*- coding: utf-8 -*-
"""统计分析 + 图表生成：读取 results.json / per_query.json / benchmark.json / latency_dense.json。"""
import json, os, math
import numpy as np
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Patch

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(HERE, "figures")
os.makedirs(FIG, exist_ok=True)

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 150
plt.rcParams["savefig.dpi"] = 180
plt.rcParams["font.size"] = 10

R = json.load(open(os.path.join(HERE, "results.json"), encoding="utf-8"))
PQ = json.load(open(os.path.join(HERE, "per_query.json"), encoding="utf-8"))
B = json.load(open(os.path.join(HERE, "benchmark.json"), encoding="utf-8"))
LAT = json.load(open(os.path.join(HERE, "latency_dense.json"), encoding="utf-8"))

METHODS = list(R["methods"].keys())
GOLD_METHODS = [m for m in METHODS if m != "recency (dsh)"]
QBY = {q["id"]: q for q in B["queries"]}
ENTRY = {e["id"]: e for e in B["entries"]}
gold_ids = [q["id"] for q in B["queries"] if q["category"] != "novel"]

# ---------------------------------------------------------------------------
# 0. 查询-主 gold 字符 2-gram 覆盖率（刻画词面难度）
# ---------------------------------------------------------------------------
def bigrams(s):
    s = "".join(str(s).split())
    return {s[i:i + 2] for i in range(len(s) - 1)}

def coverage(gold_text, query_text):
    G, Q = bigrams(gold_text), bigrams(query_text)
    if not G:
        return 0.0
    return len(G & Q) / len(G)

q_cov = {}
for q in B["queries"]:
    if q["category"] == "novel":
        continue
    p2 = [g["id"] for g in q["gold"] if g["grade"] == 2]
    qt = "\n".join(x["text"] for x in q["new"])
    q_cov[q["id"]] = max(coverage(ENTRY[i]["text"], qt) for i in p2) if p2 else 0.0

cov_by_cat = {}
for c in ["continuation", "revision", "paraphrase", "ambiguous"]:
    vals = [q_cov[q["id"]] for q in B["queries"] if q["category"] == c and q["id"] in q_cov]
    cov_by_cat[c] = {
        "n": len(vals), "mean": float(np.mean(vals)), "median": float(np.median(vals)),
        "min": float(np.min(vals)), "max": float(np.max(vals)),
        "frac_ge_0.05": float(np.mean(np.array(vals) >= 0.05)),
        "frac_ge_0.10": float(np.mean(np.array(vals) >= 0.10)),
    }

# paraphrase 分层
para_ids = [q["id"] for q in B["queries"] if q["category"] == "paraphrase"]
strata = {"low (<0.05)": [i for i in para_ids if q_cov[i] < 0.05],
          "high (>=0.05)": [i for i in para_ids if q_cov[i] >= 0.05]}

def rows_for(method, ids):
    by = {r["id"]: r for r in PQ[method]}
    return [by[i] for i in ids]

# ---------------------------------------------------------------------------
# 1. 主表 + 显著性检验 + bootstrap
# ---------------------------------------------------------------------------
rng = np.random.default_rng(20261217)

def paired_tests(a, b, n_boot=10000):
    """a = 对比方法, b = dsh-hybrid; 返回 diff(a-b) 均值、bootstrap 95%CI、Wilcoxon p。"""
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = a - b
    n = len(d)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot = d[idx].mean(axis=1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    if np.all(d == 0):
        p = 1.0
    else:
        try:
            p = float(stats.wilcoxon(a, b, zero_method="wilcox", alternative="two-sided").pvalue)
        except ValueError:
            p = 1.0
    return {"diff": float(d.mean()), "ci_lo": float(lo), "ci_hi": float(hi), "p_wilcoxon": p,
            "win": int((d > 1e-12).sum()), "tie": int((np.abs(d) <= 1e-12).sum()), "lose": int((d < -1e-12).sum())}

COMPARE = [
    "classic (dsh)", "tfidf-cos (char)", "bm25-char", "bm25-word (jieba)",
    "bm25 * rec", "bm25 + rec (minmax 0.95)", "dense bge-small-zh",
    "dense + rec (minmax 0.95)", "rrf(bm25, dense) k=60",
    "rrf(bm25, rec) w=0.95/0.05", "rrf(bm25, dense, rec) k=60",
]
HYB = "dsh-hybrid (0.3.3)"

tests = {}
for metric_key, label in [("ndcg10", "nDCG@10"), ("primRecall16", "PrimaryRecall@16")]:
    tests[label] = {}
    hyb_rows = rows_for(HYB, gold_ids)
    b = [r[metric_key] for r in hyb_rows]
    raw_ps = []
    for m in COMPARE:
        a = [r[metric_key] for r in rows_for(m, gold_ids)]
        t = paired_tests(a, b)
        t["better"] = bool(t["diff"] > 0)
        tests[label][m] = t
        raw_ps.append(t["p_wilcoxon"])
    # Holm 校正
    order = np.argsort(raw_ps)
    m_ = len(raw_ps)
    adj = np.empty(m_)
    prev = 0.0
    for k, oi in enumerate(order):
        prev = max(prev, min(1.0, raw_ps[oi] * (m_ - k)))
        adj[oi] = prev
    for k, m in enumerate(COMPARE):
        tests[label][m]["p_holm"] = float(adj[k])

# bundle goldRecall / primaryHit: 用 per_query 的 bundle_ 指标（与 results 一致）
tests["bundle_goldRecall"] = {}
b = [r["bundle_goldRecall"] for r in rows_for(HYB, gold_ids)]
raw_ps = []
for m in [x for x in COMPARE if x != "classic (dsh)"]:
    a = [r["bundle_goldRecall"] for r in rows_for(m, gold_ids)]
    t = paired_tests(a, b)
    tests["bundle_goldRecall"][m] = t
    raw_ps.append(t["p_wilcoxon"])
order = np.argsort(raw_ps)
prev = 0.0
for k, oi in enumerate(order):
    prev = max(prev, min(1.0, raw_ps[oi] * (len(raw_ps) - k)))
    tests["bundle_goldRecall"][list(tests["bundle_goldRecall"].keys())[oi]]["p_holm"] = float(prev)

# 方法均值 ± bootstrap 95%CI（nDCG@10）
ci = {}
for m in METHODS:
    a = np.array([r["ndcg10"] for r in rows_for(m, gold_ids)])
    bs = a[rng.integers(0, len(a), size=(5000, len(a)))].mean(axis=1)
    ci[m] = {"mean": float(a.mean()), "lo": float(np.percentile(bs, 2.5)), "hi": float(np.percentile(bs, 97.5))}

# ---------------------------------------------------------------------------
# 2. 互补性分析：dsh-hybrid vs dense / rrf
# ---------------------------------------------------------------------------
def hit_ids(method, key, k):
    """主 gold（grade 2）是否进 top-k（ranking 指标），逐查询。"""
    out = set()
    # 用 primRecall16 只有 k=16；top-10 用 hit 不在 per_query 里，按 ndcg 无法判断，重算：读 results 无 top10 排名。
    # 这里用 per_query 可用字段：primRecall16（top-16 命中主 gold）。top-10 用近似：未保存，跳过。
    return out

# 重算 top-10/top-16 主 gold 命中需要重跑打分，代价高；改用 delivery bundle/prim 与 primRecall16 做互补。
def comp_pair(m1, m2, key):
    r1 = {r["id"]: r for r in PQ[m1]}
    r2 = {r["id"]: r for r in PQ[m2]}
    both = only1 = only2 = neither = 0
    cats = {}
    for qid in gold_ids:
        c = QBY[qid]["category"]
        v1, v2 = r1[qid][key], r2[qid][key]
        cats.setdefault(c, [0, 0, 0, 0])
        if v1 and v2: both += 1; cats[c][0] += 1
        elif v1: only1 += 1; cats[c][1] += 1
        elif v2: only2 += 1; cats[c][2] += 1
        else: neither += 1; cats[c][3] += 1
    n = len(gold_ids)
    return {"both": both, "only_m1": only1, "only_m2": only2, "neither": neither, "n": n,
            "union": (both + only1 + only2) / n, "m1": (both + only1) / n, "m2": (both + only2) / n,
            "by_cat": cats}

comp = {
    "primRecall16 hybrid vs dense": comp_pair(HYB, "dense bge-small-zh", "primRecall16"),
    "primRecall16 hybrid vs rrf(bm25,dense)": comp_pair(HYB, "rrf(bm25, dense) k=60", "primRecall16"),
    "primRecall16 hybrid vs bm25-char": comp_pair(HYB, "bm25-char", "primRecall16"),
}

# ---------------------------------------------------------------------------
# 3. 汇总表 -> analysis.json / markdown
# ---------------------------------------------------------------------------
def rnd(x, n=4):
    return round(float(x), n)

main_rows = []
for m in METHODS:
    rm = R["methods"][m]
    rk = rm["ranking"]
    row = {
        "method": m,
        "ndcg10": rnd(rk["ndcg10"]["overall"]), "mrr20": rnd(rk["mrr20"]["overall"]),
        "hit1": rnd(rk["hit1"]["overall"]), "primRecall16": rnd(rk["primRecall16"]["overall"]),
        "recall10": rnd(rk["recall10"]["overall"]), "recall20": rnd(rk["recall20"]["overall"]),
        "flat_goldRecall": rnd(rm["flat16"]["all"]["goldRecall"]),
        "flat_primaryHit": rnd(rm["flat16"]["all"]["primaryHit"]),
        "bundle_goldRecall": rnd(rm["bundle16"]["all"]["goldRecall"]),
        "bundle_primaryHit": rnd(rm["bundle16"]["all"]["primaryHit"]),
        "bundle_precision": rnd(rm["bundle16"]["all"]["precision"]),
        "novel_delivered": rnd(rm["bundle16"]["novel"]["deliveredCount"], 2),
        "scoring_ms": rnd(rm["scoringMsPerQuery"], 2),
        "native_ms": rnd(rm["native"]["msPerQuery"], 2) if rm.get("native") else None,
        "native_bundle_goldRecall": rnd(rm["native"]["all"]["goldRecall"]) if rm.get("native") else None,
        "native_bundle_primaryHit": rnd(rm["native"]["all"]["primaryHit"]) if rm.get("native") else None,
        "native_bundle_precision": rnd(rm["native"]["all"]["precision"]) if rm.get("native") else None,
    }
    main_rows.append(row)

cat_rows = []
CATS = ["continuation", "revision", "paraphrase", "ambiguous"]
for m in METHODS:
    rm = R["methods"][m]
    row = {"method": m}
    for c in CATS:
        row[f"ndcg_{c}"] = rnd(rm["ranking"]["ndcg10"][c])
        row[f"pr16_{c}"] = rnd(rm["ranking"]["primRecall16"][c])
        row[f"mrr_{c}"] = rnd(rm["ranking"]["mrr20"][c])
    cat_rows.append(row)

analysis = {
    "coverage_by_category": cov_by_cat,
    "paraphrase_strata": {k: len(v) for k, v in strata.items()},
    "para_strata_metrics": {},
    "significance_vs_hybrid": tests,
    "ndcg_ci": ci,
    "complementarity": comp,
    "main_rows": main_rows,
    "cat_rows": cat_rows,
}
for m in METHODS:
    analysis["para_strata_metrics"][m] = {}
    for k, ids in strata.items():
        rr = rows_for(m, ids)
        if not rr:
            continue
        analysis["para_strata_metrics"][m][k] = {
            "ndcg10": rnd(np.mean([r["ndcg10"] for r in rr])),
            "primRecall16": rnd(np.mean([r["primRecall16"] for r in rr])),
            "bundle_goldRecall": rnd(np.mean([r["bundle_goldRecall"] for r in rr])),
        }
json.dump(analysis, open(os.path.join(HERE, "analysis.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)

print("=== coverage by category ===")
for c, v in cov_by_cat.items():
    print(c, {k: (round(x, 3) if isinstance(x, float) else x) for k, x in v.items()})
print("paraphrase strata:", {k: len(v) for k, v in strata.items()})
print("=== significance (nDCG@10) ===")
for m, t in tests["nDCG@10"].items():
    print(f"{m:30s} diff={t['diff']:+.4f} CI[{t['ci_lo']:+.4f},{t['ci_hi']:+.4f}] p={t['p_wilcoxon']:.3g} holm={t['p_holm']:.3g} win/tie/lose={t['win']}/{t['tie']}/{t['lose']}")
print("=== significance (primRecall16) ===")
for m, t in tests["PrimaryRecall@16"].items():
    print(f"{m:30s} diff={t['diff']:+.4f} CI[{t['ci_lo']:+.4f},{t['ci_hi']:+.4f}] p={t['p_wilcoxon']:.3g} holm={t['p_holm']:.3g} win/tie/lose={t['win']}/{t['tie']}/{t['lose']}")
print("=== significance (bundle goldRecall) ===")
for m, t in tests["bundle_goldRecall"].items():
    print(f"{m:30s} diff={t['diff']:+.4f} CI[{t['ci_lo']:+.4f},{t['ci_hi']:+.4f}] p={t['p_wilcoxon']:.3g} holm={t['p_holm']:.3g} win/tie/lose={t['win']}/{t['tie']}/{t['lose']}")
print("=== complementarity ===")
for k, v in comp.items():
    print(k, {kk: (round(vv, 3) if isinstance(vv, float) else vv) for kk, vv in v.items() if kk != "by_cat"})
print("=== paraphrase strata ===")
for m in [HYB, "classic (dsh)", "bm25-char", "dense bge-small-zh", "rrf(bm25, dense) k=60"]:
    print(m, analysis["para_strata_metrics"][m])

# ---------------------------------------------------------------------------
# 4. 图表
# ---------------------------------------------------------------------------
COLORS = {
    "dsh": "#e07b39", "lex": "#4c72b0", "dense": "#55a868", "fusion": "#8172b3", "rec": "#999999",
}
def group_of(m):
    if m.startswith("dsh-"): return "dsh"
    if m.startswith("recency"): return "rec"
    if m.startswith("dense bge") or m.startswith("dense +"): return "dense"
    if m.startswith("rrf"): return "fusion"
    return "lex"

SHORT = {
    "recency (dsh)": "recency",
    "classic (dsh)": "classic",
    "dsh-hybrid (0.3.3)": "dsh-hybrid",
    "tfidf-cos (char)": "tfidf-cos",
    "bm25-char": "bm25-char",
    "bm25-word (jieba)": "bm25-word",
    "bm25 * rec": "bm25*rec",
    "bm25 + rec (minmax 0.5)": "bm25+rec(.5)",
    "bm25 + rec (minmax 0.95)": "bm25+rec(.95)",
    "dense bge-small-zh": "dense",
    "dense + rec (minmax 0.5)": "dense+rec(.5)",
    "dense + rec (minmax 0.95)": "dense+rec(.95)",
    "rrf(bm25, rec) k=60": "rrf(bm25,rec)",
    "rrf(bm25, rec) w=0.95/0.05": "rrf(bm25,rec)w.95",
    "rrf(bm25, dense) k=60": "rrf(bm25,dense)",
    "rrf(bm25, dense, rec) k=60": "rrf(3路)",
}
GROUP_LABEL = {"dsh": "dsh-memo 系列", "lex": "词面/稀疏检索", "dense": "稠密检索(BGE)", "fusion": "秩融合", "rec": "纯时间衰减"}

# ---- Fig 1 主对比 ----
order = sorted(METHODS, key=lambda m: R["methods"][m]["ranking"]["ndcg10"]["overall"])
fig, axes = plt.subplots(1, 2, figsize=(13, 6.8), sharey=True)
y = np.arange(len(order))
nd = [R["methods"][m]["ranking"]["ndcg10"]["overall"] for m in order]
cols = [COLORS[group_of(m)] for m in order]
axes[0].barh(y, nd, color=cols, edgecolor="white")
for i, v in enumerate(nd):
    axes[0].text(v + 0.008, i, f"{v:.3f}", va="center", fontsize=8)
axes[0].set_yticks(y); axes[0].set_yticklabels([SHORT[m] for m in order], fontsize=9)
axes[0].set_xlim(0, 1.0); axes[0].set_xlabel("nDCG@10（越高越好）"); axes[0].set_title("逐条排序质量（nDCG@10）")
axes[0].grid(axis="x", alpha=0.25)

bg = []
for m in order:
    if m.startswith("dsh-") or m == "classic (dsh)":
        bg.append(R["methods"][m]["native"]["all"]["goldRecall"])
    else:
        bg.append(R["methods"][m]["bundle16"]["all"]["goldRecall"])
axes[1].barh(y, bg, color=cols, edgecolor="white")
for i, v in enumerate(bg):
    axes[1].text(v + 0.008, i, f"{v:.3f}", va="center", fontsize=8)
axes[1].set_xlim(0, 1.0); axes[1].set_xlabel("bundle@16 goldRecall（越高越好）"); axes[1].set_title("交付召回（dsh 原生 / 其余统一 bundle 口径）")
axes[1].grid(axis="x", alpha=0.25)
handles = [Patch(facecolor=COLORS[k], label=GROUP_LABEL[k]) for k in ["dsh", "lex", "dense", "fusion", "rec"]]
fig.legend(handles=handles, loc="lower center", ncol=5, frameon=False, fontsize=9, bbox_to_anchor=(0.5, -0.01))
fig.suptitle("图 1  dsh-memo 混合检索与 15 个基线的整体对比（603 条旧记忆，200 个含 gold 查询）", fontsize=12)
fig.tight_layout(rect=[0, 0.04, 1, 0.96])
fig.savefig(os.path.join(FIG, "fig1_main_comparison.png"), bbox_inches="tight")
plt.close(fig)

# ---- Fig 2 分题型热力图 ----
sel = [HYB, "classic (dsh)", "bm25-char", "bm25-word (jieba)", "bm25 + rec (minmax 0.95)",
       "dense bge-small-zh", "dense + rec (minmax 0.95)", "rrf(bm25, dense) k=60", "rrf(bm25, dense, rec) k=60"]
CATLAB = {"continuation": "continuation\n(延续)", "revision": "revision\n(改口)", "paraphrase": "paraphrase\n(改写)", "ambiguous": "ambiguous\n(同主题歧义)"}
for metric, fname, title, fmt in [
    ("ndcg", "fig2_category_ndcg.png", "图 2  分题型 nDCG@10 热力图", "%.3f"),
    ("pr16", "fig2_category_pr16.png", "图 3  分题型 PrimaryRecall@16 热力图", "%.2f"),
]:
    mat = np.array([[R["methods"][m]["ranking"]["ndcg10"][c] if metric == "ndcg" else R["methods"][m]["ranking"]["primRecall16"][c] for c in CATS] for m in sel])
    fig, ax = plt.subplots(figsize=(8.2, 5.6))
    im = ax.imshow(mat, cmap="YlGnBu", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(len(CATS))); ax.set_xticklabels([CATLAB[c] for c in CATS], fontsize=9)
    ax.set_yticks(range(len(sel))); ax.set_yticklabels([SHORT[m] for m in sel], fontsize=9)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            v = mat[i, j]
            ax.text(j, i, fmt % v, ha="center", va="center", fontsize=9, color="white" if v > 0.55 else "black")
    ax.set_title(title, fontsize=12)
    fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, fname), bbox_inches="tight")
    plt.close(fig)

# ---- Fig 4 alpha & relMode ----
al = R["ablation"]["alpha"]
fig, axes = plt.subplots(1, 2, figsize=(12, 4.3))
xs = [a["alpha"] for a in al]
axes[0].plot(xs, [a["overall"]["ndcg10"] for a in al], "o-", label="nDCG@10", color="#4c72b0")
axes[0].plot(xs, [a["overall"]["goldRecall"] for a in al], "s-", label="bundle goldRecall", color="#e07b39")
axes[0].plot(xs, [a["overall"]["primaryHit"] for a in al], "^-", label="bundle primaryHit", color="#55a868")
axes[0].axvline(0.95, color="red", ls="--", lw=1.2)
axes[0].text(0.93, 0.93, "默认 α=0.95", color="red", ha="right", va="top", fontsize=9,
             bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.8))
axes[0].set_xlabel("内容权重 α（rec 权重 = 1-α）"); axes[0].set_ylim(0, 1)
axes[0].set_title("α 敏感性（halfLife=30, tier 模式）")
axes[0].legend(fontsize=8, loc="lower right"); axes[0].grid(alpha=0.25)

rm = R["ablation"]["relMode"]
labels = {"tier": "tier（默认）", "plain": "plain（全局纯秩）", "rawlinear": "rawlinear（原始值线性）", "noidf": "noidf（去 IDF）"}
x = np.arange(len(rm)); w = 0.25
axes[1].bar(x - w, [a["overall"]["ndcg10"] for a in rm], w, label="nDCG@10", color="#4c72b0")
axes[1].bar(x, [a["overall"]["hit1"] for a in rm], w, label="Hit@1", color="#8172b3")
axes[1].bar(x + w, [a["overall"]["goldRecall"] for a in rm], w, label="bundle goldRecall", color="#e07b39")
for k, a in enumerate(rm):
    for j, key in enumerate(["ndcg10", "hit1", "goldRecall"]):
        v = a["overall"][key]
        axes[1].text(k + (j - 1) * w, v + 0.012, f"{v:.2f}", ha="center", fontsize=7.5)
axes[1].set_xticks(x); axes[1].set_xticklabels([labels[a["mode"]] for a in rm], fontsize=8.5)
axes[1].set_ylim(0, 1.0); axes[1].set_title("内容分量构造方式对比（α=0.95）")
axes[1].legend(fontsize=8, loc="lower right"); axes[1].grid(axis="y", alpha=0.25)
fig.suptitle("图 4  混合评分消融：α 权重与 rel 分档模式", fontsize=12)
fig.tight_layout(rect=[0, 0, 1, 0.95])
fig.savefig(os.path.join(FIG, "fig4_ablation_alpha_mode.png"), bbox_inches="tight")
plt.close(fig)

# ---- Fig 5 neighborK & budget ----
fig, axes = plt.subplots(1, 2, figsize=(12, 4.3))
nk = R["ablation"]["neighborK"]
xs = [a["neighborK"] for a in nk]
ax = axes[0]
ax.plot(xs, [a["overall"]["goldRecall"] for a in nk], "o-", label="bundle goldRecall", color="#e07b39")
ax.plot(xs, [a["overall"]["primaryHit"] for a in nk], "s-", label="bundle primaryHit", color="#55a868")
ax.plot(xs, [a["overall"]["precision"] for a in nk], "^-", label="bundle precision", color="#4c72b0")
ax.set_xlabel("neighborK（邻域扩张半径）"); ax.set_ylim(0, 1); ax.set_xticks(xs)
ax2 = ax.twinx()
ax2.plot(xs, [a["novelDelivered"] for a in nk], "d--", label="novel 平均带出条数", color="#c44e52")
ax2.set_ylim(0, 20); ax2.set_ylabel("novel 平均带出条数")
ax.set_title("邻域扩张 neighborK 敏感性"); ax.grid(alpha=0.25)
h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
ax.legend(h1 + h2, l1 + l2, fontsize=7.5, loc="lower left")

bd = R["ablation"]["budget"]
xs = [a["budget"] for a in bd]
ax = axes[1]
ax.plot(xs, [a["overall"]["goldRecall"] for a in bd], "o-", label="bundle goldRecall", color="#e07b39")
ax.plot(xs, [a["overall"]["primaryHit"] for a in bd], "s-", label="bundle primaryHit", color="#55a868")
ax.plot(xs, [a["overall"]["precision"] for a in bd], "^-", label="bundle precision", color="#4c72b0")
ax.set_xlabel("relatedOldMax（交付预算）"); ax.set_ylim(0, 1); ax.set_xticks(xs)
ax2 = ax.twinx()
ax2.plot(xs, [a["novelDelivered"] for a in bd], "d--", label="novel 平均带出条数", color="#c44e52")
ax2.set_ylim(0, 60); ax2.set_ylabel("novel 平均带出条数")
ax.set_title("交付预算敏感性"); ax.grid(alpha=0.25)
h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
ax.legend(h1 + h2, l1 + l2, fontsize=7.5, loc="center right")
fig.suptitle("图 5  neighborK 与交付预算的权衡（预算 16 为线上 merge 口径）", fontsize=12)
fig.tight_layout(rect=[0, 0, 1, 0.95])
fig.savefig(os.path.join(FIG, "fig5_neighbor_budget.png"), bbox_inches="tight")
plt.close(fig)

# ---- Fig 6 novel 噪声 ----
nov = sorted(METHODS, key=lambda m: R["methods"][m]["bundle16"]["novel"]["deliveredCount"])
fig, ax = plt.subplots(figsize=(8.5, 5.2))
vals = [R["methods"][m]["bundle16"]["novel"]["deliveredCount"] for m in nov]
cmap = {"dsh": "#e07b39", "lex": "#4c72b0", "dense": "#55a868", "fusion": "#8172b3", "rec": "#999999"}
ax.barh(range(len(nov)), vals, color=[cmap[group_of(m)] for m in nov], edgecolor="white")
for i, v in enumerate(vals):
    ax.text(v + 0.15, i, f"{v:.1f}", va="center", fontsize=8)
ax.axvline(16, color="red", ls="--", lw=1.0)
ax.text(15.8, len(nov) - 0.6, "预算上限 16", color="red", ha="right", fontsize=9)
ax.set_yticks(range(len(nov))); ax.set_yticklabels([SHORT[m] for m in nov], fontsize=9)
ax.set_xlim(0, 18); ax.set_xlabel("novel 查询（无任何相关旧记忆）平均带出条数（越低越好）")
ax.set_title("图 6  novel 噪声：所有方法都几乎把 16 条预算塞满", fontsize=11.5)
ax.grid(axis="x", alpha=0.25)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "fig6_novel_noise.png"), bbox_inches="tight")
plt.close(fig)

# ---- Fig 7 效率 ----
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
eff = [
    ("dsh-hybrid 原生 pickRelated", R["methods"][HYB]["native"]["msPerQuery"], "#e07b39"),
    ("dsh-hybrid 缓存 basis 镜像", R["methods"][HYB]["scoringMsPerQuery"], "#e07b39"),
    ("classic 原生 pickRelated", R["methods"]["classic (dsh)"]["native"]["msPerQuery"], "#e07b39"),
    ("bm25 + rec minmax(.95)", R["methods"]["bm25 + rec (minmax 0.95)"]["scoringMsPerQuery"], "#4c72b0"),
    ("rrf(bm25, dense)", R["methods"]["rrf(bm25, dense) k=60"]["scoringMsPerQuery"], "#8172b3"),
    ("tfidf-cos (char)", R["methods"]["tfidf-cos (char)"]["scoringMsPerQuery"], "#4c72b0"),
    ("bm25-char", R["methods"]["bm25-char"]["scoringMsPerQuery"], "#4c72b0"),
    ("bm25-word (jieba)", R["methods"]["bm25-word (jieba)"]["scoringMsPerQuery"], "#4c72b0"),
    ("dense 扫描（不含编码）", R["methods"]["dense bge-small-zh"]["scoringMsPerQuery"], "#55a868"),
    ("dense 单条编码（GPU bs=1）", LAT["bge_ms_per_text_bs1"], "#55a868"),
    ("dense 批量编码（GPU bs=32）", LAT["bge_ms_per_text_bs32"], "#55a868"),
]
eff_sorted = sorted(eff, key=lambda t: t[1])
yy = np.arange(len(eff_sorted))
axes[0].barh(yy, [e[1] for e in eff_sorted], color=[e[2] for e in eff_sorted], edgecolor="white")
for i, e in enumerate(eff_sorted):
    axes[0].text(e[1] * 1.12, i, f"{e[1]:.2f} ms", va="center", fontsize=7.5)
axes[0].set_xscale("log"); axes[0].set_xlim(0.04, 500)
axes[0].set_yticks(yy); axes[0].set_yticklabels([e[0] for e in eff_sorted], fontsize=8)
axes[0].set_xlabel("每查询耗时 ms（对数坐标）"); axes[0].set_title("单查询时延（N=603，RTX 5060 Laptop）")
axes[0].grid(axis="x", alpha=0.25, which="both")

sc = R["scale"]
Ns = [603, 2412, 6030]
for key, lab, col, mk in [("hybridMs", "dsh-hybrid 缓存打分", "#e07b39", "o"), ("bm25CharMs", "bm25-char", "#4c72b0", "s"), ("denseScanMs", "dense 向量扫描", "#55a868", "^"), ("bm25BuildMs", "bm25 索引构建（一次性）", "#8c564b", "D")]:
    axes[1].plot(Ns, [sc[str(n)][key] for n in Ns], marker=mk, label=lab, color=col)
axes[1].set_xlabel("旧记忆条数 N"); axes[1].set_ylabel("耗时 ms（对数坐标）"); axes[1].set_yscale("log")
axes[1].set_title("规模扩展性"); axes[1].legend(fontsize=8); axes[1].grid(alpha=0.25, which="both")
fig.suptitle("图 7  检索时延与规模扩展性", fontsize=12)
fig.tight_layout(rect=[0, 0, 1, 0.95])
fig.savefig(os.path.join(FIG, "fig7_efficiency.png"), bbox_inches="tight")
plt.close(fig)

# ---- Fig 8 paraphrase 词面覆盖分层 ----
fig, axes = plt.subplots(1, 2, figsize=(12, 4.3))
data = [[q_cov[q["id"]] for q in B["queries"] if q["category"] == c] for c in CATS]
bp = axes[0].boxplot(data, patch_artist=True, showfliers=True, widths=0.55)
for patch, c in zip(bp["boxes"], ["#4c72b0", "#8172b3", "#e07b39", "#55a868"]):
    patch.set_facecolor(c); patch.set_alpha(0.7)
axes[0].set_xticks(range(1, 5)); axes[0].set_xticklabels(["continuation", "revision", "paraphrase", "ambiguous"], fontsize=9)
axes[0].set_ylabel("查询对主 gold 的字符 2-gram 覆盖率"); axes[0].set_title("各题型词面重合度分布")
axes[0].axhline(0.05, color="red", ls="--", lw=1.0); axes[0].text(3.55, 0.09, "0.05", color="red", fontsize=8)
axes[0].grid(axis="y", alpha=0.25)

meths_para = [HYB, "classic (dsh)", "bm25-char", "bm25-word (jieba)", "dense bge-small-zh",
              "bm25 + rec (minmax 0.95)", "dense + rec (minmax 0.95)", "rrf(bm25, dense) k=60"]
low = [analysis["para_strata_metrics"][m].get("low (<0.05)", {}).get("ndcg10", 0) for m in meths_para]
high = [analysis["para_strata_metrics"][m].get("high (>=0.05)", {}).get("ndcg10", 0) for m in meths_para]
x = np.arange(len(meths_para)); w = 0.36
axes[1].bar(x - w / 2, low, w, label=f"低重合 (<0.05, n={len(strata['low (<0.05)'])})", color="#e07b39")
axes[1].bar(x + w / 2, high, w, label=f"高重合 (>=0.05, n={len(strata['high (>=0.05)'])})", color="#4c72b0")
for i in range(len(meths_para)):
    axes[1].text(i - w / 2, low[i] + 0.01, f"{low[i]:.2f}", ha="center", fontsize=7)
    axes[1].text(i + w / 2, high[i] + 0.01, f"{high[i]:.2f}", ha="center", fontsize=7)
axes[1].set_xticks(x); axes[1].set_xticklabels([SHORT[m] for m in meths_para], rotation=25, ha="right", fontsize=8)
axes[1].set_ylim(0, 0.8); axes[1].set_ylabel("nDCG@10"); axes[1].set_title("paraphrase 按残余词面重合度分层")
axes[1].legend(fontsize=8); axes[1].grid(axis="y", alpha=0.25)
fig.suptitle("图 8  评测集难度校准与 paraphrase 分层结果", fontsize=12)
fig.tight_layout(rect=[0, 0, 1, 0.95])
fig.savefig(os.path.join(FIG, "fig8_paraphrase_strata.png"), bbox_inches="tight")
plt.close(fig)

# ---- Fig 9 互补性 ----
fig, ax = plt.subplots(figsize=(8.6, 4.0))
cats_order = ["overall"] + CATS
keys = ["both", "only_m1", "only_m2", "neither"]
labels = [f"两者都命中", f"仅 dsh-hybrid 命中", f"仅 dense 命中", "两者都未命中"]
colors = ["#55a868", "#e07b39", "#4c72b0", "#dddddd"]
cp = comp["primRecall16 hybrid vs dense"]
rows_cats = {"overall": {k: cp[k] for k in ["both", "only_m1", "only_m2", "neither"]}}
for c in CATS:
    b1, o1, o2, ne = cp["by_cat"].get(c, [0, 0, 0, 0])
    rows_cats[c] = {"both": b1, "only_m1": o1, "only_m2": o2, "neither": ne}
left = np.zeros(len(cats_order))
for k, lab, col in zip(keys, labels, colors):
    vals = np.array([rows_cats[c][k] / max(1, sum(rows_cats[c].values())) for c in cats_order])
    bars = ax.barh(cats_order[::-1], vals, left=left[::-1], color=col, label=lab, edgecolor="white")
    left = left + vals
    for i, v in enumerate(vals[::-1]):
        if v > 0.06:
            ax.text((left[::-1][i] - v / 2), i, f"{v*100:.0f}%", ha="center", va="center", fontsize=8,
                    color="white" if k != "neither" else "black")
ax.set_xlim(0, 1); ax.set_xlabel("主 gold（grade=2）进入各自 top-16 的比例")
ax.set_title("图 9  dsh-hybrid 与 dense 的主 gold 命中互补性（PrimaryRecall@16）", fontsize=11)
ax.legend(fontsize=8, ncol=4, loc="lower center", bbox_to_anchor=(0.5, -0.32), frameon=False)
ax.grid(axis="x", alpha=0.25)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "fig9_complementarity.png"), bbox_inches="tight")
plt.close(fig)

print("figures written:", sorted(os.listdir(FIG)))