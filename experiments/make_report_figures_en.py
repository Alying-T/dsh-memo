# -*- coding: utf-8 -*-
"""Generate English report figures (same layout and palette as the Chinese report)."""
import json, os, numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Patch, Rectangle

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(HERE, "figures_en")
os.makedirs(FIG, exist_ok=True)

R = json.load(open(os.path.join(HERE, "results.json"), encoding="utf-8"))
A = json.load(open(os.path.join(HERE, "analysis.json"), encoding="utf-8"))
B = json.load(open(os.path.join(HERE, "benchmark.json"), encoding="utf-8"))
LAT = json.load(open(os.path.join(HERE, "latency_dense.json"), encoding="utf-8"))

for f in ["Microsoft YaHei", "SimHei"]:
    try:
        font_manager.findfont(f, fallback_to_default=False)
        break
    except Exception:
        pass
plt.rcParams.update({
    "font.family": "Arial",
    "font.size": 10,
    "axes.edgecolor": "#D0D5DD",
    "axes.linewidth": 0.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.color": "#ECEFF3",
    "grid.linewidth": 0.75,
    "axes.axisbelow": True,
    "xtick.color": "#475467",
    "ytick.color": "#344054",
    "text.color": "#1D2939",
    "axes.labelcolor": "#344054",
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.12,
})

INK = "#1D2939"
MUTED = "#667085"
GRID = "#EAECF0"
COL = {"dsh": "#C46A3A", "lex": "#3D6B9E", "dense": "#3E8E7E", "fusion": "#7B6CA8", "rec": "#A3A9B3"}
COL_LIGHT = {"dsh": "#E9B79C", "lex": "#A9C0DC", "dense": "#A7D2C8", "fusion": "#C9C0E0", "rec": "#D5D9DF"}
CMAP = LinearSegmentedColormap.from_list("report", ["#F7F3EA", "#DCE8E4", "#93BDB5", "#4E80A8", "#243B63"])

METHODS = list(R["methods"].keys())
HYB = "dsh-hybrid (0.3.3)"
CATS = ["continuation", "revision", "paraphrase", "ambiguous"]
CAT_CN = {"continuation": "Continuation", "revision": "Revision", "paraphrase": "Paraphrase", "ambiguous": "Ambiguous"}

SHORT = {
    "recency (dsh)": "recency",
    "classic (dsh)": "classic",
    "dsh-hybrid (0.3.3)": "dsh-hybrid",
    "tfidf-cos (char)": "tfidf-cos",
    "bm25-char": "bm25-char",
    "bm25-word (jieba)": "bm25-word",
    "bm25 * rec": "bm25×rec",
    "bm25 + rec (minmax 0.5)": "bm25+rec(0.5)",
    "bm25 + rec (minmax 0.95)": "bm25+rec(0.95)",
    "dense bge-small-zh": "dense",
    "dense + rec (minmax 0.5)": "dense+rec(0.5)",
    "dense + rec (minmax 0.95)": "dense+rec(0.95)",
    "rrf(bm25, rec) k=60": "rrf(bm25,rec)",
    "rrf(bm25, rec) w=0.95/0.05": "rrf(bm25,rec)w.95",
    "rrf(bm25, dense) k=60": "rrf(bm25,dense)",
    "rrf(bm25, dense, rec) k=60": "rrf(3-way)",
}
GROUP_CN = {"dsh": "dsh-memo", "lex": "Lexical", "dense": "Dense", "fusion": "Rank fusion", "rec": "Recency"}


def group_of(m):
    if m.startswith("dsh-"):
        return "dsh"
    if m.startswith("recency"):
        return "rec"
    if m.startswith("dense"):
        return "dense"
    if m.startswith("rrf"):
        return "fusion"
    return "lex"


def native_bundle(m, key):
    if m in ("classic (dsh)", HYB, "recency (dsh)"):
        return R["methods"][m]["native"]["all"][key]
    return R["methods"][m]["bundle16"]["all"][key]


def novel_count(m):
    if m in ("classic (dsh)", HYB, "recency (dsh)"):
        return R["methods"][m]["native"]["novel"]["deliveredCount"]
    return R["methods"][m]["bundle16"]["novel"]["deliveredCount"]


def style_ax(ax, grid_axis="x"):
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    ax.spines["left"].set_color("#D0D5DD")
    ax.spines["bottom"].set_color("#D0D5DD")
    ax.grid(axis=grid_axis, color=GRID, linewidth=0.75)
    ax.set_axisbelow(True)


# ---------------------------------------------------------------------------
# Fig. 1 overall ranking quality and delivery recall
# ---------------------------------------------------------------------------
order = sorted(METHODS, key=lambda m: R["methods"][m]["ranking"]["ndcg10"]["overall"])
y = np.arange(len(order))
fig, axes = plt.subplots(1, 2, figsize=(10.2, 6.4), sharey=True)
for ax, vals, title, fmt in [
    (axes[0], [R["methods"][m]["ranking"]["ndcg10"]["overall"] for m in order], "Per-item ranking quality (nDCG@10)", "{:.3f}"),
    (axes[1], [native_bundle(m, "goldRecall") for m in order], "Delivery recall (bundle goldRecall)", "{:.3f}"),
]:
    cols = [COL[group_of(m)] for m in order]
    bars = ax.barh(y, vals, color=cols, height=0.68, edgecolor="none")
    for i, (m, v) in enumerate(zip(order, vals)):
        ax.text(v + 0.012, i, fmt.format(v), va="center", ha="left", fontsize=8.3, color=INK)
        if m == HYB:
            bars[i].set_edgecolor("#5B2D14")
            bars[i].set_linewidth(1.2)
    ax.set_xlim(0, 0.92)
    ax.set_title(title, loc="left", fontsize=11.2, fontweight="bold", pad=10)
    ax.set_xlabel("Score (higher is better)", fontsize=9.2)
    ax.tick_params(axis="x", labelsize=8.5)
    style_ax(ax, "x")

axes[0].set_yticks(y)
axes[0].set_yticklabels([SHORT[m] for m in order], fontsize=9)
for lbl in axes[0].get_yticklabels():
    if lbl.get_text() == "dsh-hybrid":
        lbl.set_fontweight("bold")
        lbl.set_color(COL["dsh"])
axes[0].set_ylim(-0.7, len(order) - 0.3)
handles = [Patch(facecolor=COL[k], label=GROUP_CN[k]) for k in ["dsh", "lex", "dense", "fusion", "rec"]]
fig.legend(handles=handles, loc="lower center", ncol=5, frameon=False, fontsize=8.2, bbox_to_anchor=(0.5, -0.025))
fig.text(0.012, 0.985, "Overall ranking and delivery performance of 16 retrieval methods", fontsize=13.2, fontweight="bold", color=INK, ha="left", va="top")
fig.text(0.012, 0.948, "603 old memories and 200 queries with gold labels; the dsh series uses native results in both panels, other methods use the unified bundle selector for delivery",
         fontsize=8.7, color=MUTED, ha="left", va="top")
fig.tight_layout(rect=[0, 0.05, 1, 0.925])
fig.savefig(os.path.join(FIG, "fig01_overall.png"), dpi=220)
plt.close(fig)

# ---------------------------------------------------------------------------
# Fig. 2 metric heatmap
# ---------------------------------------------------------------------------
metric_cols = [
    ("nDCG@10", lambda m: R["methods"][m]["ranking"]["ndcg10"]["overall"]),
    ("MRR@20", lambda m: R["methods"][m]["ranking"]["mrr20"]["overall"]),
    ("Hit@1", lambda m: R["methods"][m]["ranking"]["hit1"]["overall"]),
    ("P-Recall@16", lambda m: R["methods"][m]["ranking"]["primRecall16"]["overall"]),
    ("bundle\nG-Recall", lambda m: native_bundle(m, "goldRecall")),
    ("bundle\nPrimHit", lambda m: native_bundle(m, "primaryHit")),
]
order2 = sorted(METHODS, key=lambda m: (-R["methods"][m]["ranking"]["ndcg10"]["overall"], -native_bundle(m, "goldRecall")))
mat = np.array([[fn(m) for _, fn in metric_cols] for m in order2])
fig, ax = plt.subplots(figsize=(8.6, 7.0))
im = ax.imshow(mat, cmap=CMAP, vmin=0, vmax=1, aspect="auto")
ax.set_xticks(range(len(metric_cols)))
ax.set_xticklabels([c for c, _ in metric_cols], fontsize=9.2)
ax.set_yticks(range(len(order2)))
labels = []
for m in order2:
    s = SHORT[m]
    if m == "classic (dsh)":
        s += " †"
    labels.append(s)
ax.set_yticklabels(labels, fontsize=9)
for i, m in enumerate(order2):
    if m == HYB:
        ax.get_yticklabels()[i].set_fontweight("bold")
        ax.get_yticklabels()[i].set_color(COL["dsh"])
        ax.add_patch(Rectangle((-0.5, i - 0.5), len(metric_cols), 1, fill=False, edgecolor=COL["dsh"], lw=1.8, zorder=5))
for i in range(mat.shape[0]):
    for j in range(mat.shape[1]):
        v = mat[i, j]
        ax.text(j, i, f"{v:.3f}", ha="center", va="center", fontsize=8.4,
                color="white" if v > 0.62 else "#1D2939", fontweight="bold" if order2[i] == HYB else "normal")
ax.set_title("", loc="left")
ax.tick_params(length=0)
for s in ax.spines.values():
    s.set_visible(False)
ax.grid(False)
fig.text(0.012, 0.985, "Heatmap of six metrics for 16 methods", fontsize=13.2, fontweight="bold", color=INK, ha="left", va="top")
fig.text(0.012, 0.945, "Darker color indicates a higher score; † marks classic native whole-topic delivery; the orange box marks dsh-hybrid",
         fontsize=8.5, color=MUTED, ha="left", va="top")
cb = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.025)
cb.outline.set_visible(False)
cb.ax.tick_params(labelsize=8, length=0, colors=MUTED)
fig.tight_layout(rect=[0, 0, 1, 1])
fig.subplots_adjust(left=0.22, right=0.90, top=0.85, bottom=0.09)
fig.savefig(os.path.join(FIG, "fig02_metric_heatmap.png"), dpi=220)
plt.close(fig)

# ---------------------------------------------------------------------------
# Fig. 3 heatmap by query category
# ---------------------------------------------------------------------------
sel = [HYB, "classic (dsh)", "bm25-char", "bm25-word (jieba)", "bm25 + rec (minmax 0.95)",
       "dense bge-small-zh", "dense + rec (minmax 0.95)", "rrf(bm25, dense) k=60", "rrf(bm25, dense, rec) k=60"]
fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.9), gridspec_kw={"wspace": 0.10})
for ax, key, title, fmt in [
    (axes[0], "ndcg10", "nDCG@10", "{:.3f}"),
    (axes[1], "primRecall16", "PrimaryRecall@16", "{:.2f}"),
]:
    mat = np.array([[R["methods"][m]["ranking"][key][c] for c in CATS] for m in sel])
    im = ax.imshow(mat, cmap=CMAP, vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(len(CATS)))
    ax.set_xticklabels([CAT_CN[c] for c in CATS], fontsize=8.8)
    ax.set_yticks(range(len(sel)))
    ax.set_yticklabels([SHORT[m] for m in sel] if ax is axes[0] else [""] * len(sel), fontsize=9)
    if ax is axes[0]:
        for i, m in enumerate(sel):
            if m == HYB:
                ax.get_yticklabels()[i].set_fontweight("bold")
                ax.get_yticklabels()[i].set_color(COL["dsh"])
    if ax is axes[1]:
        for i, m in enumerate(sel):
            if m == HYB:
                ax.add_patch(Rectangle((-0.5, i - 0.5), 4, 1, fill=False, edgecolor=COL["dsh"], lw=1.8, zorder=5))
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            v = mat[i, j]
            ax.text(j, i, fmt.format(v), ha="center", va="center", fontsize=8.6,
                    color="white" if v > 0.62 else "#1D2939", fontweight="bold" if sel[i] == HYB else "normal")
    ax.set_title(title, loc="left", fontsize=11, fontweight="bold", pad=10)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.grid(False)
fig.text(0.012, 0.99, "Ranking quality and primary-decision recall by query category", fontsize=12.5, fontweight="bold", ha="left", va="top")
fig.text(0.012, 0.945, "9 representative methods across four query categories; continuation and ambiguous are near-lexical matches, paraphrase has low lexical overlap; the orange box marks dsh-hybrid",
         fontsize=8.5, color=MUTED, ha="left", va="top")
cax = fig.add_axes([0.925, 0.14, 0.015, 0.70])
cb = fig.colorbar(im, cax=cax)
cb.outline.set_visible(False)
cb.ax.tick_params(labelsize=8, length=0, colors=MUTED)
fig.subplots_adjust(left=0.15, right=0.905, top=0.84, bottom=0.10)
fig.savefig(os.path.join(FIG, "fig03_category_heatmap.png"), dpi=220)
plt.close(fig)

# ---------------------------------------------------------------------------
# Fig. 4 paraphrase coverage distribution and strata
# ---------------------------------------------------------------------------
def bigrams(s):
    s = "".join(str(s).split())
    return {s[i:i + 2] for i in range(len(s) - 1)}

ENTRY = {e["id"]: e for e in B["entries"]}
def cov(gold_text, query_text):
    G, Q = bigrams(gold_text), bigrams(query_text)
    return len(G & Q) / len(G) if G else 0.0

q_cov = {}
for q in B["queries"]:
    if q["category"] == "novel":
        continue
    p2 = [g["id"] for g in q["gold"] if g["grade"] == 2]
    qt = "\n".join(x["text"] for x in q["new"])
    q_cov[q["id"]] = max(cov(ENTRY[i]["text"], qt) for i in p2) if p2 else 0.0

fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.2))
data = [[q_cov[q["id"]] for q in B["queries"] if q["category"] == c] for c in CATS]
bp = axes[0].boxplot(data, patch_artist=True, widths=0.5, showfliers=False,
                     medianprops=dict(color=INK, linewidth=1.2),
                     whiskerprops=dict(color="#667085"), capprops=dict(color="#667085"))
for patch, c in zip(bp["boxes"], ["#3D6B9E", "#7B6CA8", "#C46A3A", "#3E8E7E"]):
    patch.set_facecolor(c)
    patch.set_alpha(0.78)
    patch.set_edgecolor("none")
rng = np.random.default_rng(7)
for i, vals in enumerate(data):
    xj = rng.normal(i + 1, 0.055, size=len(vals))
    axes[0].scatter(xj, vals, s=6, color="#344054", alpha=0.28, linewidths=0)
    axes[0].scatter([i + 1], [np.mean(vals)], marker="D", s=24, color="white", edgecolor=INK, linewidth=0.9, zorder=4)
    axes[0].text(i + 1, 1.035, f"n={len(vals)}", ha="center", fontsize=8, color=MUTED)
axes[0].axhline(0.05, color="#B54747", ls="--", lw=1.1)
axes[0].text(3.55, 0.085, "0.05 strata threshold", color="#B54747", fontsize=8.2)
axes[0].set_xticks(range(1, 5))
axes[0].set_xticklabels([CAT_CN[c] for c in CATS], fontsize=9.2)
axes[0].set_ylim(-0.03, 1.08)
axes[0].set_ylabel("Character 2-gram coverage of query against primary gold")
axes[0].set_title("Coverage distribution by query category", loc="left", fontsize=11, fontweight="bold", pad=10)
style_ax(axes[0], "y")

low_ids = [q["id"] for q in B["queries"] if q["category"] == "paraphrase" and q_cov[q["id"]] < 0.05]
high_ids = [q["id"] for q in B["queries"] if q["category"] == "paraphrase" and q_cov[q["id"]] >= 0.05]
meths_para = [HYB, "classic (dsh)", "bm25-char", "bm25-word (jieba)", "dense bge-small-zh",
              "dense + rec (minmax 0.95)", "rrf(bm25, dense) k=60"]
low = [A["para_strata_metrics"][m]["low (<0.05)"]["ndcg10"] for m in meths_para]
high = [A["para_strata_metrics"][m]["high (>=0.05)"]["ndcg10"] for m in meths_para]
x = np.arange(len(meths_para))
w = 0.36
axes[1].bar(x - w / 2, low, w, label=f"Low overlap n={len(low_ids)}", color="#C46A3A")
axes[1].bar(x + w / 2, high, w, label=f"High overlap n={len(high_ids)}", color="#3D6B9E")
for i in range(len(meths_para)):
    axes[1].text(i - w / 2, low[i] + 0.012, f"{low[i]:.2f}", ha="center", fontsize=7.4, color=MUTED)
    axes[1].text(i + w / 2, high[i] + 0.012, f"{high[i]:.2f}", ha="center", fontsize=7.4, color=MUTED)
axes[1].set_xticks(x)
axes[1].set_xticklabels([SHORT[m] for m in meths_para], rotation=24, ha="right", fontsize=8.2)
axes[1].set_xlim(-0.55, len(meths_para) - 0.45)
axes[1].set_ylim(0, 0.82)
axes[1].set_ylabel("nDCG@10")
axes[1].set_title("Two lexical-overlap strata of paraphrase", loc="left", fontsize=11, fontweight="bold", pad=10)
axes[1].legend(fontsize=8, frameon=False, loc="upper left")
style_ax(axes[1], "y")
fig.text(0.012, 0.99, "Benchmark difficulty calibration and paraphrase strata", fontsize=12.5, fontweight="bold", ha="left", va="top")
fig.tight_layout(rect=[0, 0, 1, 0.93])
fig.savefig(os.path.join(FIG, "fig04_paraphrase.png"), dpi=220)
plt.close(fig)

# ---------------------------------------------------------------------------
# Fig. 5 alpha sensitivity and relMode
# ---------------------------------------------------------------------------
al = R["ablation"]["alpha"]
fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.0))
xs = [a["alpha"] for a in al]
axes[0].axvspan(0.90, 0.95, color="#F6E9E1", alpha=0.9, zorder=0)
axes[0].plot(xs, [a["overall"]["ndcg10"] for a in al], "o-", color="#3D6B9E", lw=1.8, ms=5, label="nDCG@10")
axes[0].plot(xs, [a["overall"]["goldRecall"] for a in al], "s-", color="#C46A3A", lw=1.8, ms=5, label="bundle goldRecall")
axes[0].plot(xs, [a["overall"]["primaryHit"] for a in al], "^-", color="#3E8E7E", lw=1.8, ms=5, label="bundle primaryHit")
axes[0].axvspan(0.90, 0.95, color="#F1E3D8", alpha=0.45, zorder=0)
axes[0].axvline(0.95, color="#7A4A33", ls="--", lw=1.0)
axes[0].axvline(0.90, color="#7A4A33", ls=":", lw=1.0)
axes[0].text(0.33, 0.045, "Shaded band 0.90 to 0.95; 0.90 recommended", color="#7A4A33", ha="left", va="bottom", fontsize=7.8)
for a in al:
    if a["alpha"] == 0.9:
        axes[0].annotate(f"{a['overall']['goldRecall']:.3f}", (a["alpha"], a["overall"]["goldRecall"]),
                         textcoords="offset points", xytext=(-16, 7), ha="right", fontsize=7.6, color="#8B4B2E")
    if a["alpha"] == 0.95:
        axes[0].annotate(f"{a['overall']['goldRecall']:.3f}", (a["alpha"], a["overall"]["goldRecall"]),
                         textcoords="offset points", xytext=(4, -16), ha="left", fontsize=7.6, color="#8B4B2E")
axes[0].set_xlim(-0.03, 1.03)
axes[0].set_ylim(0, 1.02)
axes[0].set_xlabel("Content weight α")
axes[0].set_ylabel("Metric value")
axes[0].set_title("α sweep", loc="left", fontsize=11, fontweight="bold", pad=10)
axes[0].legend(fontsize=7.8, frameon=False, loc="upper left")
style_ax(axes[0], "y")

rm = R["ablation"]["relMode"]
labels = {"tier": "tier\ndefault quantile bins", "plain": "plain\nglobal rank", "rawlinear": "rawlinear\nraw weighted", "noidf": "noidf\nno IDF"}
xx = np.arange(len(rm))
ww = 0.25
axes[1].bar(xx - ww, [a["overall"]["ndcg10"] for a in rm], ww, label="nDCG@10", color="#3D6B9E")
axes[1].bar(xx, [a["overall"]["hit1"] for a in rm], ww, label="Hit@1", color="#7B6CA8")
axes[1].bar(xx + ww, [a["overall"]["goldRecall"] for a in rm], ww, label="bundle goldRecall", color="#C46A3A")
for k, a in enumerate(rm):
    for j, key in enumerate(["ndcg10", "hit1", "goldRecall"]):
        v = a["overall"][key]
        axes[1].text(k + (j - 1) * ww, v + 0.014, f"{v:.2f}", ha="center", fontsize=7.4, color=MUTED)
axes[1].set_xticks(xx)
axes[1].set_xticklabels([labels[a["mode"]] for a in rm], fontsize=8.2)
axes[1].set_ylim(0, 1.0)
axes[1].set_ylabel("Metric value")
axes[1].set_title("Content component construction", loc="left", fontsize=11, fontweight="bold", pad=10)
axes[1].legend(fontsize=7.6, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.20), ncol=3, handlelength=1.2, columnspacing=1.0)
style_ax(axes[1], "y")
fig.text(0.012, 0.99, "Ablation on fusion weight and content component construction", fontsize=12.5, fontweight="bold", ha="left", va="top")
fig.tight_layout(rect=[0, 0.05, 1, 0.925])
fig.savefig(os.path.join(FIG, "fig05_alpha_relmode.png"), dpi=220)
plt.close(fig)

# ---------------------------------------------------------------------------
# Fig. 6 neighborK and budget
# ---------------------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.0))
nk = R["ablation"]["neighborK"]
ks = [a["neighborK"] for a in nk]
x = np.arange(len(ks))
w = 0.36
axes[0].bar(x - w / 2, [a["overall"]["goldRecall"] for a in nk], w, color="#C46A3A", label="bundle goldRecall")
axes[0].bar(x + w / 2, [a["overall"]["primaryHit"] for a in nk], w, color="#3E8E7E", label="bundle primaryHit")
for i, a in enumerate(nk):
    axes[0].text(i - w / 2, a["overall"]["goldRecall"] + 0.012, f"{a['overall']['goldRecall']:.3f}", ha="center", fontsize=7.5, color=MUTED)
    axes[0].text(i + w / 2, a["overall"]["primaryHit"] + 0.012, f"{a['overall']['primaryHit']:.3f}", ha="center", fontsize=7.5, color=MUTED)
axes[0].set_xticks(x)
axes[0].set_xticklabels([f"{k}" for k in ks])
axes[0].set_xlabel("Neighbour expansion radius neighborK")
axes[0].set_ylim(0, 1.05)
axes[0].set_title("Gains and costs of neighbourhood expansion", loc="left", fontsize=11, fontweight="bold", pad=10)
ax2 = axes[0].twinx()
ax2.plot(x, [a["novelDelivered"] for a in nk], "D--", color="#7B6CA8", lw=1.4, ms=5, label="Mean novel items delivered")
ax2.set_ylim(0, 20)
ax2.set_ylabel("Mean novel items delivered", color="#665A8F", fontsize=8.8)
ax2.tick_params(axis="y", colors="#665A8F", labelsize=8)
for s in ["top"]:
    ax2.spines[s].set_visible(False)
h1, l1 = axes[0].get_legend_handles_labels()
h2, l2 = ax2.get_legend_handles_labels()
axes[0].legend(h1 + h2, l1 + l2, fontsize=7.4, frameon=False, loc="upper center",
               bbox_to_anchor=(0.5, -0.22), ncol=3, handlelength=1.2, columnspacing=0.9)
style_ax(axes[0], "y")

bd = R["ablation"]["budget"]
bs = [a["budget"] for a in bd]
x = np.arange(len(bs))
w3 = 0.26
axes[1].bar(x - w3, [a["overall"]["goldRecall"] for a in bd], w3, color="#C46A3A", label="bundle goldRecall")
axes[1].bar(x, [a["overall"]["primaryHit"] for a in bd], w3, color="#3E8E7E", label="bundle primaryHit")
axes[1].bar(x + w3, [a["overall"]["precision"] for a in bd], w3, color="#3D6B9E", label="bundle precision")
for i, a in enumerate(bd):
    axes[1].text(i - w3, a["overall"]["goldRecall"] + 0.012, f"{a['overall']['goldRecall']:.2f}", ha="center", fontsize=7.0, color=MUTED)
    axes[1].text(i, a["overall"]["primaryHit"] + 0.012, f"{a['overall']['primaryHit']:.2f}", ha="center", fontsize=7.0, color=MUTED)
    axes[1].text(i + w3, a["overall"]["precision"] + 0.012, f"{a['overall']['precision']:.2f}", ha="center", fontsize=7.0, color=MUTED)
axes[1].set_xticks(x)
axes[1].set_xticklabels([f"Budget {b}\nnovel {a['novelDelivered']:.0f} items" for b, a in zip(bs, bd)], fontsize=8.0)
axes[1].set_ylim(0, 1.05)
axes[1].set_title("Recall and precision trade-off of delivery budget", loc="left", fontsize=11, fontweight="bold", pad=10)
axes[1].legend(fontsize=7.4, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.28),
               ncol=3, handlelength=1.2, columnspacing=0.9)
style_ax(axes[1], "y")
fig.text(0.012, 0.99, "Effects of carry radius and delivery budget on recall, primary hit and noise", fontsize=12.5, fontweight="bold", ha="left", va="top")
fig.tight_layout(rect=[0, 0.07, 1, 0.925])
fig.savefig(os.path.join(FIG, "fig06_neighbor_budget.png"), dpi=220)
plt.close(fig)

# ---------------------------------------------------------------------------
# Fig. 7 novel-query noise
# ---------------------------------------------------------------------------
nov = sorted(METHODS, key=lambda m: (novel_count(m), m))
fig, ax = plt.subplots(figsize=(9.8, 5.4))
fig.subplots_adjust(left=0.17, right=0.70, top=0.88, bottom=0.14)
vals = [novel_count(m) for m in nov]
ax.barh(np.arange(len(nov)), vals, height=0.66, color=[COL[group_of(m)] for m in nov], edgecolor="none")
for i, v in enumerate(vals):
    ax.text(v + 0.15, i, f"{v:.1f}", va="center", fontsize=8.2, color=INK)
ax.axvline(16, color="#B54747", ls="--", lw=1.2)
ax.text(16.15, len(nov) + 0.05, "Budget cap 16", color="#B54747", ha="left", va="bottom", fontsize=8.5)
ax.set_yticks(np.arange(len(nov)))
ax.set_yticklabels([SHORT[m] for m in nov], fontsize=8.8)
ax.set_ylim(-0.6, len(nov) + 0.4)
ax.set_xlim(0, 18.6)
ax.set_xlabel("Mean old memories delivered for novel queries (lower is better)")
ax.set_title("Context noise on queries without relevant memories", loc="left", fontsize=12, fontweight="bold", pad=10)
fig.text(0.725, 0.58,
         "dsh-hybrid diagnostics\n\nmean maxRel 0.0501\n24/24 queries exceed the 0.02 threshold\nmean 16.0 items delivered\nmean 5.79 topics selected",
         ha="left", va="center", fontsize=8.6, color="#5B2D14", linespacing=1.55,
         bbox=dict(boxstyle="round,pad=0.6", fc="#FBF3EC", ec="#E7C9B5", lw=0.8))
style_ax(ax, "x")
fig.savefig(os.path.join(FIG, "fig07_novel.png"), dpi=220)
plt.close(fig)

# ---------------------------------------------------------------------------
# Fig. 8 efficiency and scale
# ---------------------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.1))
eff = [
    ("dense batch encode, GPU bs=32", LAT["bge_ms_per_text_bs32"], COL["dense"]),
    ("dense vector scan", R["methods"]["dense bge-small-zh"]["scoringMsPerQuery"], COL["dense"]),
    ("bm25-word", R["methods"]["bm25-word (jieba)"]["scoringMsPerQuery"], COL["lex"]),
    ("bm25-char", R["methods"]["bm25-char"]["scoringMsPerQuery"], COL["lex"]),
    ("rrf(bm25,dense)", R["methods"]["rrf(bm25, dense) k=60"]["scoringMsPerQuery"], COL["fusion"]),
    ("bm25+rec(0.95)", R["methods"]["bm25 + rec (minmax 0.95)"]["scoringMsPerQuery"], COL["lex"]),
    ("tfidf-cos", R["methods"]["tfidf-cos (char)"]["scoringMsPerQuery"], COL["lex"]),
    ("dsh-hybrid cached mirror", R["methods"][HYB]["scoringMsPerQuery"], COL["dsh"]),
    ("classic native", R["methods"]["classic (dsh)"]["native"]["msPerQuery"], COL["dsh"]),
    ("dsh-hybrid native", R["methods"][HYB]["native"]["msPerQuery"], COL["dsh"]),
    ("dense single encode, GPU bs=1", LAT["bge_ms_per_text_bs1"], COL["dense"]),
]
eff = sorted(eff, key=lambda t: t[1])
yy = np.arange(len(eff))
axes[0].barh(yy, [e[1] for e in eff], height=0.64, color=[e[2] for e in eff], edgecolor="none")
for i, e in enumerate(eff):
    axes[0].text(e[1] * 1.14, i, f"{e[1]:.2f} ms", va="center", fontsize=7.8, color=INK)
axes[0].set_xscale("log")
axes[0].set_xlim(0.35, 320)
axes[0].set_yticks(yy)
axes[0].set_yticklabels([e[0] for e in eff], fontsize=8.2)
axes[0].set_xlabel("Per-query time (ms, log scale)")
axes[0].set_title("Per-query latency, N=603", loc="left", fontsize=11, fontweight="bold", pad=10)
style_ax(axes[0], "x")

sc = R["scale"]
Ns = [603, 2412, 6030]
for key, lab, col, mk in [("hybridMs", "dsh-hybrid cached scoring", COL["dsh"], "o"),
                          ("bm25CharMs", "bm25-char", COL["lex"], "s"),
                          ("denseScanMs", "dense vector scan", COL["dense"], "^"),
                          ("bm25BuildMs", "bm25 build index", "#8C6A4F", "D")]:
    vals = [sc[str(n)][key] for n in Ns]
    axes[1].plot(Ns, vals, marker=mk, color=col, lw=1.7, ms=5.5, label=lab)
    axes[1].text(Ns[-1] * 1.03, vals[-1], f"{vals[-1]:.1f}", color=col, fontsize=7.8, va="center")
axes[1].set_xscale("log")
axes[1].set_xticks(Ns)
axes[1].set_xticklabels([str(n) for n in Ns])
axes[1].xaxis.set_minor_formatter(mticker.NullFormatter())
axes[1].set_yscale("log")
axes[1].set_xlim(540, 7300)
axes[1].set_xlabel("Number of old memories N")
axes[1].set_ylabel("Time (ms, log scale)")
axes[1].set_title("Scalability", loc="left", fontsize=11, fontweight="bold", pad=10)
axes[1].legend(fontsize=7.6, frameon=False, loc="upper left")
style_ax(axes[1], "y")
fig.text(0.012, 0.99, "Retrieval latency and scalability", fontsize=12.5, fontweight="bold", ha="left", va="top")
fig.text(0.012, 0.94, "Dense vector scan excludes BGE encoding and the 14.09 s model load; all latencies are warm in-process micro-benchmarks",
         fontsize=8.3, color=MUTED, ha="left", va="top")
fig.tight_layout(rect=[0, 0, 1, 0.92])
fig.savefig(os.path.join(FIG, "fig08_efficiency.png"), dpi=220)
plt.close(fig)

# ---------------------------------------------------------------------------
# Fig. 9 complementarity
# ---------------------------------------------------------------------------
cp = A["complementarity"]["primRecall16 hybrid vs dense"]
cats_order = ["overall"] + CATS
labels_cn = {"overall": "All queries", "continuation": "Continuation", "revision": "Revision", "paraphrase": "Paraphrase", "ambiguous": "Ambiguous"}
rows = {"overall": {k: cp[k] for k in ["both", "only_m1", "only_m2", "neither"]}}
for c in CATS:
    b1, o1, o2, ne = cp["by_cat"].get(c, [0, 0, 0, 0])
    rows[c] = {"both": b1, "only_m1": o1, "only_m2": o2, "neither": ne}
keys = ["both", "only_m1", "only_m2", "neither"]
segs = ["Both hit", "dsh-hybrid only", "dense only", "Neither"]
cols = ["#3E8E7E", "#C46A3A", "#3D6B9E", "#D8DCE3"]
fig, ax = plt.subplots(figsize=(9.0, 3.6))
left = np.zeros(len(cats_order))
ys = np.arange(len(cats_order))[::-1]
for k, lab, c in zip(keys, segs, cols):
    vals = np.array([rows[c][k] / max(1, sum(rows[c].values())) for c in cats_order])
    ax.barh(ys, vals, left=left, color=c, height=0.62, label=lab, edgecolor="white", linewidth=0.8)
    for yi, (l, v) in enumerate(zip(left, vals)):
        if v >= 0.09:
            ax.text(l + v / 2, ys[yi], f"{v * 100:.0f}%", ha="center", va="center", fontsize=8.4,
                    color="white" if k != "neither" else INK)
    left = left + vals
ax.set_yticks(ys)
ax.set_yticklabels([labels_cn[c] for c in cats_order], fontsize=9.2)
ax.set_xlim(0, 1)
ax.set_xlabel("Share of queries with primary gold in each top-16")
ax.set_title("Primary-decision hit overlap between dsh-hybrid and dense", loc="left", fontsize=11.5, fontweight="bold", pad=10)
ax.legend(fontsize=8, frameon=False, ncol=4, loc="lower center", bbox_to_anchor=(0.5, -0.36))
style_ax(ax, "x")
ax.tick_params(axis="y", length=0)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "fig09_complementarity.png"), dpi=220)
plt.close(fig)

print("done", sorted(os.listdir(FIG)))