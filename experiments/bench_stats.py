# -*- coding: utf-8 -*-
"""benchmark 统计：各题型的词面重合度、gold 年龄、novel 最近邻相关度。"""
import json, re, statistics, datetime, os
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
B = json.load(open(os.path.join(HERE, "benchmark.json"), encoding="utf-8"))
entries = B["entries"]
emap = {e["id"]: e for e in entries}
NOW = datetime.datetime.strptime(B["meta"]["now"][:19], "%Y-%m-%dT%H:%M:%S")


def grams(text):
    s = re.sub(r"[\s\W_]+", "", text, flags=re.UNICODE)
    return {s[i:i + n] for n in (2, 3) for i in range(len(s) - n + 1)}


def coverage(old, new):
    """与 retrieval.js relScore（无 IDF）同构：old 的 gram 被 new 覆盖的加权比例。"""
    A, Bm = grams(old), grams(new)
    if not A:
        return 0.0
    return len(A & Bm) / len(A)


by_cat = {}
for q in B["queries"]:
    cat = q["category"]
    new_text = " ".join(n["text"] for n in q["new"])
    if cat == "novel":
        mx = max(coverage(e["text"], new_text) for e in entries)
        by_cat.setdefault(cat, []).append(mx)
        continue
    g2 = [g["id"] for g in q["gold"] if g["grade"] == 2]
    covs = [coverage(emap[i]["text"], new_text) for i in g2]
    ages = [(NOW - datetime.datetime.strptime(emap[i]["time"], "%Y-%m-%d %H:%M")).total_seconds() / 86400 for i in g2]
    by_cat.setdefault(cat, []).append((max(covs), max(ages)))

for cat, vals in by_cat.items():
    if cat == "novel":
        print(f"{cat:13s} n={len(vals):3d}  max coverage to any bank entry: mean={statistics.mean(vals):.3f} max={max(vals):.3f}")
    else:
        covs = [v[0] for v in vals]; ages = [v[1] for v in vals]
        print(f"{cat:13s} n={len(vals):3d}  primary-gold coverage: mean={statistics.mean(covs):.3f} med={statistics.median(covs):.3f} min={min(covs):.3f} | age(d): mean={statistics.mean(ages):.1f} max={max(ages):.1f}")

print("types:", Counter(e["type"] for e in entries))
print("stale:", sum(1 for e in entries if e["status"]), "/", len(entries))
print("topic sizes:", Counter(Counter(e["topic"] for e in entries).values()))
print("batch sizes:", Counter(len(q["new"]) for q in B["queries"]))