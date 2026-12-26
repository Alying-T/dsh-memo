// eval_retrieval.mjs —— dsh-memo 检索层对比实验主程序（Node 22, ESM）
// 直接 import 项目自带的 retrieval.js（不复制、不改写），基线方法在同一套字符 n-gram 预处理上实现。
// 运行： node eval_retrieval.mjs
// 输出： results.json（汇总指标）、per_query.json（逐查询指标，供显著性检验）、raw_scores.json（可选）

import fs from 'node:fs'
import path from 'node:path'
import { fileURLToPath } from 'node:url'
import { performance } from 'node:perf_hooks'
import {
  pickRelated, contentBasis, relScoreIdf, buildIdf, recScore, rankValues,
} from '../dsh-memo/dsh-memo/retrieval.js'

const HERE = path.dirname(fileURLToPath(import.meta.url))
const bench = JSON.parse(fs.readFileSync(path.join(HERE, 'benchmark.json'), 'utf8'))
const tokensFile = JSON.parse(fs.readFileSync(path.join(HERE, 'tokens.json'), 'utf8'))
const embFile = JSON.parse(fs.readFileSync(path.join(HERE, 'embeddings.json'), 'utf8'))

const NOW = Date.parse(bench.meta.now)
const entries = bench.entries                      // 已按时间升序
const queries = bench.queries
const N = entries.length
const entryIdx = new Map(entries.map((e, i) => [e.id, i]))
const topicCount = new Map()
for (const e of entries) topicCount.set(e.topic, (topicCount.get(e.topic) || 0) + 1)
const SMALL = new Set([...topicCount].filter(([, c]) => c <= 2).map(([t]) => t))

// index.js 中的默认参数（0.3.4）
const CFG = {
  alpha: 0.95, halfLifeDays: 30, relatedTopics: 8, relatedOldMax: 60, minWeight: 0.05,
  topicTopK: 4, carryTopN: 12, carryRecentN: 3, neighborK: 4, smallMax: 2,
  mergeOldCap: 16,          // index.js: oldCap = Math.min(relParams.relatedOldMax, 16)
}

// ---------------------------------------------------------------------------
// 基础工具：与 retrieval.js 相同的字符预处理与 n-gram
// ---------------------------------------------------------------------------
const isStale = (e) => /^失效/.test(String(e?.status || ''))
const cutChars = (text) => Array.from(String(text || '').replace(/[\s\p{P}\p{S}]+/gu, ''))

function charCounts(text) {
  const s = cutChars(text)
  const map = new Map()
  let total = 0
  for (const n of [2, 3]) {
    for (let i = 0; i + n <= s.length; i++) {
      const g = n === 2 ? s[i] + s[i + 1] : s[i] + s[i + 1] + s[i + 2]
      map.set(g, (map.get(g) || 0) + 1)
      total++
    }
  }
  return { map, total }
}

const newTexts = (q) => q.new.map((n) => n.text)
const poolText = (q) => newTexts(q).join(' ')

// ---------------------------------------------------------------------------
// 预计算：字符 gram、jieba 词、稠密向量
// ---------------------------------------------------------------------------
const charDocs = entries.map((e) => charCounts(e.text))
const docBases = charDocs.map((d) => {
  const m = new Map()
  for (const [g, c] of d.map) m.set(g, c / d.total)
  return { map: m, count: d.total }
})
const idfBank = buildIdf(docBases)          // 与 plugin hybrid 一致：df 在库内统计

const wordDocs = entries.map((e) => tokensFile.entry_tokens[e.id] || [])
const embDocs = entries.map((e) => embFile.vectors['e:' + e.id])

// tf-idf（char 2-3gram）文档向量（次线性 tf * idf，L2 归一）
const tfidfIdf = new Map()
{
  const df = new Map()
  for (const d of charDocs) for (const g of d.map.keys()) df.set(g, (df.get(g) || 0) + 1)
  for (const [g, d] of df) tfidfIdf.set(g, Math.log((N + 1) / (d + 1)) + 1)
}
const tfidfDocs = charDocs.map((d) => {
  const m = new Map()
  let norm = 0
  for (const [g, c] of d.map) {
    const w = (1 + Math.log(c)) * (tfidfIdf.get(g) || Math.log(N + 1) + 1)
    m.set(g, w)
    norm += w * w
  }
  return { m, norm: Math.sqrt(norm) || 1 }
})

// BM25（char）文档词频与长度
const bm25Char = (() => {
  const df = new Map()
  let totalLen = 0
  for (const d of charDocs) {
    totalLen += d.total
    for (const g of d.map.keys()) df.set(g, (df.get(g) || 0) + 1)
  }
  const idf = new Map()
  for (const [g, d] of df) idf.set(g, Math.log((N - d + 0.5) / (d + 0.5) + 1))
  return { df, idf, avgdl: totalLen / N, k1: 1.5, b: 0.75 }
})()

// BM25（jieba 词）
const bm25Word = (() => {
  const df = new Map()
  let totalLen = 0
  for (const toks of wordDocs) {
    totalLen += toks.length
    for (const t of new Set(toks)) df.set(t, (df.get(t) || 0) + 1)
  }
  const idf = new Map()
  for (const [t, d] of df) idf.set(t, Math.log((N - d + 0.5) / (d + 0.5) + 1))
  return { df, idf, avgdl: totalLen / N, k1: 1.5, b: 0.75 }
})()

// ---------------------------------------------------------------------------
// 打分函数：输入 (query)，输出长度 N 的 Float64Array（已含失效降权 0.5）
// ---------------------------------------------------------------------------
function applyStale(scores) {
  for (let i = 0; i < N; i++) if (isStale(entries[i])) scores[i] *= 0.5
  return scores
}

function recArray(hl = CFG.halfLifeDays) {
  const r = new Float64Array(N)
  for (let i = 0; i < N; i++) r[i] = recScore(entries[i].time, NOW, hl)
  return r
}

function scoreRecency(q) { return applyStale(recArray()) }

function scoreClassic(q) {
  const qGrams = new Set()
  for (const t of newTexts(q)) for (const g of charCounts(t).map.keys()) qGrams.add(g)
  const s = new Float64Array(N)
  for (let i = 0; i < N; i++) {
    let hits = 0
    for (const g of charDocs[i].map.keys()) if (qGrams.has(g)) hits++
    s[i] = hits
  }
  return applyStale(s)
}

// dsh-memo hybrid 打分镜像（0.3.3 hybridPath 的逐条目 W，mode 可做消融）
function dshHybridScoreVector(q, opts = {}) {
  const alpha = opts.alpha ?? CFG.alpha
  const hl = opts.halfLifeDays ?? CFG.halfLifeDays
  const mode = opts.mode ?? 'tier'          // tier | plain | rawlinear | noidf
  const texts = newTexts(q)

  // 新条目池：各条 contentBasis 按条平均（与 hybridPath 一致）
  let newMap = null, newTotal = 0
  for (const t of texts) {
    const b = contentBasis(t)
    if (!b) continue
    if (!newMap) newMap = new Map()
    for (const [g, v] of b.map) newMap.set(g, (newMap.get(g) || 0) + v)
    newTotal++
  }
  if (newMap && newTotal > 0) for (const [g, v] of newMap) newMap.set(g, v / newTotal)
  const newBasis = newTotal ? { map: newMap } : null

  const rels = new Float64Array(N)
  const recs = new Float64Array(N)
  for (let i = 0; i < N; i++) {
    const b = docBases[i]
    let rel = 0
    if (newBasis) {
      if (mode === 'noidf') {
        let num = 0, den = 0
        for (const [g, av] of b.map) {
          den += av
          const bv = newBasis.map.get(g)
          if (bv) num += Math.min(av, bv)
        }
        rel = den > 0 ? num / den : 0
      } else {
        rel = relScoreIdf(b, newBasis, idfBank)
      }
    }
    rels[i] = rel
    recs[i] = recScore(entries[i].time, NOW, hl)
  }

  if (mode === 'rawlinear') {
    const s = new Float64Array(N)
    for (let i = 0; i < N; i++) s[i] = alpha * rels[i] + (1 - alpha) * recs[i]
    return { W: applyStale(s), rels, recs }
  }

  let relRank = new Float64Array(N)
  if (mode === 'plain') {
    const posIdx = []
    for (let i = 0; i < N; i++) if (rels[i] > 0) posIdx.push(i)
    const ranks = rankValues(posIdx.map((i) => rels[i]))
    posIdx.forEach((i, k) => { relRank[i] = ranks[k] })
  } else {
    const _pos = [...rels].filter((x) => x > 0).sort((a, b) => b - a)
    const _maxRel = _pos.length ? _pos[0] : 0
    const _q = (p) => (_pos.length ? _pos[Math.min(_pos.length - 1, Math.floor(_pos.length * p))] : 0)
    const _hi = _q(0.01), _mid = _q(0.10)
    const tierOf = (rel) => {
      if (_maxRel < 0.02) return 0
      if (rel >= _hi) return 0.85
      if (rel >= _mid) return 0.55
      if (rel > 0) return 0.25
      return 0
    }
    const byTier = new Map()
    for (let i = 0; i < N; i++) {
      const base = tierOf(rels[i])
      if (base <= 0) continue
      if (!byTier.has(base)) byTier.set(base, [])
      byTier.get(base).push(i)
    }
    for (const [base, idxs] of byTier) {
      if (idxs.length === 1) { relRank[idxs[0]] = Math.min(1, base + 0.15); continue }
      const ranks = rankValues(idxs.map((i) => rels[i]))
      for (let k = 0; k < idxs.length; k++) relRank[idxs[k]] = Math.min(1, base + 0.15 * ranks[k])
    }
  }
  const recRank = rankValues([...recs])
  const W = new Float64Array(N)
  for (let i = 0; i < N; i++) {
    W[i] = alpha * relRank[i] + (1 - alpha) * recRank[i]
  }
  return { W: applyStale(W), rels, recs }
}
function scoreDshHybrid(q) { return dshHybridScoreVector(q).W }

function scoreTfidf(q) {
  const qMap = new Map()
  let norm = 0
  for (const t of newTexts(q)) {
    for (const [g, c] of charCounts(t).map) qMap.set(g, (qMap.get(g) || 0) + c)
  }
  for (const [g, c] of qMap) {
    const w = (1 + Math.log(c)) * (tfidfIdf.get(g) || Math.log(N + 1) + 1)
    qMap.set(g, w)
    norm += w * w
  }
  norm = Math.sqrt(norm) || 1
  const s = new Float64Array(N)
  for (let i = 0; i < N; i++) {
    const d = tfidfDocs[i]
    let dot = 0
    for (const [g, qw] of qMap) {
      const dw = d.m.get(g)
      if (dw) dot += qw * dw
    }
    s[i] = dot / (norm * d.norm)
  }
  return applyStale(s)
}

function scoreBm25Char(q) {
  const qMap = new Map()
  for (const t of newTexts(q)) {
    for (const [g, c] of charCounts(t).map) qMap.set(g, (qMap.get(g) || 0) + c)
  }
  const { idf, avgdl, k1, b } = bm25Char
  const s = new Float64Array(N)
  for (let i = 0; i < N; i++) {
    const d = charDocs[i]
    let sc = 0
    for (const [g, tf] of d.map) {
      const qtf = qMap.get(g)
      if (!qtf) continue
      const w = idf.get(g) || 0
      sc += w * (tf * (k1 + 1)) / (tf + k1 * (1 - b + b * d.total / avgdl)) * qtf
    }
    s[i] = sc
  }
  return applyStale(s)
}

function scoreBm25Word(q) {
  const qMap = new Map()
  for (let k = 0; k < q.new.length; k++) {
    for (const t of tokensFile.query_tokens[q.id][k]) qMap.set(t, (qMap.get(t) || 0) + 1)
  }
  const { idf, avgdl, k1, b } = bm25Word
  const s = new Float64Array(N)
  for (let i = 0; i < N; i++) {
    const toks = wordDocs[i]
    if (!toks.length) continue
    const tf = new Map()
    for (const t of toks) tf.set(t, (tf.get(t) || 0) + 1)
    let sc = 0
    for (const [t, c] of tf) {
      const qtf = qMap.get(t)
      if (!qtf) continue
      const w = idf.get(t) || 0
      sc += w * (c * (k1 + 1)) / (c + k1 * (1 - b + b * toks.length / avgdl)) * qtf
    }
    s[i] = sc
  }
  return applyStale(s)
}

function queryDenseVector(q) {
  const vecs = q.new.map((_, k) => embFile.vectors[`q:${q.id}#${k}`])
  const v = new Array(512).fill(0)
  for (const x of vecs) for (let d = 0; d < 512; d++) v[d] += x[d]
  let norm = 0
  for (let d = 0; d < 512; d++) norm += v[d] * v[d]
  norm = Math.sqrt(norm) || 1
  for (let d = 0; d < 512; d++) v[d] /= norm
  return v
}
function scoreDense(q) {
  const qv = queryDenseVector(q)
  const s = new Float64Array(N)
  for (let i = 0; i < N; i++) {
    const dv = embDocs[i]
    let dot = 0
    for (let d = 0; d < 512; d++) dot += qv[d] * dv[d]
    s[i] = Math.max(0, dot)
  }
  return applyStale(s)
}

// min-max 归一化（Generative Agents 式）
function minmax(arr) {
  let mn = Infinity, mx = -Infinity
  for (const v of arr) { if (v < mn) mn = v; if (v > mx) mx = v }
  const out = new Float64Array(arr.length)
  const span = mx - mn
  for (let i = 0; i < arr.length; i++) out[i] = span > 1e-12 ? (arr[i] - mn) / span : 0
  return out
}

// 名次（1-based，同分取平均名次）
function ranksDesc(arr) {
  const n = arr.length
  const idx = Array.from(arr, (v, i) => [v, i]).sort((a, b) => b[0] - a[0])
  const out = new Float64Array(n)
  let i = 0
  while (i < n) {
    let j = i
    while (j + 1 < n && idx[j + 1][0] === idx[i][0]) j++
    const avg = (i + j) / 2 + 1
    for (let k = i; k <= j; k++) out[idx[k][1]] = avg
    i = j + 1
  }
  return out
}

// 组合打分器工厂：懒计算并缓存每类基础分（同一 query 内多次使用）
function makeScorers() {
  const cache = new Map()
  const base = (name, fn) => (q) => {
    const k = q.id + '|' + name
    if (!cache.has(k)) cache.set(k, fn(q))
    return cache.get(k)
  }
  const bm25c = base('bm25c', scoreBm25Char)
  const bm25w = base('bm25w', scoreBm25Word)
  const dense = base('dense', scoreDense)
  const rec = base('rec', () => recArray())
  const tfidf = base('tfidf', scoreTfidf)

  const gaFusion = (relFn, alphaRel) => (q) => {
    const rel = relFn(q), r = rec(q)
    const nr = minmax(rel), nr2 = minmax(r)
    const s = new Float64Array(N)
    for (let i = 0; i < N; i++) s[i] = alphaRel * nr[i] + (1 - alphaRel) * nr2[i]
    return applyStale(s)
  }
  const multFusion = (relFn) => (q) => {
    const rel = relFn(q), r = rec(q)
    let mx = 0
    for (let i = 0; i < N; i++) if (rel[i] > mx) mx = rel[i]
    const s = new Float64Array(N)
    for (let i = 0; i < N; i++) s[i] = (mx > 0 ? rel[i] / mx : 0) * r[i]
    return applyStale(s)
  }
  const rrf = (fns, weights, k = 60) => (q) => {
    const ranks = fns.map((f) => ranksDesc(f(q)))
    const s = new Float64Array(N)
    for (let i = 0; i < N; i++) {
      let v = 0
      for (let m = 0; m < fns.length; m++) v += weights[m] / (k + ranks[m][i])
      s[i] = v
    }
    return applyStale(s)
  }

  const api = {
    'recency (dsh)': scoreRecency,
    'classic (dsh)': scoreClassic,
    'dsh-hybrid (0.3.3)': scoreDshHybrid,
    'tfidf-cos (char)': tfidf,
    'bm25-char': bm25c,
    'bm25-word (jieba)': bm25w,
    'bm25 * rec': multFusion(bm25c),
    'bm25 + rec (minmax 0.5)': gaFusion(bm25c, 0.5),
    'bm25 + rec (minmax 0.95)': gaFusion(bm25c, 0.95),
    'dense bge-small-zh': dense,
    'dense + rec (minmax 0.5)': gaFusion(dense, 0.5),
    'dense + rec (minmax 0.95)': gaFusion(dense, 0.95),
    'rrf(bm25, rec) k=60': rrf([bm25c, rec], [1, 1]),
    'rrf(bm25, rec) w=0.95/0.05': rrf([bm25c, rec], [0.95, 0.05]),
    'rrf(bm25, dense) k=60': rrf([bm25c, dense], [1, 1]),
    'rrf(bm25, dense, rec) k=60': rrf([bm25c, dense, rec], [1, 1, 1]),
  }
  // 计时时清空基础分缓存，保证融合方法的耗时包含底层检索器本身
  Object.defineProperty(api, '__clear', { value: () => cache.clear() })
  return api
}

// ---------------------------------------------------------------------------
// 选择器：bundleSelect 与 plugin hybridPath 同一套主题分/带出/邻域规则
// ---------------------------------------------------------------------------
const byTopic = new Map()
for (let i = 0; i < N; i++) {
  const t = entries[i].topic
  if (!byTopic.has(t)) byTopic.set(t, [])
  byTopic.get(t).push(i)
}

function bundleSelect(scores, cfg = CFG, budget = cfg.mergeOldCap, gate = 0) {
  const byTopicW = new Map()
  for (let i = 0; i < N; i++) {
    const t = entries[i].topic
    if (SMALL.has(t)) continue
    const v = scores[i]
    if (!(v > 0) || v < gate) continue
    if (!byTopicW.has(t)) byTopicW.set(t, [])
    byTopicW.get(t).push({ i, W: v })
  }
  const topicScore = new Map()
  for (const [t, list] of byTopicW) {
    list.sort((a, b) => b.W - a.W)
    const k = Math.min(cfg.topicTopK, list.length)
    topicScore.set(t, list.slice(0, k).reduce((a, b) => a + b.W, 0) / k)
  }
  const topics = [...topicScore.entries()].filter(([, v]) => v > 0)
    .sort((a, b) => b[1] - a[1]).slice(0, cfg.relatedTopics).map(([t]) => t)
  const picked = []
  const seen = new Set()
  for (const t of topics) {
    const all = byTopic.get(t) || []
    const tops = [...(byTopicW.get(t) || [])].sort((a, b) => b.W - a.W).slice(0, cfg.carryTopN)
    const recent = all.slice().sort((a, b) => String(entries[b].time).localeCompare(String(entries[a].time))).slice(0, cfg.carryRecentN)
    let group = [...new Set([...tops.map((x) => x.i), ...recent])]
    if (cfg.neighborK > 0) {
      const sortedByTime = all.slice().sort((a, b) => String(entries[a].time).localeCompare(String(entries[b].time)))
      const posOf = new Map(sortedByTime.map((i, k) => [i, k]))
      const extra = []
      for (const i of group) {
        const k = posOf.get(i)
        for (let d = 1; d <= cfg.neighborK; d++) {
          if (sortedByTime[k - d] !== undefined) extra.push(sortedByTime[k - d])
          if (sortedByTime[k + d] !== undefined) extra.push(sortedByTime[k + d])
        }
      }
      group = [...new Set([...group, ...extra])]
    }
    for (const i of group) {
      if (!seen.has(i)) { seen.add(i); picked.push(i) }
    }
  }
  return { topics, picked: picked.slice(0, budget) }
}

function flatSelect(scores, budget = CFG.mergeOldCap, opts = {}) {
  const cand = []
  for (let i = 0; i < N; i++) {
    if (SMALL.has(entries[i].topic)) continue
    const v = scores[i]
    if (!(v > 0)) continue
    if (opts.minWeight !== undefined && v < opts.minWeight) continue
    cand.push(i)
  }
  cand.sort((a, b) => scores[b] - scores[a] || a - b)
  return { topics: [], picked: cand.slice(0, budget) }
}

// 原生 plugin 选择（pickRelated 实际代码）
function pluginSelect(q, algorithm, budget = CFG.mergeOldCap, extraParams = {}) {
  const res = pickRelated(entries, q.new, {
    algorithm, relatedOldMax: budget, alpha: CFG.alpha, halfLifeDays: CFG.halfLifeDays,
    relatedTopics: CFG.relatedTopics, minWeight: CFG.minWeight,
    topicTopK: CFG.topicTopK, carryTopN: CFG.carryTopN, carryRecentN: CFG.carryRecentN,
    neighborK: CFG.neighborK, ...extraParams,
  }, NOW)
  const picked = res.picked.filter((e) => !SMALL.has(e.topic))
  return { topics: res.topics, picked: picked.map((e) => entryIdx.get(e.id)), diag: res.diag, scores: res.scores }
}

// ---------------------------------------------------------------------------
// 指标
// ---------------------------------------------------------------------------
function rankingMetrics(q, scores) {
  const gold = new Map(q.gold.map((g) => [g.id, g.grade]))
  const goldTotal = q.gold.reduce((a, g) => a + g.grade, 0)
  const ranked = Array.from({ length: N }, (_, i) => i)
    .filter((i) => scores[i] > 0)
    .sort((a, b) => scores[b] - scores[a] || a - b)
  const pos = new Map(ranked.map((i, r) => [entries[i].id, r + 1]))
  let mrr = 0, hit1 = 0, hit5 = 0, primRecall16 = 0, recall10 = 0, recall20 = 0
  for (let r = 0; r < Math.min(20, ranked.length); r++) {
    const g = gold.get(entries[ranked[r]].id) || 0
    if (g === 2 && !mrr) mrr = 1 / (r + 1)
    if (r === 0 && g === 2) hit1 = 1
    if (r < 5 && g === 2) hit5 = 1
  }
  for (const g of q.gold) {
    const p = pos.get(g.id)
    if (g.grade === 2 && p && p <= 16) primRecall16 = 1
    if (p && p <= 10) recall10++
    if (p && p <= 20) recall20++
  }
  // nDCG@10（graded: 2^rel - 1）
  let dcg = 0, idcg = 0
  for (let r = 0; r < Math.min(10, ranked.length); r++) {
    const g = gold.get(entries[ranked[r]].id) || 0
    dcg += ((2 ** g) - 1) / Math.log2(r + 2)
  }
  const grades = q.gold.map((g) => g.grade).sort((a, b) => b - a).slice(0, 10)
  grades.forEach((g, r) => { idcg += ((2 ** g) - 1) / Math.log2(r + 2) })
  return {
    ndcg10: idcg ? dcg / idcg : 0, mrr20: mrr, hit1, hit5, primRecall16,
    recall10: q.gold.length ? recall10 / q.gold.length : 0,
    recall20: q.gold.length ? recall20 / q.gold.length : 0,
    goldTotal,
  }
}

function deliveryMetrics(q, pickedIdx) {
  const gold = new Map(q.gold.map((g) => [g.id, g.grade]))
  let rel = 0, prim = 0
  for (const i of pickedIdx) {
    const g = gold.get(entries[i].id) || 0
    if (g >= 1) rel++
    if (g === 2) prim = 1
  }
  return {
    deliveredCount: pickedIdx.length,
    goldInDelivered: rel,
    goldRecall: q.gold.length ? rel / q.gold.length : 0,
    primaryHit: q.gold.length ? prim : 0,
    precision: pickedIdx.length ? rel / pickedIdx.length : 0,
  }
}

const mean = (a) => a.length ? a.reduce((x, y) => x + y, 0) / a.length : 0
function agg(list) {
  if (!list.length) return null
  const o = {}
  for (const k of Object.keys(list[0])) {
    if (typeof list[0][k] !== 'number') continue
    o[k] = Math.round(mean(list.map((x) => x[k])) * 10000) / 10000
  }
  return o
}
function aggDelivery(list) {
  if (!list.length) return null
  const o = {}
  for (const k of Object.keys(list[0])) o[k] = Math.round(mean(list.map((x) => x[k])) * 10000) / 10000
  return o
}

const CATS = ['continuation', 'revision', 'paraphrase', 'ambiguous', 'novel']

// ---------------------------------------------------------------------------
// 主流程
// ---------------------------------------------------------------------------
const scorers = makeScorers()
const methodNames = Object.keys(scorers)

// 预热（JIT）
for (const q of queries.slice(0, 8)) for (const name of methodNames) scorers[name](q)

const perQuery = {}
const results = { meta: { bench: bench.meta, cfg: CFG, nEntries: N, nQueries: queries.length, generatedAt: new Date().toISOString() }, methods: {}, consistency: {}, scale: {} }

const smallNames = SMALL
function uniqueIdx(list) { return [...new Set(list)] }

for (const name of methodNames) {
  const tScore = performance.now()
  const scoreCache = new Map()
  const getScores = (q) => {
    if (!scoreCache.has(q.id)) scoreCache.set(q.id, scorers[name](q))
    return scoreCache.get(q.id)
  }
  // 1) 打分 + 3) 延迟统计（每条查询前清空基础分缓存，耗时=该方法的完整检索链路）
  let tOnly = 0
  for (const q of queries) { scorers.__clear(); const t0 = performance.now(); scorers[name](q); tOnly += performance.now() - t0 }
  const scoringMsPerQuery = tOnly / queries.length

  const rows = []
  for (const q of queries) {
    const scores = getScores(q)
    const row = { id: q.id, category: q.category }
    if (q.category !== 'novel') {
      Object.assign(row, rankingMetrics(q, scores))
      row.hasGold = 1
    } else {
      row.hasGold = 0
    }
    // 交付：bundle@16 / flat@16
    const flatOpt = name.startsWith('dsh-hybrid') ? { minWeight: CFG.minWeight } : {}
    const hybridGate = name.startsWith('dsh-hybrid') ? CFG.minWeight : 0
    const flat = flatSelect(scores, CFG.mergeOldCap, flatOpt)
    const bundle = bundleSelect(scores, CFG, CFG.mergeOldCap, hybridGate)
    const dmFlat = deliveryMetrics(q, flat.picked)
    const dmBundle = deliveryMetrics(q, bundle.picked)
    for (const [k, v] of Object.entries(dmFlat)) row['flat_' + k] = v
    for (const [k, v] of Object.entries(dmBundle)) row['bundle_' + k] = v
    row._bundleCount = bundle.picked.length
    row._bundleTopics = bundle.topics.length
    rows.push(row)
  }
  perQuery[name] = rows

  // 原生 plugin 管线（hybrid / classic / recency 三种算法，直接跑 pickRelated）
  let native = null
  if (name === 'dsh-hybrid (0.3.3)' || name === 'classic (dsh)' || name === 'recency (dsh)') {
    const algo = name.startsWith('dsh-hybrid') ? 'hybrid' : name.startsWith('classic') ? 'classic' : 'recency'
    const nRows = []
    let tNative = 0
    for (const q of queries) {
      const t0 = performance.now()
      const sel = pluginSelect(q, algo, CFG.mergeOldCap)
      tNative += performance.now() - t0
      const dm = deliveryMetrics(q, sel.picked)
      nRows.push({ id: q.id, category: q.category, ...dm })
    }
    const nGold = nRows.filter((r) => r.category !== 'novel')
    const nNovel = nRows.filter((r) => r.category === 'novel')
    native = {
      msPerQuery: Math.round((tNative / queries.length) * 1000) / 1000,
      all: agg(nGold),
      novel: { deliveredCount: Math.round(mean(nNovel.map((r) => r.deliveredCount)) * 10000) / 10000 },
      byCategory: Object.fromEntries(CATS.map((c) => [c, agg(nRows.filter((r) => r.category === c))])),
    }
    // 与 bundleSelect 的一致性检查（仅 hybrid）
    if (algo === 'hybrid') {
      let inter = 0, uni = 0, exact = 0
      for (const q of queries) {
        const a = new Set(pluginSelect(q, 'hybrid', CFG.mergeOldCap).picked)
        const b = new Set(bundleSelect(getScores(q), CFG, CFG.mergeOldCap, CFG.minWeight).picked)
        let ii = 0
        for (const x of a) if (b.has(x)) ii++
        inter += ii; uni += new Set([...a, ...b]).size
        if (a.size === b.size && ii === a.size) exact++
      }
      results.consistency.hybridBundleVsNative = { jaccard: Math.round((inter / Math.max(1, uni)) * 10000) / 10000, exactQueries: exact }
    }
  }

  // 汇总
  const goldRows = rows.filter((r) => r.hasGold)
  const novelRows = rows.filter((r) => r.category === 'novel')
  const rk = {}
  for (const k of ['ndcg10', 'mrr20', 'hit1', 'hit5', 'primRecall16', 'recall10', 'recall20']) {
    rk[k] = { overall: Math.round(mean(goldRows.map((r) => r[k])) * 10000) / 10000 }
    for (const c of CATS.slice(0, 4)) rk[k][c] = Math.round(mean(rows.filter((r) => r.category === c).map((r) => r[k])) * 10000) / 10000
  }
  const dlv = (prefix) => {
    const keys = ['deliveredCount', 'goldRecall', 'primaryHit', 'precision']
    const pick = (arr) => Object.fromEntries(keys.map((k) => [k, Math.round(mean(arr.map((r) => r[prefix + k])) * 10000) / 10000]))
    const o = { all: pick(goldRows), byCategory: {} }
    for (const c of CATS.slice(0, 4)) o.byCategory[c] = pick(rows.filter((r) => r.category === c))
    o.novel = { deliveredCount: Math.round(mean(novelRows.map((r) => r[prefix + 'deliveredCount'])) * 10000) / 10000, topics: Math.round(mean(novelRows.map((r) => r._bundleTopics)) * 10000) / 10000 }
    return o
  }
  results.methods[name] = { ranking: rk, bundle16: dlv('bundle_'), flat16: dlv('flat_'), scoringMsPerQuery: Math.round(scoringMsPerQuery * 1000) / 1000, native }

  console.log(`${name.padEnd(30)} nDCG@10=${rk.ndcg10.overall.toFixed(3)} Hit@1=${rk.hit1.overall.toFixed(3)} MRR20=${rk.mrr20.overall.toFixed(3)} | revR=${rk.primRecall16.revision.toFixed(3)} paraR=${rk.primRecall16.paraphrase.toFixed(3)} | bundleGold=${results.methods[name].bundle16.all.goldRecall.toFixed(3)} bundlePrim=${results.methods[name].bundle16.all.primaryHit.toFixed(3)} novelCarry=${results.methods[name].bundle16.novel.deliveredCount.toFixed(1)} | ${results.methods[name].scoringMsPerQuery.toFixed(2)}ms`)
}

// ---------------------------------------------------------------------------
// 消融实验（都是 dsh-hybrid 的打分/选择变体）
// ---------------------------------------------------------------------------
function evalVariant(scoreFn, selectFn) {
  const rows = []
  for (const q of queries) {
    const scores = scoreFn(q)
    const sel = selectFn(q, scores)
    const metrics = q.category === 'novel' ? { hasGold: 0 } : { hasGold: 1, ...rankingMetrics(q, scores) }
    Object.assign(metrics, deliveryMetrics(q, sel.picked))
    metrics.id = q.id; metrics.category = q.category
    rows.push(metrics)
  }
  const gold = rows.filter((r) => r.hasGold)
  const o = { overall: {} }
  for (const k of ['ndcg10', 'mrr20', 'hit1', 'hit5', 'primRecall16']) o.overall[k] = Math.round(mean(gold.map((r) => r[k])) * 10000) / 10000
  for (const c of CATS.slice(0, 4)) {
    o[c] = {}
    for (const k of ['ndcg10', 'primRecall16']) o[c][k] = Math.round(mean(rows.filter((r) => r.category === c).map((r) => r[k])) * 10000) / 10000
  }
  for (const k of ['goldRecall', 'primaryHit', 'precision']) o.overall[k] = Math.round(mean(gold.map((r) => r[k])) * 10000) / 10000
  o.novelDelivered = Math.round(mean(rows.filter((r) => r.category === 'novel').map((r) => r.deliveredCount)) * 10000) / 10000
  return o
}

const ablation = { alpha: [], halfLife: [], relMode: [], neighborK: [] }
const hybridBundle = (q, s, cfg = CFG, budget = CFG.mergeOldCap) => bundleSelect(s, cfg, budget, CFG.minWeight)
for (const alpha of [0, 0.5, 0.65, 0.8, 0.9, 0.95, 1.0]) {
  const sf = (q) => dshHybridScoreVector(q, { alpha }).W
  const r = evalVariant(sf, (q, s) => hybridBundle(q, s))
  // 原始值线性混合同参数对照：rec 项实际得分占比
  let shareSum = 0, nq = 0
  for (const q of queries.slice(0, 40)) {
    const raw = dshHybridScoreVector(q, { alpha, mode: 'rawlinear' })
    for (let i = 0; i < N; i++) {
      const tot = alpha * raw.rels[i] + (1 - alpha) * raw.recs[i]
      if (tot > 0) shareSum += ((1 - alpha) * raw.recs[i]) / tot
    }
    nq++
  }
  ablation.alpha.push({ alpha, ...r, rawLinearRecShare: Math.round((shareSum / (nq * N)) * 10000) / 10000 })
}
for (const hl of [3, 7, 14, 30, 60, 90, 180]) {
  const sf = (q) => dshHybridScoreVector(q, { halfLifeDays: hl }).W
  ablation.halfLife.push({ halfLifeDays: hl, ...evalVariant(sf, (q, s) => hybridBundle(q, s)) })
}
for (const mode of ['tier', 'plain', 'rawlinear', 'noidf']) {
  const sf = (q) => dshHybridScoreVector(q, { mode }).W
  ablation.relMode.push({ mode, ...evalVariant(sf, (q, s) => hybridBundle(q, s)) })
}
for (const k of [0, 2, 4, 8]) {
  const sf = (q) => dshHybridScoreVector(q).W
  ablation.neighborK.push({ neighborK: k, ...evalVariant(sf, (q, s) => hybridBundle(q, s, { ...CFG, neighborK: k })) })
}
// 预算敏感：16 / 32 / 60
ablation.budget = []
for (const b of [8, 16, 32, 60]) {
  const sf = (q) => dshHybridScoreVector(q).W
  const r = evalVariant(sf, (q, s) => hybridBundle(q, s, CFG, b))
  ablation.budget.push({ budget: b, ...r })
}
results.ablation = ablation

// 新颖条目诊断：dsh-hybrid 在无相关旧条目的查询上，内容分 maxRel 是否过 0.02 的绝对门
{
  const nq = queries.filter((x) => x.category === 'novel')
  const maxRels = [], delivered = [], topicsSelected = []
  for (const q of nq) {
    const v = dshHybridScoreVector(q)
    let mx = 0
    for (let i = 0; i < N; i++) if (v.rels[i] > mx) mx = v.rels[i]
    maxRels.push(mx)
    const sel = bundleSelect(v.W, CFG, CFG.mergeOldCap, CFG.minWeight)
    delivered.push(sel.picked.length)
    topicsSelected.push(sel.topics.length)
  }
  results.novelDiag = {
    meanMaxRel: Math.round(mean(maxRels) * 10000) / 10000,
    fracMaxRelGe002: Math.round((maxRels.filter((x) => x >= 0.02).length / nq.length) * 10000) / 10000,
    meanDelivered: Math.round(mean(delivered) * 100) / 100,
    fullCarryFrac: Math.round((delivered.filter((x) => x >= 16).length / nq.length) * 10000) / 10000,
    meanTopics: Math.round(mean(topicsSelected) * 100) / 100,
  }
}

// ---------------------------------------------------------------------------
// 标签核查：pickRelated 逐条对照（第 1 题 / 改口题）
// ---------------------------------------------------------------------------
{
  const q = queries.find((x) => x.category === 'revision')
  const native = pluginSelect(q, 'hybrid', CFG.mergeOldCap)
  results.example = {
    queryId: q.id, query: q.new.map((n) => n.text), gold: q.gold.map((g) => entries[entryIdx.get(g.id)].text),
    pluginTopics: native.topics,
  }
}

// ---------------------------------------------------------------------------
// 规模扩展延迟测试（克隆条目合成大库，仅测时延）
// ---------------------------------------------------------------------------
function buildScale(mult) {
  const big = []
  for (let r = 0; r < mult; r++) {
    for (let i = 0; i < N; i++) {
      const e = entries[i]
      big.push(r === 0 ? e : { ...e, id: `${e.id}_c${r}`, topic: `${e.topic}#${r}`, text: e.text + '（副本' + r + '）' })
    }
  }
  return big
}

for (const mult of [1, 4, 10]) {
  const big = buildScale(mult)
  const n = big.length
  const qs = queries.slice(0, 24)
  // 预计算每个方法在该库上的依赖
  const basesBig = big.map((e) => contentBasis(e.text) || { map: new Map(), count: 0 })
  const idfBig = buildIdf(basesBig)
  // dsh hybrid 单次打分（直接复用同构实现，但基于 big 库）
  const timeHybrid = () => {
    let tt = 0
    for (const q of qs) {
      const t0 = performance.now()
      const map = new Map(); let k = 0
      for (const x of q.new) { const b = contentBasis(x.text); if (!b) continue; for (const [g, v] of b.map) map.set(g, (map.get(g) || 0) + v); k++ }
      for (const [g, v] of map) map.set(g, v / k)
      const qb = { map }
      const rels = new Float64Array(n), recs = new Float64Array(n)
      for (let i = 0; i < n; i++) { rels[i] = relScoreIdf(basesBig[i], qb, idfBig); recs[i] = recScore(big[i].time, NOW, 30) }
      const pos = [...rels].filter((x) => x > 0).sort((a, b) => b - a)
      const maxRel = pos.length ? pos[0] : 0
      const qf = (p) => (pos.length ? pos[Math.min(pos.length - 1, Math.floor(pos.length * p))] : 0)
      const hi = qf(0.01), mid = qf(0.10)
      const byT = new Map()
      for (let i = 0; i < n; i++) {
        const rel = rels[i]
        const base = maxRel < 0.02 ? 0 : rel >= hi ? 0.85 : rel >= mid ? 0.55 : rel > 0 ? 0.25 : 0
        if (base > 0) { if (!byT.has(base)) byT.set(base, []); byT.get(base).push(i) }
      }
      const relRank = new Float64Array(n)
      for (const [base, idxs] of byT) {
        const rk = rankValues(idxs.map((i) => rels[i]))
        idxs.forEach((i, kk) => { relRank[i] = Math.min(1, base + 0.15 * (idxs.length === 1 ? 1 : rk[kk])) })
      }
      const recRank = rankValues([...recs])
      let best = 0
      for (let i = 0; i < n; i++) best += 0.95 * relRank[i] + 0.05 * recRank[i]
      tt += performance.now() - t0
    }
    return tt / qs.length
  }
  // BM25-char on big（含建索引时间另计）
  const buildT0 = performance.now()
  const dfBig = new Map(); let lenSum = 0
  const docBig = big.map((e) => { const c = charCounts(e.text); lenSum += c.total; for (const g of c.map.keys()) dfBig.set(g, (dfBig.get(g) || 0) + 1); return c })
  const avgdl = lenSum / n
  const idfB = new Map(); for (const [g, d] of dfBig) idfB.set(g, Math.log((n - d + 0.5) / (d + 0.5) + 1))
  const bm25BuildMs = performance.now() - buildT0
  let bm25T = 0
  for (const q of qs) {
    const t0 = performance.now()
    const qm = new Map()
    for (const x of q.new) for (const [g, c] of charCounts(x.text).map) qm.set(g, (qm.get(g) || 0) + c)
    for (let i = 0; i < n; i++) {
      const d = docBig[i]; let sc = 0
      for (const [g, tf] of d.map) { const qtf = qm.get(g); if (!qtf) continue; sc += (idfB.get(g) || 0) * (tf * 2.5) / (tf + 1.5 * (0.25 + 0.75 * d.total / avgdl)) * qtf }
    }
    bm25T += performance.now() - t0
  }
  let denseT = 0
  const dim = 512
  const dvBig = new Float64Array(n * dim)
  for (let i = 0; i < n; i++) { const v = embDocs[i % N]; for (let d = 0; d < dim; d++) dvBig[i * dim + d] = v[d] }
  for (const q of qs) {
    const t0 = performance.now(); const qv = queryDenseVector(q); let mx = 0
    for (let i = 0; i < n; i++) { let dot = 0; const off = i * dim; for (let d = 0; d < dim; d++) dot += qv[d] * dvBig[off + d]; if (dot > mx) mx = dot }
    denseT += performance.now() - t0
  }
  results.scale[n] = {
    hybridMs: Math.round(timeHybrid() * 100) / 100,
    bm25CharMs: Math.round((bm25T / qs.length) * 100) / 100,
    denseScanMs: Math.round((denseT / qs.length) * 100) / 100,
    bm25BuildMs: Math.round(bm25BuildMs * 100) / 100,
  }
  console.log('scale', n, JSON.stringify(results.scale[n]))
}

fs.writeFileSync(path.join(HERE, 'results.json'), JSON.stringify(results, null, 1))
fs.writeFileSync(path.join(HERE, 'per_query.json'), JSON.stringify(perQuery, null, 1))
console.log('written results.json / per_query.json')
console.log('consistency:', JSON.stringify(results.consistency))