// retrieval.js · 记忆检索层（v0.3.3 · 秩融合 + IDF 加权 + 分位分档 + 邻域扩张 + 失效降权 + Top100 预筛）
//
// ── 这一段是给读代码的队友看的 ──────────────────────────────────────
// 这一层回答一个问题：合并阶段要送「新条目 + 相关旧条目」给模型，
// 旧条目怎么挑？
//
// 三个策略（面板可切）：
//   hybrid   秩融合（本次修订的默认）：内容相关分 + 时间衰减分，
//            两路各自转成本批内的相对排名再混合
//   classic  旧 2~3 字滑窗计数（0.1.0 原逻辑，留作对照，一行没动）
//   recency  纯时间衰减（mlmemory RecencyRetriever 的日历版）
//
// ── 为什么 0.2.0 的原始线性混合失败了（改这次之前先读这段） ──────
// 0.2.0 的 hybrid 是 W = α·rel + (1-α)·rec 直接加权原始值。
// 实测两路分数量级差 ~100 倍（rel 0.002~0.007，rec 0.93~0.999），
// 即使 α=0.95，时间项仍占总分的 94%——α 旋钮形同虚设，
// 实际行为就是按时间排序（详见发送版 README-打分问题 §3 的分数表）。
// 另外主题分按条目分「求和」，大主题靠条数霸占名额；
// 选中主题后「全部条目」带走，每轮带进 100~200 条，真正同主题的 <5%。
//
// ── 0.2.1 的三处改法（都在 hybrid 分支，classic/recency 不动） ────
// 1) 秩融合：rel、rec 各自在候选池里转成 0~1 的排名（同分取平均秩），
//    再 W = α·rankRel + (1-α)·rankRec。排名对量级免疫——小库内容分
//    普遍低不再是问题（比的是相对顺序），A/C 两个魔数
//    （MIN_ABS 0.02 / REL_GATE 0.3）删除，不需要了。
//    rel 用「两级秩」：有内容重合（rel>0）的条目内部排名，
//    没有重合的直接 0——否则「零重合」会被排到中位拿到 0.5 的内容分。
// 2) 主题分 = 该主题合格条目 W 的 top-3 均值（K 可配 topicTopK），
//    不再求和——条目多少不再能霸占主题名额。
// 3) 带出量受限：每个选中主题只带「W 前 8 条 ∪ 该主题最近 3 条」。
//    最近 3 条不看分数——改口检测要求「原决定和最新说法同时在场」，
//    最近的永远在场；前 8 条管住总量。
//    （classic 依旧全主题带走，行为不变。）
//
// 碎主题（≤2 条）照旧不参与打分、整组带走——不送来没法并筐。
//
// mlmemory 对照关系（0.2.0 写的那份仍成立）：
//   frozen content basis ↔ n-gram 词频向量；相似度检索 ↔ rel 分；
//   p^λ 时间衰减 ↔ 半衰期；学习门控 g ↔ α（这里面板手调，不学习）。
// 本次新增的秩融合对应推荐系统里的 RankFusion/RRF 家族思想。
// ─────────────────────────────────────────────────────────────────────

// n-gram 的长度范围：2~3 字（三个策略共用，跟 0.1.0 一致）
const NGRAM_N = [2, 3]

// hybrid 分支的新参数（classic/recency 不读这些）
const HYBRID_DEFAULTS = {
  topicTopK: 4,        // 主题分 = 该主题合格条目 W 的前 K 条均值
  carryTopN: 12,       // 每个选中主题最多带 W 前几条
  carryRecentN: 3,     // 每个选中主题无条件带最近几条（改口检测用）
}

/**
 * 把一条文本切成 n-gram 词频向量（frozen content basis 的朴素实现）。
 * 返回 { map: Map<string, 相对频率>, count }；太短切不出 gram 返回 null。
 */
export function contentBasis(text) {
  const s = Array.from(String(text || '').replace(/[\s\p{P}\p{S}]+/gu, ''))
  if (s.length < 2) return null
  const map = new Map()
  for (const n of NGRAM_N) {
    for (let i = 0; i + n <= s.length; i++) {
      const g = s.slice(i, i + n).join('')
      map.set(g, (map.get(g) || 0) + 1)
    }
  }
  let total = 0
  for (const v of map.values()) total += v
  if (!total) return null
  for (const k of map.keys()) map.set(k, map.get(k) / total)
  return { map, count: total }
}

/**
 * 内容分（IDF 加权覆盖率）：Σ idf(g)·min(旧, 新) / Σ idf(g)·旧
 * 罕见片段权重大，分母用旧条目自己的 idf 总量归一，结果恒在 0~1。
 */
export function relScoreIdf(oldBasis, newBasis, idf) {
  let num = 0
  let den = 0
  for (const [g, av] of oldBasis.map) {
    const w = idf && idf.has(g) ? idf.get(g) : 1
    den += w * av
    const bv = newBasis.map.get(g)
    if (bv) num += w * Math.min(av, bv)
  }
  if (den <= 0) return 0
  return Math.max(0, Math.min(1, num / den))
}

/** 一批条目的 idf（df 在池子里统计）。纯本地。 */
export function buildIdf(bases) {
  const df = new Map()
  const n = bases.length
  for (const b of bases) {
    if (!b) continue
    for (const g of b.map.keys()) df.set(g, (df.get(g) || 0) + 1)
  }
  const idf = new Map()
  for (const [g, d] of df) idf.set(g, Math.log((n - d + 0.5) / (d + 0.5) + 1))
  return idf
}

/**
 * 新鲜度分（不变）：2^(-距今天数/半衰期)。时间解析失败给 0.5 中性。
 */
export function recScore(timeStr, nowMs, halfLifeDays = 30) {
  const t = parseTime(timeStr)
  if (t === null) return 0.5
  const ageDays = Math.max(0, (nowMs - t) / 86400000)
  return Math.pow(0.5, ageDays / halfLifeDays)
}

/**
 * 条目时间 → 毫秒。能认本子里真实存在过的三种形态：
 *   'YYYY-MM-DD HH:MM'                    现行标准
 *   'MM-DD HH:MM'                         0.1.0 存量（缺年份 → 按当前年推）
 *   '10-28 22:20, 22:27, 10-30 09:54' 等  改口合并（取最后一个时间，最新说法为准）
 * 实在解析不出返回 null（调用方给中性值，不误伤）。
 */
export function parseTime(s) {
  const text = String(s || '')
  // 改口合并形如「2026-10-28 22:11, 2026-10-30 09:54」或「10-28 22:20, 22:27」：
  // 取最后一个日期（兼容 YYYY-MM-DD 与 MM-DD），保留 HH:MM（末尾有更新的单独时刻则采用该时刻）。
  const dates = [...text.matchAll(/(?:(\d{4})-)?(\d{1,2})-(\d{1,2})(?:\s+(\d{1,2}):(\d{2}))?/g)]
  if (dates.length) {
    const m = dates[dates.length - 1]
    const mm = +m[2], dd = +m[3]
    if (mm >= 1 && mm <= 12 && dd >= 1 && dd <= 31) {
      const now = new Date()
      let year = m[1] ? +m[1] : now.getFullYear()
      if (!m[1] && mm > now.getMonth() + 2) year--   // 跨年回推（例如当前 1 月遇到 12 月）
      let hh = m[4] !== undefined ? +m[4] : 0
      let mi = m[5] !== undefined ? +m[5] : 0
      const tail = text.slice(m.index + m[0].length)
      const tailHms = tail.match(/\b(\d{1,2}):(\d{2})\b/g)
      if (tailHms) {
        const [th, tm] = tailHms[tailHms.length - 1].split(':').map(Number)
        hh = th; mi = tm
      }
      return new Date(year, mm - 1, dd, hh, mi, 0, 0).getTime()
    }
  }
  // 只有时刻没有日期（'22:20/22:27/22:39' 改口串）→ 按最近一个时刻算今天/昨天
  const hms = text.match(/\b(\d{1,2}):(\d{2})\b/g)
  if (!hms) return null
  const [hh, mi] = hms[hms.length - 1].split(':').map(Number)
  const d = new Date()
  d.setHours(hh, mi, 0, 0)
  if (d.getTime() > Date.now()) d.setDate(d.getDate() - 1)
  return d.getTime()
}

/**
 * 批内秩（0~1，最高 = 1，最低 = 0，同分取平均秩）。
 * 输入是同一批条目的一个分量，输出与输入等长的秩向量。
 * 导出是为了评测脚本直接复用、并且能画「秩分布」。
 */
export function rankValues(vals) {
  const n = vals.length
  if (n === 0) return []
  if (n === 1) return [1]
  const idx = vals.map((v, i) => [v, i]).sort((a, b) => b[0] - a[0])
  const out = new Array(n)
  let i = 0
  while (i < n) {
    let j = i
    while (j + 1 < n && idx[j + 1][0] === idx[i][0]) j++   // 同分组
    const avgRank = (i + j) / 2                              // 秩 0-based（越大越靠后）
    const r = (n - 1 - avgRank) / (n - 1)                     // 归一化到 0~1，最高=1
    for (let k = i; k <= j; k++) out[idx[k][1]] = r
    i = j + 1
  }
  return out
}

/**
 * 选「该送进合并的旧条目」。整层唯一入口，index.js 只调它。
 * 返回 { topics, picked, scores, diag }：
 *   topics  被选中的主题名（按主题分降序，前 relatedTopics 个）
 *   picked  带走的旧条目（≤ relatedOldMax，外加全部碎主题条目）
 *   scores  每条 picked 的 W（写进 .state.json 诊断，面板/目录.md 用）
 *   diag    { strategy, gateDropped, smallCarried, capApplied }
 *            给评测和排查用的运行细节
 */
// 带 status（如 [失效:...]）的条目：内容仍然可能相关（改口要成对看见），
// 但不该盖过现行说法 —— 打分时打折，检索优先给未失效的那条。
const STALE_WEIGHT = 0.5
const isStale = (e) => Boolean(e && /^失效/.test(String(e.status || '')))   // 只认明确的失效标记，别的括号内容（比如误标成状态的正文）不算

export function pickRelated(entries, newOnes, params, nowMs) {
  const cfg = {
    algorithm: 'hybrid', alpha: 0.95, halfLifeDays: 30,
    relatedTopics: 8, relatedOldMax: 60, minWeight: 0.05, neighborK: 4,
    ...HYBRID_DEFAULTS, ...(params || {}),
  }
  const smallMax = 2   // 与 index.js 的 smallTopicMax 对齐（并筐阈值）

  // ── 碎主题：所有策略下都不走打分，整组带走（并筐需要看见它们） ──
  const byTopic = new Map()
  for (const e of entries) {
    if (!e.topic) continue
    if (!byTopic.has(e.topic)) byTopic.set(e.topic, [])
    byTopic.get(e.topic).push(e)
  }
  const small = []
  for (const [t, list] of byTopic) if (list.length <= smallMax) small.push(...list)

  if (!newOnes.length) return { topics: [], picked: dedupe([...small]), scores: {}, diag: { strategy: cfg.algorithm, gateDropped: 0, smallCarried: small.length, capApplied: false } }

  if (cfg.algorithm === 'classic') return classicPath(entries, newOnes, byTopic, small, cfg)
  if (cfg.algorithm === 'recency') return recencyPath(entries, newOnes, byTopic, small, cfg, nowMs)
  return hybridPath(entries, newOnes, byTopic, small, cfg, nowMs, smallMax)
}

// ── classic：0.1.0 原逻辑（滑窗计数），留作对照，一行没动 ─────────
function classicPath(entries, newOnes, byTopic, small, cfg) {
  const newGrams = unionGrams(newOnes)
  const score = new Map()
  for (const e of entries) {
    if (!e.topic) continue
    let hits = 0
    for (const g of gramsOf(e.text)) if (newGrams.has(g)) hits++
    if (hits) score.set(e.topic, (score.get(e.topic) || 0) + hits * (isStale(e) ? STALE_WEIGHT : 1))
  }
  const topics = [...score.entries()].sort((a, b) => b[1] - a[1])
    .slice(0, cfg.relatedTopics).map(([t]) => t)
  const picked = []
  for (const t of topics) picked.push(...(byTopic.get(t) || []))
  for (const e of small) picked.push(e)
  return { topics, picked: dedupe(picked).slice(0, cfg.relatedOldMax), scores: {},
    diag: { strategy: 'classic', gateDropped: 0, smallCarried: small.length, capApplied: false } }
}

// ── recency：只看新鲜度（0.2.0 原逻辑，行为不变） ────────────────
function recencyPath(entries, newOnes, byTopic, small, cfg, nowMs) {
  const w = new Map()
  for (const e of entries) {
    if (!e.topic) continue
    const raw = recScore(e.time, nowMs, cfg.halfLifeDays)
    const s = isStale(e) ? raw * STALE_WEIGHT : raw
    if (s >= cfg.minWeight) w.set(e, s)
  }
  const topicSum = new Map()
  for (const [e, s] of w) topicSum.set(e.topic, (topicSum.get(e.topic) || 0) + s)
  const topics = [...topicSum.entries()].filter(([, v]) => v > 0)
    .sort((a, b) => b[1] - a[1]).slice(0, cfg.relatedTopics).map(([t]) => t)
  const picked = []
  for (const t of topics) picked.push(...(byTopic.get(t) || []))
  for (const e of small) picked.push(e)
  const final = dedupe(picked).slice(0, cfg.relatedOldMax)
  const scores = {}
  for (const e of final) if (w.has(e)) scores[entryKey(e)] = Math.round(w.get(e) * 1000) / 1000
  return { topics, picked: final, scores,
    diag: { strategy: 'recency', gateDropped: 0, smallCarried: small.length, capApplied: final.length < picked.length } }
}

// ── hybrid（0.2.1）：两级秩融合 + top-K 均值 + 限量带出 ───────────
function hybridPath(entries, newOnes, byTopic, small, cfg, nowMs, smallMax) {
  // 新条目池：所有有效新条目的 n-gram 向量按有效条数平均（一条长条目不会带偏池子）
  let newMap = null
  let newTotal = 0
  for (const e of newOnes) {
    const b = contentBasis(e.text)
    if (!b) continue
    if (!newMap) newMap = new Map()
    for (const [g, v] of b.map) newMap.set(g, (newMap.get(g) || 0) + v)
    newTotal++
  }
  if (newMap && newTotal > 0) {
    for (const [g, v] of newMap) newMap.set(g, v / newTotal)
  }
  const newBasis = newTotal ? { map: newMap } : null

  // 逐条目算两路分量（内容分 = IDF 加权覆盖率；df 按本批池子统计）
  const scored = []   // { e, rel, rec }
  const bases = new Map()
  for (const e of entries) {
    if (!e.topic) continue
    const b = newBasis ? contentBasis(e.text) : null
    if (b) bases.set(e, b)
  }
  const idf = newBasis ? buildIdf([...bases.values()]) : null
  for (const e of entries) {
    if (!e.topic) continue
    const b = bases.get(e)
    const rel = newBasis && b ? relScoreIdf(b, newBasis, idf) : 0
    const rec = recScore(e.time, nowMs, cfg.halfLifeDays)
    scored.push({ e, rel, rec })
  }

  // ① rel 的分量：量级分层 + 层内秩（这一步定 0.2.1 的上限，重点看）
  // 纯秩的毛病：把 105 条「rel>0」在 0~1 之间均匀铺开，「强相关」和
  // 「沾边但新」被拉平了。改用 10 的幂做层界（是内容分本身的量级结构，
  // 不是数据集魔数）：
  //   rel > 0.1  → 层 1.0（强相关）
  //   rel > 0.01 → 层 0.6
  //   rel > 0    → 层 0.25（沾边）
  //   rel = 0    → 0
  // 层内按 rel 相对排名给 ±0.15 的微调带，层间差 0.35 不可逾越。
  // 效果：小库（全池 rel<0.01）自动退化成「内容打平、时间定序」；
  // 大库有强命中时自动拉开。
  // 分档改成「批内分位」：前 1% → 1.0、前 10% → 0.6、其余 >0 → 0.25。
  // 理由（实测）：绝对值档界 0.1/0.01 是按旧的 min-overlap 量纲定的，换算法就失配；
  // 分位档界随批次自适应，大小库都成立。全部为 0 时全体归零（没有内容信号）。
  const _pos = scored.map((x) => x.rel).filter((x) => x > 0).sort((a, b) => b - a)
  const _maxRel = _pos.length ? _pos[0] : 0
  const _q = (p) => (_pos.length ? _pos[Math.min(_pos.length - 1, Math.floor(_pos.length * p))] : 0)
  const _hi = _q(0.01)
  const _mid = _q(0.10)
  // 顶层基线设为 0.85，使层内秩落在 [0.85, 1.00]（不再被 Math.min(1, 1.0+...) 钳死）；
  // 中层 [0.55, 0.70]、底层 [0.25, 0.40]，层间留 0.15 硬间隔、互不重叠。
  const tierOf = (rel) => {
    if (_maxRel < 0.02) return 0        // 整批都只有零星字面重合 → 视为没有内容信号
    if (rel >= _hi) return 0.85
    if (rel >= _mid) return 0.55
    if (rel > 0) return 0.25
    return 0
  }
  const relRank = new Array(scored.length).fill(0)
  const byTier = new Map()
  for (let i = 0; i < scored.length; i++) {
    const base = tierOf(scored[i].rel)
    if (base <= 0) continue
    if (!byTier.has(base)) byTier.set(base, [])
    byTier.get(base).push(i)
  }
  for (const [base, idxs] of byTier) {
    if (idxs.length === 1) {
      relRank[idxs[0]] = Math.min(1, base + 0.15)
      continue
    }
    const ranks = rankValues(idxs.map((i) => scored[i].rel))   // 0~1，最高 = 1
    for (let k = 0; k < idxs.length; k++) {
      relRank[idxs[k]] = Math.min(1, base + 0.15 * ranks[k])
    }
  }
  // rec 全池排名（新鲜度是稠密信号，零值不存在）
  const recRank = rankValues(scored.map((s) => s.rec))

  // ② 混合（现在是可通约的两个 0~1 量）+ 噪声地板
  const gateDropped = { count: 0 }
  const eligible = []   // { e, W }
  for (let i = 0; i < scored.length; i++) {
    const base = cfg.alpha * relRank[i] + (1 - cfg.alpha) * recRank[i]
    const W = isStale(scored[i].e) ? base * STALE_WEIGHT : base
    if (W < cfg.minWeight) { gateDropped.count++; continue }
    eligible.push({ e: scored[i].e, W })
  }

  // ③ 主题分 = 该主题合格条目的 W 取前 K 条均值（K=topicTopK）
  const byTopicW = new Map()
  for (const { e, W } of eligible) {
    if (!byTopicW.has(e.topic)) byTopicW.set(e.topic, [])
    byTopicW.get(e.topic).push({ e, W })
  }
  const topicScore = new Map()
  for (const [t, list] of byTopicW) {
    if ((byTopic.get(t) || []).length <= smallMax) continue   // 碎主题不靠分选，走整组带走
    list.sort((a, b) => b.W - a.W)
    const k = Math.min(cfg.topicTopK, list.length)
    topicScore.set(t, list.slice(0, k).reduce((a, b) => a + b.W, 0) / k)
  }
  const topics = [...topicScore.entries()].filter(([, v]) => v > 0)
    .sort((a, b) => b[1] - a[1]).slice(0, cfg.relatedTopics).map(([t]) => t)

  // ④ 限量带出：按主题分降序，每个选中主题带出「W 前 carryTopN ∪ 最近 carryRecentN + ±neighborK 邻域扩张」
  //    实测（检索黄金集 182 对改口）：若把第 1~2 名主题的邻域扩张排在靠后主题核心之后，
  //    成对带回会从 109/182 掉到 95/182（等权轮转掉到 89/182），因为改口旧说法高度集中在最相关主题的邻域内。
  const picked = []
  const scores = {}
  for (const t of topics) {
    const all = byTopic.get(t) || []
    const tops = [...(byTopicW.get(t) || [])]
      .sort((a, b) => b.W - a.W).slice(0, cfg.carryTopN)
    const recent = all.slice()
      .sort((a, b) => String(b.time).localeCompare(String(a.time)))
      .slice(0, cfg.carryRecentN)
    let group = dedupe([...tops.map((x) => x.e), ...recent])
    // ④b 邻域扩张：同主题里时间上相邻的 ±neighborK 条也一起带，
    // 让「旧说法」和「改口」总是成对出现（neighborK=0 关闭）。
    if (cfg.neighborK > 0) {
      const sortedByTime = all.slice().sort((a, b) => String(a.time).localeCompare(String(b.time)))
      const idxOf = new Map(sortedByTime.map((e, i) => [entryKey(e), i]))
      const extra = []
      for (const e of group) {
        const i = idxOf.get(entryKey(e))
        if (i === undefined) continue
        for (let d = 1; d <= cfg.neighborK; d++) {
          if (sortedByTime[i - d]) extra.push(sortedByTime[i - d])
          if (sortedByTime[i + d]) extra.push(sortedByTime[i + d])
        }
      }
      group = dedupe([...group, ...extra])
    }
    picked.push(...group)
    for (const { e, W } of byTopicW.get(t) || []) scores[entryKey(e)] = Math.round(W * 1000) / 1000
    for (const e of recent) if (scores[entryKey(e)] === undefined) scores[entryKey(e)] = null   // 无分带出的（最近 N 条）
  }
  for (const e of small) picked.push(e)
  const dedupedPicked = dedupe(picked)
  const final = dedupedPicked.slice(0, cfg.relatedOldMax)
  const capApplied = final.length < dedupedPicked.length

  return { topics, picked: final, scores,
    diag: { strategy: 'hybrid-rank', gateDropped: gateDropped.count,
             smallCarried: small.length, capApplied, eligible: eligible.length } }
}

// ── 小工具 ────────────────────────────────────────────────────────

// 主题名相似度（0.2.3 归纳层用）：两个名字的 n-gram 重合度（原始 coh，
// 不取幂）。「国旗设计」vs「国旗」→ 较高；「国旗设计」vs「国徽设计」
// → 中等（共享「设计」）——有歧义没关系，它只负责把候选对挑出来
// 送模型确认；确认那一步有 distillMaxConfirm 控成本。
export function nameSim(a, b) {
  const A = contentBasis(a)
  const B = contentBasis(b)
  if (!A || !B) return 0
  let coh = 0
  for (const [g, av] of A.map) {
    const bv = B.map.get(g)
    if (bv) coh += Math.min(av, bv)
  }
  return coh
}

/**
 * 合并阶段主题名宽松预筛（0.2.8）：
 * 当本子主题数超过 maxTopics（默认 100）时，先无条件保留本批旧条目已带主题，
 * 其余按「批正文 ↔ 主题名双向 n-gram 覆盖率」降序（同分按主题条数降序）补足到 maxTopics。
 * 7 本 1165 主题离线验算：Top 100 命中 99.40%（漏 0.60%），大本子可砍 85%+ 主题清单 token。
 */
export function prefilterTopicNames(topicNames, batchEntries, allEntries = [], maxTopics = 100) {
  if (!Array.isArray(topicNames) || topicNames.length <= maxTopics) return topicNames || []
  const mustKeep = new Set()
  for (const e of batchEntries || []) if (e?.topic) mustKeep.add(e.topic)
  const batchText = (batchEntries || []).map((e) => e?.text || '').join(' ')
  const batchBasis = contentBasis(batchText)
  const batchMap = batchBasis ? batchBasis.map : new Map()
  const freq = new Map()
  for (const e of allEntries || []) if (e?.topic) freq.set(e.topic, (freq.get(e.topic) || 0) + 1)

  const affinity = (name) => {
    if (!batchMap.size) return 0
    const nb = contentBasis(name)
    if (!nb || !nb.map.size) return 0
    let hitA = 0, totA = 0
    for (const [g, w] of batchMap) { totA += w; if (nb.map.has(g)) hitA += w }
    let hitB = 0, totB = 0
    for (const [g, w] of nb.map) { totB += w; if (batchMap.has(g)) hitB += w }
    if (!totA || !totB) return 0
    return (hitA / totA + hitB / totB) / 2
  }

  const out = [...mustKeep].filter((t) => topicNames.includes(t))
  const rest = topicNames
    .filter((t) => !mustKeep.has(t))
    .map((t) => ({ t, s: affinity(t), f: freq.get(t) || 0 }))
    .sort((a, b) => (b.s - a.s) || (b.f - a.f))
  for (const item of rest) {
    if (out.length >= maxTopics) break
    out.push(item.t)
  }
  return out
}

function unionGrams(list) {
  const out = new Set()
  for (const e of list) for (const g of gramsOf(e.text)) out.add(g)
  return out
}

function gramsOf(text) {
  const s = Array.from(String(text || '').replace(/[\s\p{P}\p{S}]+/gu, ''))
  const out = new Set()
  for (const n of NGRAM_N) {
    for (let i = 0; i + n <= s.length; i++) out.add(s.slice(i, i + n).join(''))
  }
  return out
}

// 同一条目可能被「选中主题」和「碎主题」两条路带进来，按行内容去重
function dedupe(list) {
  const seen = new Set()
  const out = []
  for (const e of list) {
    const k = entryKey(e)
    if (seen.has(k)) continue
    seen.add(k); out.push(e)
  }
  return out
}

// 条目的身份 = 时间|类型|正文（本子里没有别的稳定 id；跟 0.2.0 一致）
function entryKey(e) {
  return `${e.time}|${e.type}|${e.text}`
}

export default { pickRelated, contentBasis, relScoreIdf, recScore, parseTime, rankValues, prefilterTopicNames }
