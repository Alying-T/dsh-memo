window.__ModuleLoader__.load({
  id: "@local/dsh-memo",
  factory: (require) => {
    var module = { exports: {} }
    var exports = module.exports
    Object.defineProperty(exports, Symbol.toStringTag, { value: "Module" })

    const react = require("react")
    const h = react.createElement
    const { useState, useEffect, useRef, useCallback } = react

    const API = "/api/dsh/memo"
    const API_LITE = "/api/dsh/memo?lite=1"
    const API_SESSIONS = "/api/dsh/memo?sessions=1"
    const MODE_STORAGE_KEY = "dsh-memo-ui-mode"
    const BALL_POS_KEY = "dsh-memo-ball-pos"

    // ── 参数与预设元数据（后端 schema + RELATIONAL_BOUNDS 为唯一真值） ──
    const PRESETS = [
      {
        id: "cost",
        label: "成本优先",
        tag: "默认 · 更快更省",
        desc: "单次合并带入 60 条高相关旧记忆，兼顾改口检测与响应速度",
        values: {
          algorithm: "hybrid", alpha: 0.95, halfLifeDays: 30,
          relatedTopics: 8, relatedOldMax: 60, minWeight: 0.05,
          topicTopK: 4, carryTopN: 12, carryRecentN: 3, neighborK: 4,
          distillMaxConfirm: 0, distillMaxSummary: 0, crossCarryMax: 0,
        },
      },
      {
        id: "quality",
        label: "质量优先",
        tag: "召回更广 · 耗时略增",
        desc: "旧记忆带入上限提升至 200 条，适合超长对话的深度交叉核对",
        values: {
          algorithm: "hybrid", alpha: 0.95, halfLifeDays: 30,
          relatedTopics: 8, relatedOldMax: 200, minWeight: 0.05,
          topicTopK: 4, carryTopN: 12, carryRecentN: 3, neighborK: 4,
          distillMaxConfirm: 0, distillMaxSummary: 0, crossCarryMax: 0,
        },
      },
    ]
    const PRESET_KEYS = Object.keys(PRESETS[0].values)

    // 检索策略仅在高级模式可见：classic / recency 仅为离线实验对照
    const ALGOS = [
      { id: "hybrid", label: "混合检索（推荐）", hint: "IDF 内容相关 + 时间衰减 + 邻域扩张" },
      { id: "classic", label: "滑窗关键词", hint: "0.1.0 旧版，仅供实验对照" },
      { id: "recency", label: "纯时间衰减", hint: "不看内容只看时间，仅供实验对照" },
    ]

    const RETRIEVAL_SLIDERS = [
      { key: "alpha", label: "内容权重 α", min: 0, max: 1, step: 0.01, hint: "0 = 只看时间，1 = 只看内容（默认 0.95）", onlyHybrid: true },
      { key: "halfLifeDays", label: "新鲜度半衰期", min: 1, max: 365, step: 1, unit: "天", hint: "30 天前的条目新鲜度折半（默认 30 天）", onlyTime: true },
      { key: "relatedTopics", label: "最多带入主题数", min: 1, max: 20, step: 1, unit: "个", hint: "合并时最多带进模型的命中主题数（默认 8）" },
      { key: "relatedOldMax", label: "旧条目带入上限", min: 10, max: 1000, step: 10, unit: "条", hint: "单轮合并最多带多少条旧记忆（成本优先 60 / 质量优先 200）" },
      { key: "minWeight", label: "最低入选得分", min: 0, max: 0.9, step: 0.01, hint: "低于该得分的旧条目直接滤除（默认 0.05）", onlyHybrid: true },
      { key: "topicTopK", label: "主题分取前 K 条均值", min: 1, max: 10, step: 1, unit: "条", hint: "防大主题靠条数霸榜（默认 4）", onlyHybrid: true },
      { key: "carryTopN", label: "每主题带 W 前几条", min: 1, max: 50, step: 1, unit: "条", hint: "每个选中主题按得分最多带入的条数（默认 12）", onlyHybrid: true },
      { key: "carryRecentN", label: "每主题无条件带最近几条", min: 0, max: 10, step: 1, unit: "条", hint: "改口检测用，确保最新说法一定在场（默认 3）", onlyHybrid: true },
      { key: "neighborK", label: "邻域扩张（同主题 ±N 条）", min: 0, max: 10, step: 1, unit: "条", hint: "带出时间相邻条目让改口成对；0 = 关闭（默认 4）", onlyHybrid: true },
    ]

    const TOOL_SLIDERS = [
      { key: "toolMaxChars", label: "单条参数/结果截断", min: 40, max: 2000, step: 20, unit: "字", hint: "超长输出记前 N 字 + 总长，防单条命令撑爆流水" },
      { key: "toolLedgerMaxLines", label: "流水行数上限", min: 0, max: 20000, step: 100, unit: "行", hint: "超限把最旧一半滚进 工具-归档.md（0 = 不滚）" },
    ]

    const DISTILL_SLIDERS = [
      { key: "distillMaxConfirm", label: "每轮确认相似主题对", min: 0, max: 10, step: 1, unit: "对", hint: "0 = 不花模型钱确认跨本异名主题" },
      { key: "distillMaxSummary", label: "每轮生成脉络归纳段", min: 0, max: 10, step: 1, unit: "段", hint: "0 = 不生成「## 归纳」段" },
      { key: "crossCarryMax", label: "合并时跨本参考上限", min: 0, max: 200, step: 5, unit: "条", hint: "0 = 合并时不看其他对话（互不串味）" },
    ]

    // 0.3.4 移植（自 0.3.0）：JEV 本地判官。判断类调用（归纳异名确认）先走本地
    // 4-bit 9B 决策模型（jev-judge/jev_judge.py 起的 /decide 服务），0 云端 token；
    // 拿不准或服务没起 → 自动回退大模型（行为退化同 0.3.3，不报错）。
    const JEV_MODES = [
      { id: "llm", label: "大模型", hint: "判断全走云端（默认，同 0.3.3）" },
      { id: "jev", label: "JEV 本地", hint: "先走本地判官，拿不准回退大模型" },
      { id: "off", label: "全关", hint: "只做纯本地同名归堆，不花任何判断" },
    ]
    const JEV_SLIDERS = [
      { key: "jevMinProb", label: "JEV 敢判门槛（概率）", min: 0.5, max: 0.99, step: 0.01, hint: "双侧门控：true/false 概率 ≥ 它才敢判，否则这对回退大模型（越高越保守，默认 0.6）" },
      { key: "jevTimeoutMs", label: "JEV 单题超时", min: 5000, max: 300000, step: 5000, unit: "ms", hint: "本地 4-bit 9B 一次判定实测 ~几秒到几十秒；没起服务时连接立即失败，不会真等满" },
    ]

    const PHASES = [
      { id: "reading", label: "准备" },
      { id: "recording", label: "记录" },
      { id: "merging", label: "合并" },
      { id: "bucketing", label: "并筐" },
      { id: "splitting", label: "拆筐" },
    ]

    // ── 工具函数 ──────────────────────────────────────────────────────
    function isPeakNow() {
      const d = new Date()
      const day = d.getDay()
      if (day === 0 || day === 6) return false
      const hr = d.getHours()
      return (hr >= 9 && hr < 12) || (hr >= 14 && hr < 18)
    }

    function formatMoney(io, params) {
      if (!io || (!io.inTok && !io.outTok)) return "—"
      const peak = isPeakNow()
      const pin = Number((params && params.priceInPerM) || 0) || (peak ? 2 : 1)
      const pout = Number((params && params.priceOutPerM) || 0) || (peak ? 8 : 4)
      const y = ((io.inTok || 0) / 1e6) * pin + ((io.outTok || 0) / 1e6) * pout
      if (!y) return "—"
      return y < 0.01 ? "¥" + y.toFixed(4) : "¥" + y.toFixed(2)
    }

    function formatDuration(ms) {
      const sec = Math.max(0, Math.round((Number(ms) || 0) / 1000))
      if (sec < 60) return sec + " 秒"
      const m = Math.floor(sec / 60)
      const s = sec % 60
      return s > 0 ? m + " 分 " + s + " 秒" : m + " 分钟"
    }

    function formatShortTime(iso) {
      if (!iso) return ""
      try {
        const d = new Date(iso)
        if (Number.isNaN(d.getTime())) return ""
        const pad = (n) => String(n).padStart(2, "0")
        return (d.getMonth() + 1) + "-" + pad(d.getDate()) + " " + pad(d.getHours()) + ":" + pad(d.getMinutes())
      } catch {
        return ""
      }
    }

    function clampBallPos(pos) {
      if (!pos || !Number.isFinite(pos.x) || !Number.isFinite(pos.y)) return null
      if (typeof window === "undefined") return pos
      const size = 44
      return {
        x: Math.max(12, Math.min(Math.max(12, window.innerWidth - size - 12), pos.x)),
        y: Math.max(12, Math.min(Math.max(12, window.innerHeight - size - 12), pos.y)),
      }
    }

    function detectCurrentSidFromUrl() {
      try {
        const href = String((typeof window !== "undefined" && window.location && window.location.href) || "")
        const m = href.match(/session-[0-9a-f-]{8,}/i)
        return m ? m[0] : ""
      } catch { return "" }
    }

    function detectCurrentTitleFromPage() {
      try {
        if (typeof document === "undefined") return ""
        // 优先从页面侧边栏激活项或顶部标题栏读取当前会话名，再兜底 document.title
        const active = document.querySelector("[aria-current='page'], [data-active='true'], [aria-selected='true']")
        if (active && active.textContent) {
          const line = String(active.textContent).split("\n").map((s) => s.trim()).filter(Boolean)[0] || ""
          if (line && line.length <= 60) return line
        }
        return String(document.title || "").replace(/\s*[-–—|·]\s*DeepSeek.*$/i, "").trim()
      } catch { return "" }
    }

    function IconMemoOrb() {
      return h("svg", { width: 20, height: 20, viewBox: "0 0 20 20", fill: "none", style: { flexShrink: 0 } },
        h("rect", { x: 3.5, y: 2.8, width: 13, height: 14.4, rx: 2.8, stroke: "currentColor", strokeWidth: 1.5 }),
        h("path", { d: "M6.8 6.8H13.2M6.8 10H13.2M6.8 13.2H10.6", stroke: "currentColor", strokeWidth: 1.4, strokeLinecap: "round" }),
      )
    }

    function ensureMemoAnimCss() {
      if (typeof document === "undefined" || !document.head) return
      if (document.getElementById("dsh-memo-anim-css")) return
      const el = document.createElement("style")
      el.id = "dsh-memo-anim-css"
      el.textContent = [
        "@keyframes dshMemoPopIn { 0% { opacity: 0; transform: scale(0.74) translateY(8px); } 100% { opacity: 1; transform: scale(1) translateY(0); } }",
        "@keyframes dshMemoContentFade { 0% { opacity: 0; transform: translateY(4px); } 100% { opacity: 1; transform: translateY(0); } }",
        "@keyframes dshMemoPageFlip { 0% { opacity: 0; transform: translateX(10px); } 100% { opacity: 1; transform: translateX(0); } }",
        "@media (prefers-reduced-motion: reduce) { .dsh-memo-pop, .dsh-memo-content, .dsh-memo-page { animation: none !important; transition: none !important; } }",
      ].join("\n")
      document.head.appendChild(el)
    }

    function stripBrackets(s) {
      return String(s || "").replace(/^《|》$/g, "").trim()
    }

    // ── 极简内联 SVG 图标 ─────────────────────────────────────────────
    function IconCheck() {
      return h("svg", { width: 16, height: 16, viewBox: "0 0 16 16", fill: "none", style: { flexShrink: 0 } },
        h("circle", { cx: 8, cy: 8, r: 7, fill: "color-mix(in oklab, var(--dsw-alias-brand-primary, #6382f6) 18%, transparent)", stroke: "var(--dsw-alias-brand-primary, #6382f6)", strokeWidth: 1.2 }),
        h("path", { d: "M5 8.2L7.1 10.3L11.2 5.8", stroke: "var(--dsw-alias-brand-primary, #6382f6)", strokeWidth: 1.5, strokeLinecap: "round", strokeLinejoin: "round" }),
      )
    }

    function IconWarn() {
      return h("svg", { width: 16, height: 16, viewBox: "0 0 16 16", fill: "none", style: { flexShrink: 0 } },
        h("path", { d: "M8 2.2L14.2 13.2H1.8L8 2.2Z", fill: "color-mix(in oklab, var(--dsw-alias-state-error-primary, #e57353) 18%, transparent)", stroke: "var(--dsw-alias-state-error-primary, #e57353)", strokeWidth: 1.2, strokeLinejoin: "round" }),
        h("path", { d: "M8 6.2V9.5M8 11.4V11.6", stroke: "var(--dsw-alias-state-error-primary, #e57353)", strokeWidth: 1.5, strokeLinecap: "round" }),
      )
    }

    function IconPulse() {
      return h("svg", { width: 16, height: 16, viewBox: "0 0 16 16", fill: "none", style: { flexShrink: 0 } },
        h("circle", { cx: 8, cy: 8, r: 6.5, stroke: "var(--dsw-alias-brand-primary, #6382f6)", strokeOpacity: 0.35, strokeWidth: 1.5 }),
        h("circle", { cx: 8, cy: 8, r: 3.2, fill: "var(--dsw-alias-brand-primary, #6382f6)" }),
      )
    }

    function IconClose() {
      return h("svg", { width: 12, height: 12, viewBox: "0 0 12 12", fill: "none" },
        h("path", { d: "M3 3L9 9M9 3L3 9", stroke: "currentColor", strokeWidth: 1.4, strokeLinecap: "round" }),
      )
    }

    // ── 滑动开关组件（高对比，一眼分清开关状态） ──────────────────────
    function Switch({ checked, disabled, onChange, title }) {
      const trackStyle = {
        position: "relative",
        display: "inline-flex",
        alignItems: "center",
        width: 38,
        height: 21,
        borderRadius: 999,
        padding: 2,
        cursor: disabled ? "not-allowed" : "pointer",
        opacity: disabled ? 0.5 : 1,
        border: "1px solid " + (checked ? "var(--dsw-alias-brand-primary, #6382f6)" : "var(--dsw-alias-border-l2, rgba(255,255,255,0.2))"),
        background: checked
          ? "var(--dsw-alias-brand-primary, #6382f6)"
          : "var(--dsw-alias-bg-layer-2, rgba(255,255,255,0.08))",
        transition: "background 160ms ease, border-color 160ms ease",
        flexShrink: 0,
      }
      const thumbStyle = {
        width: 15,
        height: 15,
        borderRadius: "50%",
        background: "#ffffff",
        boxShadow: "0 1px 3px rgba(0,0,0,0.28)",
        transform: checked ? "translateX(17px)" : "translateX(0px)",
        transition: "transform 160ms ease",
      }
      return h("button", {
        type: "button",
        role: "switch",
        "aria-checked": Boolean(checked),
        disabled: Boolean(disabled),
        title: title || (checked ? "已开启" : "已关闭"),
        style: trackStyle,
        onClick: () => { if (!disabled && onChange) onChange(!checked) },
      }, h("span", { style: thumbStyle }))
    }

    // ── 设置页样式（完全使用 DSH 原生 --dsw-alias-* Design Tokens） ──
    const S = {
      page: { maxWidth: 720, color: "var(--dsw-alias-label-primary)", display: "flex", flexDirection: "column", gap: 16 },
      header: { display: "flex", alignItems: "flex-start", justifyContent: "space-between", gap: 12, flexWrap: "wrap" },
      title: { margin: 0, fontSize: 16, fontWeight: 600 },
      sub: { margin: "4px 0 0", fontSize: 12.5, lineHeight: "18px", color: "var(--dsw-alias-label-secondary)" },
      modePillWrap: {
        display: "inline-flex", padding: 3, borderRadius: 10,
        border: "1px solid var(--dsw-alias-border-l1)",
        background: "var(--dsw-alias-bg-layer-1)",
        gap: 2, flexShrink: 0,
      },
      modePill: (on) => ({
        cursor: "pointer", border: "none", borderRadius: 7, padding: "5px 12px",
        font: "inherit", fontSize: 12, fontWeight: on ? 600 : 400,
        color: on ? "var(--dsw-alias-label-primary)" : "var(--dsw-alias-label-secondary)",
        background: on ? "color-mix(in oklab, var(--dsw-alias-brand-primary) 18%, transparent)" : "transparent",
        transition: "background 140ms ease, color 140ms ease",
      }),
      card: {
        border: "1px solid var(--dsw-alias-border-l1)",
        borderRadius: 12,
        background: "var(--dsw-alias-bg-layer-1)",
        padding: "14px 16px",
      },
      cardHead: { display: "flex", alignItems: "center", justifyContent: "space-between", gap: 12 },
      cardTitle: { fontSize: 13.5, fontWeight: 600 },
      cardHint: { fontSize: 12, color: "var(--dsw-alias-label-secondary)", marginTop: 3, lineHeight: "17px" },
      cardBody: { marginTop: 12 },
      nbRow: {
        display: "flex", alignItems: "center", gap: 10, padding: "10px 0",
        borderTop: "1px solid var(--dsw-alias-border-l1)",
      },
      nbMain: { flex: "1 1 auto", minWidth: 0, display: "flex", flexDirection: "column", gap: 2 },
      nbNameRow: { display: "flex", alignItems: "center", gap: 6, minWidth: 0 },
      nbName: { overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap", fontSize: 13, fontWeight: 500 },
      nbSub: { fontSize: 11.5, color: "var(--dsw-alias-label-secondary)", display: "flex", alignItems: "center", gap: 8, flexWrap: "wrap" },
      badgeWarn: {
        fontSize: 11, padding: "1px 6px", borderRadius: 999,
        color: "var(--dsw-alias-state-error-primary, #e57353)",
        background: "color-mix(in oklab, var(--dsw-alias-state-error-primary, #e57353) 14%, transparent)",
      },
      nbCtrl: { display: "flex", alignItems: "center", gap: 8, flexShrink: 0 },
      autoLabel: (on) => ({
        fontSize: 11.5,
        color: on ? "var(--dsw-alias-label-primary)" : "var(--dsw-alias-label-secondary)",
        minWidth: 28, textAlign: "right",
      }),
      btn: (disabled) => ({
        cursor: disabled ? "not-allowed" : "pointer",
        opacity: disabled ? 0.5 : 1,
        padding: "4px 10px", borderRadius: 8,
        border: "1px solid var(--dsw-alias-border-l2)",
        background: "transparent", color: "var(--dsw-alias-label-primary)",
        font: "inherit", fontSize: 11.5, flexShrink: 0,
      }),
      btnDanger: {
        cursor: "pointer", padding: "4px 9px", borderRadius: 8,
        border: "1px solid var(--dsw-alias-state-error-primary)",
        background: "color-mix(in oklab, var(--dsw-alias-state-error-primary) 12%, transparent)",
        color: "var(--dsw-alias-state-error-primary)",
        font: "inherit", fontSize: 11.5, flexShrink: 0,
      },
      btnGhost: {
        cursor: "pointer", padding: "4px 8px", borderRadius: 8,
        border: "1px solid transparent",
        background: "transparent", color: "var(--dsw-alias-label-secondary)",
        font: "inherit", fontSize: 11.5, flexShrink: 0,
      },
      segGrid: { display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(200px, 1fr))", gap: 10 },
      segCard: (on) => ({
        cursor: "pointer", textAlign: "left", padding: "11px 13px", borderRadius: 10,
        border: "1px solid " + (on ? "var(--dsw-alias-brand-primary)" : "var(--dsw-alias-border-l1)"),
        background: on ? "color-mix(in oklab, var(--dsw-alias-brand-primary) 12%, transparent)" : "transparent",
        color: "inherit", font: "inherit",
        transition: "border-color 140ms ease, background 140ms ease",
      }),
      segTop: { display: "flex", alignItems: "center", justifyContent: "space-between", gap: 6 },
      segName: { fontSize: 13, fontWeight: 600 },
      segTag: (on) => ({
        fontSize: 11, padding: "1px 7px", borderRadius: 999,
        color: on ? "var(--dsw-alias-brand-primary)" : "var(--dsw-alias-label-secondary)",
        background: on ? "color-mix(in oklab, var(--dsw-alias-brand-primary) 16%, transparent)" : "var(--dsw-alias-bg-layer-2)",
      }),
      segDesc: { fontSize: 11.5, color: "var(--dsw-alias-label-secondary)", marginTop: 5, lineHeight: "17px" },
      sliderRow: { paddingTop: 12, paddingBottom: 4 },
      sliderHead: { display: "flex", justifyContent: "space-between", alignItems: "baseline", gap: 12 },
      sliderLabel: { fontSize: 12.5 },
      sliderVal: { fontSize: 12.5, fontWeight: 600, fontVariantNumeric: "tabular-nums" },
      sliderHint: { fontSize: 11.5, color: "var(--dsw-alias-label-secondary)", marginTop: 2 },
      range: { width: "100%", marginTop: 7, accentColor: "var(--dsw-alias-brand-primary)" },
      diagBanner: (isErr) => ({
        marginTop: 10, padding: "8px 10px", borderRadius: 8, fontSize: 12, lineHeight: "18px",
        color: isErr ? "var(--dsw-alias-state-error-primary)" : "var(--dsw-alias-label-secondary)",
        background: isErr
          ? "color-mix(in oklab, var(--dsw-alias-state-error-primary) 10%, transparent)"
          : "var(--dsw-alias-bg-layer-2)",
        border: "1px solid " + (isErr ? "color-mix(in oklab, var(--dsw-alias-state-error-primary) 30%, transparent)" : "var(--dsw-alias-border-l1)"),
      }),
      textarea: {
        width: "100%", boxSizing: "border-box", minHeight: 72, resize: "vertical",
        padding: "8px 10px", borderRadius: 8, font: "inherit", fontSize: 12.5, lineHeight: "18px",
        color: "var(--dsw-alias-label-primary)",
        background: "var(--dsw-alias-bg-layer-2)",
        border: "1px solid var(--dsw-alias-border-l2)",
        outline: "none",
      },
      citeItem: {
        marginTop: 10, padding: "10px 12px", borderRadius: 9,
        background: "var(--dsw-alias-bg-layer-2)",
        border: "1px solid var(--dsw-alias-border-l1)",
      },
      citePre: {
        margin: "8px 0 0", padding: "8px 10px", borderRadius: 7,
        background: "var(--dsw-alias-bg-layer-1)",
        borderLeft: "2.5px solid var(--dsw-alias-brand-primary)",
        fontSize: 12, lineHeight: "18px", whiteSpace: "pre-wrap", wordBreak: "break-word",
        color: "var(--dsw-alias-label-primary)", fontFamily: "inherit",
      },
      empty: { fontSize: 12.5, color: "var(--dsw-alias-label-secondary)", paddingTop: 4 },
      mono: { fontFamily: "ui-monospace, SFMono-Regular, Menlo, monospace" },
      foot: { display: "flex", alignItems: "center", justifyContent: "space-between", gap: 10, fontSize: 12, color: "var(--dsw-alias-label-secondary)" },
    }

    // ── 设置页主组件 ──────────────────────────────────────────────────
    function Panel() {
      const [mode, setMode] = useState(() => {
        try { return window.localStorage.getItem(MODE_STORAGE_KEY) === "advanced" ? "advanced" : "basic" } catch { return "basic" }
      })
      const [data, setData] = useState(null)
      const [params, setParams] = useState(null)
      const [books, setBooks] = useState([])
      const [hiddenBooks, setHiddenBooks] = useState([])
      const [showHidden, setShowHidden] = useState(false)
      const [armed, setArmed] = useState("")
      const [status, setStatus] = useState({ kind: "idle", text: "读取中…" })
      const [diagResult, setDiagResult] = useState(null)
      const [diagBusy, setDiagBusy] = useState(false)
      const [citeInput, setCiteInput] = useState("")
      const [citeBusy, setCiteBusy] = useState(false)
      const [citeResult, setCiteResult] = useState(null)

      const timer = useRef(null)
      const pending = useRef({})
      const mounted = useRef(true)

      const switchMode = useCallback((next) => {
        setMode(next)
        try { window.localStorage.setItem(MODE_STORAGE_KEY, next) } catch {}
      }, [])

      const load = useCallback(async () => {
        try {
          const r = await fetch(API, { credentials: "same-origin" })
          const j = await r.json()
          if (!mounted.current) return
          if (!j.ok) { setStatus({ kind: "error", text: j.error || "读不到参数" }); return }
          setData(j)
          setParams({ ...j.params })
          setBooks(Array.isArray(j.notebooks) ? j.notebooks : [])
          setHiddenBooks(Array.isArray(j.hiddenNotebooks) ? j.hiddenNotebooks : [])
          setStatus({ kind: "idle", text: "已同步" })
        } catch (e) {
          if (mounted.current) setStatus({ kind: "error", text: String((e && e.message) || e) })
        }
      }, [])

      const flush = useCallback(async () => {
        const patch = pending.current
        pending.current = {}
        if (!Object.keys(patch).length) return
        if (mounted.current) setStatus({ kind: "idle", text: "保存中…" })
        try {
          const r = await fetch(API, {
            method: "POST",
            credentials: "same-origin",
            headers: { "content-type": "application/json" },
            body: JSON.stringify({ patch }),
          })
          const j = await r.json()
          if (!mounted.current) return
          if (!j.ok) { setStatus({ kind: "error", text: j.error || "写入失败" }); return }
          setStatus({ kind: "idle", text: "已保存，立即生效" })
        } catch (e) {
          if (mounted.current) setStatus({ kind: "error", text: String((e && e.message) || e) })
        }
      }, [])

      useEffect(() => {
        mounted.current = true
        load()
        return () => {
          mounted.current = false
          if (timer.current) {
            clearTimeout(timer.current)
            timer.current = null
            flush()
          }
        }
      }, [load, flush])

      const change = useCallback((key, value) => {
        setParams((p) => ({ ...p, [key]: value }))
        pending.current[key] = value
        if (timer.current) clearTimeout(timer.current)
        timer.current = setTimeout(flush, 350)
      }, [flush])

      const applyAll = useCallback(async (values) => {
        setParams((prev) => ({ ...prev, ...values }))
        pending.current = {}
        if (timer.current) { clearTimeout(timer.current); timer.current = null }
        setStatus({ kind: "idle", text: "应用中…" })
        try {
          const r = await fetch(API, {
            method: "POST",
            credentials: "same-origin",
            headers: { "content-type": "application/json" },
            body: JSON.stringify({ patch: values }),
          })
          const j = await r.json()
          if (!mounted.current) return
          if (!j.ok) { setStatus({ kind: "error", text: j.error || "写入失败" }); return }
          setStatus({ kind: "idle", text: "已应用预设" })
        } catch (e) {
          if (mounted.current) setStatus({ kind: "error", text: String((e && e.message) || e) })
        }
      }, [])

      const actNotebook = useCallback(async (sid, body) => {
        setStatus({ kind: "idle", text: "更新中…" })
        try {
          const r = await fetch(API, {
            method: "POST",
            credentials: "same-origin",
            headers: { "content-type": "application/json" },
            body: JSON.stringify({ action: "notebook", sid, ...body }),
          })
          const j = await r.json()
          if (!mounted.current) return
          if (!j.ok) { setStatus({ kind: "error", text: j.error || "操作失败" }); return }
          if (Array.isArray(j.notebooks)) setBooks(j.notebooks)
          if (Array.isArray(j.hiddenNotebooks)) setHiddenBooks(j.hiddenNotebooks)
          if (body.delete) setArmed("")
          setStatus({
            kind: "idle",
            text: body.delete ? "已隐藏（记忆文件保留在磁盘）" : body.restore ? "已恢复到列表" : "已更新",
          })
        } catch (e) {
          if (mounted.current) setStatus({ kind: "error", text: String((e && e.message) || e) })
        }
      }, [])

      const triggerRun = useCallback(async (sid, folder) => {
        setStatus({ kind: "idle", text: "正在启动《" + folder + "》整理…" })
        try {
          const r = await fetch(API, {
            method: "POST",
            credentials: "same-origin",
            headers: { "content-type": "application/json" },
            body: JSON.stringify({ action: "run", sid }),
          })
          const j = await r.json()
          if (!mounted.current) return
          if (!j.ok) { setStatus({ kind: "error", text: j.error || "启动失败" }); return }
          setStatus({ kind: "idle", text: "已开始整理《" + folder + "》，进度见右下角气泡" })
          load()
        } catch (e) {
          if (mounted.current) setStatus({ kind: "error", text: String((e && e.message) || e) })
        }
      }, [load])

      const runCiteLookup = useCallback(async () => {
        const text = citeInput.trim()
        if (!text) { setCiteResult({ ok: false, error: "先贴一段带 [引:对话名｜主题] 的模型答话" }); return }
        setCiteBusy(true)
        setCiteResult(null)
        try {
          const r = await fetch(API, {
            method: "POST",
            credentials: "same-origin",
            headers: { "content-type": "application/json" },
            body: JSON.stringify({ action: "cite", text }),
          })
          const j = await r.json()
          if (!mounted.current) return
          setCiteResult(j)
        } catch (e) {
          if (mounted.current) setCiteResult({ ok: false, error: "查询失败：" + String((e && e.message) || e) })
        } finally {
          if (mounted.current) setCiteBusy(false)
        }
      }, [citeInput])

      const runDiagAction = useCallback(async (action) => {
        setDiagBusy(true)
        setDiagResult(null)
        try {
          const r = await fetch(API, {
            method: "POST",
            credentials: "same-origin",
            headers: { "content-type": "application/json" },
            body: JSON.stringify({ action }),
          })
          const j = await r.json()
          if (!mounted.current) return
          if (action === "selftest") {
            if (j.ok) {
              setDiagResult({
                ok: true,
                text: "连通正常 · " + (j.route ? j.route.provider + "/" + j.route.model : "") + " · " + (j.ms || 0) + "ms",
              })
            } else {
              const errMsg = (j.error && j.error.message) || (j.finishError && j.finishError.message) || "请求失败"
              setDiagResult({ ok: false, text: "连通异常：" + errMsg })
            }
          } else {
            const n = Array.isArray(j.restored) ? j.restored.length : 0
            setDiagResult({
              ok: true,
              text: n > 0 ? "已补回 " + n + " 项缺失配置：" + j.restored.join(", ") : (j.note || "配置完整"),
            })
            if (n > 0) load()
          }
        } catch (e) {
          if (mounted.current) setDiagResult({ ok: false, text: "自检调用失败：" + String((e && e.message) || e) })
        } finally {
          if (mounted.current) setDiagBusy(false)
        }
      }, [load])

      if (!data || !params) {
        return h("div", { style: S.page },
          h("div", null,
            h("h2", { style: S.title }, "记忆"),
            h("p", { style: S.sub }, status.kind === "error" ? status.text : "读取中…"),
          ),
        )
      }

      const isAdvanced = mode === "advanced"
      const isRunning = Boolean(data.running)
      const algo = params.algorithm || "hybrid"
      const toolOn = (params.toolLog || "all") !== "off"
      const visibleSliders = RETRIEVAL_SLIDERS.filter((s) => {
        if (algo === "classic") return !s.onlyHybrid && !s.onlyTime
        if (algo === "recency") return Boolean(s.onlyTime) || (!s.onlyHybrid && !s.onlyTime)
        return true
      })

      return h("div", { style: S.page },
        // ── 页头 + 基础/高级双模式切换 ──
        h("div", { style: S.header },
          h("div", null,
            h("h2", { style: S.title }, "记忆"),
            h("p", { style: S.sub },
              "每场对话整理成一本长期记忆，存在工作区 ",
              h("span", { style: S.mono }, "memory/"),
              " 下。",
            ),
          ),
          h("div", { style: { display: "flex", alignItems: "center", gap: 8, flexWrap: "wrap" } },
            h("button", {
              type: "button",
              style: S.btn(false),
              title: "在新标签页打开阶段总览与整理记录栈",
              onClick: () => window.open("/api/dsh/memo?view=board", "_blank", "noopener"),
            }, "阶段总览 ↗"),
            h("div", { style: S.modePillWrap },
              h("button", { type: "button", style: S.modePill(!isAdvanced), onClick: () => switchMode("basic") }, "基础模式"),
              h("button", { type: "button", style: S.modePill(isAdvanced), onClick: () => switchMode("advanced") }, "高级模式"),
            ),
          ),
        ),

        // ── 无工作区提示条 ──
        data.hasWorkspace === false
          ? h("div", {
              style: {
                padding: "11px 14px",
                borderRadius: 10,
                border: "1px solid rgba(245, 158, 11, 0.45)",
                background: "rgba(245, 158, 11, 0.12)",
                color: "var(--dsw-alias-label-primary)",
                fontSize: 12.5,
                lineHeight: 1.55,
              },
            }, "未检测到工作区：请先在 DSH 左侧添加一个工作文件夹并将对话绑定到工作区，记忆文件会存放在工作区内的 memory/ 目录中。")
          : null,

        // ── 卡片 1：对话管理（基础 + 高级共用） ──
        h("div", { style: S.card },
          h("div", { style: S.cardHead },
            h("div", null,
              h("div", { style: S.cardTitle }, "对话记忆本"),
              h("div", { style: S.cardHint }, "开启「自动」后每天 03:00 自动续写该对话；也可随时点「整理」手动触发"),
            ),
            isRunning
              ? h("span", { style: { fontSize: 11.5, color: "var(--dsw-alias-brand-primary)", flexShrink: 0 } },
                  "正在整理 " + (data.running.current || "…"))
              : null,
          ),
          h("div", { style: S.cardBody },
            books.length === 0
              ? h("div", { style: S.empty }, "还没有记忆本。在任意对话里打 /memo 就会生成第一本。")
              : books.map((b) => h("div", { key: b.sid, style: S.nbRow },
                  h("div", { style: S.nbMain },
                    h("div", { style: S.nbNameRow },
                      h("span", { style: S.nbName, title: b.folder }, b.folder),
                      b.failedCount > 0 ? h("span", { style: S.badgeWarn }, b.failedCount + " 段待补") : null,
                    ),
                    h("div", { style: S.nbSub },
                      h("span", null, b.count == null ? "? 条" : b.count + " 条"),
                      b.updatedAt ? h("span", null, "更新于 " + formatShortTime(b.updatedAt)) : null,
                    ),
                  ),
                  h("div", { style: S.nbCtrl },
                    h("button", {
                      type: "button",
                      disabled: isRunning,
                      style: S.btn(isRunning),
                      onClick: () => triggerRun(b.sid, b.folder),
                    }, "整理"),
                    h("span", { style: S.autoLabel(b.auto) }, b.auto ? "自动" : "手动"),
                    h(Switch, {
                      checked: b.auto,
                      title: b.auto ? "点击关闭自动整理" : "点击开启每日自动整理",
                      onChange: (next) => actNotebook(b.sid, { auto: next }),
                    }),
                    armed === b.sid
                      ? h(react.Fragment, null,
                          h("button", {
                            type: "button",
                            style: S.btnDanger,
                            onClick: () => actNotebook(b.sid, { delete: true }),
                          }, "确认隐藏"),
                          h("button", {
                            type: "button",
                            style: S.btnGhost,
                            onClick: () => setArmed(""),
                          }, "取消"),
                        )
                      : h("button", {
                          type: "button",
                          style: S.btnGhost,
                          onClick: () => setArmed(b.sid),
                        }, "隐藏"),
                  ),
                )),
            hiddenBooks.length > 0
              ? h("div", { style: { marginTop: 10, paddingTop: 10, borderTop: "1px solid var(--dsw-alias-border-l1)" } },
                  h("button", {
                    type: "button",
                    style: { ...S.btnGhost, padding: "2px 0", fontSize: 12 },
                    onClick: () => setShowHidden((v) => !v),
                  }, (showHidden ? "▾ " : "▸ ") + "已隐藏的对话（" + hiddenBooks.length + "）"),
                  showHidden
                    ? h("div", { style: { marginTop: 6 } },
                        hiddenBooks.map((hb) => h("div", { key: hb.sid, style: { ...S.nbRow, padding: "7px 0" } },
                          h("div", { style: S.nbMain },
                            h("span", { style: { ...S.nbName, color: "var(--dsw-alias-label-secondary)" } }, hb.folder),
                            h("span", { style: S.nbSub }, hb.count == null ? "? 条" : hb.count + " 条"),
                          ),
                          h("button", {
                            type: "button",
                            style: S.btn(false),
                            onClick: () => actNotebook(hb.sid, { restore: true }),
                          }, "恢复"),
                        )),
                      )
                    : null,
                )
              : null,
          ),
        ),

        // ── 卡片 2：整理预设（基础模式核心；高级模式顶部快捷预设） ──
        h("div", { style: S.card },
          h("div", { style: S.cardHead },
            h("div", null,
              h("div", { style: S.cardTitle }, "整理模式预设"),
              h("div", { style: S.cardHint },
                isAdvanced
                  ? "可一键套用调好的预设，或在下方继续微调单项参数"
                  : "使用已验证的最佳检索参数；如需手动微调各项算法参数，可切到右上角「高级模式」"),
            ),
            isAdvanced
              ? h("button", {
                  type: "button",
                  style: S.btn(false),
                  onClick: () => applyAll(PRESETS[0].values),
                }, "恢复默认")
              : null,
          ),
          h("div", { style: { ...S.cardBody, ...S.segGrid } },
            PRESETS.map((ps) => {
              const on = PRESET_KEYS.every((k) => params[k] === ps.values[k])
              return h("button", {
                key: ps.id,
                type: "button",
                style: S.segCard(on),
                onClick: () => applyAll(ps.values),
              },
                h("div", { style: S.segTop },
                  h("span", { style: S.segName }, ps.label),
                  h("span", { style: S.segTag(on) }, on ? "当前使用" : ps.tag),
                ),
                h("div", { style: S.segDesc }, ps.desc),
              )
            }),
          ),
        ),

        // ── 卡片 2.5：整理模型（自动对齐推荐 Flash + 下拉框列出用户在 DSH 配过的所有模型） ──
        (() => {
          const cfgProvider = String(params.provider || "").trim()
          const cfgModel = String(params.model || "").trim()
          const isAuto = !cfgProvider || !cfgModel
          const curKey = isAuto ? "" : (cfgProvider + "::" + cfgModel)
          const autoM = data.autoModel || data.effectiveModel || { provider: "deepseek-official", model: "deepseek-flash" }
          const rawHost = Array.isArray(data.hostModels) ? data.hostModels : []
          const options = []
          const seen = new Set()
          for (const hm of rawHost) {
            const k = hm.provider + "::" + hm.model
            if (seen.has(k)) continue
            seen.add(k)
            options.push(hm)
          }
          if (!isAuto && !seen.has(curKey)) {
            options.unshift({ provider: cfgProvider, model: cfgModel, isFlash: /flash|mini|haiku|lite|fast/i.test(cfgModel) })
          }

          return h("div", { style: S.card },
            h("div", { style: S.cardHead },
              h("div", null,
                h("div", { style: S.cardTitle }, "整理模型"),
                h("div", { style: S.cardHint }, "默认自动从你已配模型中对齐最优 Flash 模型；也可手动指定其他已配置模型"),
              ),
              h("button", {
                type: "button",
                disabled: diagBusy,
                style: S.btn(diagBusy),
                onClick: () => runDiagAction("selftest"),
              }, diagBusy ? "测试中…" : "测试连通性"),
            ),
            h("div", { style: { ...S.cardBody, display: "flex", alignItems: "center", gap: 10, flexWrap: "wrap" } },
              h("span", { style: { fontSize: 12.5, color: "var(--dsw-alias-label-secondary)", flexShrink: 0 } }, "当前整理模型"),
              h("select", {
                value: curKey,
                style: {
                  flex: 1,
                  minWidth: 220,
                  padding: "7px 10px",
                  borderRadius: 8,
                  border: "1px solid var(--dsw-alias-border-l2)",
                  background: "var(--dsw-alias-bg-layer-1)",
                  color: "var(--dsw-alias-label-primary)",
                  fontSize: 13,
                  outline: "none",
                  cursor: "pointer",
                },
                onChange: (e) => {
                  const val = String(e.target.value || "")
                  if (!val) {
                    applyAll({ provider: "", model: "" })
                    return
                  }
                  const sep = val.indexOf("::")
                  if (sep <= 0) return
                  const p = val.slice(0, sep)
                  const m = val.slice(sep + 2)
                  applyAll({ provider: p, model: m })
                },
              },
                h("option", { key: "__auto__", value: "" },
                  "自动对齐 Flash（当前：" + autoM.model + " · " + autoM.provider + "）"),
                options.map((opt) => h("option", {
                  key: opt.provider + "::" + opt.model,
                  value: opt.provider + "::" + opt.model,
                }, opt.model + "（" + opt.provider + "）" + (opt.isFlash ? " · 推荐 Flash" : ""))),
              ),
            ),
            !isAdvanced && diagResult
              ? h("div", {
                  style: {
                    marginTop: 8,
                    fontSize: 12,
                    color: diagResult.ok ? "var(--dsw-alias-state-success-primary, #4ade80)" : "var(--dsw-alias-state-error-primary, #e57353)",
                  },
                }, diagResult.ok ? ("连通正常（" + (diagResult.ms || 0) + "ms）") : ("连通失败：" + (diagResult.error && diagResult.error.message ? diagResult.error.message : "请换一个可用模型")))
              : null,
          )
        })(),

        // ── 卡片 3：工具调用流水（独立平级卡片，基础模式仅留开关） ──
        h("div", { style: S.card },
          h("div", { style: S.cardHead },
            h("div", null,
              h("div", { style: S.cardTitle }, "工具调用流水"),
              h("div", { style: S.cardHint }, "将每次工具调用旁录到每本的 工具.md（0 模型开销，不混入记忆正文）"),
            ),
            h("div", { style: { display: "flex", alignItems: "center", gap: 8 } },
              h("span", { style: S.autoLabel(toolOn) }, toolOn ? "记录" : "关闭"),
              h(Switch, {
                checked: toolOn,
                title: toolOn ? "关闭工具流水记录" : "开启工具流水记录",
                onChange: (next) => change("toolLog", next ? "all" : "off"),
              }),
            ),
          ),
          isAdvanced && toolOn
            ? h("div", { style: { marginTop: 8, paddingTop: 6, borderTop: "1px solid var(--dsw-alias-border-l1)" } },
                TOOL_SLIDERS.map((s) => h("div", { key: s.key, style: S.sliderRow },
                  h("div", { style: S.sliderHead },
                    h("span", { style: S.sliderLabel }, s.label),
                    h("span", { style: S.sliderVal }, String(params[s.key] ?? 0) + (s.unit ? " " + s.unit : "")),
                  ),
                  h("input", {
                    type: "range", style: S.range,
                    min: s.min, max: s.max, step: s.step,
                    value: Number(params[s.key]) || 0,
                    onChange: (e) => change(s.key, Number(e.target.value)),
                  }),
                  h("div", { style: S.sliderHint }, s.hint),
                )),
              )
            : null,
        ),

        // ── 卡片 4：引用定位（基础 + 高级共用，纯本地 0 模型） ──
        h("div", { style: S.card },
          h("div", { style: S.cardTitle }, "引用定位"),
          h("div", { style: S.cardHint }, "把 AI 答旧事时带 [引:对话名｜主题] 的段落贴进来，一键展开当时那段原对话（纯本地、0 模型）"),
          h("div", { style: S.cardBody },
            h("textarea", {
              style: S.textarea,
              placeholder: "把带 [引:对话名｜主题] 的那段话贴进来…",
              value: citeInput,
              onChange: (e) => setCiteInput(e.target.value),
            }),
            h("div", { style: { display: "flex", alignItems: "center", gap: 8, marginTop: 8 } },
              h("button", {
                type: "button",
                disabled: citeBusy,
                style: S.btn(citeBusy),
                onClick: runCiteLookup,
              }, citeBusy ? "定位中…" : "定位引用"),
              citeInput || citeResult
                ? h("button", {
                    type: "button",
                    style: S.btnGhost,
                    onClick: () => { setCiteInput(""); setCiteResult(null) },
                  }, "清空")
                : null,
            ),
            citeResult && !citeResult.ok
              ? h("div", { style: S.diagBanner(true) }, citeResult.error || "定位失败")
              : null,
            citeResult && citeResult.ok && Array.isArray(citeResult.cites)
              ? citeResult.cites.map((c, idx) => h("div", { key: idx, style: S.citeItem },
                  h("div", { style: { display: "flex", alignItems: "center", justifyContent: "space-between", gap: 8, flexWrap: "wrap" } },
                    h("span", { style: { fontSize: 12.5, fontWeight: 600 } },
                      "《" + c.dialog + "》" + (c.topicUsed || c.topic ? " · " + (c.topicUsed || c.topic) : "")),
                    c.time ? h("span", { style: { fontSize: 11.5, color: "var(--dsw-alias-label-secondary)" } }, c.time) : null,
                  ),
                  h("div", { style: { fontSize: 11.5, color: c.found ? "var(--dsw-alias-label-secondary)" : "var(--dsw-alias-state-error-primary)", marginTop: 3 } }, c.note),
                  c.original ? h("pre", { style: S.citePre }, c.original) : null,
                ))
              : null,
          ),
        ),

        // ── 高级模式专属区块 ──
        isAdvanced ? h(react.Fragment, null,
          // 高级 1：检索策略 + 细粒度算法滑杆
          h("div", { style: S.card },
            h("div", { style: S.cardTitle }, "检索策略与算法参数"),
            h("div", { style: S.cardHint }, "仅高级调试用：日常建议保持「混合检索」，其余两项为离线对照算法"),
            h("div", { style: { ...S.cardBody, ...S.segGrid } },
              ALGOS.map((a) => h("button", {
                key: a.id,
                type: "button",
                style: S.segCard(algo === a.id),
                onClick: () => change("algorithm", a.id),
              },
                h("div", { style: S.segName }, a.label),
                h("div", { style: S.segDesc }, a.hint),
              )),
            ),
            h("div", { style: { marginTop: 8 } },
              visibleSliders.map((s) => h("div", { key: s.key, style: S.sliderRow },
                h("div", { style: S.sliderHead },
                  h("span", { style: S.sliderLabel }, s.label),
                  h("span", { style: S.sliderVal }, String(params[s.key] ?? 0) + (s.unit ? " " + s.unit : "")),
                ),
                h("input", {
                  type: "range", style: S.range,
                  min: s.min, max: s.max, step: s.step,
                  value: Number(params[s.key]) || 0,
                  onChange: (e) => change(s.key, Number(e.target.value)),
                }),
                h("div", { style: S.sliderHint }, s.hint),
              )),
            ),
          ),

          // 高级 2：跨对话归纳
          h("div", { style: S.card },
            h("div", { style: S.cardTitle }, "跨对话归纳"),
            h("div", { style: S.cardHint }, "全部设为 0 时完全关闭跨本模型调用（纯本地、互不串味）"),
            h("div", { style: { marginTop: 4 } },
              DISTILL_SLIDERS.map((s) => h("div", { key: s.key, style: S.sliderRow },
                h("div", { style: S.sliderHead },
                  h("span", { style: S.sliderLabel }, s.label),
                  h("span", { style: S.sliderVal }, String(params[s.key] ?? 0) + (s.unit ? " " + s.unit : "")),
                ),
                h("input", {
                  type: "range", style: S.range,
                  min: s.min, max: s.max, step: s.step,
                  value: Number(params[s.key]) || 0,
                  onChange: (e) => change(s.key, Number(e.target.value)),
                }),
                h("div", { style: S.sliderHint }, s.hint),
              )),
            ),
          ),

          // 高级 2.5（0.3.4 移植自 0.3.0）：JEV 本地判官。
          // 判断类调用（归纳异名确认）先走本地 4-bit 9B 决策模型，0 云端 token；
          // 拿不准 / 服务没起自动回退大模型。服务怎么起见 jev-judge/jev_judge.py 头部注释。
          h("div", { style: S.card },
            h("div", { style: S.cardTitle }, "JEV 本地判官"),
            h("div", { style: S.cardHint },
              "判断类调用（归纳异名确认）的判定器。选「JEV 本地」后：敢判的 0 云端 token、"
              + "拿不准的（概率 < 门槛）回退大模型、服务没起整批回退大模型——没起时行为和「大模型」档完全一样，不会报错"),
            h("div", { style: { ...S.cardBody, ...S.segGrid } },
              JEV_MODES.map((m3) => h("button", {
                key: m3.id,
                type: "button",
                style: S.segCard((params.judgeMode || "llm") === m3.id),
                onClick: () => change("judgeMode", m3.id),
              },
                h("div", { style: S.segName }, m3.label),
                h("div", { style: S.segDesc }, m3.hint),
              )),
            ),
            h("div", { style: { ...S.mono, fontSize: 11.5, color: "var(--dsw-alias-label-secondary)", marginTop: 6 } },
              "服务地址：" + String(params.jevEndpoint || "http://127.0.0.1:8642")),
            h("div", { style: { marginTop: 8 } },
              JEV_SLIDERS.map((s4) => h("div", { key: s4.key, style: S.sliderRow },
                h("div", { style: S.sliderHead },
                  h("span", { style: S.sliderLabel }, s4.label),
                  h("span", { style: S.sliderVal }, String(params[s4.key] ?? s4.min) + (s4.unit ? " " + s4.unit : "")),
                ),
                h("input", {
                  type: "range", style: S.range,
                  min: s4.min, max: s4.max, step: s4.step,
                  value: Number(params[s4.key]) || s4.min,
                  onChange: (e) => change(s4.key, Number(e.target.value)),
                }),
                h("div", { style: S.sliderHint }, s4.hint),
              )),
            ),
          ),

          // 高级 3：模型与诊断 + 上次检索留痕
          h("div", { style: S.card },
            h("div", { style: S.cardHead },
              h("div", null,
                h("div", { style: S.cardTitle }, "运行诊断与留痕"),
                h("div", { style: S.cardHint },
                  "当前整理模型：",
                  h("span", { style: S.mono },
                    ((data.effectiveModel && data.effectiveModel.provider) || params.provider || "deepseek-official") +
                    " / " +
                    ((data.effectiveModel && data.effectiveModel.model) || params.model || "deepseek-flash")),
                  data.effectiveModel && data.effectiveModel.source && data.effectiveModel.source.startsWith("auto") ? "（自动对齐）" : "",
                ),
              ),
              h("div", { style: { display: "flex", gap: 8 } },
                h("button", { type: "button", disabled: diagBusy, style: S.btn(diagBusy), onClick: () => runDiagAction("selftest") }, "连通自测"),
                h("button", { type: "button", disabled: diagBusy, style: S.btn(diagBusy), onClick: () => runDiagAction("configcheck") }, "配置自检"),
              ),
            ),
            diagResult ? h("div", { style: S.diagBanner(!diagResult.ok) }, diagResult.text) : null,
            data.lastError ? h("div", { style: S.diagBanner(true) }, "最近报错：" + data.lastError) : null,
            data.lastRun
              ? h("div", { style: { marginTop: 12, paddingTop: 10, borderTop: "1px solid var(--dsw-alias-border-l1)", fontSize: 12, color: "var(--dsw-alias-label-secondary)", lineHeight: "19px" } },
                  h("div", null,
                    "上次整理：",
                    formatShortTime(data.lastRun.at),
                    data.lastRun.folder ? " · 《" + data.lastRun.folder + "》" : "",
                    " · 共 " + (data.lastRun.entries || 0) + " 条",
                    data.lastRun.io && data.lastRun.io.ms ? " · " + formatDuration(data.lastRun.io.ms) : "",
                  ),
                  data.lastRun.relational && data.lastRun.relational.topics && data.lastRun.relational.topics.length
                    ? h("div", { style: { marginTop: 4 } }, "带入主题：" + data.lastRun.relational.topics.join(" / "))
                    : null,
                  data.lastRun.relational && data.lastRun.relational.topScores && data.lastRun.relational.topScores.length
                    ? h("div", { style: { marginTop: 6 } },
                        data.lastRun.relational.topScores.slice(0, 5).map((t, i) =>
                          h("div", { key: i },
                            h("span", { style: S.mono }, Number(t.score).toFixed(2)),
                            "  ",
                            t.topic ? "[" + t.topic + "] " : "",
                            String(t.text || "").slice(0, 44),
                          ),
                        ),
                      )
                    : null,
                )
              : null,
          ),
        ) : null,

        // ── 页脚状态 ──
        h("div", { style: S.foot },
          h("span", { style: { color: status.kind === "error" ? "var(--dsw-alias-state-error-primary)" : "var(--dsw-alias-label-secondary)" } }, status.text),
          !isAdvanced && data.lastError
            ? h("span", { style: { color: "var(--dsw-alias-state-error-primary)", maxWidth: 420, overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" } }, data.lastError)
            : null,
        ),
      )
    }

    // ── 右下角常驻悬浮球 + 弹出气泡（整理一次 / 定位原话 / 进度与摘要） ──
    function MemoCard() {
      const [data, setData] = useState(null)
      const [phase, setPhase] = useState("idle")       // idle | running | done
      const [open, setOpen] = useState(false)          // 气泡是否展开（收起时仅显示右下角小球）
      const [view, setView] = useState("menu")         // menu | cite | running | done | auto-book
      const [snap, setSnap] = useState(null)
      const [autoBatch, setAutoBatch] = useState(null) // 最近一轮自动整理的多对话结果
      const [pageIdx, setPageIdx] = useState(0)        // 书页翻页当前页码
      const [nowTick, setNowTick] = useState(() => Date.now())

      // 整理一次状态
      const [runMsg, setRunMsg] = useState("")
      const [runBusy, setRunBusy] = useState(false)

      // 定位原话
      const [citeText, setCiteText] = useState("")
      const [citeBusy, setCiteBusy] = useState(false)
      const [citeRes, setCiteRes] = useState(null)

      const lastAt = useRef(null)
      const lastAutoAt = useRef(null)
      const booted = useRef(false)
      const startedAt = useRef(0)
      const startingRef = useRef(false)
      const dismissedRun = useRef(null)
      const lastRunKey = useRef(0)

      const [ballPos, setBallPos] = useState(() => {
        try {
          const raw = window.localStorage.getItem(BALL_POS_KEY)
          return clampBallPos(raw ? JSON.parse(raw) : null)
        } catch { return null }
      })
      const dragRef = useRef(null)
      const [dragging, setDragging] = useState(false)
      const [pressed, setPressed] = useState(false)

      useEffect(() => { ensureMemoAnimCss() }, [])

      // 轻量轮询（?lite=1 零磁盘扫描）：运行中 2 秒，空闲 15 秒，后台标签页暂停
      useEffect(() => {
        let stop = false
        let timerId = null

        const schedule = (ms) => {
          if (stop) return
          if (timerId) clearTimeout(timerId)
          timerId = setTimeout(tick, ms)
        }

        const tick = async () => {
          if (stop) return
          if (typeof document !== "undefined" && document.hidden) {
            schedule(15000)
            return
          }
          let nextDelay = 15000
          try {
            const r = await fetch(API_LITE, { credentials: "same-origin" })
            const j = await r.json()
            if (stop || !j || !j.ok) { schedule(nextDelay); return }
            setData(j)
            const at = j.lastRun && j.lastRun.at

            if (j.running) {
              booted.current = true
              const runStart = Number(j.running.startedAt) || startedAt.current || Date.now()
              startedAt.current = runStart
              lastRunKey.current = runStart
              setPhase("running")
              if (dismissedRun.current !== runStart) {
                setOpen(true)
                setView((cur) => cur === "cite" ? "cite" : "running")
              }
              nextDelay = 2000
              schedule(nextDelay)
              return
            }

            if (!booted.current) {
              booted.current = true
              lastAt.current = at
              if (j.lastAutoBatch && j.lastAutoBatch.at) {
                lastAutoAt.current = j.lastAutoBatch.at
                setAutoBatch(j.lastAutoBatch)
              }
              schedule(nextDelay)
              return
            }

            // 整轮自动整理结束：弹出书页翻页气泡展示全部对话结果，不再被最后一场冲掉
            if (j.lastAutoBatch && j.lastAutoBatch.at && j.lastAutoBatch.at !== lastAutoAt.current && Array.isArray(j.lastAutoBatch.items) && j.lastAutoBatch.items.length) {
              lastAutoAt.current = j.lastAutoBatch.at
              lastAt.current = at
              const key = lastRunKey.current || startedAt.current
              startedAt.current = 0
              setAutoBatch(j.lastAutoBatch)
              setPageIdx(0)
              setPhase("done")
              if (!key || dismissedRun.current !== key) {
                setOpen(true)
                setView((cur) => cur === "cite" ? "cite" : "auto-book")
              }
              schedule(nextDelay)
              return
            }

            const isFinishedReason = j.lastRun && ["ok", "partial", "aborted", "quota", "no-text", "tools-only"].includes(j.lastRun.reason)
            if (at && at !== lastAt.current && isFinishedReason) {
              lastAt.current = at
              const isAlert = ["quota", "aborted", "partial"].includes(j.lastRun.reason)
              const isManual = j.lastRun.trigger === "manual" || startedAt.current > 0
              if (isAlert || isManual) {
                const key = lastRunKey.current || startedAt.current
                startedAt.current = 0
                setSnap(j.lastRun)
                setPhase("done")
                if (!key || dismissedRun.current !== key) {
                  setOpen(true)
                  setView((cur) => cur === "cite" ? "cite" : "done")
                }
              }
            } else if (startedAt.current > 0 && !startingRef.current) {
              startedAt.current = 0
              setPhase("idle")
              setView((cur) => cur === "running" ? "menu" : cur)
            }
          } catch { /* 网络抖动忽略 */ }
          schedule(nextDelay)
        }

        const onVis = () => { if (!document.hidden) tick() }
        if (typeof document !== "undefined") document.addEventListener("visibilitychange", onVis)
        tick()
        return () => {
          stop = true
          if (timerId) clearTimeout(timerId)
          if (typeof document !== "undefined") document.removeEventListener("visibilitychange", onVis)
        }
      }, [])

      // 运行中本地 1 秒平滑刷新耗时
      useEffect(() => {
        if (!open || phase !== "running") return
        setNowTick(Date.now())
        const id = setInterval(() => setNowTick(Date.now()), 1000)
        return () => clearInterval(id)
      }, [open, phase])

      // 正常结束自动缩回小球；异常状态（quota / aborted / partial）常驻直到手动收起
      useEffect(() => {
        if (!open || view !== "done" || phase !== "done") return
        const reason = snap && snap.reason
        if (reason === "quota" || reason === "aborted" || reason === "partial") return
        const ms = (reason === "no-text" || reason === "tools-only") ? 18000 : 40000
        const t = setTimeout(() => setOpen(false), ms)
        return () => clearTimeout(t)
      }, [open, view, phase, snap])

      // 拖拽小球（区分点击 vs 拖拽）+ 窗口缩放自动夹回视口
      useEffect(() => {
        const onMove = (e) => {
          const d = dragRef.current
          if (!d) return
          if (!d.moved && Math.hypot(e.clientX - d.startX, e.clientY - d.startY) >= 5) {
            d.moved = true
            setPressed(false)
            setDragging(true)
          }
          if (d.moved) {
            setBallPos(clampBallPos({ x: e.clientX - d.dx, y: e.clientY - d.dy }))
          }
        }
        const onUp = () => {
          const d = dragRef.current
          if (!d) return
          dragRef.current = null
          setPressed(false)
          setDragging(false)
          if (d.moved) {
            setBallPos((cur) => {
              try { if (cur) window.localStorage.setItem(BALL_POS_KEY, JSON.stringify(cur)) } catch {}
              return cur
            })
          } else {
            // 点击小球：切换展开/收起
            setOpen((wasOpen) => {
              const next = !wasOpen
              if (next) {
                setRunMsg("")
                setView((cur) => (phase === "running" ? "running" : (cur === "cite" ? "cite" : "menu")))
              }
              return next
            })
          }
        }
        const onResize = () => {
          setBallPos((cur) => (cur ? clampBallPos(cur) : cur))
        }
        window.addEventListener("mousemove", onMove)
        window.addEventListener("mouseup", onUp)
        window.addEventListener("resize", onResize)
        return () => {
          window.removeEventListener("mousemove", onMove)
          window.removeEventListener("mouseup", onUp)
          window.removeEventListener("resize", onResize)
        }
      }, [phase])

      const triggerMemoOnce = useCallback(async () => {
        // 立刻切到运行中页面（显示「准备」阶段与计时），不再停在菜单按钮上干等
        startingRef.current = true
        dismissedRun.current = null
        startedAt.current = Date.now()
        lastRunKey.current = startedAt.current
        setRunBusy(true)
        setRunMsg("")
        setPhase("running")
        setView("running")
        try {
          const sid = detectCurrentSidFromUrl()
          const title = detectCurrentTitleFromPage()
          const r = await fetch(API, {
            method: "POST",
            credentials: "same-origin",
            headers: { "content-type": "application/json" },
            body: JSON.stringify({ action: "run", sid, title }),
          })
          const j = await r.json()
          if (!j.ok) {
            startedAt.current = 0
            setPhase("idle")
            setView("menu")
            setRunMsg(j.error || "启动整理失败")
          }
        } catch (e) {
          startedAt.current = 0
          setPhase("idle")
          setView("menu")
          setRunMsg("请求失败：" + String((e && e.message) || e))
        } finally {
          startingRef.current = false
          setRunBusy(false)
        }
      }, [])

      const triggerCiteSearch = useCallback(async () => {
        const text = citeText.trim()
        if (!text) { setCiteRes({ ok: false, error: "先贴一段带 [引:对话名｜主题] 的内容" }); return }
        setCiteBusy(true)
        setCiteRes(null)
        try {
          const r = await fetch(API, {
            method: "POST",
            credentials: "same-origin",
            headers: { "content-type": "application/json" },
            body: JSON.stringify({ action: "cite", text }),
          })
          setCiteRes(await r.json())
        } catch (e) {
          setCiteRes({ ok: false, error: "检索失败：" + String((e && e.message) || e) })
        } finally {
          setCiteBusy(false)
        }
      }, [citeText])

      const run = phase === "running" ? null : (snap || (data && data.lastRun) || null)
      const reason = (run && run.reason) || "ok"
      const isErrorEnd = phase !== "running" && Boolean(run) && ["quota", "aborted", "partial"].includes(reason)
      const isNoopEnd = phase !== "running" && Boolean(run) && ["no-text", "tools-only"].includes(reason)
      const params = (data && data.params) || {}
      const io = (run && run.io) || {}
      const summary = (run && run.summary) || {}

      const livePhase = runBusy ? "reading" : ((data && data.running && data.running.phase) || "reading")
      const isReadingPhase = livePhase === "reading"
      const phaseIdx = Math.max(0, PHASES.findIndex((p) => p.id === livePhase))
      const runningName = stripBrackets(data && data.running && data.running.current)
      const doneName = stripBrackets(run && run.folder)

      const elapsedMs = phase === "running"
        ? Math.max(0, nowTick - (Number(data && data.running && data.running.startedAt) || startedAt.current || nowTick))
        : ((run && run.wallMs) || io.ms || 0)

      const progressRaw = String((data && data.lastRun && data.lastRun.progress) || "")
      const progressMatch = progressRaw.match(/^(\d+)\/(\d+)$/)
      const progressText = progressMatch && Number(progressMatch[2]) > 1 ? ("进度 " + progressRaw) : ""

      let doneHeading = "记忆整理完成"
      if (reason === "quota") doneHeading = "余额不足，已自动终止"
      else if (reason === "aborted") doneHeading = "连续失败，已熔断中止"
      else if (reason === "partial") doneHeading = (doneName ? "《" + doneName + "》" : "") + "部分完成（有失败段）"
      else if (reason === "tools-only") doneHeading = (doneName ? "《" + doneName + "》" : "") + "已更新工具流水"
      else if (reason === "no-text") doneHeading = (doneName ? "《" + doneName + "》" : "") + "暂无新增记忆"
      else if (doneName) doneHeading = "《" + doneName + "》整理完成"

      const isAutoRunning = Boolean(data && data.running && data.running.trigger === "auto")
      const autoProgressTag = isAutoRunning && data.running.total > 1
        ? ("(" + Math.min(data.running.done + 1, data.running.total) + "/" + data.running.total + ")")
        : ""
      const runningPrefix = isAutoRunning ? ("自动整理" + autoProgressTag) : "正在整理"
      const runningHeading = runningName ? (runningPrefix + "《" + runningName + "》") : (runningPrefix + "记忆")

      const dim = { color: "var(--dsw-alias-label-secondary, rgba(185, 198, 222, 0.78))" }

      // 小球锚点位置（默认右下角，避开输入框发送键）
      const anchorStyle = {
        position: "fixed",
        zIndex: 9999,
        ...(ballPos ? { left: ballPos.x + "px", top: ballPos.y + "px" } : { right: "24px", bottom: "112px" }),
      }

      // 气泡相对小球智能定位（优先向上向左展开，不超出视口）
      const winW = typeof window !== "undefined" ? window.innerWidth : 1280
      const winH = typeof window !== "undefined" ? window.innerHeight : 800
      const openLeft = !ballPos || ballPos.x > winW / 2
      const openUp = !ballPos || ballPos.y > winH * 0.42

      const popoverStyle = {
        position: "absolute",
        ...(openUp ? { bottom: "54px" } : { top: "54px" }),
        ...(openLeft ? { right: 0 } : { left: 0 }),
        width: "min(340px, calc(100vw - 24px))",
        padding: "14px 16px",
        borderRadius: 14,
        background: "color-mix(in oklab, var(--dsw-alias-bg-layer-2, var(--dsw-alias-bg-layer-1, #182035)) 94%, transparent)",
        border: "1px solid " + (view === "done" && isErrorEnd
          ? "color-mix(in oklab, var(--dsw-alias-state-error-primary, #e57353) 45%, transparent)"
          : "var(--dsw-alias-border-l2, var(--dsw-alias-border-l1, rgba(140, 165, 210, 0.25)))"),
        boxShadow: "0 14px 36px rgba(0, 0, 0, 0.38)",
        backdropFilter: "blur(16px)",
        WebkitBackdropFilter: "blur(16px)",
        color: "var(--dsw-alias-label-primary, #e8ecf4)",
        font: "13px/1.55 -apple-system, 'Segoe UI', 'Microsoft YaHei', sans-serif",
        textAlign: "left",
        transformOrigin: (openUp ? "bottom " : "top ") + (openLeft ? "right" : "left"),
        animation: "dshMemoPopIn 190ms cubic-bezier(0.16, 1, 0.3, 1) both",
        willChange: "transform, opacity",
      }

      const ballStyle = {
        position: "relative",
        width: 44,
        height: 44,
        borderRadius: "50%",
        display: "flex",
        alignItems: "center",
        justifyContent: "center",
        cursor: dragging ? "grabbing" : "pointer",
        userSelect: "none",
        color: "var(--dsw-alias-label-primary, #e8ecf4)",
        background: pressed
          ? "color-mix(in oklab, var(--dsw-alias-bg-layer-2, #182035) 74%, #000000)"
          : "color-mix(in oklab, var(--dsw-alias-bg-layer-2, var(--dsw-alias-bg-layer-1, #182035)) 92%, transparent)",
        border: "1.5px solid " + (phase === "running"
          ? "var(--dsw-alias-brand-primary, #6382f6)"
          : (isErrorEnd
            ? "var(--dsw-alias-state-error-primary, #e57353)"
            : (open || pressed
              ? "color-mix(in oklab, var(--dsw-alias-brand-primary, #6382f6) 60%, var(--dsw-alias-border-l2, rgba(150, 175, 220, 0.35)))"
              : "var(--dsw-alias-border-l2, rgba(150, 175, 220, 0.35))"))),
        boxShadow: pressed
          ? "inset 0 2px 6px rgba(0, 0, 0, 0.45), 0 3px 10px rgba(0, 0, 0, 0.28)"
          : (phase === "running"
            ? "0 0 0 4px color-mix(in oklab, var(--dsw-alias-brand-primary, #6382f6) 24%, transparent), 0 8px 22px rgba(0,0,0,0.36)"
            : "0 8px 22px rgba(0, 0, 0, 0.32)"),
        transform: pressed ? "scale(0.88) translateY(1px)" : "scale(1) translateY(0)",
        backdropFilter: "blur(14px)",
        WebkitBackdropFilter: "blur(14px)",
        transition: "transform 130ms cubic-bezier(0.22, 1, 0.36, 1), background 130ms ease, box-shadow 150ms ease, border-color 150ms ease",
      }

      const primaryBtn = (disabled) => ({
        cursor: disabled ? "not-allowed" : "pointer",
        opacity: disabled ? 0.55 : 1,
        width: "100%",
        padding: "9px 12px",
        borderRadius: 10,
        border: "1px solid var(--dsw-alias-brand-primary, #6382f6)",
        background: "color-mix(in oklab, var(--dsw-alias-brand-primary, #6382f6) 22%, transparent)",
        color: "var(--dsw-alias-label-primary, #e8ecf4)",
        font: "inherit",
        fontSize: 13,
        fontWeight: 600,
        textAlign: "center",
      })

      const secondaryBtn = {
        cursor: "pointer",
        width: "100%",
        padding: "9px 12px",
        borderRadius: 10,
        border: "1px solid var(--dsw-alias-border-l2, rgba(255,255,255,0.18))",
        background: "color-mix(in oklab, var(--dsw-alias-bg-layer-1, rgba(255,255,255,0.04)) 80%, transparent)",
        color: "var(--dsw-alias-label-primary, #e8ecf4)",
        font: "inherit",
        fontSize: 13,
        fontWeight: 500,
        textAlign: "center",
      }

      const tinyLink = {
        cursor: "pointer",
        border: "none",
        background: "transparent",
        padding: "2px 4px",
        color: "var(--dsw-alias-label-secondary)",
        font: "inherit",
        fontSize: 11.5,
      }

      const selectStyle = {
        width: "100%",
        marginTop: 6,
        marginBottom: 8,
        padding: "6px 8px",
        borderRadius: 8,
        border: "1px solid var(--dsw-alias-border-l2, rgba(255,255,255,0.18))",
        background: "var(--dsw-alias-bg-layer-1, rgba(16,22,38,0.9))",
        color: "var(--dsw-alias-label-primary, #e8ecf4)",
        font: "inherit",
        fontSize: 12.5,
        outline: "none",
      }

      return h("div", { style: anchorStyle },
        // ── 弹出气泡（由小到大快速展开 + 内容稍后迅速渐变浮现） ──
        open ? h("div", { className: "dsh-memo-pop", style: popoverStyle },
          h("div", { key: view, className: "dsh-memo-content", style: { animation: "dshMemoContentFade 160ms ease-out 70ms both" } },
          // 气泡顶栏
          h("div", { style: { display: "flex", alignItems: "center", gap: 8 } },
            view === "cite"
              ? h("button", { type: "button", style: tinyLink, onClick: () => setView(phase === "running" ? "running" : "menu") }, "← 返回")
              : (view === "running" ? h(IconPulse) : (view === "done" ? (isErrorEnd ? h(IconWarn) : h(IconCheck)) : h(IconMemoOrb))),
            h("strong", {
              style: {
                flex: 1, minWidth: 0, overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap",
                fontSize: 13.5, fontWeight: 600,
                color: view === "done" && isErrorEnd ? "var(--dsw-alias-state-error-primary, #e57353)" : "inherit",
              },
            },
              view === "menu" ? "记忆助手"
                : view === "cite" ? "定位原话"
                  : view === "running" ? runningHeading
                    : view === "auto-book" ? ("自动整理完成（共 " + ((autoBatch && autoBatch.items && autoBatch.items.length) || 0) + " 本）")
                      : doneHeading),
            h("button", {
              type: "button",
              title: "收起成小球",
              style: {
                cursor: "pointer", border: "none", background: "transparent", padding: 4,
                color: "var(--dsw-alias-label-secondary)", display: "inline-flex", alignItems: "center",
              },
              onClick: () => {
                if (view === "running" || view === "done") {
                  dismissedRun.current = view === "running" ? (startedAt.current || lastRunKey.current) : "done"
                }
                setOpen(false)
              },
            }, h(IconClose)),
          ),

          // ── 视图 1：主菜单（整理一次 + 定位原话） ──
          view === "menu"
            ? h("div", { style: { marginTop: 12, display: "flex", flexDirection: "column", gap: 10 } },
                data && data.hasWorkspace === false
                  ? h("div", {
                      style: {
                        padding: "7px 9px",
                        borderRadius: 8,
                        border: "1px solid rgba(245, 158, 11, 0.4)",
                        background: "rgba(245, 158, 11, 0.12)",
                        fontSize: 11.5,
                        lineHeight: 1.45,
                        color: "var(--dsw-alias-label-primary)",
                      },
                    }, "未检测到工作区：请先在左侧添加一个工作文件夹。")
                  : null,
                h("div", null,
                  h("button", {
                    type: "button",
                    disabled: runBusy || phase === "running",
                    style: primaryBtn(runBusy || phase === "running"),
                    onClick: triggerMemoOnce,
                  }, runBusy ? "正在启动…" : "整理一次"),
                  runMsg ? h("div", { style: { marginTop: 6, fontSize: 11.5, color: "var(--dsw-alias-state-error-primary)" } }, runMsg) : null,
                ),
                h("button", {
                  type: "button",
                  style: secondaryBtn,
                  onClick: () => { setCiteRes(null); setView("cite") },
                }, "定位原话"),
                h("button", {
                  type: "button",
                  style: secondaryBtn,
                  onClick: () => window.open("/api/dsh/memo?view=board", "_blank", "noopener"),
                }, "阶段总览 ↗"),
                autoBatch && Array.isArray(autoBatch.items) && autoBatch.items.length > 0
                  ? h("div", { style: { display: "flex", justifyContent: "space-between", alignItems: "center", paddingTop: 6, borderTop: "1px solid var(--dsw-alias-border-l1)" } },
                      h("span", { style: { ...dim, fontSize: 11.5 } }, "最近自动整理：" + autoBatch.items.length + " 本"),
                      h("button", { type: "button", style: tinyLink, onClick: () => { setPageIdx(0); setView("auto-book") } }, "翻页查看 →"),
                    )
                  : (run
                    ? h("div", { style: { display: "flex", justifyContent: "space-between", alignItems: "center", paddingTop: 6, borderTop: "1px solid var(--dsw-alias-border-l1)" } },
                        h("span", { style: { ...dim, fontSize: 11.5 } }, "上次：" + (doneName || "记忆") + " · " + (run.entries || 0) + " 条"),
                        h("button", { type: "button", style: tinyLink, onClick: () => setView("done") }, "看详情 →"),
                      )
                    : null),
              )
            : null,

          // ── 视图 2：定位原话（粘贴带 [引:…] 段落 → 开始检索） ──
          view === "cite"
            ? h("div", { style: { marginTop: 10 } },
                h("textarea", {
                  style: { ...S.textarea, minHeight: 74, fontSize: 12 },
                  placeholder: "把带 [引:对话名｜主题] 的那段话贴进来…",
                  value: citeText,
                  onChange: (e) => setCiteText(e.target.value),
                }),
                h("div", { style: { display: "flex", gap: 8, marginTop: 8 } },
                  h("button", {
                    type: "button",
                    disabled: citeBusy,
                    style: { ...primaryBtn(citeBusy), padding: "7px 12px", fontSize: 12.5 },
                    onClick: triggerCiteSearch,
                  }, citeBusy ? "检索中…" : "开始检索"),
                  citeText || citeRes
                    ? h("button", {
                        type: "button",
                        style: { ...secondaryBtn, width: "auto", padding: "7px 12px", fontSize: 12.5 },
                        onClick: () => { setCiteText(""); setCiteRes(null) },
                      }, "清空")
                    : null,
                ),
                citeRes && !citeRes.ok
                  ? h("div", { style: { ...S.diagBanner(true), marginTop: 8, fontSize: 11.5 } }, citeRes.error || "没找到引用")
                  : null,
                citeRes && citeRes.ok && Array.isArray(citeRes.cites)
                  ? h("div", { style: { maxHeight: 240, overflowY: "auto", marginTop: 8 } },
                      citeRes.cites.map((c, idx) => h("div", { key: idx, style: { ...S.citeItem, marginTop: idx ? 8 : 0, padding: "8px 10px" } },
                        h("div", { style: { display: "flex", justifyContent: "space-between", gap: 6, fontSize: 12, fontWeight: 600 } },
                          h("span", null, "《" + c.dialog + "》" + (c.topicUsed || c.topic ? " · " + (c.topicUsed || c.topic) : "")),
                          c.time ? h("span", { style: { ...dim, fontWeight: 400, fontSize: 11 } }, c.time) : null,
                        ),
                        h("div", { style: { fontSize: 11, marginTop: 2, color: c.found ? "var(--dsw-alias-label-secondary)" : "var(--dsw-alias-state-error-primary)" } }, c.note),
                        c.original ? h("pre", { style: { ...S.citePre, fontSize: 11.5, marginTop: 6 } }, c.original) : null,
                      )),
                    )
                  : null,
              )
            : null,

          // ── 视图 3：运行中 5 步进度条（准备 → 记录 → 合并 → 并筐 → 拆筐）+ 实时计时 ──
          view === "running"
            ? h("div", { style: { marginTop: 10 } },
                h("div", { style: { display: "grid", gridTemplateColumns: "repeat(5, 1fr)", gap: 6 } },
                  PHASES.map((p, idx) => {
                    const doneStep = idx < phaseIdx
                    const activeStep = idx === phaseIdx
                    return h("div", { key: p.id, style: { display: "flex", flexDirection: "column", gap: 4 } },
                      h("div", {
                        style: {
                          height: 3, borderRadius: 99,
                          background: (doneStep || activeStep)
                            ? "var(--dsw-alias-brand-primary, #6382f6)"
                            : "var(--dsw-alias-border-l1, rgba(255,255,255,0.14))",
                          opacity: doneStep ? 0.55 : 1,
                        },
                      }),
                      h("span", {
                        style: {
                          fontSize: 11, textAlign: "center",
                          fontWeight: activeStep ? 600 : 400,
                          color: activeStep ? "var(--dsw-alias-label-primary)" : "var(--dsw-alias-label-secondary)",
                        },
                      }, p.label),
                    )
                  }),
                ),
                h("div", { style: { ...dim, marginTop: 9, fontSize: 12, display: "flex", justifyContent: "space-between", alignItems: "center" } },
                  h("span", null, runBusy ? "正在定位对话并准备整理…" : (isReadingPhase ? "正在读取对话日志…" : (progressText || ("当前阶段：" + (PHASES[phaseIdx] ? PHASES[phaseIdx].label : "整理中"))))),
                  h("span", { style: { fontVariantNumeric: "tabular-nums" } }, "已用 " + formatDuration(elapsedMs)),
                ),
                h("div", { style: { marginTop: 8, paddingTop: 7, borderTop: "1px solid var(--dsw-alias-border-l1)", display: "flex", justifyContent: "flex-end" } },
                  h("button", { type: "button", style: tinyLink, onClick: () => setView("cite") }, "定位原话 →"),
                ),
              )
            : null,

          // ── 视图 4：结束摘要 + 三列数据（no-text / tools-only 不再误显旧摘要） ──
          view === "done" && run
            ? h("div", { style: { marginTop: 10 } },
                !isNoopEnd && summary.what
                  ? h("div", {
                      style: {
                        padding: "8px 10px",
                        borderRadius: 8,
                        borderLeft: "2.5px solid var(--dsw-alias-brand-primary, #6382f6)",
                        background: "color-mix(in oklab, var(--dsw-alias-bg-layer-1, rgba(255,255,255,0.05)) 75%, transparent)",
                        fontSize: 12.5,
                        lineHeight: 1.55,
                      },
                    }, summary.what)
                  : null,
                isErrorEnd && (run.error || (data && data.lastError))
                  ? h("div", {
                      style: {
                        marginTop: summary.what ? 8 : 0,
                        fontSize: 12, lineHeight: 1.5,
                        color: "var(--dsw-alias-state-error-primary, #e57353)",
                      },
                    }, String(run.error || (data && data.lastError)))
                  : null,
                !isNoopEnd
                  ? h("div", {
                      style: {
                        marginTop: 10, paddingTop: 9,
                        borderTop: "1px solid var(--dsw-alias-border-l1, rgba(255,255,255,0.1))",
                        display: "grid", gridTemplateColumns: "repeat(3, 1fr)", gap: 8,
                      },
                    },
                      h("div", null,
                        h("div", { style: { ...dim, fontSize: 11 } }, "记忆条数"),
                        h("div", { style: { fontSize: 12.5, fontWeight: 600, fontVariantNumeric: "tabular-nums", marginTop: 1 } },
                          (run.added ? "+" + run.added + " → " : "") + (run.entries || 0)),
                      ),
                      h("div", null,
                        h("div", { style: { ...dim, fontSize: 11 } }, "耗时"),
                        h("div", { style: { fontSize: 12.5, fontWeight: 600, fontVariantNumeric: "tabular-nums", marginTop: 1 } },
                          formatDuration(elapsedMs)),
                      ),
                      h("div", null,
                        h("div", { style: { ...dim, fontSize: 11 } }, "本轮花费"),
                        h("div", { style: { fontSize: 12.5, fontWeight: 600, fontVariantNumeric: "tabular-nums", marginTop: 1 } },
                          formatMoney(io, params)),
                      ),
                    )
                  : h("div", { style: { ...dim, marginTop: 8, fontSize: 12 } },
                      reason === "tools-only" ? "本轮无新对话，已把工具调用记入 工具.md" : "本轮没有需要新记的对话内容"),
                h("div", { style: { marginTop: 8, paddingTop: 7, borderTop: "1px solid var(--dsw-alias-border-l1)", display: "flex", justifyContent: "space-between" } },
                  h("button", { type: "button", style: tinyLink, onClick: () => setView("menu") }, "← 菜单"),
                  h("button", { type: "button", style: tinyLink, onClick: () => setView("cite") }, "定位原话 →"),
                ),
              )
            : null,

          // ── 视图 5：书页翻页式自动整理总览（逐本翻阅，不互冲） ──
          view === "auto-book" && autoBatch && Array.isArray(autoBatch.items) && autoBatch.items.length > 0
            ? (() => {
                const items = autoBatch.items
                const idx = Math.max(0, Math.min(pageIdx, items.length - 1))
                const cur = items[idx]
                const curReason = cur.reason || "ok"
                const curErr = ["quota", "aborted", "partial"].includes(curReason)
                const curNoop = ["no-text", "tools-only"].includes(curReason)
                const curStatusLabel = curReason === "quota" ? "余额不足"
                  : curReason === "aborted" ? "已熔断"
                    : curReason === "partial" ? "部分失败"
                      : curReason === "tools-only" ? "仅更新工具"
                        : curReason === "no-text" ? "无新增"
                          : "完成"
                const totalAdded = items.reduce((a, x) => a + (x.added || 0), 0)
                const totalIn = items.reduce((a, x) => a + ((x.io && x.io.inTok) || 0), 0)
                const totalOut = items.reduce((a, x) => a + ((x.io && x.io.outTok) || 0), 0)
                const totalMoney = formatMoney({ inTok: totalIn, outTok: totalOut }, params)
                return h("div", { style: { marginTop: 10 } },
                  // 单页内容（翻页带轻微滑动淡入）
                  h("div", {
                    key: idx,
                    className: "dsh-memo-page",
                    style: {
                      padding: "10px 11px",
                      borderRadius: 10,
                      background: "color-mix(in oklab, var(--dsw-alias-bg-layer-1, rgba(255,255,255,0.05)) 80%, transparent)",
                      border: "1px solid " + (curErr
                        ? "color-mix(in oklab, var(--dsw-alias-state-error-primary, #e57353) 40%, transparent)"
                        : "var(--dsw-alias-border-l1, rgba(255,255,255,0.12))"),
                      animation: "dshMemoPageFlip 160ms cubic-bezier(0.16, 1, 0.3, 1) both",
                    },
                  },
                    h("div", { style: { display: "flex", alignItems: "center", justifyContent: "space-between", gap: 8 } },
                      h("span", { style: { fontSize: 13, fontWeight: 600, overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" } },
                        "《" + (stripBrackets(cur.folder) || "对话") + "》"),
                      h("span", {
                        style: {
                          fontSize: 11, padding: "1px 7px", borderRadius: 999, flexShrink: 0,
                          color: curErr ? "var(--dsw-alias-state-error-primary)" : "var(--dsw-alias-brand-primary)",
                          background: curErr
                            ? "color-mix(in oklab, var(--dsw-alias-state-error-primary) 14%, transparent)"
                            : "color-mix(in oklab, var(--dsw-alias-brand-primary) 16%, transparent)",
                        },
                      }, curStatusLabel),
                    ),
                    !curNoop && cur.summary && cur.summary.what
                      ? h("div", {
                          style: {
                            marginTop: 8, padding: "6px 9px", borderRadius: 7,
                            borderLeft: "2.5px solid var(--dsw-alias-brand-primary, #6382f6)",
                            background: "color-mix(in oklab, var(--dsw-alias-bg-layer-2, rgba(0,0,0,0.15)) 60%, transparent)",
                            fontSize: 12, lineHeight: 1.5,
                          },
                        }, cur.summary.what)
                      : null,
                    curErr && cur.error
                      ? h("div", { style: { marginTop: 6, fontSize: 11.5, color: "var(--dsw-alias-state-error-primary)", lineHeight: 1.45 } }, cur.error)
                      : null,
                    !curNoop
                      ? h("div", { style: { marginTop: 8, paddingTop: 7, borderTop: "1px solid var(--dsw-alias-border-l1)", display: "grid", gridTemplateColumns: "repeat(3, 1fr)", gap: 6 } },
                          h("div", null,
                            h("div", { style: { ...dim, fontSize: 10.5 } }, "条数"),
                            h("div", { style: { fontSize: 12, fontWeight: 600, fontVariantNumeric: "tabular-nums" } },
                              (cur.added ? "+" + cur.added + " → " : "") + (cur.entries || 0)),
                          ),
                          h("div", null,
                            h("div", { style: { ...dim, fontSize: 10.5 } }, "耗时"),
                            h("div", { style: { fontSize: 12, fontWeight: 600, fontVariantNumeric: "tabular-nums" } }, formatDuration(cur.wallMs)),
                          ),
                          h("div", null,
                            h("div", { style: { ...dim, fontSize: 10.5 } }, "花费"),
                            h("div", { style: { fontSize: 12, fontWeight: 600, fontVariantNumeric: "tabular-nums" } }, formatMoney(cur.io, params)),
                          ),
                        )
                      : h("div", { style: { ...dim, marginTop: 6, fontSize: 11.5 } },
                          curReason === "tools-only" ? "本轮无新对话，已更新工具流水" : "本轮无新增记忆"),
                  ),

                  // 书页翻页控制条（上一本 · 圆点与页码 · 下一本）
                  items.length > 1
                    ? h("div", { style: { marginTop: 9, display: "flex", alignItems: "center", justifyContent: "space-between", gap: 6 } },
                        h("button", {
                          type: "button",
                          disabled: idx <= 0,
                          style: { ...tinyLink, opacity: idx <= 0 ? 0.35 : 1, cursor: idx <= 0 ? "default" : "pointer" },
                          onClick: () => setPageIdx((p) => Math.max(0, p - 1)),
                        }, "‹ 上一本"),
                        h("div", { style: { display: "flex", alignItems: "center", gap: 6 } },
                          items.map((_, i) => h("span", {
                            key: i,
                            onClick: () => setPageIdx(i),
                            style: {
                              width: i === idx ? 14 : 6, height: 6, borderRadius: 99, cursor: "pointer",
                              background: i === idx ? "var(--dsw-alias-brand-primary, #6382f6)" : "var(--dsw-alias-border-l2, rgba(255,255,255,0.25))",
                              transition: "width 150ms ease, background 150ms ease",
                            },
                          })),
                          h("span", { style: { ...dim, fontSize: 11, fontVariantNumeric: "tabular-nums", marginLeft: 2 } }, (idx + 1) + "/" + items.length),
                        ),
                        h("button", {
                          type: "button",
                          disabled: idx >= items.length - 1,
                          style: { ...tinyLink, opacity: idx >= items.length - 1 ? 0.35 : 1, cursor: idx >= items.length - 1 ? "default" : "pointer" },
                          onClick: () => setPageIdx((p) => Math.min(items.length - 1, p + 1)),
                        }, "下一本 ›"),
                      )
                    : null,

                  // 底部总计 + 返回菜单
                  h("div", { style: { marginTop: 8, paddingTop: 7, borderTop: "1px solid var(--dsw-alias-border-l1)", display: "flex", justifyContent: "space-between", alignItems: "center" } },
                    h("button", { type: "button", style: tinyLink, onClick: () => setView("menu") }, "← 菜单"),
                    h("span", { style: { ...dim, fontSize: 11 } }, "合计 +" + totalAdded + " 条 · " + totalMoney),
                  ),
                )
              })()
            : null,
          ),
        ) : null,

        // ── 常驻悬浮小球（点一下展开气泡，按住可拖动） ──
        h("div", {
          role: "button",
          title: phase === "running" ? (runningHeading + "（点击查看进度，按住可拖动）") : "记忆助手（点击打开，按住可拖动）",
          style: ballStyle,
          onMouseDown: (e) => {
            if (e.button !== 0) return
            const rect = e.currentTarget.getBoundingClientRect ? e.currentTarget.getBoundingClientRect() : null
            dragRef.current = {
              startX: e.clientX,
              startY: e.clientY,
              dx: e.clientX - (rect ? rect.left : e.clientX),
              dy: e.clientY - (rect ? rect.top : e.clientY),
              moved: false,
            }
            setPressed(true)
            e.preventDefault()
          },
        },
          h(IconMemoOrb),
          (phase === "running" || (!open && isErrorEnd))
            ? h("span", {
                style: {
                  position: "absolute", top: 2, right: 2,
                  width: 9, height: 9, borderRadius: "50%",
                  background: phase === "running"
                    ? "var(--dsw-alias-brand-primary, #6382f6)"
                    : "var(--dsw-alias-state-error-primary, #e57353)",
                  border: "1.5px solid var(--dsw-alias-bg-layer-2, #182035)",
                },
              })
            : null,
        ),
      )
    }

    const inject = ["slots"]

    function apply(ctx) {
      try {
        ctx.slots.inject("shell.overlay", () => ctx.slots.register({
          name: "shell.overlay",
          id: "dsh-memo-progress",
          order: 80,
        }, MemoCard))
      } catch { /* 宿主没有 overlay 槽位时只保留设置页 */ }
      ctx.slots.inject("settings.section", () => ctx.slots.register({
        name: "settings.section",
        id: "dsh-memo",
        order: 60,
        label: "记忆",
      }, Panel))
    }

    exports.apply = apply
    exports.inject = inject
    return module.exports
  },
})
