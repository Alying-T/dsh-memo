dsh-memo
========

[简体中文](./README.md) | English

> A local long-term memory plugin for DeepSeek Harness (DSH): organizes each conversation into structured local Markdown notebooks, automatically maintaining indexes, topic views, and tool-call logs, with quote localization and a phase overview board.

Long conversations eventually outgrow their context window, and revisiting past decisions across multiple chats gets tedious. `dsh-memo` automatically distills each conversation in your workspace into clean local Markdown files under `memory/` — zero external databases, fully inspectable, editable, and traceable back to the original message.

I. Key Features
---------------

1. One Notebook per Conversation (Pure Local Markdown): Stores `记忆.md`, `主题视图.md`, and `工具.md` directly inside `<workspace>/memory/`. No external database required.
2. On-Demand & Daily Auto-Sync: Trigger manually via `/memo` or the floating button, or toggle daily scheduled incremental updates (skips automatically when there is no new chat).
3. Lightweight Prompt Injection: Injects only a compact ~250–400 token directory into the system prompt so the assistant proactively reads the relevant topic view when past topics come up.
4. Exact Quote Localization: Paste any assistant reply containing `[引:chat｜topic]` into the floating menu to jump straight back to the single original user/assistant message (100% local, 0 model cost).
5. Local Phase Overview Board: Built-in standalone web dashboard aggregating recent focus topics, key decisions, run history stack, and timelines across `1d / 7d / 30d` — computed purely locally with 0 LLM calls.
6. Auto-Aligned Flash Model: Automatically selects the best available Flash/lightweight model from the models you already configured in DSH (with a manual dropdown override), and disables reasoning during merge stages to keep latency and cost low.
7. Optional Local JEV Judge: Users with a local GPU can optionally offload merge-confirmation decisions to a local 9B model (disabled by default; see [jev-judge/README.md](./jev-judge/README.md)).

II. Preview
-----------

After installation, a draggable floating memory button appears at the bottom-right of DSH:

![Draggable floating memory button in DSH](./docs/preview-floating-ball.png)

Click it to run an incremental pass, locate original quotes, or open the Phase Overview Board:

![Floating memory menu](./docs/preview-menu.png)

Each run finishes with a concise summary card showing newly added entries, elapsed time, estimated cost, and a brief summary — working smoothly for both short and ultra-long conversations:

| Short Conversation Update | Ultra-Long Conversation Batch Update |
| --- | --- |
| ![Short run result](./docs/preview-result-short.png) | ![Long run result](./docs/preview-result-long.png) |

> Note: For ultra-long sessions (e.g. 100k+ events), decompressing and scanning the DSH session log introduces a fixed local read overhead, while the merge/cleanup stages run with reasoning disabled to avoid wasted time.

Manage notebooks, toggle per-conversation auto-sync, pick models, and test connectivity in Settings → 记忆 (an Advanced Mode is also available for fine-tuning parameters, though defaults are recommended):

| Settings (Notebooks & Presets) | Settings (Model, Tool Log & Quote Lookup) |
| --- | --- |
| ![Settings top](./docs/preview-settings-top.png) | ![Settings bottom](./docs/preview-settings-bottom.png) |

Open 阶段总览 ↗ for a pure-local dashboard summarizing key decisions, progress, and run history with zero LLM cost:

![Local Phase Overview Board](./docs/preview-board.png)

III. Installation
-----------------

`dsh-memo` requires no runtime `npm install` inside the plugin folder and automatically resolves its host dependency (`@deepseek-ai/schemastery`) from the running DSH instance (`npx @deepseek-ai/dsh@latest`, global npm/pnpm, or desktop builds).

(A) Option 1: Let DSH Install It for You (Recommended)

Send this repository URL (or your local extracted folder path) to DSH and ask it to install the plugin into your active profile following Option 2 below, then restart DSH.

(B) Option 2: Manual 3-Step Setup

1. Download: Clone this repository or extract the ZIP to a local folder (e.g. `D:/dsh-memo`).
2. Register in your DSH profile: Open `<DSH_HOME>/profiles/web/package.json` (replace `web` if using a desktop/custom profile; default `<DSH_HOME>` is `~/.dsh` on macOS/Linux or `C:\Users\<user>\.dsh` on Windows) and append the following entries without overwriting existing ones (use forward slashes `/` in paths):

```json
{
  "dependencies": {
    "@local/dsh-memo": "link:D:/dsh-memo"
  },
  "dsh": {
    "profile": {
      "bundles": [
        "@local/dsh-memo"
      ]
    }
  }
}
```

3. Link & Restart: Run `pnpm install` (or `npx pnpm install`) inside that profile directory, then restart DSH.

IV. How It Works
----------------

1. Local Files (`<workspace>/memory/`):
   1. `记忆.md`: Append-only chronological timeline of structured entries (`[time][type][topic][status?][出:seq] text`). Objective, concise engineering-style notes — great for coding, research, and project tracking (less suited for preserving emotional tone).
   2. `主题视图.md`: Topic-clustered view that groups scattered timeline entries, tracks revisions/superseded decisions, and serves as the primary read target for the assistant.
   3. `工具.md`: Zero-LLM local log of tool calls (edited paths, commands, errors), kept separate so it never pollutes narrative memory.
2. 5-Stage Pipeline per Run:
   1. Prepare (Local): Incrementally reads events after `lastSeq`, filters out `/memo` commands and self-report echoes, updates `工具.md`, and chunks new dialogue.
   2. Record (LLM, reasoning enabled): Extracts structured entries, anchors each entry to `[出:seq]`, and updates the conversation summary.
   3. Merge (Local retrieval + LLM, reasoning off): A lightweight local hybrid scoring algorithm selects only the most relevant historical topics/entries before asking the model to assign topics and flag superseded facts (details in [算法说明-检索.md](./算法说明-检索.md)).
   4. Bucket & Split (Local filter + LLM, reasoning off): Consolidates fragmented tiny topics and splits oversized topics when needed; skipped automatically if nothing qualifies.
   5. Atomic Save (Local): Atomically writes updated Markdown files, refreshes indexes, and appends to the run-history stack.

V. Daily Usage
--------------

| Command | Description |
| --- | --- |
| `/memo` | Incrementally organize the current conversation |
| `/memo on` / `/memo off` | Enable / disable daily auto-sync (`03:00` + boot catch-up) for this conversation |
| `/memo 查 <topic>` | Search all notebooks in the workspace for a topic (local, 0 LLM cost) |
| `/memo 归纳` | Build/update cross-conversation topic synthesis under `memory/归纳/` |

VI. Roadmap
-----------

1. Support More Agents: Currently focused on DeepSeek Harness (DSH), with plans to gradually adapt this local long-term memory workflow to more AI agent platforms.

VII. License
------------

Released under the [MIT License](./LICENSE).
