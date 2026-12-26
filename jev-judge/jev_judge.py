#!/usr/bin/env python
"""JEV 判官 runner —— 给 dsh-memo 提供本地 0-token 的「判断」服务。

背景（12-04）：
  用户要把 dsh-memo 里「大模型判断」换成 AutoTrust/JEV（HF 上的
  AutoTrust-Decider-Mini-9B，基座 Qwen3.5-9B + LoRA + 24 槽判定头）。
  JEV 是「typed decision」模型：一次 prefill、读 24 个 verbalizer 槽的
  logit + bias、按 kind 温度 softmax，出 noul/choice/score 三种校准概率。
  官方路径是 vLLM + LoRA；本机 8GB 显存放不下 vLLM 的 9B，所以这里用
  transformers + bitsandbytes(4-bit) + peft(LoRA) 等价实现：
  决策头数学完全照抄官方（head.safetensors 的 proj/bias + calibration.json 温度）。

部署（都在 D:\\models\\JEV\\ 下，由下载脚本备好）：
  Qwen3.5-9B\\            基座 4 分片 + config + tokenizer（~18GB）
  jev-adapter\\           adapter_model.safetensors + adapter_config.json + head.safetensors
  jev-meta\\              decision.json / calibration.json / decision_template.jinja ...

启动：
  python jev_judge.py            # 默认 127.0.0.1:8642
  显存不够 / 没装 bnb：自动退回 CPU fp16（34GB 内存放得下，慢但能跑）

接口（插件只依赖前两个；/stats 给排查/验证用）：
  GET  /health      → {"ok":true,"ready":true,"device":"cuda","model":"jev-9b"}
  GET  /stats       → {"ok":true,"n":累计判定次数,"last_ms":最近耗时,"ready":...}
  POST /decide      → {"kind":"noul|choice|score","state":"...","question":"...",
                       "options":["..."]}  （choice 2~16 个选项；noul 固定 false/true）
                     → {"ok":true,"kind":...,"probs":{"A":0.12,...},"pick":"A",
                        "margin":0.43,"ms":381,"device":"cuda"}
"""
import json
import math
import os
import re
import sys
import time
from pathlib import Path

import torch
from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel
import uvicorn

# ── 路径（可用环境变量覆盖）────────────────────────────────────────
JEV_ROOT = Path(os.environ.get("JEV_ROOT", "D:/models/JEV"))
BASE_DIR = JEV_ROOT / "Qwen3.5-9B"
ADAPTER_DIR = JEV_ROOT / "jev-adapter"
META_DIR = JEV_ROOT / "jev-meta"

HOST = os.environ.get("JEV_HOST", "127.0.0.1")
PORT = int(os.environ.get("JEV_PORT", "8642"))

app = FastAPI(title="jev-judge")
state = {
    "model": None,
    "head_w": None,
    "head_b": None,
    "device": "cpu",
    "ready": False,
    "error": "",
    "temps": {},
    "slots": {},
    "verbalizers": [],
    "load_ms": 0,
    "n": 0,            # 判定计数（e2e / 面板都能看：判断类调用确实走了本地）
    "last_ms": 0,      # 最近一次判定耗时
}


class DecideReq(BaseModel):
    kind: str
    state: str = ""
    question: str
    options: list[str] | None = None   # noul 固定 ["false","true"]；score 固定 0..5；choice 必给


def _load():
    """基座(4-bit) + LoRA + 判定头。任何一步失败都不崩进程，/health 报 error。"""
    t0 = time.time()
    try:
        import transformers
        from safetensors import safe_open
    except Exception as e:
        state["error"] = f"依赖缺失：{e}"
        return

    # 判定头（24 槽 proj + bias，~0.4MB）
    with safe_open(str(ADAPTER_DIR / "head.safetensors"), framework="pt") as f:
        state["head_w"] = f.get_tensor("proj.weight")
        state["head_b"] = f.get_tensor("proj.bias")
    cal = json.loads((META_DIR / "calibration.json").read_text())
    state["temps"] = cal["per_kind"]
    jcfg = json.loads((META_DIR / "judge_config.json").read_text())
    state["slots"] = jcfg["slots"]["ranges"]
    state["verbalizers"] = jcfg["slots"]["verbalizers"]

    # 基座：显存够就 4-bit GPU，否则 CPU fp16（34GB 内存放得下 9B）
    try:
        import bitsandbytes as bnb
        from transformers import BitsAndBytesConfig
        if torch.cuda.is_available():
            qcfg = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,   # 双重量化，省 ~1GB
                bnb_4bit_compute_dtype=torch.bfloat16,
            )
            dtype = None
            device_map = {"": 0}
            state["device"] = "cuda"
        else:
            qcfg, dtype, device_map = None, torch.float16, "cpu"
            state["device"] = "cpu"
        print(f"[jev] loading base {BASE_DIR} (4bit={qcfg is not None}) ...", flush=True)
        model = transformers.AutoModelForCausalLM.from_pretrained(
            str(BASE_DIR),
            quantization_config=qcfg,
            torch_dtype=dtype,
            device_map=device_map,
            low_cpu_mem_usage=True,
        )
    except Exception as e:
        print(f"[jev] quant load failed ({e}); CPU fp16 fallback", flush=True)
        model = transformers.AutoModelForCausalLM.from_pretrained(
            str(BASE_DIR), torch_dtype=torch.float16, device_map="cpu", low_cpu_mem_usage=True)
        state["device"] = "cpu"

    # LoRA（决策头是和骨干 LoRA 一起训练的；vllm 版把它折进了 lm_head，
    # 非 vllm 路径照官方用 peft 加载；merge_and_unload 后 model 不再带
    # .tokenizer 属性，所以 tokenizer 单独持有）
    tok = transformers.AutoTokenizer.from_pretrained(str(BASE_DIR))
    try:
        from peft import PeftModel
        m2 = PeftModel.from_pretrained(model, str(ADAPTER_DIR))
        model = m2.merge_and_unload() if hasattr(m2, "merge_and_unload") else m2
        print("[jev] LoRA merged", flush=True)
    except Exception as e:
        print(f"[jev] LoRA load failed: {e}", flush=True)

    model.eval()
    state["model"] = model
    state["tok"] = tok
    # 判定头跟基座同设备（4-bit 时 cuda:0，fp16 兜底时 cpu），否则 matmul 跨设备
    state["head_w"] = state["head_w"].to(model.device)
    state["head_b"] = state["head_b"].to(model.device)
    state["ready"] = True
    state["error"] = ""
    state["load_ms"] = int((time.time() - t0) * 1000)
    print(f"[jev] ready on {state['device']} in {state['load_ms']}ms", flush=True)


def _decide(req: DecideReq):
    if not state["ready"]:
        raise HTTPException(503, f"model not ready: {state['error'] or 'loading'}")
    kind = req.kind
    if kind == "noul":
        options = ["false", "true"]
    elif kind == "score":
        options = [str(i) for i in range(6)]
    else:
        options = [str(o) for o in (req.options or [])]
        if not (2 <= len(options) <= 16):
            raise HTTPException(400, f"choice options must be 2..16, got {len(options)}")

    t0 = time.time()
    model = state["model"]
    # bare-v1 模板（照抄 decision_template.jinja）：
    prompt = (
        f"[kind] {kind}\n"
        f"[state] {req.state if isinstance(req.state, str) else json.dumps(req.state, ensure_ascii=False)}\n"
        f"[question] {req.question}\n"
        f"[options]\n"
        + "\n".join(
            (f"{chr(65+i)}) {o}" if kind == "choice" else o) for i, o in enumerate(options)
        )
        + "\n[decision]:"
    )
    dev = state["device"]
    ids = state["tok"](prompt, return_tensors="pt", add_special_tokens=False).to(dev)
    with torch.no_grad():
        out = model(**ids, output_hidden_states=True)
    hidden = out.hidden_states[-1][0, -1, :]     # 最后层、最后一个 token 的隐向量
    # 官方数学：logits24 = hidden·Wᵀ；每槽再 + bias[kind 段]，÷ 该 kind 的温度
    logits24 = hidden.float() @ state["head_w"].t()
    s = state["slots"][kind][0]
    sel = (logits24[s : s + len(options)] + state["head_b"][s : s + len(options)]) / state["temps"][kind]
    sel = sel - sel.max()
    exp = torch.exp(sel)
    probs = (exp / exp.sum()).tolist()
    state["n"] += 1
    state["last_ms"] = int((time.time() - t0) * 1000)
    best = int(max(range(len(options)), key=lambda i: probs[i]))
    print(f'[jev] #{state["n"]} {kind} -> {options[best]} '
          f'({[f"{o}={p:.2f}" for o, p in zip(options, probs)]})', flush=True)
    pick = options[best] if kind == "choice" else (kind == "noul" and str(options[best]) or options[best])
    return {
        "ok": True,
        "kind": kind,
        "probs": {o: round(p, 4) for o, p in zip(options, probs)},
        "pick": pick,
        "margin": round(probs[best] - sorted(probs, reverse=True)[min(1, len(probs)-1)], 4),
        "ms": int((time.time() - t0) * 1000),
        "device": dev,
    }


@app.get("/health")
def health():
    return {
        "ok": True,
        "ready": state["ready"],
        "device": state["device"],
        "model": "jev-9b (Qwen3.5-9B + LoRA + 24-slot head)",
        "error": state["error"],
    }


@app.get("/stats")
def stats():
    return {"ok": True, "n": state["n"], "last_ms": state["last_ms"],
            "ready": state["ready"], "device": state["device"], "load_ms": state["load_ms"]}


@app.post("/decide")
def decide(req: DecideReq):
    try:
        return _decide(req)
    except HTTPException:
        raise
    except Exception as e:
        return JSONResponse(status_code=500, content={"ok": False, "error": str(e)[:200]})


if __name__ == "__main__":
    _load()          # 先加载（失败的进程也起 HTTP，/health 能报原因）
    uvicorn.run(app, host=HOST, port=PORT, log_level="warning")
