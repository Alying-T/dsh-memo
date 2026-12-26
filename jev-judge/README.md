# jev-judge · dsh-memo 的本地判断服务

给 dsh-memo 0.3.0 的「JEV 本地判官」档用。判断类调用（归纳里的
「这两个主题是不是同一件事」）先问它，不问云端大模型；0 云端 token。

它本身**不是插件的一部分**，是插件旁边的一个本地小服务：
插件通过 `judgeMode=jev` + `jevEndpoint` 去调它，服务没起时插件自动
回退大模型（行为和 0.2.8 一样），所以起不起它对插件都没风险。

## 它是什么

AutoTrust / JEV 的开源复刻（HF 上的 `JEV-9B`，后改名
`AutoTrust-Decider-Mini-9B`）的**非 vLLM 等价实现**：

```
Qwen3.5-9B 基座 + LoRA + 24 槽判定头
一次 prefill → 读最后层最后一个 token 的隐向量
→ hidden · head_wᵀ + head_b → 按 kind 取槽 → ÷ 该 kind 校准温度 → softmax
```

出的是**校准概率**（不是文本）：`noul`（是/否）、`score`（0~5）、
`choice`（2~16 个选项）。插件只用 `noul`。

官方路径是 vLLM + LoRA；本机 8GB 显存放不下 vLLM 的 9B，所以换成
transformers + bitsandbytes 4-bit（nf4 双重量化，~6.6GB 显存）+ peft 合并 LoRA。
判定头数学与官方一致（head.safetensors 的 proj/bias + calibration.json 温度），
但 4-bit 量化 + 非 vLLM 路径与官方逐位不一致，概率有量化误差。

## 模型文件（本机布局，全部在 `D:\models\JEV\`）

```
D:\models\JEV\
  Qwen3.5-9B\       基座 4 分片（~18GB）+ config + tokenizer
  jev-adapter\      adapter_model.safetensors（LoRA）+ head.safetensors（判定头）
  jev-meta\         decision.json / calibration.json / judge_config.json /
                    decision_template.jinja / decision_head.json
```

换地方：设环境变量 `JEV_ROOT`（默认 `D:/models/JEV`）。

三份文件的来源（换机器重新下）：
- 基座 Qwen3.5-9B：AutoTrust 发在 HF 的 `autotrust/JEV-9B` 仓库里（`hf download autotrust/JEV-9B`，
  本仓库把骨干权重放 `vl/` 子目录、LoRA + 判定头放根目录）；
- jev-adapter / jev-meta：同仓库根目录的 `adapter_model.safetensors`、`head.safetensors`
  与 `decision*.json / calibration.json / judge_config.json / decision_template.jinja`
  （拷进 jev-adapter 和 jev-meta 两个文件夹即可）。
  国内 HF 直连不通时用 hf-mirror.com 或 ModelScope 镜像。

## 起服务

```powershell
python jev-judge\jev_judge.py          # 默认 127.0.0.1:8642
```

- 首次加载约 90 秒（4-bit 量化 + LoRA 合并），加载完日志打
  `[jev] ready on cuda in …ms`；没 ready 前 `/health` 返回 `ready:false`。
- 显存不够 / 没装 bitsandbytes：自动退回 CPU fp16（34GB 内存放得下，慢但能跑）。
- 环境变量：`JEV_ROOT`（模型目录）、`JEV_HOST` / `JEV_PORT`（监听地址）。
- 停：Ctrl+C（或 `taskkill //F //PID <uvicorn 的 pid>`）。
- **改 `jev_judge.py` 后必须重启才生效**（权重只在启动时加载一次）。

## 接口

```
GET  /health  → {"ok":true,"ready":true,"device":"cuda","error":""}
GET  /stats   → {"ok":true,"n":12,"last_ms":9000,"ready":true,...}
                n = 起服务以来判了几次（插件侧「JEV 代判 N 对」的旁证）
POST /decide
  {"kind":"noul|choice|score","state":"...","question":"...","options":[...]}
  → {"ok":true,"kind":"noul","probs":{"false":0.94,"true":0.06},
     "pick":"false","margin":0.88,"ms":2557,"device":"cuda"}
```

`noul` 不用传 options（固定 false/true）；`choice` 必须传 2~16 个；
`score` 固定 0~5。

## 实测（2026-12-04，4-bit / RTX 5060 8GB）

| 输入 | 结果 | 说明 |
|---|---|---|
| 「工具调用」vs「世界观设定」 | false 0.94 | 明确无关：JEV 高置信判否，0 云端 token |
| 「机械键盘」vs「机械键盘轴体」 | false 0.77~0.86 | 细粒度中文偏保守（真·同一件事也常判否） |
| 「晚饭」vs「晚餐」 | false 0.90 | 同义词也判否 —— 所以 0.6 门槛下大部分「是」对会回退大模型 |

单次判定 ~1~6 秒（4-bit，空载）；GPU 忙时可能 20~30 秒，`jevTimeoutMs` 默认 60 秒。

**结论口径**：JEV 强在「高置信判否」——这正是归纳确认里占多数的对；
拿不准的（含绝大多数「是」）回退大模型，保守口径不变。想让它多判，
调低 `jevMinProb`（门槛降了，拿不准的也由 JEV 定，不再问大模型）。
