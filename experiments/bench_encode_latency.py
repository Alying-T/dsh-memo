# -*- coding: utf-8 -*-
"""测量稠密模型查询编码时延（GPU，warm）与 jieba 分词时延，供效率对比表使用。"""
import json, time, os
import numpy as np
import jieba

HERE = os.path.dirname(os.path.abspath(__file__))
B = json.load(open(os.path.join(HERE, "benchmark.json"), encoding="utf-8"))
jieba.setLogLevel(20)

# jieba
texts = [q["new"][0]["text"] for q in B["queries"]]
cut = lambda t: [w for w in jieba.lcut(t) if w.strip()]
cut(texts[0])
t0 = time.perf_counter()
for t in texts:
    cut(t)
jieba_ms = (time.perf_counter() - t0) / len(texts) * 1000

# BGE
import torch
from transformers import AutoTokenizer, AutoModel
model_dir = r"C:\Users\R9000P\.cache\huggingface\hub\models--BAAI--bge-small-zh-v1.5\snapshots\7999e1d3359715c523056ef9478215996d62a620"
device = "cuda" if torch.cuda.is_available() else "cpu"
tok = AutoTokenizer.from_pretrained(model_dir)
model = AutoModel.from_pretrained(model_dir).to(device).eval()
with torch.no_grad():
    for _ in range(10):
        enc = tok(["预热文本"], padding=True, truncation=True, max_length=256, return_tensors="pt").to(device)
        model(**enc)[0][:, 0]

def time_encode(batch_size):
    n = len(texts)
    t0 = time.perf_counter()
    with torch.no_grad():
        for i in range(0, n, batch_size):
            batch = texts[i:i + batch_size]
            enc = tok(batch, padding=True, truncation=True, max_length=256, return_tensors="pt").to(device)
            out = model(**enc)[0][:, 0]
            out = torch.nn.functional.normalize(out.float(), dim=-1)
            out.cpu()
    return (time.perf_counter() - t0) / n * 1000

bs1 = time_encode(1)
bs8 = time_encode(8)
bs32 = time_encode(32)
size_mb = os.path.getsize(os.path.join(model_dir, "model.safetensors")) / 1024 / 1024
out = {
    "device": torch.cuda.get_device_name(0) if device == "cuda" else "cpu",
    "model": "BAAI/bge-small-zh-v1.5",
    "model_size_mb": round(size_mb, 1),
    "jieba_ms_per_text": round(jieba_ms, 2),
    "bge_ms_per_text_bs1": round(bs1, 2),
    "bge_ms_per_text_bs8": round(bs8, 2),
    "bge_ms_per_text_bs32": round(bs32, 2),
    "n_texts": len(texts),
}
json.dump(out, open(os.path.join(HERE, "latency_dense.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(json.dumps(out, ensure_ascii=False))