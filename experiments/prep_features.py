# -*- coding: utf-8 -*-
"""为基准准备两类外部特征（供 JS 侧基线使用）：
1) tokens.json   —— jieba 分词结果（词级 BM25 基线用）
2) embeddings.json —— BAAI/bge-small-zh-v1.5 句向量（稠密检索基线用）
运行： C:/Users/R9000P/anaconda3/python.exe prep_features.py
"""
import json, os, time, re
import jieba

HERE = os.path.dirname(os.path.abspath(__file__))
B = json.load(open(os.path.join(HERE, "benchmark.json"), encoding="utf-8"))
jieba.setLogLevel(20)

PUNCT = re.compile(r"^[\s\W_]+$", re.UNICODE)


def cut(text):
    return [w for w in jieba.lcut(text) if w.strip() and not PUNCT.match(w)]


def tokenize():
    entry_tokens = {e["id"]: cut(e["text"]) for e in B["entries"]}
    query_tokens = {}
    for q in B["queries"]:
        query_tokens[q["id"]] = [cut(n["text"]) for n in q["new"]]
    out = {"entry_tokens": entry_tokens, "query_tokens": query_tokens}
    with open(os.path.join(HERE, "tokens.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False)
    print("tokens.json written; entries=%d queries=%d" % (len(entry_tokens), len(query_tokens)))


def embed():
    import torch
    from transformers import AutoTokenizer, AutoModel
    model_dir = r"C:\Users\R9000P\.cache\huggingface\hub\models--BAAI--bge-small-zh-v1.5\snapshots\7999e1d3359715c523056ef9478215996d62a620"
    device = "cuda" if torch.cuda.is_available() else "cpu"
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModel.from_pretrained(model_dir).to(device).eval()
    load_s = time.time() - t0

    texts, keys = [], []
    for e in B["entries"]:
        keys.append(("e", e["id"]))
        texts.append(e["text"])
    for q in B["queries"]:
        for i, n in enumerate(q["new"]):
            keys.append(("q", f"{q['id']}#{i}"))
            texts.append(n["text"])

    vecs = {}
    bs = 64
    t1 = time.time()
    with torch.no_grad():
        for i in range(0, len(texts), bs):
            batch = texts[i:i + bs]
            enc = tok(batch, padding=True, truncation=True, max_length=256, return_tensors="pt").to(device)
            out = model(**enc)[0][:, 0]           # BGE: CLS pooling
            out = torch.nn.functional.normalize(out.float(), dim=-1)
            for (kind, key), v in zip(keys[i:i + bs], out.cpu().tolist()):
                vecs[f"{kind}:{key}"] = [round(x, 4) for x in v]
    enc_s = time.time() - t1

    out = {
        "meta": {"model": "BAAI/bge-small-zh-v1.5", "dim": 512, "pooling": "cls", "device": device,
                 "load_seconds": round(load_s, 2), "encode_seconds": round(enc_s, 2), "n_texts": len(texts)},
        "vectors": vecs,
    }
    with open(os.path.join(HERE, "embeddings.json"), "w", encoding="utf-8") as f:
        json.dump(out, f)
    print("embeddings.json written; n=%d dim=512 load=%.1fs encode=%.2fs device=%s" % (len(texts), load_s, enc_s, device))


if __name__ == "__main__":
    tokenize()
    embed()