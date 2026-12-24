"""Pack HybridSearch for its web page: SQuAD's 48 test articles (2,067 paragraphs) as the searchable library, their sentence
vectors, a 2-D map of those vectors, the question encoder, the reranker and example questions. Also writes every sentence
and question vector to data/ for bench_index.mjs, and builds the page's HNSW index with web/hnsw.js."""
import base64
import json
import subprocess

import numpy as np
import torch
from sklearn.manifold import TSNE

from hybrid_search.data import load, words
from hybrid_search.dense import Encoder
from train_dense import prepared

EXAMPLE_ARTICLES = ["Nikola Tesla", "Amazon rainforest", "Black Death", "Apollo program", "Oxygen", "Super Bowl 50",
                    "Steam engine", "Victoria (Australia)", "Packet switching", "Rhine"]


def int8_rows(a):
    a = np.asarray(a, np.float32).reshape(len(a), -1)
    scale = np.abs(a).max(1) / 127 + 1e-12
    return np.round(a / scale[:, None]).astype(np.int8), scale.astype(np.float32)


if __name__ == "__main__":
    paras, qs = load()
    d = prepared()
    saved = torch.load("encoder.pt", weights_only=False)
    enc = Encoder(**saved["config"])
    enc.load_state_dict(saved["weights"])
    sv, qv = enc.embed(*d["S"], 1), enc.embed(*d["Q"], 0)
    sv.astype(np.float32).tofile("data/sentences.f32")
    qv.astype(np.float32).tofile("data/questions.f32")
    json.dump([q["part"] for q in qs], open("data/question_parts.json", "w"))

    # the library: test paragraphs and their sentences
    keep = [i for i, p in enumerate(paras) if p["part"] == "test"]
    local = {p: n for n, p in enumerate(keep)}
    titles = list(dict.fromkeys(paras[i]["title"] for i in keep))
    units = [(n, u) for n, u in enumerate(d["U"]) if u[0] in local]
    vec = sv[[n for n, _ in units]]
    q8, scale = int8_rows(vec)
    json.dump(dict(data=base64.b64encode(q8.tobytes() + scale.tobytes()).decode()), open("web/vectors.json", "w"))
    shown = (q8 * scale[:, None]).astype(np.float32)
    shown /= np.linalg.norm(shown, axis=1, keepdims=True)
    shown.tofile("data/web_vectors.f32")
    xy = TSNE(2, perplexity=30, init="pca", learning_rate="auto", random_state=1).fit_transform(shown)
    xy = (xy - xy.min(0)) / (xy.max(0) - xy.min(0))
    examples = []
    for t in EXAMPLE_ARTICLES:
        q = next(q for q in qs if q["part"] == "test" and paras[q["para"]]["title"] == t)
        examples.append(dict(q=q["text"], para=local[q["para"]], answer=q["answer"], at=q["at"]))
    json.dump(dict(titles=titles, paragraphs=[[titles.index(paras[i]["title"]), paras[i]["text"]] for i in keep],
                   sentences=[[local[u[0]], u[1], u[2]] for _, u in units], map=np.round(xy, 4).tolist(), examples=examples),
              open("web/corpus.json", "w"), ensure_ascii=False)

    # the question encoder: every letter-triple row, and word rows for common words and the library's own words
    vocab = saved["vocab"]
    library = {w for i in keep for w in words(paras[i]["title"] + " " + paras[i]["text"])}
    ids = sorted({i for w, i in vocab.items() if i < 6002 or w in library})
    W = {k: v.numpy() for k, v in saved["weights"].items()}
    tensors, blob = [], bytearray()

    def put(name, a, rows=None):
        a = np.asarray(a, np.float32)
        a = a.reshape(len(a), -1) if a.ndim > 1 else a[None]
        q, s = int8_rows(a)
        t = dict(name=name, rows=len(a), cols=a.shape[1], at=len(blob))
        blob.extend(q.tobytes())
        while len(blob) % 4:
            blob.append(0)
        t["scales"] = len(blob)
        blob.extend(s.tobytes())
        if rows is not None:
            t["map"] = rows
        tensors.append(t)

    put("word.weight", W["word.weight"][ids], ids)
    for k in ("gram.weight", "kind.weight", "conv.weight", "conv.bias", "score.weight", "score.bias", "proj.weight", "proj.bias"):
        put(k, W[k])
    inv = {i: w for w, i in vocab.items()}
    json.dump(dict(config=saved["config"], words=[inv[i] for i in ids], ids=ids, tensors=tensors, blob=base64.b64encode(bytes(blob)).decode()),
              open("web/encoder.json", "w"))
    json.dump(json.load(open("results/reranker.json")), open("web/reranker.json", "w"))
    subprocess.run(["node", "build_index.mjs"], check=True)
    print(f"{len(keep)} paragraphs, {len(units)} sentences, {len(ids)} words kept")
