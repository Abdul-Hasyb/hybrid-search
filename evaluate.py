"""Score every way of searching on held-out questions: keywords (BM25), meaning (the encoder), both (rank fusion), and
both followed by the reranker. The reranker is learned on the tune questions; the test questions are scored once.

python evaluate.py           tune the reranker, then score the test questions
"""
import json
import time

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.neural_network import MLPClassifier

from hybrid_search.data import BM25, indexed, load, recall, top
from hybrid_search.dense import Encoder
from hybrid_search.rerank import NAMES, Paragraph, Reranker, clues
from train_dense import prepared

DEPTH = 50  # candidates from each search


def fuse(a, b, k=60):
    """Reciprocal rank fusion of two ranked lists."""
    s = {}
    for lst in (a, b):
        for r, p in enumerate(lst):
            s[p] = s.get(p, 0) + 1 / (k + r + 1)
    return sorted(s, key=lambda p: -s[p])


def searched(part, qs, bm, sv, qv, starts, idx):
    """Keyword and meaning top-50 for each question, and the clues for the union of both lists."""
    pick = [i for i, q in enumerate(qs) if q["part"] == part]
    idf = {w: float(bm.idf[j]) for w, j in bm.vocab.items()}
    K, M, rows = [], [], []
    for s in range(0, len(pick), 500):
        chunk = pick[s:s + 500]
        b = bm.scores([qs[i]["text"] for i in chunk])
        m = np.maximum.reduceat(qv[chunk] @ sv.T, starts, axis=1)  # a paragraph scores as its best sentence
        tb, tm = top(b, DEPTH), top(m, DEPTH)
        for r, i in enumerate(chunk):
            cand = np.array(list(dict.fromkeys([*tb[r], *tm[r]])))
            kr, mr = {p: n for n, p in enumerate(tb[r])}, {p: n for n, p in enumerate(tm[r])}
            rows.append((cand, clues(qs[i]["text"], idf, [(idx[p], b[r, p], m[r, p], kr.get(p, DEPTH), mr.get(p, DEPTH)) for p in cand])))
        K.append(tb)
        M.append(tm)
    return pick, np.concatenate(K), np.concatenate(M), rows


def ranked_by(model, rows, k=20):
    return np.array([np.pad(c[np.argsort(-model(x))][:k], (0, max(0, k - len(c))), constant_values=-1) for c, x in rows])


if __name__ == "__main__":
    t0 = time.time()
    paras, qs = load()
    d = prepared()
    bm = BM25([indexed(p) for p in paras])
    saved = torch.load("encoder.pt", weights_only=False)
    enc = Encoder(**saved["config"])
    enc.load_state_dict(saved["weights"])
    sv, qv = enc.embed(*d["S"], 1), enc.embed(*d["Q"], 0)
    starts = np.searchsorted(np.array([u[0] for u in d["U"]]), np.arange(len(paras)))
    idx = [Paragraph(p["title"], p["text"]) for p in paras]
    res, rows = {}, {}
    for part in ("tune", "test"):
        pick, K, M, cand = searched(part, qs, bm, sv, qv, starts, idx)
        gold = np.array([qs[i]["para"] for i in pick])
        res[part] = {"keywords (BM25)": recall(K, gold), "meaning (encoder)": recall(M, gold),
                     "both (rank fusion)": recall(np.array([fuse(a, b)[:DEPTH] for a, b in zip(K, M)]), gold)}
        rows[part] = (gold, cand)
    # learn the reranker on the tune questions: try two models with 5-fold cross-validation, keep the better one
    gold, cand = rows["tune"]
    X = np.concatenate([x for _, x in cand])
    y = np.concatenate([(c == g).astype(int) for (c, _), g in zip(cand, gold)])
    groups = np.concatenate([[n] * len(c) for n, (c, _) in enumerate(cand)])
    mean, std = X.mean(0), X.std(0) + 1e-6
    tries = {"logistic regression": lambda: LogisticRegression(C=1.0, max_iter=2000),
             "network, 16 hidden": lambda: MLPClassifier((16,), activation="tanh", alpha=1e-3, max_iter=300, random_state=1)}
    cv = {}
    for name, make in tries.items():
        hits = []
        for tr, te in GroupKFold(5).split(X, y, groups):
            m = make().fit((X[tr] - mean) / std, y[tr])
            for n in np.unique(groups[te]):
                s = m.decision_function((X[groups == n] - mean) / std) if hasattr(m, "decision_function") else m.predict_proba((X[groups == n] - mean) / std)[:, 1]
                hits.append(cand[n][0][np.argmax(s)] == gold[n])
        cv[name] = round(float(np.mean(hits)), 4)
    best = max(cv, key=cv.get)
    m = tries[best]().fit((X - mean) / std, y)
    layers = [(m.coef_.T, m.intercept_)] if best.startswith("logistic") else list(zip(m.coefs_, m.intercepts_))
    rr = Reranker(mean, std, layers)
    json.dump(rr.to_json() | dict(kind=best, clues=NAMES), open("results/reranker.json", "w"))
    for part in ("tune", "test"):
        gold, cand = rows[part]
        res[part]["both, then reranked"] = recall(ranked_by(rr, cand), gold, ks=(1, 5, 20))
    res["reranker"] = dict(chosen=best, cross_validated_top1_on_tune=cv, questions=dict(tune=len(rows["tune"][0]), test=len(rows["test"][0])),
                           paragraphs=len(paras), minutes=round((time.time() - t0) / 60, 1))
    json.dump(res, open("results/search.json", "w"), indent=1)
    print(json.dumps(res, indent=1))
