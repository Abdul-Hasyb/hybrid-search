"""How much does the meaning encoder add? The same reranker, learned on the tune questions without the three meaning clues."""
import json

import numpy as np
import torch
from sklearn.neural_network import MLPClassifier

from hybrid_search.data import BM25, indexed, load, recall
from hybrid_search.dense import Encoder
from hybrid_search.rerank import NAMES, Paragraph, Reranker
from evaluate import ranked_by, searched
from train_dense import prepared

if __name__ == "__main__":
    paras, qs = load()
    d = prepared()
    bm = BM25([indexed(p) for p in paras])
    saved = torch.load("encoder.pt", weights_only=False)
    enc = Encoder(**saved["config"])
    enc.load_state_dict(saved["weights"])
    sv, qv = enc.embed(*d["S"], 1), enc.embed(*d["Q"], 0)
    starts = np.searchsorted(np.array([u[0] for u in d["U"]]), np.arange(len(paras)))
    idx = [Paragraph(p["title"], p["text"]) for p in paras]
    keep = [i for i, n in enumerate(NAMES) if not n.startswith("meaning")]
    rows = {}
    for part in ("tune", "test"):
        pick, K, M, cand = searched(part, qs, bm, sv, qv, starts, idx)
        rows[part] = (np.array([qs[i]["para"] for i in pick]), [(c, x[:, keep]) for c, x in cand])
    gold, cand = rows["tune"]
    X = np.concatenate([x for _, x in cand])
    y = np.concatenate([(c == g).astype(int) for (c, _), g in zip(cand, gold)])
    mean, std = X.mean(0), X.std(0) + 1e-6
    m = MLPClassifier((16,), activation="tanh", alpha=1e-3, max_iter=300, random_state=1).fit((X - mean) / std, y)
    rr = Reranker(mean, std, list(zip(m.coefs_, m.intercepts_)))
    gold, cand = rows["test"]
    out = recall(ranked_by(rr, cand), gold, ks=(1, 5, 20))
    json.dump({"reranked, without the meaning clues": out}, open("results/ablation.json", "w"), indent=1)
    print(out)
