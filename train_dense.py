"""Train the meaning-based encoder on sentences. Every paragraph is split into sentences (103,344 in all), each read with
its article title. A question must pick the sentence that holds its answer out of a batch: the other questions' sentences,
plus one hard negative each (another sentence from its own paragraph, or the closest sentence of a paragraph that keyword
search confuses with it). A paragraph's meaning score is the score of its best sentence."""
import argparse
import json
import math
import pickle
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from hybrid_search.data import BM25, STOP, indexed, load, recall, sentences, top, words
from hybrid_search.dense import Encoder, build_vocab, tokens

S_LEN, Q_LEN = 64, 40


def units(paras):
    """Every sentence as (paragraph, start, end), in paragraph order, and the text the encoder reads for it."""
    out = [(i, a, b) for i, p in enumerate(paras) for a, b in sentences(p["text"])]
    return out, [paras[i]["title"] + ". " + paras[i]["text"][a:b] for i, a, b in out]


def prepared():
    path = Path("data/prepared.pkl")
    if not path.exists():
        paras, qs = load()
        U, texts = units(paras)
        of_para = np.array([u[0] for u in U])
        first = np.searchsorted(of_para, np.arange(len(paras)))
        answer = []
        for q in qs:
            s = first[q["para"]]
            while s + 1 < len(U) and U[s + 1][0] == q["para"] and U[s + 1][1] <= q["at"]:
                s += 1
            answer.append(s)
        docs = [indexed(p) for p in paras]
        vocab = build_vocab([d for d, p in zip(docs, paras) if p["part"] == "train"] + [q["text"] for q in qs if q["part"] == "train"])
        bm, train_q, near = BM25(docs), [i for i, q in enumerate(qs) if q["part"] == "train"], {}
        for s in range(0, len(train_q), 2000):  # the sentence of the most confusable other paragraph that shares most words
            chunk = train_q[s:s + 2000]
            for i, row in zip(chunk, top(bm.scores([qs[i]["text"] for i in chunk]), 5)):
                other = next((int(p) for p in row if p != qs[i]["para"]), None)
                if other is not None:
                    qw = set(words(qs[i]["text"])) - STOP
                    cand = range(first[other], first[other + 1] if other + 1 < len(paras) else len(U))
                    near[i] = max(cand, key=lambda u: len(qw & set(words(texts[u]))))
        pickle.dump(dict(vocab=vocab, U=U, first=first, answer=answer, near=near, S=tokens(texts, vocab, S_LEN),
                         Q=tokens([q["text"] for q in qs], vocab, Q_LEN)), open(path, "wb"))
    return pickle.load(open(path, "rb"))


def paragraph_scores(sv, qv, of_para, n_paras):
    """Best sentence score for every paragraph."""
    s = qv @ sv.T
    starts = np.searchsorted(of_para, np.arange(n_paras))
    return np.maximum.reduceat(s, starts, axis=1)


def evaluate(model, d, qs, n_paras, part):
    sv = model.embed(*d["S"], 1)
    pick = [i for i, q in enumerate(qs) if q["part"] == part]
    qv = model.embed(d["Q"][0][pick], d["Q"][1][pick], 0)
    of_para = np.array([u[0] for u in d["U"]])
    ranked = np.concatenate([top(paragraph_scores(sv, qv[i:i + 500], of_para, n_paras), 100) for i in range(0, len(pick), 500)])
    r = recall(ranked, [qs[i]["para"] for i in pick])
    best = np.concatenate([(qv[i:i + 500] @ sv.T).argmax(1) for i in range(0, len(pick), 500)])
    r["answer sentence first"] = round(float(np.mean(best == np.array([d["answer"][i] for i in pick]))), 4)
    return r


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--steps", type=int, default=0, help="stop after this many steps (speed checks)")
    a = ap.parse_args()
    torch.manual_seed(1)
    random.seed(1)
    paras, qs = load()
    d = prepared()
    train_q = [i for i, q in enumerate(qs) if q["part"] == "train"]
    span = lambda p: range(d["first"][p], d["first"][p + 1] if p + 1 < len(paras) else len(d["U"]))
    model = Encoder(len(d["vocab"]) + 2)
    print(f"{len(train_q):,} training questions, {len(d['U']):,} sentences, {sum(p.numel() for p in model.parameters()):,} weights", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    T = lambda x: torch.from_numpy(x)
    total, step, log, best, t0 = a.epochs * (len(train_q) // a.batch), 0, [], 0, time.time()
    for epoch in range(1, a.epochs + 1):
        random.shuffle(train_q)
        run = 0
        for s in range(0, len(train_q) - a.batch + 1, a.batch):
            step += 1
            for g in opt.param_groups:
                g["lr"] = a.lr * min(step / 100, 0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * step / total)))
            q = train_q[s:s + a.batch]
            pos = [d["answer"][i] for i in q]
            neg = []
            for i, p in zip(q, pos):
                own = [u for u in span(qs[i]["para"]) if u != p]
                neg.append(random.choice(own) if own and (random.random() < 0.5 or i not in d["near"]) else d["near"].get(i, random.randrange(len(d["U"]))))
            qv = model(T(d["Q"][0][q]), T(d["Q"][1][q]), 0)
            sv = model(T(d["S"][0][pos + neg]), T(d["S"][1][pos + neg]), 1)
            logits = qv @ sv.T * model.scale.exp()
            same = torch.tensor(pos + neg)[None] == torch.tensor(pos)[:, None]  # the same sentence answers two questions
            logits = logits.masked_fill(same & ~torch.eye(len(q), 2 * len(q), dtype=torch.bool), -1e9)
            loss = F.cross_entropy(logits, torch.arange(len(q)))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            run = 0.95 * run + 0.05 * loss.item() if run else loss.item()
            if a.steps and step >= a.steps:
                print(f"{step} steps, {(time.time() - t0) / step:.2f} s per step, loss {run:.3f}")
                raise SystemExit
        if epoch % 2 == 0 or epoch == a.epochs:
            r = evaluate(model, d, qs, len(paras), "tune")
            log.append(dict(epoch=epoch, loss=round(run, 3), tune=r, minutes=round((time.time() - t0) / 60, 1)))
            print(log[-1], flush=True)
            json.dump(log, open("results/training.json", "w"), indent=1)
            if r["MRR@20"] > best:
                best = r["MRR@20"]
                torch.save(dict(config=model.config, vocab=d["vocab"], weights=model.state_dict()), "encoder.pt")
