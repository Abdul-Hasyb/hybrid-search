"""SQuAD v1.1 as a search test: 20,963 Wikipedia paragraphs, and questions whose answer is in one of them."""
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
import scipy.sparse as sp

DATA = Path(__file__).resolve().parent.parent / "data"
WORD = re.compile(r"\w+")
STOP = set("""a an the of in on at to for from by with and or is are was were be been being what which who whom whose when where why
how did does do that this these those as it its his her their there than then into over under after before during while has have
had not no if also such can could would should may might will about""".split())


def words(text):
    return WORD.findall(text.lower())


def terms(text):
    return [w for w in words(text) if w not in STOP]


def load():
    """Paragraphs and questions. Test: SQuAD's dev set (48 articles). Tune: every 10th training article, kept out of training."""
    paras, questions = [], []
    for split in ("train", "dev"):
        for a, art in enumerate(json.load(open(DATA / f"{split}-v1.1.json"))["data"]):
            title = art["title"].replace("_", " ")
            part = "test" if split == "dev" else "tune" if a % 10 == 7 else "train"
            for p in art["paragraphs"]:
                pid = len(paras)
                paras.append(dict(title=title, text=p["context"], part=part))
                for qa in p["qas"]:
                    questions.append(dict(text=qa["question"], para=pid, part=part, answer=qa["answers"][0]["text"],
                                          at=qa["answers"][0]["answer_start"]))
    return paras, questions


SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])")


def sentences(text):
    """(start, end) of each sentence: split after . ! or ? when the next word starts like a new sentence."""
    out, start = [], 0
    for m in SENTENCE_END.finditer(text):
        out.append((start, m.start()))
        start = m.end()
    out.append((start, len(text)))
    return [(a, b) for a, b in out if b > a]


def indexed(p):
    """What gets indexed: the article title, then the paragraph."""
    return p["title"] + ". " + p["text"]


class BM25:
    """Keyword search: Okapi BM25 over words, minus very common ones."""

    def __init__(self, docs, k1=0.9, b=0.4):
        self.vocab, rows, cols, vals, lens = {}, [], [], [], []
        for i, d in enumerate(docs):
            c = Counter(terms(d))
            lens.append(sum(c.values()))
            for t, n in c.items():
                rows.append(i)
                cols.append(self.vocab.setdefault(t, len(self.vocab)))
                vals.append(n)
        rows, cols, tf, lens = np.array(rows), np.array(cols), np.array(vals, np.float32), np.array(lens, np.float32)
        df = np.bincount(cols, minlength=len(self.vocab))
        self.idf = np.log(1 + (len(docs) - df + 0.5) / (df + 0.5)).astype(np.float32)
        w = self.idf[cols] * tf * (k1 + 1) / (tf + k1 * (1 - b + b * lens[rows] / lens.mean()))
        self.W = sp.csr_matrix((w, (cols, rows)), shape=(len(self.vocab), len(docs)))
        self.k1, self.b, self.avg = k1, b, float(lens.mean())

    def queries(self, texts):
        rows, cols = [], []
        for i, q in enumerate(texts):
            for t in set(terms(q)):
                if t in self.vocab:
                    rows.append(i)
                    cols.append(self.vocab[t])
        return sp.csr_matrix((np.ones(len(rows), np.float32), (rows, cols)), shape=(len(texts), len(self.vocab)))

    def scores(self, texts):
        return (self.queries(texts) @ self.W).toarray()


def top(scores, k):
    """Indices of the k best scores in each row, best first."""
    part = np.argpartition(-scores, k, axis=1)[:, :k]
    order = np.take_along_axis(scores, part, 1).argsort(1)[:, ::-1]
    return np.take_along_axis(part, order, 1)


def recall(ranked, gold, ks=(1, 5, 20, 100)):
    hit = ranked == np.asarray(gold)[:, None]
    first = np.where(hit.any(1), hit.argmax(1), ranked.shape[1])
    out = {f"R@{k}": round(float((first < k).mean()), 4) for k in ks if k <= ranked.shape[1]}
    out["MRR@20"] = round(float(np.where(first < 20, 1 / (first + 1), 0).mean()), 4)
    return out
