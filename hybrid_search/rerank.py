"""The reranker: for each candidate paragraph, a few clues about how well it matches the question, then a tiny model
(learned on held-out questions) that weighs them. hybrid-search.js computes the same clues."""
import math
import re

import numpy as np

from .data import STOP, words

SENTENCE = re.compile(r"(?<=[.!?])\s+")
YEAR = re.compile(r"\b\d{3,4}\b")
DIGIT = re.compile(r"\d")
NAMES = ["keyword score, relative", "keyword score, absolute", "meaning score", "meaning score, relative", "keyword rank",
         "meaning rank", "question words found", "word pairs found", "best sentence", "title in question", "asks when, has a year",
         "asks how many, has a number"]


class Paragraph:
    """What the clues need from a paragraph, computed once."""

    def __init__(self, title, text):
        ws = words(text)
        self.terms, self.pairs = set(ws) - STOP, set(zip(ws, ws[1:]))
        self.sentences = [set(words(s)) - STOP for s in SENTENCE.split(text)]
        self.title = set(words(title)) - STOP
        self.year, self.digit = bool(YEAR.search(text)), bool(DIGIT.search(text))


def clues(question, idf, cands):
    """cands: list of (Paragraph, keyword score, meaning score, keyword rank, meaning rank). Returns one row of clues each."""
    ws = words(question)
    qt = [w for w in dict.fromkeys(ws) if w not in STOP]
    weight = {w: idf.get(w, 0.0) for w in qt}
    total = sum(weight.values()) or 1.0
    qpairs = set(zip(ws, ws[1:]))
    qset, low = set(qt), question.lower()
    when = low.startswith("when") or "what year" in low or "which year" in low
    many = "how many" in low or "how much" in low
    top_k = max(c[1] for c in cands) or 1.0
    top_m = max(c[2] for c in cands)
    rows = []
    for p, k, m, kr, mr in cands:
        found = sum(weight[w] for w in qt if w in p.terms) / total
        best = max((sum(weight[w] for w in qt if w in s) / total for s in p.sentences), default=0.0)
        rows.append([k / top_k, k / total, m, m - top_m, 1 / (1 + kr), 1 / (1 + mr), found,
                     len(qpairs & p.pairs) / max(1, len(qpairs)), best, len(p.title & qset) / max(1, len(p.title)),
                     float(when and p.year), float(many and p.digit)])
    return np.array(rows, np.float32)


class Reranker:
    """Logistic regression or a one-layer network over the clues, with the clues standardised first."""

    def __init__(self, mean, std, layers):
        self.mean, self.std, self.layers = np.asarray(mean), np.asarray(std), [(np.asarray(w), np.asarray(b)) for w, b in layers]

    def __call__(self, x):
        h = (x - self.mean) / self.std
        for i, (w, b) in enumerate(self.layers):
            h = h @ w + b
            if i < len(self.layers) - 1:
                h = np.tanh(h)
        return h[:, 0]

    def to_json(self):
        return dict(mean=self.mean.tolist(), std=self.std.tolist(), layers=[(w.tolist(), b.tolist()) for w, b in self.layers])
