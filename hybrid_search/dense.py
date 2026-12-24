"""A small text encoder trained from scratch: each word plus its letter triples, one convolution over the words,
attention pooling, then 128 numbers on the unit sphere. Questions and paragraphs share it."""
from collections import Counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .data import words

GRAMS, PER_WORD = 16384, 8


def grams(word):
    """Up to 8 hashed letter triples (FNV-1a), the same as hybrid-search.js."""
    w = "<" + word + ">"
    out = []
    for i in range(max(1, len(w) - 2)):
        h = 2166136261
        for ch in w[i:i + 3]:
            h = ((h ^ ord(ch)) * 16777619) & 0xFFFFFFFF
        out.append(1 + h % (GRAMS - 1))
    return out[:PER_WORD]


def build_vocab(texts, min_count=3, size=25000):
    count = Counter(w for t in texts for w in words(t))
    return {w: i + 2 for i, (w, n) in enumerate(count.most_common(size - 2)) if n >= min_count}


def tokens(texts, vocab, length):
    """Word ids (0 = padding, 1 = unknown) and letter-triple ids for each text, cut to `length` words."""
    ids, g = np.zeros((len(texts), length), np.int32), np.zeros((len(texts), length, PER_WORD), np.int16)
    for r, t in enumerate(texts):
        for c, w in enumerate(words(t)[:length]):
            ids[r, c] = vocab.get(w, 1)
            x = grams(w)
            g[r, c, :len(x)] = x
    return ids, g


class Encoder(nn.Module):
    def __init__(self, vocab, d=128, hidden=256, out=128):
        super().__init__()
        self.config = dict(vocab=vocab, d=d, hidden=hidden, out=out)
        self.word, self.gram = nn.Embedding(vocab, d, padding_idx=0), nn.Embedding(GRAMS, d, padding_idx=0)
        self.kind = nn.Embedding(2, d)  # 0 question, 1 paragraph
        self.conv = nn.Conv1d(d, hidden, 3, padding=1)
        self.score, self.proj = nn.Linear(hidden, 1), nn.Linear(hidden, out)
        self.scale = nn.Parameter(torch.tensor(3.0))  # log of the softmax temperature's inverse

    def forward(self, ids, g, kind):
        ids, g = ids.long(), g.long()
        mask = ids > 0
        x = self.word(ids) + self.gram(g).sum(2) / (g > 0).sum(2, keepdim=True).clamp(min=1) + self.kind.weight[kind]
        h = F.gelu(self.conv(x.transpose(1, 2)).transpose(1, 2), approximate="tanh")
        w = self.score(h).squeeze(-1).masked_fill(~mask, -1e9).softmax(-1)
        return F.normalize(self.proj((w[..., None] * h).sum(1)), dim=-1)

    @torch.no_grad()
    def embed(self, ids, g, kind, batch=512):
        self.eval()
        out = torch.cat([self(torch.from_numpy(ids[i:i + batch]), torch.from_numpy(g[i:i + batch]), kind)
                         for i in range(0, len(ids), batch)])
        self.train()
        return out.numpy()
