"""Retrieval primitives. Ties follow lexicographic document IDs."""

import math
import re
import unicodedata
from collections import Counter, defaultdict

import numpy as np

from corpus import SEED


def fold(s):
    return "".join(
        x
        for x in unicodedata.normalize(
            "NFD", s.lower().replace("ё", "е").replace("й", "и")
        )
        if not unicodedata.combining(x)
    )


def tokens(s):
    return re.findall(r"[a-zа-я0-9]+(?:[.,]\d+)?", fold(s))


def top(scores, k):
    return np.argsort(-scores, kind="stable")[:k]


class BM25:
    def __init__(self, docs, k1=1.5, b=0.75):
        postings = defaultdict(list)
        lengths = []
        for i, d in enumerate(docs):
            words = tokens(d.text)
            lengths.append(len(words))
            for w, freq in Counter(words).items():
                postings[w].append((i, freq))
        self.n = len(docs)
        norm = k1 * (1 - b + b * np.asarray(lengths) / np.mean(lengths))
        self.index = {}
        for w, post in postings.items():
            idx, tf = np.array(post).T
            idf = math.log1p((self.n - len(idx) + 0.5) / (len(idx) + 0.5))
            self.index[w] = (idx, idf * (1 + k1) * tf / (tf + norm[idx]))

    def score(self, q):
        s = np.zeros(self.n)
        for word in sorted(set(tokens(q)) & self.index.keys()):
            ids, weights = self.index[word]
            s[ids] += weights
        return s


def fuse(rankings, n, k=60):
    s = np.zeros(n)
    for ids in rankings:
        s[ids] += 1 / (k + np.arange(1, len(ids) + 1))
    return s


class IVF:
    """Spherical Lloyd iterations, inverted lists and exact cosine in probed lists."""

    def __init__(self, x, centers=None, clusters=64):
        if centers is None:
            rng = np.random.default_rng(SEED)
            centers = x[rng.choice(len(x), clusters, replace=False)].copy()
            for _ in range(18):
                labels = (x @ centers.T).argmax(1)
                for j in range(len(centers)):
                    if np.any(labels == j):
                        center = x[labels == j].mean(0)
                        centers[j] = center / max(np.linalg.norm(center), 1e-12)
        self.centers = centers
        self.x = x
        labels = (x @ centers.T).argmax(1)
        self.lists = [
            np.flatnonzero(labels == j).astype("int32") for j in range(len(centers))
        ]

    def search(self, v, probe, k):
        selected = top(self.centers @ v, probe)
        ids = np.sort(np.concatenate([self.lists[j] for j in selected]))
        values = self.x[ids] @ v
        order = top(values, k)
        return ids[order], len(ids)

    def bytes(self):
        return self.x.nbytes + self.centers.nbytes + sum(a.nbytes for a in self.lists)
