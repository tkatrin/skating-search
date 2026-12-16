"""Domain-independent text retrieval. Only text fields and embeddings enter the ranker."""

from collections import Counter, defaultdict
from types import SimpleNamespace

import numpy as np

from retrieval import BM25, IVF, fuse, tokens, top

K = 200
PROBE = 8


def stems(text):
    return " ".join(t[:4] for t in tokens(text))


def terms(fields):
    return {(col, t) for col, s in enumerate(fields) for t in tokens(s)}


def lexicon(docs):
    counts = Counter(item for d in docs for item in sorted(terms(d.fields)))
    return sorted(item for item, n in counts.items() if n >= 32)


class FieldIndex:
    def __init__(self, docs, vocab):
        self.n = len(docs)
        self.width = len(docs[0].fields)
        bag = {tuple(t): j for j, t in enumerate(vocab)}
        self.words = np.zeros((self.n, len(vocab)), np.float32)
        posts = defaultdict(list)
        for i, d in enumerate(docs):
            words = terms(d.fields)
            for item in words & bag.keys():
                self.words[i, bag[item]] = 1.0
            prefixes = {(j + self.width, t[:4]) for j, t in words}
            for j, t in words | prefixes:
                posts[t, j // self.width].append((i, j))
        self.index = {
            k: (
                np.asarray(p, dtype=np.int32).T,
                np.log((self.n + 1) / (len(set(i for i, j in p)) + 1)),
            )
            for k, p in posts.items()
        }

    def overlap(self, q, ids):
        mapping = np.full(self.n, -1, np.int32)
        mapping[ids] = np.arange(len(ids))
        out = np.zeros((len(ids), self.width * 4), np.float32)
        keys = {(t, 0) for t in tokens(q)} | {(t[:4], 1) for t in tokens(q)}
        for key in sorted(keys & self.index.keys()):
            (idx, col), idf = self.index[key]
            row = mapping[idx]
            ok = row >= 0
            out[row[ok], col[ok]] += 1.0
            out[row[ok], col[ok] + 2 * self.width] += idf
        return np.log1p(out)


def score(x, v, model):
    weights = model["w"] + np.tanh(v @ model["U"] + model["b"]) @ model["V"]
    return x @ weights


class Search:
    def __init__(self, docs, x, vocab, centers=None):
        self.docs = docs
        self.bm = BM25(docs)
        self.prefix = BM25([SimpleNamespace(text=stems(d.text)) for d in docs])
        self.fields = FieldIndex(docs, vocab)
        self.ivf = IVF(x, centers)
        self.all_ids = np.arange(len(docs))

    def candidates(self, q, v, probe=PROBE):
        bm = self.bm.score(q)
        prefix = self.prefix.score(stems(q))
        exact = top(bm, K)
        approx = top(prefix, K)
        dense, _ = self.ivf.search(v, probe, K)
        lex = exact[bm[exact] > 0]
        pre = approx[prefix[approx] > 0]
        fusion = fuse([lex, pre, dense], len(bm))
        ids = np.flatnonzero(fusion)
        return lex, dense, (bm, prefix), fusion, ids

    def features(self, q, v, ids, sparse, fusion):
        bm, pre = sparse
        return np.column_stack(
            (
                bm[ids] / max(1e-8, bm.max()),
                pre[ids] / max(1e-8, pre.max()),
                self.ivf.x[ids] @ v,
                fusion[ids] * 61 / 3,
                self.fields.overlap(q, ids),
                self.fields.words[ids],
            )
        ).astype(np.float32)

    def sparse_features(self, q, ids):
        bm, pre = self.bm.score(q), self.prefix.score(stems(q))
        return np.column_stack(
            (
                bm[ids] / max(1e-8, bm.max()),
                pre[ids] / max(1e-8, pre.max()),
                self.fields.overlap(q, ids),
                self.fields.words[ids],
            )
        ).astype(np.float32)

    def inputs(self, q, v):
        lex, dense, sparse, fusion, ids = self.candidates(q, v)
        x = self.features(q, v, ids, sparse, fusion)
        return lex, dense, ids, x

    def rank(self, q, v, model, experiments=False):
        lex, dense, sparse, fusion, ids = self.candidates(q, v)
        x = self.features(q, v, ids, sparse, fusion)
        runs = {
            "Offline": top(self.sparse_features(q, self.all_ids) @ model["offline"], K),
            "BM25": lex,
            "MiniLM": dense,
            "RRF": ids[top(x[:, 3], K)],
            "Linear": ids[top(x @ model["linear"], K)],
            "Templates": ids[
                top(
                    score(x, v, {k: model["base_" + k] for k in ("w", "U", "b", "V")}),
                    K,
                )
            ],
            "Final": ids[top(score(x, v, model), K)],
        }

        if experiments:
            for column, name in [(2, "NoCos"), (3, "NoRRF")]:
                masked = x.copy()
                masked[:, column] = 0
                runs[name] = ids[top(score(masked, v, model), K)]
            runs["NoQuery"] = ids[top(x @ model["w"], K)]
            pre = top(sparse[1], K)
            fusion = fuse([lex, pre[sparse[1][pre] > 0]], len(self.docs))
            sparse_ids = np.flatnonzero(fusion)
            reduced = self.features(q, v, sparse_ids, sparse, fusion)
            runs["NoIVF"] = sparse_ids[top(score(reduced, v, model), K)]
            runs["Candidates"] = ids
        return runs
