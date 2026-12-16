"""Learned reranking with phonetic subwords and a joint dense + lexical query encoder."""

import re
from collections import Counter, defaultdict
from datetime import datetime

import numpy as np

from engine import K, score
from engine import Search as OriginalSearch
from retrieval import fuse, tokens, top

LATIN = str.maketrans(
    dict(
        zip(
            "абвгдежзиклмнопрстуфхцчшщъыьэюя",
            "a b v g d e zh z i k l m n o p r s t u f kh ts ch sh shch _ y _ e yu ya".split(),
            strict=True,
        )
    )
)
DATE = re.compile(r"(?<!\d)(\d{1,2})[./-](\d{1,2})[./-](\d{4}|\d{2})(?!\d)")


def expand_dates(text):
    def year(match):
        date = ".".join(match.groups())
        try:
            return str(
                datetime.strptime(
                    date, "%d.%m.%Y" if len(match[3]) == 4 else "%d.%m.%y"
                ).year
            )
        except ValueError:
            return match[0]

    return DATE.sub(year, text)


def grams(text):
    out = set()
    for word in tokens(text):
        if not word.isalpha():
            continue
        word = "^" + word.translate(LATIN).replace("_", "") + "$"
        for k in (3, 4):
            out.update(word[j : j + k] for j in range(len(word) - k + 1))
    return out


class CharIndex:
    def __init__(self, docs):
        self.shape = len(docs), len(docs[0].fields)
        bag = defaultdict(list)
        for i, d in enumerate(docs):
            for col, s in enumerate(d.fields):
                for gram in grams(s):
                    bag[gram].append(i * self.shape[1] + col)
        self.index = {}
        for g, post in bag.items():
            idx = np.asarray(post, dtype=np.int32)
            df = len(np.unique(idx // self.shape[1]))
            self.index[g] = (idx, np.log((len(docs) + 1) / (df + 1)) ** 2)

    def overlap(self, q):
        mass = np.zeros(self.shape[0] * self.shape[1], dtype=np.float32)
        for g in sorted(grams(q)):
            pair = self.index.get(g)
            if pair is not None:
                idx, w = pair
                mass[idx] += w
        return np.log1p(mass.reshape(self.shape))


def prefixes(q):
    return {t[:4] for t in tokens(q) if t.isalpha()}


def vocabulary(rows):
    counts = Counter(t for r in rows for t in prefixes(r["query"]))
    return sorted(t for t, n in counts.items() if n >= 8)


def joint(q, v, words, strength):
    terms = prefixes(q)
    x = np.array([t in terms for t in words], np.float32)
    return np.concatenate(
        [v, x * (float(strength) / max(np.linalg.norm(x), 1))]
    ).astype(np.float32)


def network(model):
    return {k: model["new_" + k] for k in ("w", "U", "b", "V")}


class Enhanced(OriginalSearch):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.chars = CharIndex(self.docs)

    def inputs_new(self, q, v):
        text = expand_dates(q)
        lex, dense, sparse, _, _ = self.candidates(text, v)
        pref = top(sparse[1], K)
        chars = self.chars.overlap(text)
        total = chars.sum(1)
        char_ids = top(total, K)
        lists = [lex, pref[sparse[1][pref] > 0], dense, char_ids[total[char_ids] > 0]]
        return text, lists, sparse, chars

    def features_new(self, info, v, ids=None, without=-1):
        text, lists, sparse, chars = info
        combined = fuse(
            [a for i, a in enumerate(lists) if i != without], len(self.docs)
        )
        if ids is None:
            ids = np.flatnonzero(combined)
        x = self.features(text, v, ids, sparse, combined)
        x[:, 3] *= 0.75
        char = chars[ids]
        if without == 3:
            char = np.zeros_like(char)
        return ids, np.column_stack([x, char])

    def trace(self, q, v, model):
        info = self.inputs_new(q, v)
        ids, x = self.features_new(info, v)
        z = joint(info[0], v, model["qwords"].tolist(), model["strength"])
        return info, ids, x, z, network(model)

    def rank(self, q, v, model, experiments=False):
        runs = super().rank(q, v, model)
        runs["V6"] = runs.pop("Final")
        info, ids, x, z, p = self.trace(q, v, model)
        runs["Final"] = ids[top(score(x, z, p), K)]
        if experiments:
            for column, name in [(2, "NoCos"), (3, "NoRRF")]:
                masked = x.copy()
                masked[:, column] = 0
                runs[name] = ids[top(score(masked, z, p), K)]
            runs["NoQuery"] = ids[top(x @ p["w"], K)]
            for j, name in [(2, "NoIVF"), (3, "NoChar")]:
                reduced, feats = self.features_new(info, v, without=j)
                runs[name] = reduced[top(score(feats, z, p), K)]
            runs["Candidates"] = ids
        return runs
