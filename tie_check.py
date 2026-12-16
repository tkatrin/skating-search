"""Check sensitivity to the document ID tie break, holding trained weights and IVF centers fixed."""

import numpy as np

from baseline import labels
from corpus import BUILD, SEED, corpus
from dataset import queries
from enhanced import Enhanced as Search
from metrics import metrics, table


def run():
    documents = corpus()
    x = np.load(BUILD / "docs.npy")
    vectors = np.load(BUILD / "public.npy")
    params = dict(np.load(BUILD / "index.npz"))
    vocab = [(int(j), t) for j, t in params["vocab"]]
    orders = [np.arange(len(documents))]
    rng = np.random.default_rng(SEED)
    orders.extend(rng.permutation(len(documents)) for _ in range(10))
    out = []
    for j, perm in enumerate(orders):
        docs = [documents[i] for i in perm]
        ix = {d.id: i for i, d in enumerate(docs)}
        engine = Search(docs, x[perm], vocab, params["centers"])
        scores = []
        for q, v in zip(queries("public"), vectors, strict=True):
            ranks = engine.rank(q["query"], v, params)
            g = labels(q, ix)
            scores.append([metrics(ranks[m], g)[0] for m in ["BM25", "Final"]])
        out.append([j, *np.mean(scores, axis=0)])
    table("ties.csv", ["permutation", "BM25", "Final"], out)
    print(out[0], np.min(out[1:], axis=0), np.max(out[1:], axis=0))


if __name__ == "__main__":
    run()
