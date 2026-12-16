"""Fit a separate lightweight model for browsers without Transformers."""

import csv

import numpy as np

from corpus import BUILD, RESULTS, corpus
from dataset import queries, training_id, training_rows
from engine import Search
from train import fit


def run():
    params = dict(np.load(BUILD / "index.npz"))
    vocab = [(int(j), t) for j, t in params["vocab"]]
    docs = corpus()
    idx = np.array([i for i, d in enumerate(docs) if training_id(d)])
    ds = [docs[i] for i in idx]
    eng = Search(ds, np.load(BUILD / "docs.npy")[idx], vocab)
    lookup = {d.id: i for i, d in enumerate(ds)}
    pairs = {}
    with (RESULTS / "pairs.csv").open() as f:
        for r in csv.DictReader(f):
            pairs.setdefault(r["qid"], []).append(
                [lookup[r["preferred"]], lookup[r["other"]]]
            )
    base = training_rows()
    train = base + queries("spoken")
    x = []
    for q in train:
        a = np.array(pairs[q["qid"]])
        ids, inv = np.unique(a.ravel(), return_inverse=True)
        features = eng.sparse_features(q["query"], ids)[inv].reshape(len(a), 2, -1)
        x.append(features[:, 0] - features[:, 1])
    take = np.r_[np.arange(len(base)), np.tile(np.arange(len(base), len(train)), 10)]
    p = fit(np.array(x)[take], np.zeros((len(take), 1), np.float32), 0)[0]
    params["offline"] = p["w"]
    for path in [BUILD / "index.npz", RESULTS / "ranker.npz"]:
        np.savez(path, **params)


if __name__ == "__main__":
    run()
