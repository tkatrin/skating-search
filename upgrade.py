"""Model selection uses only the original two development slices."""

import csv

import numpy as np

from baseline import labels
from corpus import BUILD, RESULTS, corpus
from dataset import queries, training_id
from engine import K, score
from enhanced import Enhanced, joint, vocabulary
from metrics import metrics, table
from retrieval import top
from train import differences, fit


def run():
    model = dict(np.load(BUILD / "index.npz"))
    vocab = [(int(j), t) for j, t in model["vocab"]]
    docs = corpus()
    tr = np.array([i for i, d in enumerate(docs) if training_id(d)])
    vectors = np.load(BUILD / "docs.npy")
    with (RESULTS / "augmented.csv").open() as f:
        extra = list(csv.DictReader(f))
    rows = queries("train") + queries("spoken") + extra
    words = vocabulary(rows)
    print("queries", len(rows), "lexical dimensions", len(words), flush=True)
    embeddings = np.vstack(
        [np.load(BUILD / (part + ".npy")) for part in ["train", "spoken", "augmented"]]
    )
    small = Enhanced([docs[i] for i in tr], vectors[tr], vocab)
    differences_tr = differences(small, rows, embeddings, expanded=True)
    print("pairs", differences_tr.shape, flush=True)
    del small
    full = Enhanced(docs, vectors, vocab, model["centers"])
    ix = {d.id: i for i, d in enumerate(docs)}
    dev = queries("dev") + queries("tune")
    dv = np.vstack([np.load(BUILD / (p + ".npy")) for p in ["dev", "tune"]])
    cache = []
    old = []
    for q, v in zip(dev, dv, strict=True):
        info = full.inputs_new(q["query"], v)
        ids, x = full.features_new(info, v)
        g = labels(q, ix)
        cache.append((ids, x, g))
        _, _, idx, feats = full.inputs(q["query"], v)
        old.append(metrics(idx[top(score(feats, v, model), K)], g)[0])

    def summarize(a):
        return [float(np.mean(a[:100])), float(np.mean(a[100:]))]

    base = summarize(old)
    print("v6", base, np.mean(base), flush=True)
    trialrows = [["V6", "", int(model["epoch"]), *base, float(np.mean(base))]]
    best = -np.inf
    n = len(queries("train"))
    spoken = np.arange(n, n + len(queries("spoken")))
    # Each spoken record has total weight ten. No repeats in metric denominators.
    take = np.r_[np.arange(len(rows)), np.tile(spoken, 9)]
    logs = []
    for strength in [0.0, 0.6, 1.5]:
        zv = np.stack(
            [
                joint(q["query"], v, words, strength)
                for q, v in zip(dev, dv, strict=True)
            ]
        )
        z = np.stack(
            [
                joint(q["query"], v, words, strength)
                for q, v in zip(rows, embeddings, strict=True)
            ]
        )

        def validate(p):
            values = summarize(
                [
                    metrics(ids[top(score(x, v, p), K)], g)[0]
                    for (ids, x, g), v in zip(cache, zv, strict=True)
                ]
            )
            val = float(np.mean(values))
            trialrows.append(
                [
                    "V7",
                    strength,
                    4 * (1 + sum(r[1] == strength for r in trialrows)),
                    *values,
                    val,
                ]
            )
            return val

        p, hist, ep = fit(differences_tr[take], z[take], 64, validate)
        logs.extend([[strength, *r] for r in hist])
        quality = hist[ep - 1][-1]
        if quality > best:
            best = quality
            model.update({"new_" + k: a for k, a in p.items()})
            model.update(strength=strength, new_epoch=ep, qwords=np.array(words))
    table(
        "selection.csv",
        ["version", "lexical_scale", "epoch", "dev100", "tune16", "mean"],
        trialrows,
    )
    table("new_training.csv", ["lexical_scale", "epoch", "loss", "mean"], logs)
    for path in [BUILD / "index.npz", RESULTS / "ranker.npz"]:
        np.savez(path, **model)
    print("selected", model["strength"], model["new_epoch"], best)


if __name__ == "__main__":
    run()
