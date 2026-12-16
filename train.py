"""Pairwise neural RankNet. Frozen MiniLM features, NumPy forward and backward."""

import hashlib
from collections import defaultdict

import numpy as np

from baseline import labels
from corpus import BUILD, RESULTS, SEED, corpus
from dataset import queries, training_id, training_rows
from encoder import REV
from engine import K, Search, lexicon, score
from metrics import metrics, table
from retrieval import top


def signature(texts):
    return hashlib.sha256((REV + "\n" + "\n".join(texts)).encode()).hexdigest()


def differences(engine, examples, vs, expanded=False):
    rng = np.random.default_rng(SEED)
    by_id = {d.id: i for i, d in enumerate(engine.docs)}
    same = defaultdict(list)
    for i, d in enumerate(engine.docs):
        same[d.year, d.event, d.disc].append(i)
    delta = []
    pairs = []
    for r, v in zip(examples, vs, strict=True):
        q = r["query"]
        g = labels(r, by_id)
        pos = np.array(sorted(i for i in g if g[i] == 2))
        part = np.array(sorted(i for i in g if g[i] == 1), dtype=int)
        d = engine.docs[pos[0]]
        if expanded:
            info = engine.inputs_new(q, v)
            near = np.setdiff1d(np.concatenate([a[:24] for a in info[1]]), list(g))
        else:
            lex, dense, bm, rrf, _ = engine.candidates(q, v)
            near = np.setdiff1d(np.r_[lex[:40], dense[:40]], list(g))
        others = np.setdiff1d(same[d.year, d.event, d.disc], list(g))
        random = np.setdiff1d(engine.all_ids, list(g))

        def pick(pool, k):
            pool = pool if len(pool) else random
            return rng.choice(pool, k, replace=len(pool) < k)

        good = pick(pos, 16)
        bad = np.r_[pick(near, 6), pick(others, 6), pick(random, 4)]
        if len(part):
            bad[-2:] = pick(part, 2)
            good[-4:-2] = pick(part, 2)
        assert all(g[i] > g.get(j, 0) for i, j in zip(good, bad))
        ids, inv = np.unique(np.r_[good, bad], return_inverse=True)
        if expanded:
            x = engine.features_new(info, v, ids)[1][inv]
        else:
            x = engine.features(q, v, ids, bm, rrf)[inv]
        delta.append(x[:16] - x[16:])
        pairs.extend(
            [r["qid"], engine.docs[i].id, engine.docs[j].id, g[i], g.get(j, 0)]
            for i, j in zip(good, bad)
        )
    table(
        "new_pairs.csv" if expanded else "pairs.csv",
        ["qid", "preferred", "other", "preferred_grade", "other_grade"],
        pairs,
    )
    return np.stack(delta)


def init(n, h, d, rng):
    scale = lambda a, b: rng.normal(0, np.sqrt(2 / (a + b)), (a, b)).astype("float32")
    return dict(
        w=np.zeros(n, "float32"), U=scale(d, h), b=np.zeros(h, "float32"), V=scale(h, n)
    )


def loss_grad(p, x, v, l2=0.00002):
    h = np.tanh(v @ p["U"] + p["b"])
    weights = p["w"] + h @ p["V"]
    z = np.einsum("qkf,qf->qk", x, weights)
    loss = np.logaddexp(0, -z).mean() + l2 / 2 * sum(np.sum(a * a) for a in p.values())
    dz = -np.exp(-np.logaddexp(0, z)) / z.size
    dw = np.einsum("qk,qkf->qf", dz, x)
    dh = (dw @ p["V"].T) * (1 - h * h)
    grad = dict(w=dw.sum(0), V=h.T @ dw, b=dh.sum(0), U=v.T @ dh)
    return float(loss), {k: g + l2 * p[k] for k, g in grad.items()}


def fit(x, v, hidden, evaluate=None, epochs=24):
    rng = np.random.default_rng(SEED)
    params = init(x.shape[-1], hidden, v.shape[1], rng)
    m = {k: np.zeros_like(a) for k, a in params.items()}
    s = {k: a.copy() for k, a in m.items()}
    step = 0
    history = []
    best = -np.inf
    for epoch in range(1, epochs + 1):
        order = rng.permutation(len(x))
        losses = []
        for start in range(0, len(order), 96):
            ids = order[start : start + 96]
            loss, grad = loss_grad(params, x[ids], v[ids])
            losses.append(loss)
            step += 1
            for k, g in grad.items():
                m[k] = 0.9 * m[k] + 0.1 * g
                s[k] = 0.999 * s[k] + 0.001 * g * g
                params[k] -= (
                    0.009
                    * (m[k] / (1 - 0.9**step))
                    / (np.sqrt(s[k] / (1 - 0.999**step)) + 1e-8)
                )
        ndcg = ""
        if epoch in {4, 8, 12, 16, 20, epochs} and evaluate:
            ndcg = evaluate(params)
            print("epoch", epoch, "loss", np.mean(losses), "dev", ndcg, flush=True)
            if ndcg > best:
                best = ndcg
                chosen = {k: a.copy() for k, a in params.items()}
                selected = epoch
        history.append([epoch, np.mean(losses), ndcg])
    return (chosen, history, selected) if evaluate else (params, history, epochs)


def run():
    docs = corpus()
    x = np.load(BUILD / "docs.npy")
    tr = np.array([i for i, d in enumerate(docs) if training_id(d)])
    ds = [docs[i] for i in tr]
    vocab = lexicon(ds)
    print(len(vocab), "learned terms", len(ds), "training starts")
    eng = Search(ds, x[tr], vocab)
    basic = training_rows()
    extra = queries("spoken")
    lookup = {
        r["qid"]: v
        for r, v in zip(queries("train"), np.load(BUILD / "train.npy"), strict=True)
    }
    v = np.vstack(
        [np.stack([lookup[r["qid"]] for r in basic]), np.load(BUILD / "spoken.npy")]
    )
    dif = differences(eng, basic + extra, v)
    print("differences", dif.shape, flush=True)
    full = Search(docs, x, vocab)
    ix = {d.id: i for i, d in enumerate(docs)}
    dev = queries("dev") + queries("tune")
    dv = np.vstack([np.load(BUILD / (part + ".npy")) for part in ("dev", "tune")])
    cache = [
        (full.inputs(q["query"], z), z, labels(q, ix))
        for q, z in zip(dev, dv, strict=True)
    ]

    def val(params):
        values = np.array(
            [
                metrics(ids[top(score(feats, z, params), K)], g)[0]
                for (_, _, ids, feats), z, g in cache
            ]
        )
        return float((values[:100].mean() + values[100:].mean()) / 2)

    n = len(basic)
    base, basehist, epochbase = fit(dif[:n], v[:n], 64, val)
    # Balance the small open-ended set without counting repetitions as new examples.
    take = np.r_[np.arange(n), np.tile(np.arange(n, len(v)), 10)]
    p, hist, ep = fit(dif[take], v[take], 64, val)
    p.update({"base_" + k: a for k, a in base.items()})
    p["linear"] = fit(dif[take], v[take], 0)[0]["w"]
    table(
        "training.csv",
        ["mode", "epoch", "loss", "dev_ndcg"],
        [
            [name, *r]
            for name, h in [("Templates", basehist), ("Final", hist)]
            for r in h
        ],
    )
    for path in [BUILD / "index.npz", RESULTS / "ranker.npz"]:
        np.savez(
            path,
            **p,
            centers=full.ivf.centers,
            epoch=ep,
            base_epoch=epochbase,
            vocab=np.asarray([(str(j), t) for j, t in vocab]),
            signature=signature([d.text for d in docs]),
        )
    print("selected", ep, epochbase)


if __name__ == "__main__":
    run()
