import csv

import numpy as np

from corpus import RESULTS, SEED
from retrieval import top


def metrics(order, labels):
    def dcg(grades):
        return sum((2**g - 1) / np.log2(i + 2) for i, g in enumerate(grades[:10]))

    grades = [labels.get(i, 0) for i in order]
    best = dcg(sorted(labels.values(), reverse=True))
    hits = [k for k, g in enumerate(grades, 1) if g > 0]
    ap = sum(n / r for n, r in enumerate(hits, 1)) / max(
        1, sum(g > 0 for g in labels.values())
    )
    return [dcg(grades) / best if best else 0, ap, 1 / hits[0] if hits else 0]


def paired(delta):
    rng = np.random.default_rng(SEED)
    null = np.concatenate(
        [(rng.choice([-1, 1], (1000, len(delta))) * delta).mean(1) for _ in range(50)]
    )
    p = (1 + np.sum(abs(null) >= abs(delta.mean()) - 1e-12)) / (len(null) + 1)
    ci = np.quantile(
        np.concatenate(
            [rng.choice(delta, (1000, len(delta))).mean(1) for _ in range(20)]
        ),
        [0.025, 0.975],
    )
    return dict(
        delta=float(delta.mean()),
        p=float(p),
        ci=ci.tolist(),
        wins=int((delta > 1e-10).sum()),
        losses=int((delta < -1e-10).sum()),
    )


def table(name, cols, rows):
    with (RESULTS / name).open("w", encoding="utf8", newline="") as f:
        out = csv.writer(f)
        out.writerow(cols)
        out.writerows(rows)


def benchmark(ivf, vs):
    truth = [set(top(ivf.x @ v, 10)) for v in vs]
    out = []
    for probe in [1, 2, 4, 8, 16, 32, 64]:
        runs = [ivf.search(v, probe, 10) for v in vs]
        recall = np.mean([len(set(ids) & gt) / 10 for (ids, _), gt in zip(runs, truth)])
        work = np.mean([n for _, n in runs])
        out.append([probe, float(recall), float(work), ivf.bytes()])
    assert out[-1][1] == 1
    return out
