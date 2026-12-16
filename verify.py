"""Reconcile CP2, judgments, training pairs and published metrics."""

import csv
import hashlib
import json
from collections import Counter, defaultdict

import numpy as np

from corpus import DATA, RESULTS, SEED, corpus
from dataset import queries, training_id
from metrics import metrics


def rows(name):
    with (RESULTS / name).open(encoding="utf-8-sig") as f:
        yield from csv.DictReader(f)


def run():
    docs = corpus()
    train = {d.id for d in docs if training_id(d)}
    public = {q["qid"]: q for q in queries("public")}
    assert len(public) >= 20 and len({q["source"] for q in public.values()}) == len(
        public
    )
    allowed = {q["qid"] for part in ["train", "spoken"] for q in queries(part)}
    counts = Counter()
    for r in rows("pairs.csv"):
        assert r["preferred"] in train and r["other"] in train
        assert int(r["preferred_grade"]) > int(r["other_grade"])
        counts[r["qid"]] += 1
    assert counts == Counter({q: 16 for q in allowed})
    from dataset import key

    extended = list(rows("augmented.csv"))
    assert len(extended) == 3919
    for r in extended:
        assert set(r["exact"].split()) <= train
    allq = [
        key(q["query"])
        for part in [
            "train",
            "spoken",
            "dev",
            "tune",
            "test",
            "fresh",
            "public",
            "example",
            "probes",
        ]
        for q in queries(part)
    ] + [key(q["query"]) for q in extended]
    assert len(allq) == len(set(allq))
    ids = allowed | {r["qid"] for r in extended}
    expanded_counts = Counter()
    for r in rows("new_pairs.csv"):
        assert r["preferred"] in train and r["other"] in train
        assert int(r["preferred_grade"]) > int(r["other_grade"])
        expanded_counts[r["qid"]] += 1
    assert expanded_counts == Counter({q: 16 for q in ids})
    winner = max(
        (r for r in rows("selection.csv") if r["version"] == "V7"),
        key=lambda r: float(r["mean"]),
    )
    with np.load(RESULTS / "ranker.npz") as p:
        assert float(p["strength"]) == float(winner["lexical_scale"])
        assert int(p["new_epoch"]) == int(winner["epoch"])
    print(
        "Verified",
        len(ids),
        "distinct training questions and",
        sum(expanded_counts.values()),
        "new preference pairs",
    )
    cp = json.loads((RESULTS / "cp2.json").read_text())
    assert cp["seed"] == SEED and cp["judgments"] == len(public) * 10
    for name, digest in cp["sha256"].items():
        assert (
            hashlib.sha256(
                ((DATA if name.endswith(".tsv") else RESULTS) / name).read_bytes()
            ).hexdigest()
            == digest
        )
    summary = json.loads((RESULTS / "summary.json").read_text())
    scores = summary["metrics"]["public"]
    np.testing.assert_allclose(scores["BM25"][:3], cp["public_metrics"])
    grades = {}
    for qid, q in public.items():
        positives = {
            i: g for g, key in [(1, "partial"), (2, "exact")] for i in q[key].split()
        }
        assert positives and not set(positives) & train
        grades[qid] = positives
    orders = defaultdict(list)
    pooled = set()
    for r in rows("search_top10.csv"):
        k = r["qid"]
        if k in public:
            i = r["doc_id"]
            assert int(r["grade"]) == grades[k].get(i, 0)
            order = orders[k, r["method"]]
            assert int(r["rank"]) == len(order) + 1 and i not in order
            order.append(i)
            pooled.add((k, i))
    assert pooled == {
        (r["qid"], r["doc_id"])
        for r in rows("pool.csv")
        if r["qid"] in public and r["in_top10_pool"] == "1"
    }
    for m in scores:
        assert all(len(orders[k, m]) == 10 for k in public)
        values = [metrics(orders[k, m], grades[k])[0] for k in public]
        np.testing.assert_allclose(np.mean(values), scores[m][0])
    assert (RESULTS / "SkateSearch.html").is_file()
    print(
        "Verified",
        len(public),
        "public questions,",
        len(pooled),
        "pooled judgments,",
        sum(counts.values()),
        "training pairs",
    )


if __name__ == "__main__":
    run()
