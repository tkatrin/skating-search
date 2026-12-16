"""Additional authored questions. Scores cannot influence training or choice of checkpoint."""

import csv
import json

import numpy as np

from corpus import RESULTS
from dataset import key, queries, training_id
from metrics import metrics, paired, table
from search import load


def run():
    questions = queries("probes")
    seen = {
        key(r["query"])
        for part in [
            "train",
            "dev",
            "spoken",
            "tune",
            "public",
            "test",
            "example",
            "fresh",
        ]
        for r in queries(part)
    }
    with (RESULTS / "augmented.csv").open() as f:
        seen.update(key(q["query"]) for q in csv.DictReader(f))
    engine, weights, encoder = load()
    index = {d.id: i for i, d in enumerate(engine.docs)}
    methods = ["BM25", "V6", "Final"]
    results = []
    rows = []
    for q in questions:
        query = q["query"]
        assert key(query) not in seen
        seen.add(key(query))
        positives = {index[t]: 2 for t in q["exact"].split()}
        assert all(not training_id(engine.docs[i]) for i in positives)
        runs = engine.rank(query, encoder.encode([query])[0], weights)
        vals = [metrics(runs[m], positives)[0] for m in methods]
        results.append(vals)
        rows.append(
            [
                q["qid"],
                q["group"],
                query,
                q["exact"],
                *vals,
                *[engine.docs[runs[m][0]].id for m in methods],
                *[int(runs[m][0] in positives) for m in methods],
            ]
        )
    table(
        "probes.csv",
        [
            "qid",
            "group",
            "query",
            "targets",
            *methods,
            *[m + "_first" for m in methods],
            *[m + "_hit1" for m in methods],
        ],
        rows,
    )
    x = np.array(results)
    out = {}
    for group in ["all", "name", "medal", "context"]:
        mask = np.array([group == "all" or q["group"] == group for q in questions])
        out[group] = dict(zip(methods, x[mask].mean(0).tolist()))
    out["delta"] = paired(x[:, 2] - x[:, 1])
    (RESULTS / "probes.json").write_text(json.dumps(out, indent=2))
    print(out)


if __name__ == "__main__":
    run()
