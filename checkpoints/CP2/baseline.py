"""CP2. No model or evaluation-time query parser."""

from corpus import RESULTS, corpus
from dataset import queries
from metrics import metrics, table
from retrieval import BM25, top
from standings import export


def labels(r, index):
    return {
        index[d]: g for g, col in [(1, "partial"), (2, "exact")] for d in r[col].split()
    }


def run():
    RESULTS.mkdir(exist_ok=True)
    ds = corpus()
    export(ds)
    ix = {d.id: i for i, d in enumerate(ds)}
    bm = BM25(ds)
    rows = []
    pool = []
    for part in ["dev", "tune", "test", "fresh", "example", "public"]:
        for q in queries(part):
            a = bm.score(q["query"])
            ids = top(a, 200)
            ids = ids[a[ids] > 0]
            grades = labels(q, ix)
            assert grades
            rows.append([q["qid"], *metrics(ids, grades)])
            for pos, i in enumerate(ids[:10], 1):
                pool.append([q["qid"], pos, ds[i].id, grades.get(i, 0)])
    table("cp2_metrics.csv", ["qid", "nDCG@10", "AP@200", "RR@200"], rows)
    table("cp2_pool.csv", ["qid", "position", "doc_id", "grade"], pool)
    import hashlib
    import json

    import numpy as np

    from corpus import DATA, SEED

    public = [row for row in rows if row[0].startswith("public")]
    assert len(public) == 24
    records = [row for row in pool if row[0].startswith("public")]
    assert len(records) == 10 * len(public)
    audit = {
        "seed": SEED,
        "n": len(public),
        "judgments": len(records),
        "public_metrics": np.mean([z[1:] for z in public], axis=0).tolist(),
        "sha256": {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in (
                DATA / "public.tsv",
                RESULTS / "cp2_pool.csv",
                RESULTS / "cp2_metrics.csv",
            )
        },
    }
    (RESULTS / "cp2.json").write_text(json.dumps(audit, indent=2))
    print("CP2", len(pool), "judgments")


if __name__ == "__main__":
    run()
