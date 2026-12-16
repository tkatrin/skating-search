"""Generate a local, self-contained view of the score and season tables."""

import csv
import json

import numpy as np

from corpus import BUILD, DISC, EVENTS, RESULTS, ROOT, corpus
from dataset import queries
from program_catalog import export_catalog
from standings import endyear, export


def build():
    docs = corpus()
    rows = export(docs)

    def row(d):
        return [
            d.name,
            d.alias,
            d.nation,
            d.year,
            d.event,
            d.disc,
            d.sp,
            d.sp_score,
            d.fs,
            d.fs_score,
            d.rank,
            d.total,
            d.ws,
            d.source,
            d.p["url"] if d.p else "",
            endyear(d),
            d.id,
            " ".join(e[0] for e in d.p["elements"]) if d.p else "",
            dict(
                falls=d.falls,
                quads=d.quads,
                jumps=d.jumps,
                tes=d.p["tes"],
                pcs=d.p["pcs"],
                spread=d.spread,
                ded=d.p["ded"],
            )
            if d.p
            else None,
            d.text,
            d.fields,
            d.programs,
        ]

    index = {d.id: i for i, d in enumerate(docs)}
    ranks = [
        [
            int(r["season_end"]),
            r["disc"],
            int(r["rank"]),
            r["name"],
            index[r["example"]],
            r["starts"],
            r["source"],
            [index[s] for s in r["ids"].split()],
            r["as_of"],
        ]
        for r in rows
    ]
    data = json.dumps(
        [EVENTS, DISC, [row(d) for d in docs], ranks, export_catalog(docs)],
        ensure_ascii=False,
        separators=(",", ":"),
    ).replace("</", "<\\/")
    with np.load(BUILD / "index.npz") as f:
        from engine import FieldIndex

        ix = FieldIndex(docs, [(int(j), t) for j, t in f["vocab"]])
        w = f["offline"]
        weights = json.dumps(
            [
                w[: 2 + 4 * ix.width].tolist(),
                (ix.words @ w[2 + 4 * ix.width :]).tolist(),
            ]
        )
    tests = {}
    for q in (
        queries("test") + queries("fresh") + queries("example") + queries("public")
    ):
        tests[q["qid"]] = [
            q["qid"],
            q["group"],
            q["origin"],
            q["query"],
            q["criterion"],
            *[[index[d] for d in q[key].split()] for key in ["exact", "partial"]],
            {
                m: []
                for m in "Final V6 NoChar BM25 MiniLM RRF Templates Linear Offline NoCos NoQuery NoIVF NoRRF".split()
            },
            {},
            q.get("source", ""),
        ]
    for name in ["search_top10", "queries"]:
        with (RESULTS / (name + ".csv")).open(encoding="utf8") as f:
            for r in csv.DictReader(f):
                item = tests[r["qid"]]
                m = r["method"]
                if m not in item[7]:
                    continue
                if name == "queries":
                    item[8][m] = float(r["nDCG@10"])
                else:
                    item[7][m].append(index[r["doc_id"]])
    review = json.dumps(
        list(tests.values()), ensure_ascii=False, separators=(",", ":")
    ).replace("</", "<\\/")
    html = (ROOT / "table.html").read_text(encoding="utf8")
    (RESULTS / "SkateSearch.html").write_text(
        html.replace("/*SEARCH*/", (ROOT / "browser.js").read_text(encoding="utf8"))
        .replace("/*W*/null", weights)
        .replace("/*DATA*/null", data)
        .replace("/*REVIEW*/null", review),
        encoding="utf8",
    )


if __name__ == "__main__":
    build()
