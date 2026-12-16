"""One fixed evaluation. Labels are accessible only to the evaluator."""

import csv
import json
from collections import Counter, defaultdict
from itertools import product

import numpy as np

from baseline import labels
from corpus import BUILD, DISC, EVENTS, RESULTS, corpus
from dataset import queries
from enhanced import Enhanced as Search
from metrics import benchmark, metrics, paired, table


def run():
    docs = corpus()
    ix = {d.id: i for i, d in enumerate(docs)}
    p = dict(np.load(BUILD / "index.npz"))
    engine = Search(
        docs,
        np.load(BUILD / "docs.npy"),
        [(int(j), t) for j, t in p["vocab"]],
        p["centers"],
    )
    vs = np.vstack(
        [
            np.load(BUILD / (part + ".npy"))
            for part in ("test", "fresh", "example", "public")
        ]
    )
    test = queries("test") + queries("fresh") + queries("example") + queries("public")
    anchor = defaultdict(list)
    with (RESULTS / "cp2_pool.csv").open() as f:
        for r in csv.DictReader(f):
            anchor[r["qid"]].append((r["doc_id"], int(r["grade"])))
    audit, stages, blocks = [], [], defaultdict(float)
    rows = []
    tops = []
    pool = []
    review = []
    scores = defaultdict(list)
    groups = {
        "program": "Музыка и костюмы",
        "person": "Имена",
        "event": "Турниры",
        "story": "Перемены мест",
        "protocol": "Протоколы",
    }

    def show(d):
        return f"{d.name} · {EVENTS[d.event]} {d.year} · {DISC[d.disc]} · №{d.rank} ({d.total:.2f})"

    for q, v in zip(test, vs, strict=True):
        k = q["qid"]
        g = labels(q, ix)
        union = set()
        runs = engine.rank(q["query"], v, p, experiments=True)
        candidates = runs.pop("Candidates")
        if q["origin"] == "public":
            gold = {i for i in g if g[i] == 2}
            stages.append(
                [
                    k,
                    len(gold),
                    len(candidates),
                    *[
                        len(gold & set(o))
                        for o in (
                            runs["BM25"],
                            runs["MiniLM"],
                            candidates,
                            runs["Final"][:10],
                        )
                    ],
                ]
            )
        assert [(docs[i].id, g.get(i, 0)) for i in runs["BM25"][:10]] == anchor[k]
        for m, order in runs.items():
            assert len(set(order[:10])) == min(10, len(order))
            grades = [g.get(i, 0) for i in order[:10]]
            values = [*metrics(order, g), int(2 in grades[:1]), int(2 in grades)]
            scores[m].append(values)
            rows.append([k, q["group"], q["origin"], m, *values])
            union.update(order[:10])
            tops.extend(
                [k, m, j, docs[i].id, g.get(i, 0)] for j, i in enumerate(order[:10], 1)
            )
        pool.extend(
            [k, docs[i].id, g.get(i, 0), int(i in union)]
            for i in sorted(union | set(g))
        )
        ids = runs["Final"]
        if q["origin"] == "public":
            key = tuple(sorted({t.rsplit("-", 2)[0] for t in q["exact"].split()}))
            blocks[key] += scores["Final"][-1][0] - scores["BM25"][-1][0]
            ranks = [{i: j for j, i in enumerate(o[:10], 1)} for o in runs.values()]
            for i in sorted(union | set(g)):
                d = docs[i]
                audit.append(
                    [
                        k,
                        q["query"],
                        q["source"],
                        q["criterion"],
                        d.id,
                        d.name,
                        d.year,
                        EVENTS[d.event],
                        DISC[d.disc],
                        d.rank,
                        d.sp_score,
                        d.fs_score,
                        d.total,
                        d.source,
                        g.get(i, 0),
                        int(i in union),
                        *[r.get(i, "") for r in ranks],
                    ]
                )
        review.append(
            [
                k,
                groups[q["group"]],
                {
                    "authored": "Свободная",
                    "public": "Опубликованная",
                    "generated": "Шаблон",
                }[q["origin"]],
                q["query"],
                q["criterion"],
                *[
                    " | ".join(show(docs[ix[d]]) for d in q[key].split())
                    for key in ["exact", "partial"]
                ],
                show(docs[ids[0]]),
                g.get(ids[0], 0),
                next((r for r, i in enumerate(ids, 1) if g.get(i) == 2), ">200"),
                *[
                    f"{scores[m][-1][0]:.4f}".replace(".", ",")
                    for m in ["Final", "BM25"]
                ],
                " | ".join(str(g.get(i, 0)) for i in ids[:10]),
                docs[ids[0]].source,
            ]
        )
    table(
        "stages.csv",
        [
            "qid",
            "targets",
            "candidates",
            "bm25_hits",
            "ivf_hits",
            "union_hits",
            "final10_hits",
        ],
        stages,
    )
    with (RESULTS / "SkateSearch_public.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as f:
        w = csv.writer(f, delimiter=";")
        w.writerow(
            [
                "ID",
                "Вопрос",
                "Источник вопроса",
                "Критерий",
                "doc_id",
                "Имя",
                "Год",
                "Турнир",
                "Дисциплина",
                "Место",
                "Короткая",
                "Произвольная",
                "Сумма",
                "Результаты",
                "Оценка",
                "В пуле",
                *runs,
            ]
        )
        w.writerows(audit)
    with (RESULTS / "SkateSearch_566.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as f:
        w = csv.writer(f, delimiter=";")
        w.writerow(
            [
                "ID",
                "Тема",
                "Формулировка",
                "Запрос",
                "Критерий",
                "Точные ответы (2)",
                "Частичные (1)",
                "Первый результат",
                "Оценка первого",
                "Позиция первого точного",
                "nDCG@10 Final",
                "nDCG@10 BM25",
                "Оценки топ-10",
                "Источник первого",
            ]
        )
        w.writerows(review)
    cols = ["nDCG@10", "AP@200", "RR@200", "exact@1", "any_exact@10"]
    table("queries.csv", ["qid", "group", "origin", "method", *cols], rows)
    table("search_top10.csv", ["qid", "method", "rank", "doc_id", "grade"], tops)
    table("pool.csv", ["qid", "doc_id", "grade", "in_top10_pool"], pool)
    scores = {m: np.asarray(x) for m, x in scores.items()}
    slices = {
        "public": list(range(542, len(test))),
        "original": list(range(500)),
        "fresh": list(range(500, 540)),
        "programs": list(range(500, 524)),
        "other_fresh": list(range(524, 540)),
        "demo": [540, 541],
    }
    for key in ["person", "event", "story", "protocol", "authored", "generated"]:
        slices[key] = [
            i for i, q in enumerate(test[:500]) if key in (q["group"], q["origin"])
        ]
    report = {
        k: {m: s[ids].mean(0).tolist() for m, s in scores.items()}
        for k, ids in slices.items()
    }
    table(
        "metrics.csv",
        ["slice", "n", "method", "nDCG@10", "MAP@200", "MRR@200", *cols[3:]],
        [[k, len(slices[k]), m, *v] for k, ms in report.items() for m, v in ms.items()],
    )
    stats = {
        k: {
            m: paired(scores["Final"][slices[k], 0] - scores[m][slices[k], 0])
            for m in ["BM25", "Linear", "Templates", "V6"]
        }
        for k in ["public", "original", "fresh", "authored"]
    }
    for m in scores:
        assert len(scores[m]) == len(test)
    delta = scores["Final"][slices["public"], 0] - scores["V6"][slices["public"], 0]
    grouped = defaultdict(float)
    for i, d in zip(slices["public"], delta, strict=True):
        grouped[
            tuple(sorted({t.rsplit("-", 2)[0] for t in test[i]["exact"].split()}))
        ] += d
    signs_v6 = np.array(list(product([-1, 1], repeat=len(grouped))))
    stats["public"]["V6"]["block_p"] = float(
        np.mean(
            np.abs(signs_v6 @ np.array(list(grouped.values())))
            >= abs(sum(grouped.values())) - 1e-12
        )
    )
    ivf = benchmark(engine.ivf, vs[:500])
    table("ivf.csv", ["nprobe", "recall@10", "scanned", "bytes"], ivf)
    ivfp = benchmark(engine.ivf, vs[slices["public"]])
    table("ivf_public.csv", ["nprobe", "recall@10", "scanned", "bytes"], ivfp)
    signs = np.array(list(product([-1, 1], repeat=len(blocks))))
    diffs = np.array(list(blocks.values()))
    block_p = float(np.mean(abs(signs @ diffs) >= abs(diffs.sum()) - 1e-12))
    summary = dict(
        public_grades=Counter(r[14] for r in audit if r[15]),
        public_extra=sum(1 - r[15] for r in audit),
        blocks=len(blocks),
        block_p=block_p,
        ivf_public=ivfp,
        metrics=report,
        paired=stats,
        ivf=ivf,
        grades=Counter(row[2] for row in pool if row[3]),
        pool_size=sum(r[3] for r in pool),
        extra=sum(1 - r[3] for r in pool),
    )
    (RESULTS / "summary.json").write_text(json.dumps(summary, indent=2))
    print(stats["public"], block_p)


if __name__ == "__main__":
    run()
