"""An inspectable comparison of the two frozen runs including regressions."""

import csv
from collections import defaultdict

from corpus import DISC, EVENTS, RESULTS, corpus
from dataset import queries
from metrics import metrics


def rows(name):
    with (RESULTS / name).open(encoding="utf-8-sig") as f:
        yield from csv.DictReader(f)


def run():
    docs = {d.id: d for d in corpus()}

    def show(idx):
        d = docs[idx]
        return f"{d.name} · {EVENTS[d.event]} {d.year} · {DISC[d.disc]} · №{d.rank}"

    ranks = defaultdict(list)
    for r in rows("search_top10.csv"):
        ranks[r["qid"], r["method"]].append(r["doc_id"])
    names = {
        "public": "Опубликованные",
        "probes": "Дополнительные 36",
        "example": "Примеры с платьем",
        "test": "Прежние 500",
        "fresh": "Свободные 40",
    }
    check = {r["qid"]: r for r in rows("probes.csv")}
    output = []
    for part in names:
        for q in queries(part):
            k = q["qid"]
            g = {
                i: v
                for v, col in [(1, "partial"), (2, "exact")]
                for i in q.get(col, "").split()
            }
            first = []
            scores = []
            for method in ["V6", "Final"]:
                if part == "probes":
                    first.append(check[k][method + "_first"])
                    scores.append(float(check[k][method]))
                else:
                    order = ranks[k, method]
                    first.append(order[0])
                    scores.append(metrics(order, g)[0])
            change = scores[1] - scores[0]
            output.append(
                [
                    names[part],
                    k,
                    q["query"],
                    " | ".join(show(t) for t in q["exact"].split()),
                    *[show(t) for t in first],
                    *[g.get(t, 0) for t in first],
                    *[f"{v:.4f}".replace(".", ",") for v in [*scores, change]],
                    q.get("source", ""),
                    *[docs[t].source for t in first],
                ]
            )
    with (RESULTS / "SkateSearch_compare.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as f:
        w = csv.writer(f, delimiter=";")
        w.writerow(
            [
                "Набор",
                "ID",
                "Запрос",
                "Точные ответы",
                "Первый V6",
                "Первый V7",
                "Оценка V6",
                "Оценка V7",
                "nDCG@10 V6",
                "nDCG@10 V7",
                "Изменение",
                "Источник вопроса",
                "Результат V6",
                "Результат V7",
            ]
        )
        w.writerows(output)
    print("Side-by-side comparison", len(output))


if __name__ == "__main__":
    run()
