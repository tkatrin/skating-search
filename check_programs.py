"""One known target per authored probe. No training or model selection on these questions."""

import csv

from corpus import DATA, RESULTS
from search import load


def run():
    with (DATA / "program_checks.tsv").open(encoding="utf-8") as f:
        questions = list(csv.DictReader(f, delimiter="\t"))
    engine, weights, encoder = load()
    index = {d.id: i for i, d in enumerate(engine.docs)}
    output = []
    for q in questions:
        target = q["doc_id"]
        doc = engine.docs[index[target]]
        assert doc.programs
        query = q["query"]
        runs = engine.rank(query, encoder.encode([query])[0], weights)
        ranks = [
            next((i for i, j in enumerate(runs[m], 1) if j == index[target]), 201)
            for m in ["BM25", "Offline", "Final", "V6"]
        ]
        output.append(
            [
                query,
                target,
                doc.name,
                doc.notes,
                doc.programs[0][1],
                *ranks,
                engine.docs[runs["Final"][0]].name,
            ]
        )
    with (RESULTS / "program_checks.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as f:
        w = csv.writer(f, delimiter=";")
        w.writerow(
            [
                "Вопрос",
                "ID",
                "Ожидаемый участник",
                "Данные",
                "Источник",
                "BM25",
                "Offline",
                "Final",
                "V6",
                "Первый в Final",
            ]
        )
        w.writerows(output)
    print(
        "Program probes",
        len(output),
        "hits@10 BM25, Offline, Final",
        [sum(r[i] <= 10 for r in output) for i in [5, 6, 7]],
    )


if __name__ == "__main__":
    run()
