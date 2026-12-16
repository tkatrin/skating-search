"""Synthetic questions from training rows only. Never imported by the search service."""

import csv
from collections import defaultdict

import numpy as np

from corpus import BUILD, EVENTS, RESULTS, SEED, corpus
from dataset import key, queries, training_id
from encoder import Encoder

DISCIPLINES = {
    "W": [
        "женщины",
        "у девушек",
        "в женском одиночном",
        "одиночницы",
        "женское катание",
    ],
    "M": [
        "мужчины",
        "у парней",
        "в мужском одиночном",
        "одиночники",
        "мужское катание",
    ],
    "P": ["пары", "спортивные пары", "у пар", "в парном катании", "парники"],
    "D": ["танцы на льду", "танцоры", "в танцах", "танцевальные дуэты", "танцы"],
}
ABBR = {"WC": "ЧМ", "EC": "ЧЕ", "OG": "ОИ", "WJC": "ЮЧМ", "4CC": "4CC"}
# These are question generators with known answers. No scoring is performed here.
PROMPTS = [
    (
        "rank",
        [1],
        [
            "кому досталось золото",
            "кто выиграл",
            "кто чемпион",
            "назовите победителя",
            "кто взял первое место",
            "кто победил по сумме",
        ],
    ),
    (
        "rank",
        [1, 2, 3],
        [
            "кто занял первые три места",
            "все медалисты",
            "кто призёры",
            "у кого медали",
            "назовите тройку лучших",
            "итоговый пьедестал",
            "кому достались награды",
        ],
    ),
    ("rank", [2], ["кто второй", "кому досталась серебряная медаль", "у кого серебро"]),
    ("rank", [3], ["кто на третьем месте", "бронзовый призёр", "кто выиграл бронзу"]),
    (
        "sp",
        [1],
        [
            "кто лидировал после короткой",
            "победа в короткой программе",
            "у кого лучший результат в первом сегменте",
        ],
    ),
    (
        "fs",
        [1],
        [
            "кто выиграл произвольную",
            "победитель второй части",
            "какой результат был лучшим в произвольной программе",
        ],
    ),
    (
        "sp",
        [1, 2, 3],
        [
            "первая тройка после короткой",
            "лидеры первой части",
            "кто в тройке в короткой программе",
        ],
    ),
    ("fs", [1, 2, 3], ["три лучших в произвольной", "кто в тройке за второй прокат"]),
]


def generate():
    data = defaultdict(list)
    for d in corpus():
        if training_id(d):
            data[d.year, d.event, d.disc].append(d)
    rng = np.random.default_rng(SEED)

    def pick(values):
        return values[rng.integers(len(values))]

    seen = {key(r["query"]) for part in ["train", "spoken"] for r in queries(part)}
    rows = []

    def add(parts, targets, kind):
        rng.shuffle(parts)
        query = (
            pick(["", "", "фигурное катание ", "результаты по фигурному катанию "])
            + pick([" ", ", ", ". ", " — "]).join(parts)
            + "?"
        )
        if key(query) not in seen:
            seen.add(key(query))
            rows.append(
                dict(
                    qid=f"aug{len(rows) + 1:05d}",
                    query=query,
                    exact=" ".join(d.id for d in targets),
                    partial="",
                    kind=kind,
                )
            )

    for (year, event, disc), docs in sorted(data.items()):

        def tournament():
            title = pick([EVENTS[event], ABBR.get(event, EVENTS[event])])
            return title + pick([" ", "-"]) + str(year)

        for column, ranks, words in PROMPTS:
            targets = [d for d in docs if getattr(d, column) in ranks]
            if len(targets) == len(ranks):
                add(
                    [tournament(), pick(DISCIPLINES[disc]), pick(words)],
                    targets,
                    column,
                )
        for i in rng.choice(len(docs), min(3, len(docs)), replace=False):
            d = docs[i]
            name = d.name
            add(
                [
                    tournament(),
                    name,
                    pick(
                        [
                            "какое место",
                            "как выступили",
                            "сколько набрали",
                            "какие оценки",
                        ]
                    ),
                ],
                [d],
                "name",
            )
        for d in docs:
            if d.notes:
                # A short contiguous fragment of the training description, with an unambiguous owner.
                words = d.notes.split()
                for _ in range(3):
                    start = int(rng.integers(max(1, len(words) - 3)))
                    frag = " ".join(words[start : start + 4]).strip(" .,")
                    if sum(key(frag) in key(a.notes) for a in docs) == 1:
                        add(
                            [
                                tournament(),
                                pick(DISCIPLINES[disc]),
                                frag,
                                pick(
                                    ["кто катался", "ищу выступление", "помню только"]
                                ),
                            ],
                            [d],
                            "program",
                        )
    return rows


def save():
    rows = generate()
    with (RESULTS / "augmented.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print("New training questions", len(rows), flush=True)
    np.save(BUILD / "augmented.npy", Encoder().encode([r["query"] for r in rows]))


if __name__ == "__main__":
    save()
