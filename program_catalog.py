"""Event evidence and season announcements remain separate by construction."""

import csv
from collections import defaultdict

from corpus import DATA, DISC, EVENTS, RESULTS
from retrieval import fold
from standings import endyear, key


def build_catalog(docs):
    lookup = defaultdict(list)
    entries = []
    for d in docs:
        lookup[
            endyear(d), d.disc, key(d.name), {"ROC": "Russia"}.get(d.country, d.country)
        ].append(d)
        if d.programs:
            entries.append(
                [1, endyear(d), d.disc, d.name, d.alias, d.nation, d.programs, [d.id]]
            )
    with (DATA / "season_music.tsv").open(encoding="utf-8") as f:
        seen = set()
        for row in csv.DictReader(f, delimiter="\t"):
            year, disc, name = int(row["season_end"]), row["disc"], row["name"]
            k = year, disc, key(name), row["country"]
            assert k not in seen and k in lookup, k
            seen.add(k)
            matches = lookup[k]
            assert len({fold(d.name) for d in matches}) == 1
            d = matches[0]
            segments = ["РТ", "ПТ"] if disc == "D" else ["КП", "ПП"]
            note = " · ".join(
                f"{seg} {row[col]}"
                for seg, col in zip(segments, ["short", "free"])
                if row[col]
            )
            assert note and row["source"].startswith("https://anythinggoe.com/")
            entries.append(
                [
                    0,
                    year,
                    disc,
                    d.name,
                    d.alias,
                    d.nation,
                    [(note, row["source"])],
                    [r.id for r in matches],
                ]
            )
    return sorted(entries, key=lambda r: (-r[0], -r[1], r[2], r[3]))


def export_catalog(docs):
    records = build_catalog(docs)
    byid = {d.id: d for d in docs}
    with (RESULTS / "SkateSearch_programs.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as f:
        w = csv.writer(f, delimiter=";")
        w.writerow(
            [
                "Статус",
                "Сезон",
                "Дисциплина",
                "Имя",
                "Вариант имени",
                "Страна",
                "Турнир",
                "Программа и костюм",
                "Источник описания",
                "ID стартов для справки",
                "Источник результата",
            ]
        )
        for event, year, disc, name, alias, nation, notes, ids in records:
            d = byid[ids[0]]
            w.writerow(
                [
                    "Выступление" if event else "Анонс сезона",
                    f"{year - 1}/{year % 100:02d}",
                    DISC[disc],
                    name,
                    alias,
                    nation,
                    f"{EVENTS[d.event]} {d.year}" if event else "",
                    " ".join(t for t, u in notes),
                    " ".join(u for t, u in notes),
                    " ".join(ids),
                    d.source if event else "",
                ]
            )
    print("Program records", len(records), "event specific", sum(r[0] for r in records))
    return records
