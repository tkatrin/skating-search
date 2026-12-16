"""Preserve all published top-ten entries, including ties and missing starts."""

import csv
import re
from collections import defaultdict

from corpus import DATA, RESULTS, corpus
from retrieval import fold


def key(name):
    tokens = re.findall(
        "[a-z]+",
        fold(name)
        .replace("evgeniia lopareva", "evgenia lopareva")
        .replace("aljona savchenko", "aliona savchenko")
        .replace("ø", "o")
        .replace("ł", "l"),
    )
    return "".join(sorted(tokens))


def endyear(d):
    return d.year + int(
        d.event in {"SCI", "SA", "NHK", "TEB", "FRA", "FIN", "COR", "COC"}
    )


def audit(docs):
    exact = defaultdict(list)
    for d in docs:
        exact[d.disc, key(d.name)].append(d)
    with (DATA / "standings.tsv").open(encoding="utf8") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    for row in rows:
        entries = exact[row["disc"], key(row["name"])]
        current = [d for d in entries if endyear(d) == int(row["season_end"])]
        row.update(
            career=len(entries),
            starts=len(current),
            ids=" ".join(d.id for d in current),
        )
    return rows


def export(docs):
    rows = audit(docs)
    by_name = defaultdict(list)
    for d in docs:
        by_name[d.disc, key(d.name)].append(d)
        assert d.sp_score > 0 and d.fs_score > 0
    reference = {}
    for year in range(2011, 2027):
        for disc in "MWPD":
            places = {
                int(x["rank"])
                for x in rows
                if x["disc"] == disc and int(x["season_end"]) == year
            }
            assert places == (
                set(range(1, 11)) - ({7} if (year, disc) == (2011, "D") else set())
            ), (year, disc, places)
    for row in rows:
        year = int(row["season_end"])
        disc = row["disc"]
        name = key(row["name"])
        entries = by_name[disc, name]
        # Never pass off scores from a different season as a current start.
        assert entries, row["name"]
        same = [d for d in entries if endyear(d) == year]
        ref = same or [d for d in entries if endyear(d) < year]
        assert ref, row["name"]
        d = max(ref, key=lambda x: (endyear(x), x.total))
        row.update(
            example=d.id,
            example_season=endyear(d),
            first_score=d.sp_score,
            free_score=d.fs_score,
            total=d.total,
            score_source=d.source,
            season_check="",
        )
        if not same:
            category = {
                "M": "m",
                "P": "p",
                "D": "d",
                "W": ("w" if year == 2023 else "l"),
            }[disc]
            host = "results.isu.org" if year == 2024 else "www.isuresults.com"
            row["season_check"] = (
                f"https://{host}/isujsstat/sb{year - 1}-{year % 100:02d}/sbts{category}to.htm"
            )
        reference[year, disc, name] = int(row["rank"])
    RESULTS.mkdir(exist_ok=True)
    with (RESULTS / "top10.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with (RESULTS / "scores.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "doc_id",
                "season_end",
                "event",
                "discipline",
                "skater_or_team",
                "country",
                "world_standing_top10",
                "first_rank",
                "first_score",
                "free_rank",
                "free_score",
                "final_rank",
                "total",
                "free_TES",
                "free_PCS",
                "free_deductions",
                "free_falls",
                "mean_component_sd",
                "source",
                "protocol",
            ]
        )
        for d in docs:
            ws = reference.get((endyear(d), d.disc, key(d.name)), "")
            d.ws = ws
            w.writerow(
                [
                    d.id,
                    endyear(d),
                    d.event,
                    d.disc,
                    d.name,
                    d.country,
                    ws,
                    d.sp,
                    f"{d.sp_score:.2f}",
                    d.fs,
                    f"{d.fs_score:.2f}",
                    d.rank,
                    f"{d.total:.2f}",
                    *(
                        [
                            d.p["tes"],
                            d.p["pcs"],
                            d.p["ded"],
                            d.falls,
                            round(d.spread, 4),
                        ]
                        if d.p
                        else [""] * 5
                    ),
                    d.source,
                    d.p["url"] if d.p else "",
                ]
            )
    print(
        "Top 10:",
        len(rows),
        "entries,",
        sum(bool(r["starts"]) for r in rows),
        "with a start in the same season,",
        len(set((r["disc"], key(r["name"])) for r in rows)),
        "distinct names/teams",
    )
    return rows


if __name__ == "__main__":
    export(corpus())
