"""One document per completed competition entry. No query labels here."""

import csv
import json
import re
from pathlib import Path
from statistics import pstdev
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent
DATA, BUILD, RESULTS = (ROOT / p for p in ("data", "build", "results"))
SEED = 20260605
EVENTS = dict(
    WC="Чемпионат мира",
    EC="Чемпионат Европы",
    WJC="Юниорский чемпионат мира",
    SA="Skate America",
    SCI="Skate Canada",
    NHK="NHK Trophy",
)
EVENTS.update(
    OG="Олимпийские игры",
    TEB="Trophée Éric Bompard",
    COR="Кубок Ростелекома",
    COC="Кубок Китая",
    FRA="Internationaux de France",
    FIN="Гран-при Эспоо",
)
EVENTS["4CC"] = "Чемпионат четырёх континентов"
DISC = dict(M="Мужчины", W="Женщины", P="Спортивные пары", D="Танцы на льду")
COUNTRIES = dict(
    x.split("=")
    for x in [
        "Japan=Япония",
        "Russia=Россия",
        "Canada=Канада",
        "United States=США",
        "South Korea=Южная Корея",
        "Korea=Корея",
        "France=Франция",
        "China=Китай",
        "Italy=Италия",
        "Georgia=Грузия",
        "Germany=Германия",
        "Spain=Испания",
        "Finland=Финляндия",
        "Kazakhstan=Казахстан",
        "Belgium=Бельгия",
        "Switzerland=Швейцария",
        "Poland=Польша",
        "Ukraine=Украина",
        "Estonia=Эстония",
        "Uzbekistan=Узбекистан",
        "Great Britain=Великобритания",
        "Australia=Австралия",
        "Latvia=Латвия",
        "Hungary=Венгрия",
        "Czech Republic=Чехия",
        "Austria=Австрия",
        "Belarus=Беларусь",
        "Lithuania=Литва",
        "Netherlands=Нидерланды",
        "Israel=Израиль",
        "Armenia=Армения",
        "FSR=Россия",
    ]
)


def fields(d):
    """Text columns of a record. No query or relevance judgments here."""
    protocol = d.p or {}
    return (
        d.name + " " + d.alias,
        d.nation,
        d.meet,
        str(d.year),
        DISC[d.disc],
        d.notes,
        str(d.sp),
        str(d.fs),
        str(d.rank),
        str(d.sp_score),
        str(d.fs_score),
        str(d.total),
        str(protocol.get("tes", "")),
        str(protocol.get("pcs", "")),
        str(getattr(d, "falls", "")),
        " ".join(getattr(d, "jumps", [])),
    )


def load_meta(file, key):
    with (DATA / file).open(encoding="utf-8") as f:
        return {r[key]: r["text"] for r in csv.DictReader(f, delimiter="\t")}


def corpus():
    from collections import defaultdict

    programs = defaultdict(list)
    with (DATA / "programs.tsv").open(encoding="utf-8") as f:
        for record in csv.DictReader(f, delimiter="\t"):
            programs[record["doc_id"]].append((record["text"], record["source"]))
    venues = load_meta("venues.tsv", "event")
    names = load_meta("names.tsv", "name")
    prot = [
        json.loads(line)
        for line in (DATA / "free_skating.jsonl")
        .read_text(encoding="utf8")
        .splitlines()
    ]
    protocols = {p["doc_id"]: p for p in prot}
    assert len(protocols) == len(prot)
    with (DATA / "deductions.tsv").open(encoding="utf-8") as f:
        deductions = {r["doc_id"]: r for r in csv.DictReader(f, delimiter="\t")}
    assert deductions.keys() == protocols.keys()
    docs = []
    for file in ["SkateSearch_results_v1.csv", "additions.csv", "extra_starts.csv"]:
        f = (DATA / file).read_text(encoding="utf8").splitlines()
        for x in csv.DictReader(f):
            key = x["doc_id"]
            year, event, disc, r = key.split("-")
            name = x["skater_or_team"]
            d = SimpleNamespace(
                id=key,
                year=int(year),
                event=event,
                disc=disc,
                rank=int(r),
                name=name,
                alias=names.get(name, ""),
                meet=EVENTS[event]
                + " "
                + event
                + " "
                + venues.get(str(year) + "-" + event, ""),
                programs=programs.get(key, []),
                notes=" ".join(t for t, _ in programs.get(key, [])),
                country=x["country_or_team"],
                nation=COUNTRIES.get(x["country_or_team"], x["country_or_team"]),
                sp=int(x["first_rank"]),
                fs=int(x["free_rank"]),
                total=float(x["total_score"]),
                sp_score=float(x["first_score"]),
                fs_score=float(x["free_score"]),
                source=x["source_url"],
                p=protocols.get(key),
            )
            d.gain = d.sp - d.rank
            assert (
                d.rank == int(x.get("final_rank", r))
                and abs(d.total - d.sp_score - d.fs_score) < 0.001
            )
            if d.p:
                p = d.p
                assert abs(d.fs_score - p["tes"] - p["pcs"] - p["ded"]) < 0.001
                assert abs(sum(e[5] for e in p["elements"]) - p["tes"]) < 0.001
                d.jumps = re.findall(
                    r"(?<![a-zA-Z])(?:[234](?:Lz|Lo|A|T|S|F))",
                    " ".join(e[0] for e in p["elements"]),
                )
                d.quads = sum(j.startswith("4") for j in d.jumps)
                d.falls = int(deductions[key]["falls"])
                assert float(deductions[key]["deductions"].split()[-1]) == p["ded"]
                d.fall = d.falls > 0
                d.spread = sum(map(pstdev, p["components"].values())) / len(
                    p["components"]
                )
            d.fields = fields(d)
            d.text = ". ".join(
                filter(
                    None,
                    (
                        *d.fields[:6],
                        *[
                            label + " " + val
                            for label, val in zip(
                                (
                                    "место в первой программе",
                                    "место в произвольной",
                                    "итоговое место",
                                    "баллы за первую",
                                    "баллы за произвольную",
                                    "сумма",
                                    "техника",
                                    "компоненты",
                                    "падения",
                                    "прыжки",
                                ),
                                d.fields[6:],
                                strict=True,
                            )
                            if val
                        ],
                    ),
                )
            )
            docs.append(d)
    ids = {d.id for d in docs}
    assert len(ids) == len(docs) and protocols.keys() <= ids
    assert programs.keys() <= ids
    return sorted(docs, key=lambda d: d.id)
