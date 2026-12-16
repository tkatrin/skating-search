"""Only data preparation. Searches cannot see the generated intents or the judgments."""

import csv

from corpus import DATA
from retrieval import tokens


def split(year):
    if year in (2014, 2019, 2022, 2025):
        return "test"
    if year in (2017, 2023):
        return "dev"
    return "train"


def read(name):
    with (DATA / name).open(encoding="utf-8") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def queries(part):
    return read(part + ".tsv")


def key(text):
    return " ".join(tokens(text))


# Hold out entire events, including potential negatives at those events.
HELD_EVENTS = {(2018, "OG"), (2018, "WC"), (2016, "EC")}


def training_id(doc):
    return split(doc.year) == "train" and (doc.year, doc.event) not in HELD_EVENTS


def training_rows():
    return queries("train")
