"""Interactive retrieval. Uses frozen weights, never reads the evaluation queries."""

import argparse

import numpy as np

from corpus import BUILD, DISC, EVENTS, corpus
from encoder import Encoder
from enhanced import Enhanced as Search
from train import signature


def load():
    docs = corpus()
    if not (BUILD / "index.npz").exists() or not (BUILD / "docs.npy").exists():
        raise SystemExit("Сначала запустите python reproduce.py")
    with np.load(BUILD / "index.npz") as f:
        model = dict(f)
    if str(model["signature"]) != signature([d.text for d in docs]):
        raise SystemExit("Изменились карточки, пересоберите индекс")
    return (
        Search(
            docs,
            np.load(BUILD / "docs.npy"),
            [(int(j), t) for j, t in model["vocab"]],
            model["centers"],
        ),
        model,
        Encoder(),
    )


def search(system, q, method="Final", n=10):
    engine, w, enc = system
    ids = engine.rank(q, enc.encode([q])[0], w)[method]
    return [engine.docs[i] for i in ids[:n]]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("query", nargs="?")
    parser.add_argument(
        "--method",
        choices=["V6", "Templates", "Linear", "MiniLM", "BM25", "RRF", "Final"],
        default="Final",
    )
    parser.add_argument("-n", type=int, default=10)
    parser.add_argument("--sources", action="store_true")
    args = parser.parse_args()
    system = load()
    while True:
        try:
            q = (
                args.query
                if args.query is not None
                else input("\nSkateSearch · запрос (Enter для выхода) > ")
            )
        except (KeyboardInterrupt, EOFError):
            break
        if not q.strip():
            break
        for position, d in enumerate(search(system, q, args.method, max(1, args.n)), 1):
            print(
                f"\n{position:2}. {d.name} · {d.nation}  /  {EVENTS[d.event]} {d.year} · {DISC[d.disc]}"
            )
            print(
                f"    Первая часть {d.sp_score:.2f} (#{d.sp})    Произвольная {d.fs_score:.2f} (#{d.fs})    Итого {d.total:.2f} (#{d.rank})"
            )
            for note, url in d.programs:
                print("    ", note, url if args.sources else "")
            if d.p:
                print(
                    f"    TES {d.p['tes']:.2f}   PCS {d.p['pcs']:.2f}   SD компонентов {d.spread:.2f}   Четверных попыток {d.quads}   Падений {d.falls}"
                )
                print(
                    "    "
                    + "  ".join(
                        e[0] + (" [F]" if "F" in e[1] else "") for e in d.p["elements"]
                    )
                )
            else:
                print("    Детального протокола в корпусе нет")
            if args.sources:
                print("   ", d.source, d.p["url"] if d.p else "")
        if args.query is not None:
            break


if __name__ == "__main__":
    main()
