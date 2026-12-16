import numpy as np

from corpus import BUILD, corpus
from dataset import queries
from encoder import Encoder


def run():
    BUILD.mkdir(exist_ok=True)
    enc = Encoder()
    for name in [
        "train",
        "dev",
        "test",
        "spoken",
        "fresh",
        "tune",
        "example",
        "public",
    ]:
        np.save(
            BUILD / (name + ".npy"), enc.encode([r["query"] for r in queries(name)])
        )
    np.save(BUILD / "docs.npy", enc.encode([d.text for d in corpus()]))


if __name__ == "__main__":
    run()
