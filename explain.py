"""Trace the actual reranker, with no qrels or benchmark question lookup."""

import argparse

import numpy as np

from engine import K, score
from retrieval import top
from search import load


def explain(system, text, n=5, details=False):
    engine, params, encoder = system
    v = encoder.encode([text])[0]
    _, ids, x, v, params_new = engine.trace(text, v, params)
    params = {**params, **params_new}
    w = params["w"] + np.tanh(v @ params["U"] + params["b"]) @ params["V"]
    z = score(x, v, params)
    terms = x * w
    cut = 4 + 4 * engine.fields.width
    parts = np.column_stack(
        [
            terms[:, :4],
            terms[:, 4:cut].sum(axis=1),
            terms[:, cut : -engine.fields.width].sum(axis=1),
            terms[:, -engine.fields.width :].sum(axis=1),
        ]
    )
    np.testing.assert_allclose(z, parts.sum(axis=1), atol=2e-5, rtol=1e-5)
    print("Кандидатов", len(ids))
    print(
        "Место | Документ | BM25 | Префикс | Косинус | RRF | Совпадения | Поле и токен | Части слов | Сумма | Участник"
    )
    names = (
        ["bm25", "prefix", "cosine", "rrf"]
        + [
            f"{key}[{i}]"
            for key in ("word", "prefix", "idf_word", "idf_prefix")
            for i in range(engine.fields.width)
        ]
        + [f"field[{col}]={token}" for col, token in params["vocab"]]
        + [f"grams[{i}]" for i in range(engine.fields.width)]
    )
    for r, j in enumerate(top(z, min(n, K)), 1):
        d = engine.docs[ids[j]]
        print(
            r, d.id, *[f"{a:+.4f}" for a in parts[j]], f"{z[j]:.4f}", d.name, sep=" | "
        )
        if details:
            for i in top(np.abs(terms[j]), len(names)):
                if terms[j, i] != 0:
                    print(
                        f"  {names[i]}  {x[j, i]:.5f} × {w[i]:+.5f} = {terms[j, i]:+.5f}"
                    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("query")
    parser.add_argument("-n", type=int, default=5)
    parser.add_argument("--details", action="store_true")
    args = parser.parse_args()
    explain(load(), args.query, args.n, args.details)
