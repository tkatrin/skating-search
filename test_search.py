import unittest
from types import SimpleNamespace

import numpy as np

from corpus import corpus
from metrics import metrics, paired
from retrieval import BM25, IVF, fuse, top
from standings import audit, endyear, key


class TestRetrieval(unittest.TestCase):
    def test_bm25(self):
        bm = BM25([SimpleNamespace(text=t) for t in ("a a", "a b", "b b")])
        self.assertAlmostEqual(bm.score("a")[0], np.log(1.6) * 5 / 3.5)
        self.assertEqual(list(top(bm.score("a"), 3)), [0, 1, 2])
        self.assertFalse(bm.score("unknown").any())

    def test_rrf(self):
        scores = fuse([np.array([2, 0]), np.array([1, 0])], 3)
        self.assertEqual(top(scores, 1)[0], 0)
        self.assertAlmostEqual(scores[0], 2 / 62)

    def test_subwords(self):
        from enhanced import CharIndex, grams, joint

        self.assertEqual(grams("мир"), grams("mir"))
        docs = [
            SimpleNamespace(fields=(w, "book"))
            for w in ["Konstantinova", "Johnson", "Yamamoto"]
        ]
        index = CharIndex(docs)
        scores = index.overlap("константиновой")
        self.assertEqual(0, int(scores[:, 0].argmax()))
        self.assertTrue(np.allclose(index.overlap("123.45"), 0))
        self.assertTrue(np.isfinite(joint("...", np.zeros(4), ["year"], 1.5)).all())

    def test_date_tokenization(self):
        from enhanced import expand_dates

        self.assertEqual(expand_dates("запись 05.02.23"), "запись 2023")
        self.assertEqual(expand_dates("около 123.45"), "около 123.45")
        self.assertEqual(expand_dates("31/02/2020"), "31/02/2020")

    def test_metrics(self):
        n, ap, rr = metrics([2, 1, 0], {0: 2, 1: 1})
        self.assertAlmostEqual(n, (1 / np.log2(3) + 1.5) / (3 + 1 / np.log2(3)))
        self.assertAlmostEqual(ap, (1 / 2 + 2 / 3) / 2)
        self.assertEqual(rr, 0.5)
        self.assertEqual(metrics([], {}), [0, 0, 0])
        self.assertEqual(paired(np.zeros(4))["p"], 1.0)

    def test_ivf(self):
        x = np.eye(16, dtype=np.float32)
        idx = IVF(x, clusters=4)
        q = np.arange(16, dtype=np.float32)
        ids, work = idx.search(q, 4, 10)
        np.testing.assert_array_equal(ids, top(x @ q, 10))
        self.assertEqual(work, 16)

    def test_gradient(self):
        from train import init, loss_grad

        rng = np.random.default_rng(20260605)
        p = {k: a.astype("float64") for k, a in init(4, 3, 5, rng).items()}
        x = rng.normal(size=(3, 2, 4))
        v = rng.normal(size=(3, 5))
        value, grad = loss_grad(p, x, v)
        self.assertTrue(np.isfinite(value))
        for k, a in p.items():
            for i in np.ndindex(a.shape):
                old = a[i]
                a[i] = old + 1e-5
                hi = loss_grad(p, x, v)[0]
                a[i] = old - 1e-5
                lo = loss_grad(p, x, v)[0]
                a[i] = old
                self.assertAlmostEqual(grad[k][i], (hi - lo) / 2e-5, places=7)

    def test_relevance_split(self):
        from dataset import key, queries, split

        years = {d.id: d.year for d in corpus()}
        used = {key(q["query"]) for q in queries("pilot")}
        for part, n in [("train", 4300), ("dev", 100), ("test", 500)]:
            rows = queries(part)
            self.assertEqual(len(rows), n)
            for q in rows:
                a, b = set(q["exact"].split()), set(q["partial"].split())
                self.assertTrue(a and not a & b)
                self.assertTrue(all(split(years[d]) == part for d in a | b))
                self.assertNotIn(key(q["query"]), used)
                used.add(key(q["query"]))
        self.assertEqual(len({q["exact"] for q in rows}), 500)
        self.assertEqual(sum(q["origin"] == "authored" for q in rows), 40)

    def test_field_equivalence(self):
        from engine import FieldIndex

        ix = FieldIndex(
            [
                SimpleNamespace(fields=("abcd", "тест")),
                SimpleNamespace(fields=("abcde", "тест")),
            ],
            [],
        )
        x = ix.overlap("abcd тест тест", np.array([1, 0]))
        self.assertAlmostEqual(x[0, 0], 0)
        self.assertAlmostEqual(x[1, 0], np.log(2))
        np.testing.assert_allclose(x[:, 2], np.log(2))


class TestData(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.docs = corpus()

    def test_two_scores(self):
        self.assertGreaterEqual(len(self.docs), 8173)
        self.assertEqual(
            len({(x.year, x.event, x.disc, x.name) for x in self.docs}), len(self.docs)
        )
        for d in self.docs:
            self.assertTrue(d.sp_score > 0 and d.fs_score > 0)
            self.assertAlmostEqual(d.total, d.sp_score + d.fs_score)
            self.assertTrue(d.source.startswith("https://") and " " not in d.source)
            if d.p:
                self.assertEqual(d.disc in "MW", True)
                for el in d.p["elements"]:
                    self.assertEqual(len(el[4]), 9)
                    self.assertTrue(all(-5 <= mark <= 5 for mark in el[4]))

    def test_protect_top10(self):
        rows = audit(self.docs)
        self.assertEqual(len(rows), 641)
        self.assertTrue(all(r["career"] > 0 for r in rows))
        self.assertGreaterEqual(sum(r["starts"] > 0 for r in rows), 607)
        for y in range(2011, 2027):
            for disc in "MWPD":
                self.assertGreaterEqual(
                    sum(int(r["season_end"]) == y and r["disc"] == disc for r in rows),
                    10,
                )
        self.assertEqual(key("Sui Wenjing / Han Cong"), key("Wenjing Sui / Cong Han"))
        self.assertEqual(key("Aljona Savchenko"), key("Aliona Savchenko"))
        self.assertEqual(
            endyear(next(d for d in self.docs if d.id == "2022-SA-M-01")), 2023
        )

    def test_examples(self):
        by_id = {d.id: d for d in self.docs}
        self.assertEqual(by_id["2024-WC-M-03"].gain, 16)
        self.assertEqual(by_id["2017-WC-M-01"].name, "Yuzuru Hanyu")
        self.assertIn("4A", by_id["2024-WC-M-01"].jumps)
        self.assertEqual(by_id["2021-WC-W-03"].rank, 3)
        self.assertEqual(by_id["2021-WC-W-03"].falls, 2)
        self.assertFalse(by_id["2021-WC-M-01"].fall)
        self.assertEqual(sum(d.p is not None for d in self.docs), 1149)

    def test_free_split(self):
        from dataset import key, queries, training_id, training_rows

        ids = {d.id for d in self.docs if training_id(d)}
        self.assertFalse(any(i.startswith("2018-OG-") for i in ids))
        self.assertEqual(len(training_rows()), 4300)
        train = training_rows() + queries("spoken")
        val = queries("dev") + queries("tune")
        test = (
            queries("test") + queries("fresh") + queries("example") + queries("public")
        )
        rows = train + val + test
        self.assertEqual(len(rows), len({key(q["query"]) for q in rows}))
        for qs, part in ((train, True), (val + test, False)):
            for q in qs:
                for doc in (q["exact"] + " " + q["partial"]).split():
                    self.assertEqual(doc in ids, part)

    def test_sources(self):
        self.assertEqual(sum(bool(d.notes) for d in self.docs), 169)
        for d in self.docs:
            for note, url in d.programs:
                self.assertIn(note, d.text)
                self.assertTrue(url.startswith("https://"))

    def test_catalog(self):
        from program_catalog import build_catalog

        entries = build_catalog(self.docs)
        self.assertEqual(len(entries), 444)
        self.assertEqual(sum(len(r[-1]) for r in entries if not r[0]), 613)
        by_id = {d.id: d for d in self.docs}
        for verified, year, disc, name, alias, nation, notes, ids in entries:
            self.assertTrue(
                all(endyear(by_id[i]) == year and by_id[i].disc == disc for i in ids)
            )
            if verified:
                self.assertEqual(notes, by_id[ids[0]].programs)
            else:
                self.assertFalse(
                    any(
                        "anythinggoe.com" in url
                        for i in ids
                        for _, url in by_id[i].programs
                    )
                )

    def test_ranker_uses_only_text(self):
        from engine import Search, lexicon

        docs = [
            SimpleNamespace(fields=(f"word{i}", "book"), text=f"word{i} book")
            for i in range(70)
        ]
        x = np.eye(70, dtype=np.float32)
        engine = Search(docs, x, lexicon(docs))
        _, _, ids, f = engine.inputs("word18", x[18])
        self.assertEqual(len(f), len(ids))
        self.assertTrue(np.all(np.isfinite(f)))
