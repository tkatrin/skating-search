"""Export course deliverables from this run. No submission timestamps are inferred."""

import csv
import hashlib
import json
import shutil

from corpus import DATA, RESULTS, ROOT, SEED, corpus
from dataset import queries


def save_csv(path, columns, lines):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f, delimiter=";")
        writer.writerow(columns)
        writer.writerows(lines)


def read(name):
    with (RESULTS / name).open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def build():
    base = ROOT / "checkpoints"
    cp1, cp2, cp3, cp4 = [base / f"CP{i}" for i in range(1, 5)]
    for p in (cp1, cp2, cp3, cp4):
        p.mkdir(exist_ok=True, parents=True)
    public = queries("public")
    group = {r["qid"]: r for r in public}
    docs = {d.id: d for d in corpus()}
    stats = json.loads((RESULTS / "summary.json").read_text())
    anchor = json.loads((RESULTS / "cp2.json").read_text())
    assert anchor["seed"] == SEED and anchor["n"] == len(public)
    save_csv(
        cp1 / "questions.csv",
        ["ID", "Запрос", "Публикация"],
        [(k, q["query"], q["source"]) for k, q in group.items()],
    )
    save_csv(
        cp1 / "corpus.csv",
        [
            "ID",
            "Спортсмены",
            "Страна",
            "Год",
            "Турнир",
            "Дисциплина",
            "Баллы 1",
            "Баллы 2",
            "Итог",
            "Место",
            "Источник",
        ],
        [
            [
                d.id,
                d.name,
                d.country,
                d.year,
                d.event,
                d.disc,
                d.sp_score,
                d.fs_score,
                d.total,
                d.rank,
                d.source,
            ]
            for d in docs.values()
        ],
    )
    (cp1 / "README.md").write_text(
        f"""# CP1 · Постановка и вопросы

Ищем выступление фигуриста или дуэта по свободному тексту. Документ объединяет обе части одного старта, баллы, место и источник. Поиск может вернуть несколько релевантных карточек, например всех призёров в дисциплине. Нужны данные о спортсменах, турнирах, программах и деталях прокатов.

В corpus.csv перечислены {len(docs)} стартов за 2010–2026 годы. Тексты для индекса собирает corpus.py из каталога data полного проекта. Описание источников находится в SOURCES.md. В questions.csv содержатся {len(public)} опубликованных вопроса со ссылками. Они отобраны по наличию ответа в архиве. Преобладают вопросы о турнирах и призёрах.
""",
        encoding="utf8",
    )
    shutil.copyfile(DATA / "SOURCES.md", cp1 / "SOURCES.md")
    for p in (
        DATA / "public.tsv",
        RESULTS / "cp2.json",
        RESULTS / "cp2_metrics.csv",
        RESULTS / "cp2_pool.csv",
    ):
        shutil.copyfile(p, cp2 / p.name)
    first = [r for r in read("cp2_pool.csv") if r["qid"] in group]
    assert len(first) == len(group) * 10
    save_csv(
        cp2 / "public_top10.csv",
        [
            "ID",
            "Вопрос",
            "Позиция BM25",
            "Документ",
            "Участник",
            "Оценка",
            "Критерий",
            "Результат",
        ],
        [
            [
                r["qid"],
                group[r["qid"]]["query"],
                r["position"],
                r["doc_id"],
                docs[r["doc_id"]].name,
                r["grade"],
                group[r["qid"]]["criterion"],
                docs[r["doc_id"]].source,
            ]
            for r in first
        ],
    )
    for src, out in [
        ("retrieval.py", "retrieval.py"),
        ("metrics.py", "metrics.py"),
        ("baseline.py", "baseline.py"),
    ]:
        shutil.copyfile(ROOT / src, cp2 / out)
    shutil.copyfile(RESULTS / "SkateSearch_public.csv", cp2 / "final_pool.csv")
    n, a, r = anchor["public_metrics"]
    (cp2 / "README.md").write_text(
        f"""# CP2 · Судейский набор и BM25

Для 24 вопросов из public.tsv результаты BM25 составляют nDCG@10 {n:.6f}, MAP@200 {a:.6f}, MRR@200 {r:.6f}. Файл public_top10.csv содержит 240 позиций. В cp2_metrics.csv и cp2_pool.csv есть все наборы, для основной оценки выбираются ID с префиксом public. SHA-256 исходных файлов приведены в cp2.json.

В exact перечислены точные ответы с оценкой 2. В partial перечислены частичные ответы с оценкой 1. Остальные получают 0. Решение определяется отдельным критерием в criterion. Эталоны подготовлены с помощью ИИ по результатам турниров. Второй независимой разметки нет.

В контрольном запуске baseline.py формирует эти файлы до расчёта эмбеддингов. Позже добавляется final_pool.csv с объединением первых десяток всех вариантов и дополнительными известными положительными примерами. Этот файл относится к итоговой проверке. Для пересчёта запустите python baseline.py в корне полного проекта. Три файла кода здесь даны для просмотра и зависят от модулей проекта.
""",
        encoding="utf8",
    )
    data = stats["metrics"]["public"]
    save_csv(
        cp3 / "comparison.csv",
        ["Метод", "nDCG@10", "MAP@200", "MRR@200", "Разница nDCG к BM25"],
        [[m, *v[:3], v[0] - n] for m, v in data.items()],
    )
    for name in [
        "training.csv",
        "selection.csv",
        "probes.json",
        "probes.csv",
        "new_training.csv",
        "ivf_public.csv",
        "ranker.npz",
        "summary.json",
        "program_checks.csv",
    ]:
        shutil.copyfile(RESULTS / name, cp3 / name)
    (cp3 / "README.md").write_text(
        f"""# CP3 · Нейронный поиск

Используются два индекса BM25, замороженный MiniLM через IVF и символьный индекс. RRF учитывает позиции. RankNet обучается на парах и предсказывает веса признаков для конкретного запроса. Для 24 опубликованных вопросов nDCG@10 меняется с {n:.4f} у BM25 до {data["Final"][0]:.4f} у Final. Разница {data["Final"][0] - n:+.4f}. Отдельный MiniLM получил {data["MiniLM"][0]:.4f}. Подробности и абляции приведены в comparison.csv.

ranker.npz содержит параметры ранжировщика, словарь и центры IVF. Для работы нужны также корпус, эмбеддинги документов и MiniLM. Обучение v6 фиксируется в training.csv, а v7 в new_training.csv. Выбор модели приведён в selection.csv. Файл program_checks.csv относится к отдельным составленным примерам на новые программы и костюмы. Позиция 201 означает отсутствие в первых 200 результатах.
""",
        encoding="utf8",
    )
    (cp4 / "README.md").write_text(
        """# CP4 · Итог

Для сдачи используется весь проект SkateSearch_v7. В корне найдите README.md, SkateSearch.pdf, исходный код и reproduce.py. В data/public.tsv лежит судейский набор. В results/SkateSearch_public.csv приведены оценки. Для демонстрации после сборки выполните python app.py.

На очной защите комиссия предлагает три вопроса. Время вместе с рассказом о результатах ограничено десятью минутами. Подготовка приведена в DEMO.md полного проекта. Эта папка не подтверждает прохождение защиты или предыдущих этапов.
""",
        encoding="utf8",
    )
    (base / "README.md").write_text(
        """# Контрольные точки SkateSearch

[Правила проекта на GitHub Pages](https://levshaazz.github.io/deep-learning-for-search-summer-2026/ru/assignments/project-search/)

| Этап | Ориентир в регламенте | Что открыть |
|---|---|---|
| CP1 | 2-я неделя проекта | [Постановка и 24 вопроса](CP1/README.md) |
| CP2 | 4-я неделя, обязательный этап | [Судейский набор, метрики BM25 и выдачи](CP2/README.md) |
| CP3 | 6-я неделя | [Нейронный поиск и сравнение](CP3/README.md) |
| CP4 | Финал | [Что сдавать и показывать](CP4/README.md) |

Здесь собраны материалы текущей версии. Они не подтверждают даты сдачи и не заменяют защиту. Порядок запуска в reproduce.py и контрольные суммы можно проверить локально. Перечень файлов и их SHA-256 записаны в manifest.json.
""",
        encoding="utf8",
    )
    hashes = {
        str(p.relative_to(base)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(base.rglob("*"))
        if p.is_file() and p.name != "manifest.json" and not p.name.startswith(".")
    }
    (base / "manifest.json").write_text(json.dumps(hashes, indent=2))
    print("Checkpoint files", len(hashes))


if __name__ == "__main__":
    build()
