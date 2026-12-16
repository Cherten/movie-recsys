"""Доля редких позитивов у соседей истории без штрафа за популярность.

Считает по уже сохраненным весам, без нового обучения и без тестового окна.
Ранкер заново не учится: в отчете только то, кто попал бы в первую сотню.

    python notebooks/05_neighbor_reach.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
DEPS = ROOT / ".pydeps"
if DEPS.exists():
    sys.path.append(str(DEPS))

import torch  # noqa: E402

from movie_recsys.baselines import evaluate_split  # noqa: E402
from movie_recsys.metrics import reach_report  # noqa: E402
from movie_recsys.prep import (  # noqa: E402
    build_catalog,
    build_demo_vocab,
    build_history,
    load_frames,
    log,
    positive_mask,
    windows_from_end,
)
from movie_recsys.report import dump_json  # noqa: E402
from movie_recsys.retriever import (  # noqa: E402
    Retriever,
    _log_pop,
    cpu_threads,
    history_neighbors,
    mix_pools,
    retrieve,
)
from movie_recsys.textvec import encode_items  # noqa: E402
from movie_recsys.validate import (  # noqa: E402
    RETRIEVE_POOL,
    day_number,
    find_root,
    positive_counts,
)

RANKER_DEPTH = 100
NEIGHBOR_QUOTAS = (20, 40)


def _pct(part: int, total: int) -> str:
    if not total:
        return "—"
    return f"{100.0 * part / total:.1f}%"


def _line(name: str, rare: dict) -> str:
    tail = rare["tail"]
    head = rare["head"]
    return (
        f"| {name} | {_pct(tail['in_retrieved'], tail['pairs'])} "
        f"| {_pct(tail['in_ranker'], tail['pairs'])} "
        f"| {_pct(head['in_retrieved'], head['pairs'])} "
        f"| {_pct(head['in_ranker'], head['pairs'])} |"
    )


def write_report(summary: dict, path: Path) -> None:
    rows = "\n".join(_line(name, rare) for name, rare in summary["sources"].items())
    text = (
        "# Соседи истории без штрафа за популярность\n"
        "\n"
        "Скрипт `notebooks/05_neighbor_reach.py`. Веса — замороженный прогон, "
        "обучение не повторялось. Тест 9–22 августа в прогон не входил. "
        "Ранкер заново не учился, поэтому десятка здесь не считается: "
        "ниже только доля позитивов валидации, которые попадают в пул и в первую сотню.\n"
        "\n"
        "Соседи — ближайшие тайтлы к последним 40 позитивам по скалярному произведению "
        "уже посчитанных векторов. Популярность из этого скора не вычитается. "
        "Смешанная сотня оставляет первые места ретриверу со штрафом и отдает "
        "хвост сотни соседям, которых в этой голове еще нет.\n"
        "\n"
        f"Редких пар {summary['tail_pairs']}, головных {summary['head_pairs']}. "
        "Пул обрезается до 500, первая сотня — то, что увидел бы ранкер.\n"
        "\n"
        "| Источник | Редкие, пул | Редкие, сотня | Голова, пул | Голова, сотня |\n"
        "| --- | ---: | ---: | ---: | ---: |\n"
        f"{rows}\n"
    )
    path.write_text(text, encoding="utf-8")


def main() -> None:
    root = find_root()
    log("читаю csv")
    interactions, users, items = load_frames(root / "data" / "data_original")
    bounds = windows_from_end(interactions["last_watch_dt"].max())
    interactions = interactions.loc[interactions["last_watch_dt"] < bounds["test_start"]].copy()
    catalog = build_catalog(items)
    demo = build_demo_vocab(users)
    before_val = interactions.loc[interactions["last_watch_dt"] < bounds["val_start"]].copy()
    val_positive = interactions.loc[
        (interactions["last_watch_dt"] >= bounds["val_start"]) & positive_mask(interactions)
    ]
    split = evaluate_split(before_val, val_positive, users, catalog)
    cpu_threads()
    device = torch.device("cpu")
    text = encode_items(catalog, root)
    model = Retriever(catalog, demo, text, _log_pop(catalog, positive_counts(before_val)))
    state = torch.load(root / "artifacts" / "retriever.pt", map_location=device, weights_only=True)
    model.load_state_dict(state)
    model.eval()
    table = build_history(before_val, catalog, positive_mask(before_val))
    users_personal = split["personal_ids"]
    cutoff = day_number(bounds["val_start"])
    log("пул ретривера со штрафом")
    base = retrieve(
        model, catalog, table, demo, users_personal, split["seen"], cutoff, RETRIEVE_POOL, device
    )
    log("пул ретривера без штрафа")
    no_pop = retrieve(
        model,
        catalog,
        table,
        demo,
        users_personal,
        split["seen"],
        cutoff,
        RETRIEVE_POOL,
        device,
        subtract_popularity=False,
    )
    with torch.no_grad():
        item_vecs = (
            model.item_vectors(torch.arange(len(catalog.item_ids), device=device)).cpu().numpy()
        )
    log("соседи последних позитивов")
    neighbors = history_neighbors(
        item_vecs, table, catalog, users_personal, split["seen"], RETRIEVE_POOL, device
    )
    empty: dict = {}
    sources = {
        "Ретривер, как в валидации": reach_report(base, empty, split, RANKER_DEPTH),
        "Ретривер без штрафа": reach_report(no_pop, empty, split, RANKER_DEPTH),
        "Соседи истории": reach_report(neighbors, empty, split, RANKER_DEPTH),
    }
    for quota in NEIGHBOR_QUOTAS:
        mixed = mix_pools(base, neighbors, users_personal, RANKER_DEPTH, quota)
        sources[f"Сотня: {RANKER_DEPTH - quota} ретривера и {quota} соседей"] = reach_report(
            mixed, empty, split, RANKER_DEPTH
        )
    summary = {
        "test_scored": False,
        "depth": RANKER_DEPTH,
        "pool": RETRIEVE_POOL,
        "history": 40,
        "tail_pairs": sources["Ретривер, как в валидации"]["tail"]["pairs"],
        "head_pairs": sources["Ретривер, как в валидации"]["head"]["pairs"],
        "sources": sources,
    }
    report_dir = root / "reports"
    dump_json(summary, report_dir / "neighbor_reach.json")
    write_report(summary, report_dir / "neighbor_reach.md")
    for name, rare in sources.items():
        tail = rare["tail"]
        log(
            f"{name}: редкие пул {tail['in_retrieved']}/{tail['pairs']}, "
            f"сотня {tail['in_ranker']}/{tail['pairs']}"
        )
    frozen_path = report_dir / "validation_summary.json"
    if frozen_path.exists():
        frozen = json.loads(frozen_path.read_text(encoding="utf-8"))
        frozen_tail = frozen.get("rare", {}).get("tail", {})
        recount = sources["Ретривер, как в валидации"]["tail"]
        if frozen_tail.get("in_ranker") != recount["in_ranker"]:
            log(
                "пересчет замороженного пула не совпал с validation_summary: "
                f"{recount['in_ranker']} против {frozen_tail.get('in_ranker')}"
            )


if __name__ == "__main__":
    main()
