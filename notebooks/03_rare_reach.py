"""Доля редких позитивов, которые доходят до ранкера и до десятки.

Считает по уже сохраненным весам, без нового обучения и без тестового окна.

    python notebooks/03_rare_reach.py

Дописывает ключ rare в reports/validation_summary.json и пересобирает отчет.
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
from catboost import CatBoostRanker  # noqa: E402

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
from movie_recsys.rankers import (  # noqa: E402
    RANKER_POOL,
    build_ranker_batch,
    order_lists,
    predict_catboost,
)
from movie_recsys.report import dump_json, write_report  # noqa: E402
from movie_recsys.retriever import Retriever, _log_pop, cpu_threads, retrieve  # noqa: E402
from movie_recsys.textvec import encode_items  # noqa: E402
from movie_recsys.validate import (  # noqa: E402
    RETRIEVE_POOL,
    day_number,
    find_root,
    positive_counts,
    served_from_primary,
)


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
    log("пул на валидации")
    pools = retrieve(
        model,
        catalog,
        table,
        demo,
        split["personal_ids"],
        split["seen"],
        day_number(bounds["val_start"]),
        RETRIEVE_POOL,
        device,
    )
    with torch.no_grad():
        item_vecs = (
            model.item_vectors(torch.arange(len(catalog.item_ids), device=device)).cpu().numpy()
        )
    batch = build_ranker_batch(
        split["personal_ids"],
        pools,
        split["relevant"],
        table,
        catalog,
        demo,
        item_vecs,
        RANKER_POOL,
    )
    booster = CatBoostRanker()
    booster.load_model(str(root / "artifacts" / "catboost.cbm"))
    lists = served_from_primary(order_lists(batch, predict_catboost(booster, batch)), split)
    rare = reach_report(pools, lists, split, RANKER_POOL)
    summary_path = root / "reports" / "validation_summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    summary["rare"] = rare
    dump_json(summary, summary_path)
    write_report(summary, root / "reports" / "validation.md")
    tail = rare["tail"]
    head = rare["head"]
    log(
        "редкие пары "
        f"{tail['pairs']}: пул {tail['in_retrieved']}, "
        f"ранкер {tail['in_ranker']}, десятка {tail['in_ten']}"
    )
    log(
        "голова пары "
        f"{head['pairs']}: пул {head['in_retrieved']}, "
        f"ранкер {head['in_ranker']}, десятка {head['in_ten']}"
    )


if __name__ == "__main__":
    main()
