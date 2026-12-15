"""Дообучает верхние слои e5 и заново считает редкие тайтлы на валидации.

Тестовое окно 9–22 августа отбрасывается до любого обучения. Отчет замороженного
прогона не перезаписывается.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import torch

from movie_recsys.baselines import evaluate_split, score_method
from movie_recsys.metrics import reach_report
from movie_recsys.prep import (
    build_catalog,
    build_demo_vocab,
    build_history,
    load_frames,
    log,
    positive_mask,
    windows_from_end,
)
from movie_recsys.rankers import (
    RANKER_POOL,
    build_ranker_batch,
    order_lists,
    predict_catboost,
    predict_mlp,
    train_catboost,
    train_mlp,
)
from movie_recsys.report import dump_json
from movie_recsys.retriever import _log_pop, cpu_threads, retrieve, train_retriever
from movie_recsys.text_tune import UNFREEZE_LAYERS, tuned_item_vectors
from movie_recsys.validate import (
    RETRIEVE_POOL,
    day_number,
    find_root,
    positive_counts,
    retrieval_recall,
    served_from_primary,
    to_builtin,
)


def _share(part: int, total: int) -> str:
    if not total:
        return "—"
    return f"{100.0 * part / total:.1f}%"


def _write_report(summary: dict, path: Path, baseline: dict) -> None:
    rare = summary["rare"]
    tail = rare["tail"]
    head = rare["head"]
    recall = summary["retriever_recall"]["100"]
    lines = [
        "# Дообучение текста на GPU",
        "",
        f"Скрипт `notebooks/04_gpu_train.py`. Верхние {UNFREEZE_LAYERS} слоя multilingual-e5-small",
        "дообучены на позитивах до 12 июля 2021. Тест 9–22 августа в прогон не входил.",
        "Дальше ретривер и ранкеры учатся заново на этих векторах, с теми же окнами,",
        "что и замороженный прогон. Рабочий список по-прежнему общий топ:",
        "этот счет пороги приемки не закрывает.",
        "",
        "## Редкие тайтлы",
        "",
        "Редкий позитив — позитив валидации вне топ-100 до 26 июля.",
        "Ранкер видит первые 100 кандидатов.",
        "",
        "| Группа | Пар | Дошли до ретривера | Дошли до ранкера | Попали в десятку |",
        "| --- | ---: | ---: | ---: | ---: |",
        (
            f"| Редкие | {tail['pairs']} | {_share(tail['in_retrieved'], tail['pairs'])} | "
            f"{_share(tail['in_ranker'], tail['pairs'])} | "
            f"{_share(tail['in_ten'], tail['pairs'])} |"
        ),
        (
            f"| Голова | {head['pairs']} | {_share(head['in_retrieved'], head['pairs'])} | "
            f"{_share(head['in_ranker'], head['pairs'])} | "
            f"{_share(head['in_ten'], head['pairs'])} |"
        ),
        "",
        (
            f"У замороженного e5 до ранкера доходило {baseline['tail_ranker']:.1%} редких пар, "
            f"до всего пула {baseline['tail_pool']:.1%}. "
            f"Recall@100 был {baseline['recall@100']:.3f}, "
            f"сейчас {recall['recall']:.3f}."
        ),
        "",
        f"Персональный NDCG@10 CatBoost — {summary['catboost_ndcg@10']:.3f}.",
        "Сравнение с общим топом 0.162 и порогом 0.178 остается на этом же окне",
        "и тест не заменяет.",
        "",
        f"Время прогона — {summary['runtime_min']} мин. Устройство — {summary['device']}.",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def _frozen_baseline(root: Path) -> dict:
    baseline = {"tail_ranker": 0.149, "tail_pool": 0.190, "recall@100": 0.398}
    path = root / "reports" / "validation_summary.json"
    if not path.exists():
        return baseline
    summary = json.loads(path.read_text(encoding="utf-8"))
    rare = summary.get("rare")
    if rare and rare["tail"]["pairs"]:
        tail = rare["tail"]
        baseline["tail_ranker"] = tail["in_ranker"] / tail["pairs"]
        baseline["tail_pool"] = tail["in_retrieved"] / tail["pairs"]
    recall = summary.get("retriever", {}).get("recall", {}).get("100", {})
    if "recall" in recall:
        baseline["recall@100"] = float(recall["recall"])
    return baseline


def main() -> None:
    import time

    if not torch.cuda.is_available():
        raise SystemExit("Нужен GPU. В Colab: Среда выполнения → Сменить среду → T4.")
    started = time.perf_counter()
    device = torch.device("cuda")
    cpu_threads()
    root = find_root()
    baseline = _frozen_baseline(root)
    log("читаю csv")
    interactions, users, items = load_frames(root / "data" / "data_original")
    bounds = windows_from_end(interactions["last_watch_dt"].max())
    expected = {
        "ranker_start": pd.Timestamp("2021-07-12"),
        "val_start": pd.Timestamp("2021-07-26"),
        "test_start": pd.Timestamp("2021-08-09"),
    }
    for key, stamp in expected.items():
        if bounds[key] != stamp:
            raise SystemExit(f"Граница {key} равна {bounds[key]}, ожидалась {stamp}")
    interactions = interactions.loc[interactions["last_watch_dt"] < bounds["test_start"]].copy()
    catalog = build_catalog(items)
    demo = build_demo_vocab(users)
    before_rank = interactions.loc[interactions["last_watch_dt"] < bounds["ranker_start"]].copy()
    rank_positive = interactions.loc[
        (interactions["last_watch_dt"] >= bounds["ranker_start"])
        & (interactions["last_watch_dt"] < bounds["val_start"])
        & positive_mask(interactions)
    ]
    before_val = interactions.loc[interactions["last_watch_dt"] < bounds["val_start"]].copy()
    val_positive = interactions.loc[
        (interactions["last_watch_dt"] >= bounds["val_start"]) & positive_mask(interactions)
    ]
    train_table = build_history(before_rank, catalog, positive_mask(before_rank))
    text = tuned_item_vectors(
        catalog,
        train_table,
        _log_pop(catalog, positive_counts(before_rank)),
        root,
        device,
    )
    model = train_retriever(
        catalog,
        demo,
        text,
        train_table,
        positive_counts(before_rank),
        day_number(bounds["ranker_start"]),
        device,
    )
    artifacts = root / "artifacts"
    artifacts.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), artifacts / "retriever_tuned.pt")
    with torch.no_grad():
        item_vecs = (
            model.item_vectors(torch.arange(len(catalog.item_ids), device=device)).cpu().numpy()
        )
    rank_split = evaluate_split(before_rank, rank_positive, users, catalog)
    log("пул на окне ранкера")
    rank_pools = retrieve(
        model,
        catalog,
        train_table,
        demo,
        rank_split["personal_ids"],
        rank_split["seen"],
        day_number(bounds["ranker_start"]),
        RETRIEVE_POOL,
        device,
    )
    train_batch = build_ranker_batch(
        rank_split["personal_ids"],
        rank_pools,
        rank_split["relevant"],
        train_table,
        catalog,
        demo,
        item_vecs,
        RANKER_POOL,
    )
    mean, std = _scale(train_batch)
    network = train_mlp(train_batch, mean, std, device)
    torch.save(network.state_dict(), artifacts / "list_mlp_tuned.pt")
    booster = train_catboost(train_batch)
    booster.save_model(str(artifacts / "catboost_tuned.cbm"))
    del train_batch, rank_pools

    split = evaluate_split(before_val, val_positive, users, catalog)
    val_table = build_history(before_val, catalog, positive_mask(before_val))
    log("пул на валидации")
    pools = retrieve(
        model,
        catalog,
        val_table,
        demo,
        split["personal_ids"],
        split["seen"],
        day_number(bounds["val_start"]),
        RETRIEVE_POOL,
        device,
    )
    recall = retrieval_recall(pools, split)
    val_batch = build_ranker_batch(
        split["personal_ids"],
        pools,
        split["relevant"],
        val_table,
        catalog,
        demo,
        item_vecs,
        RANKER_POOL,
    )
    lists = served_from_primary(order_lists(val_batch, predict_catboost(booster, val_batch)), split)
    network_lists = served_from_primary(
        order_lists(val_batch, predict_mlp(network, val_batch, mean, std, device)), split
    )
    catboost_ndcg = score_method(lists, split["personal_ids"], split, with_history=False)["ndcg@10"]
    network_ndcg = score_method(network_lists, split["personal_ids"], split, with_history=False)[
        "ndcg@10"
    ]
    rare = reach_report(pools, lists, split, RANKER_POOL)
    summary = {
        "test_scored": False,
        "device": torch.cuda.get_device_name(0),
        "rare": rare,
        "retriever_recall": recall,
        "catboost_ndcg@10": catboost_ndcg,
        "network_ndcg@10": network_ndcg,
        "runtime_min": round((time.perf_counter() - started) / 60.0, 1),
    }
    summary = to_builtin(summary)
    report_path = root / "reports" / "gpu_validation.md"
    json_path = root / "reports" / "gpu_validation_summary.json"
    dump_json(summary, json_path)
    _write_report(summary, report_path, baseline)
    tail = rare["tail"]
    log(
        "редкие до ранкера "
        f"{_share(tail['in_ranker'], tail['pairs'])}, "
        f"в десятке {_share(tail['in_ten'], tail['pairs'])}"
    )
    log(f"отчет {report_path}")


def _scale(batch):
    from movie_recsys.rankers import _scale as scale_batch

    return scale_batch(batch)
