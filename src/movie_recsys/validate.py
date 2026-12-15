"""Обучение бейзлайнов и моделей на валидации. Тест 9–22 августа не читается.

Запуск из корня репозитория: python notebooks/02_validation.py
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd

from movie_recsys.baselines import (
    assemble,
    evaluate_split,
    fit_lift_grid,
    personal_stages,
    popularity_lists,
    score_method,
)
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
    feature_importance,
    order_lists,
    predict_catboost,
    predict_mlp,
    train_catboost,
    train_mlp,
)
from movie_recsys.report import dump_json, write_report
from movie_recsys.retriever import (
    DIM,
    EPOCHS,
    HEADS,
    LAYERS,
    MAX_QUERIES,
    MAX_TARGETS,
    MAXLEN,
    PER_STATE,
    cpu_threads,
    retrieve,
    train_retriever,
)
from movie_recsys.textvec import MODEL_NAME, encode_items

RETRIEVE_POOL = 500


def find_root() -> Path:
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "data" / "data_original" / "interactions.csv").exists():
            return parent
    raise SystemExit("Не найден data/data_original/interactions.csv")


def day_number(stamp: pd.Timestamp) -> int:
    return int((pd.Timestamp(stamp).normalize() - pd.Timestamp("2021-03-13")).days)


def positive_counts(frame: pd.DataFrame) -> dict[int, int]:
    counts = frame.loc[positive_mask(frame), "item_id"].value_counts()
    return {int(item_id): int(count) for item_id, count in counts.items()}


def served_from_primary(primaries: dict[int, list[int]], split: dict) -> dict:
    lists = {}
    for user_id in split["personal_ids"]:
        stages = personal_stages(
            primaries.get(user_id, []),
            user_id,
            split["global_ranking"],
            split["groups"],
            split["demo_map"],
        )
        lists[user_id] = assemble(stages, split["seen"].get(user_id), split["genre_of"], cap=5)
    return lists


def with_fallback(personal: dict, fallback: dict, split: dict) -> dict:
    mixed = {}
    for user_id in split["all_ids"]:
        if split["labels"][user_id] == "personal":
            mixed[user_id] = personal[user_id]
        else:
            mixed[user_id] = fallback[user_id]
    return mixed


def pack(personal: dict, everyone: dict, split: dict) -> dict:
    return {
        "personal": score_method(personal, split["personal_ids"], split, with_history=True),
        "all_users": score_method(everyone, split["all_ids"], split, with_history=False),
    }


def retrieval_recall(pools: dict, split: dict) -> dict:
    relevant = split["relevant"]
    report: dict = {}
    for depth in (100, 200, 500):
        recalls = []
        hits = []
        for user_id in split["personal_ids"]:
            rel = relevant[user_id]
            got: set[int] = set()
            pool = pools.get(user_id)
            if pool is not None:
                got = {int(item_id) for item_id in pool[0][:depth]}
            recalls.append(len(got & rel) / len(rel))
            hits.append(bool(got & rel))
        report[str(depth)] = {
            "recall": float(np.mean(recalls)),
            "hitrate": float(np.mean(hits)),
            "n": len(split["personal_ids"]),
        }
    sizes = [len(pools[user_id][0]) for user_id in split["personal_ids"] if user_id in pools]
    report["mean_pool"] = float(np.mean(sizes)) if sizes else 0.0
    report["n_missing"] = sum(user_id not in pools for user_id in split["personal_ids"])
    return report


def label_counts(split: dict, name: str) -> dict:
    demo = split["demo_map"]
    ids = [user_id for user_id, label in split["labels"].items() if label == name]
    with_demo = sum(user_id in demo for user_id in ids)
    return {"n": len(ids), "n_demographic_list": with_demo, "n_global_list": len(ids) - with_demo}


def assert_matches_eda(root: Path, global_metrics: dict, demo_metrics: dict) -> dict:
    eda = json.loads((root / "reports" / "eda_summary.json").read_text(encoding="utf-8"))
    window = eda["candidates"]["pct50_10min"]["windows"]["val"]
    expected_ndcg = window["global"]["ndcg@10"]["mean"]
    expected_n = window["global"]["ndcg@10"]["n"]
    expected_coverage = window["global"]["coverage_items"]
    expected_demo = window["demographic"]["ndcg@10"]["mean"]
    if global_metrics["n"] != expected_n or abs(global_metrics["ndcg@10"] - expected_ndcg) > 1e-6:
        raise SystemExit(
            "Общий топ на валидации не совпал с EDA: "
            f"{global_metrics['ndcg@10']} n={global_metrics['n']}, "
            f"ждали {expected_ndcg} n={expected_n}"
        )
    if global_metrics["coverage_items"] != expected_coverage:
        raise SystemExit(
            "Coverage общего топа не совпало с EDA: "
            f"{global_metrics['coverage_items']} против {expected_coverage}"
        )
    if abs(demo_metrics["ndcg@10"] - expected_demo) > 1e-6:
        raise SystemExit(
            f"Демографический топ не совпал с EDA: {demo_metrics['ndcg@10']} против {expected_demo}"
        )
    log("общий и демографический топ совпали с EDA")
    return {
        "global_ndcg@10": expected_ndcg,
        "demographic_ndcg@10": expected_demo,
        "n": expected_n,
        "coverage_items": expected_coverage,
    }


def choose(
    global_metrics: dict, lift_metrics: dict, network_metrics: dict, catboost_metrics: dict
) -> dict:
    lift = lift_metrics["personal"]["ndcg@10"]
    network = network_metrics["personal"]["ndcg@10"]
    catboost = catboost_metrics["personal"]["ndcg@10"]
    base = global_metrics["personal"]["ndcg@10"]
    options = []
    if network > lift:
        options.append(("network", network, network_metrics["personal"]["recall@10"]))
    if catboost > lift:
        options.append(("catboost", catboost, catboost_metrics["personal"]["recall@10"]))
    if not options:
        contour = "lift"
        reason = (
            "На валидации списочная сеть и CatBoost не выше lift по NDCG@10. "
            "Сложная модель преимущества не показала. В тест идет lift. "
            "Его сравниваем с общим топом. Условие обойти lift на хвосте к нему не применяется."
        )
    else:
        options.sort(key=lambda item: (item[1], item[2], item[0] == "network"))
        contour = options[-1][0]
        title = "списочная сеть" if contour == "network" else "CatBoost"
        reason = (
            f"На валидации {title} выше lift по NDCG@10 "
            f"({options[-1][1]:.3f} против {lift:.3f}). "
            "В тест идет этот ранкер. "
            "На тесте к плюс 10% над общим топом добавляется хвост против lift."
        )
    return {
        "contour": contour,
        "reason": reason,
        "plus_10_ndcg@10": base * 1.1,
        "global_ndcg@10": base,
        "lift_ndcg@10": lift,
        "network_ndcg@10": network,
        "catboost_ndcg@10": catboost,
    }


def to_builtin(value):
    if isinstance(value, dict):
        return {str(key): to_builtin(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_builtin(item) for item in value]
    if isinstance(value, np.ndarray):
        return to_builtin(value.tolist())
    if isinstance(value, np.floating):
        number = float(value)
        return None if math.isnan(number) else number
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, float) and math.isnan(value):
        return None
    return value


def popularity_bundle(split: dict, cap: int | None) -> tuple[dict, dict]:
    shared = {
        "global_ranking": split["global_ranking"],
        "group_ranking": split["groups"],
        "demo_map": split["demo_map"],
        "seen": split["seen"],
        "genre_of": split["genre_of"],
        "cap": cap,
    }
    global_lists = popularity_lists(split["all_ids"], "global", **shared)
    demo_lists = popularity_lists(split["all_ids"], "demographic", **shared)
    return global_lists, demo_lists


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--check-popularity", action="store_true")
    parser.add_argument("--baselines-only", action="store_true")
    args = parser.parse_args()
    started = time.perf_counter()
    root = find_root()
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
    n_raw = len(interactions)
    interactions = interactions.loc[interactions["last_watch_dt"] < bounds["test_start"]].copy()
    log(f"строк теста отброшено: {n_raw - len(interactions)}")
    catalog = build_catalog(items)
    demo = build_demo_vocab(users)
    before_val = interactions.loc[interactions["last_watch_dt"] < bounds["val_start"]].copy()
    val_positive = interactions.loc[
        (interactions["last_watch_dt"] >= bounds["val_start"]) & positive_mask(interactions)
    ]
    split = evaluate_split(before_val, val_positive, users, catalog)
    log(f"валидация: персональных пользователей {len(split['personal_ids'])}")
    uncapped_global, uncapped_demo = popularity_bundle(split, cap=None)
    eda_check = assert_matches_eda(
        root,
        score_method(uncapped_global, split["personal_ids"], split, with_history=False),
        score_method(uncapped_demo, split["personal_ids"], split, with_history=False),
    )
    if args.check_popularity:
        return
    log("сетка lift")
    lift_grid, lift_personal, lift_selected = fit_lift_grid(split, cap=5)
    global_lists, demo_lists = popularity_bundle(split, cap=5)
    global_personal = {user_id: global_lists[user_id] for user_id in split["personal_ids"]}
    demo_personal = {user_id: demo_lists[user_id] for user_id in split["personal_ids"]}
    global_metrics = pack(global_personal, global_lists, split)
    demo_metrics = pack(demo_personal, demo_lists, split)
    lift_metrics = pack(lift_personal, with_fallback(lift_personal, demo_lists, split), split)
    if args.baselines_only:
        log(
            "lift выбран: порог "
            f"{lift_selected['min_count']}, квота {lift_selected['quota']}, "
            f"NDCG@10 {lift_metrics['personal']['ndcg@10']:.4f}"
        )
        return

    import torch

    cpu_threads()
    device = torch.device("cpu")
    text = encode_items(catalog, root)
    before_rank = interactions.loc[interactions["last_watch_dt"] < bounds["ranker_start"]].copy()
    rank_positive = interactions.loc[
        (interactions["last_watch_dt"] >= bounds["ranker_start"])
        & (interactions["last_watch_dt"] < bounds["val_start"])
        & positive_mask(interactions)
    ]
    rank_split = evaluate_split(before_rank, rank_positive, users, catalog)
    train_table = build_history(before_rank, catalog, positive_mask(before_rank))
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
    torch.save(model.state_dict(), artifacts / "retriever.pt")
    with torch.no_grad():
        item_vecs = (
            model.item_vectors(torch.arange(len(catalog.item_ids), device=device)).cpu().numpy()
        )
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
    torch.save(network.state_dict(), artifacts / "list_mlp.pt")
    booster = train_catboost(train_batch)
    booster.save_model(str(artifacts / "catboost.cbm"))
    importance = feature_importance(booster, train_batch.names)
    del train_batch, rank_pools

    log("пул на валидации")
    val_table = build_history(before_val, catalog, positive_mask(before_val))
    val_pools = retrieve(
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
    recall = retrieval_recall(val_pools, split)
    val_batch = build_ranker_batch(
        split["personal_ids"],
        val_pools,
        split["relevant"],
        val_table,
        catalog,
        demo,
        item_vecs,
        RANKER_POOL,
    )
    network_lists = served_from_primary(
        order_lists(val_batch, predict_mlp(network, val_batch, mean, std, device)), split
    )
    catboost_lists = served_from_primary(
        order_lists(val_batch, predict_catboost(booster, val_batch)), split
    )
    network_metrics = pack(network_lists, with_fallback(network_lists, demo_lists, split), split)
    catboost_metrics = pack(catboost_lists, with_fallback(catboost_lists, demo_lists, split), split)
    choice = choose(global_metrics, lift_metrics, network_metrics, catboost_metrics)
    n_targets = MAX_TARGETS
    retriever_text = (
        f"Башни — трансформер по истории, размерность {DIM}, слоев {LAYERS}, голов {HEADS}. "
        f"В последовательности не больше {MAXLEN} последних событий; если в них нет позитива, "
        f"окно сдвигается к последнему позитиву. "
        f"Запросы — состояния последних {MAX_QUERIES} позитивов, "
        f"с каждого берется {PER_STATE} кандидатов, пул обрезается до {RETRIEVE_POOL}. "
        f"Текст — замороженный {MODEL_NAME}, в карточку попадает не больше 256 токенов, "
        f"поверх учится проекция. Негативы — все остальные тайтлы каталога: "
        f"только остальные цели батча оставляли хвост без штрафа, "
        f"и после вычитания логарифма популярности наверх выходили редкие тайтлы. "
        f"Из скалярного произведения вычитается логарифм популярности тайтла до 12 июля. "
        f"Эпох {EPOCHS}, целей в эпохе не больше {n_targets}."
    )
    summary = {
        "protocol": {
            "test_scored": False,
            "ranker_train": ["2021-07-12", "2021-07-25"],
            "validation": ["2021-07-26", "2021-08-08"],
            "towers_before": "2021-07-12",
            "positive": {"watched_pct_min": 50, "total_dur_min_seconds": 600},
            "device": "cpu",
        },
        "window": {
            "n_with_positive_inside": len(split["labels"]),
            "personal": label_counts(split, "personal"),
            "no_history": label_counts(split, "no_history"),
            "below_threshold": label_counts(split, "below_threshold"),
        },
        "eda_check": eda_check,
        "global": global_metrics,
        "demographic": demo_metrics,
        "lift_grid": lift_grid,
        "lift_selected": lift_selected,
        "lift": lift_metrics,
        "retriever": {"recall": recall, "text": retriever_text},
        "network": network_metrics,
        "catboost": catboost_metrics,
        "catboost_importance": importance,
        "rare": reach_report(val_pools, catboost_lists, split, RANKER_POOL),
        "choice": choice,
        "runtime_min": round((time.perf_counter() - started) / 60.0, 1),
    }
    summary = to_builtin(summary)
    report_path = root / "reports" / "validation.md"
    json_path = root / "reports" / "validation_summary.json"
    dump_json(summary, json_path)
    write_report(summary, report_path)
    log(f"контур: {choice['contour']}")
    log(f"отчет {report_path}")


def _scale(batch):
    from movie_recsys.rankers import _scale as scale_batch

    return scale_batch(batch)


if __name__ == "__main__":
    main()
