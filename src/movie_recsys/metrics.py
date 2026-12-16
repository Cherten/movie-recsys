"""NDCG@10 и Recall@10 в том же определении, что в notebooks/01_eda.py."""

from __future__ import annotations

import math

import numpy as np

K = 10
LOG_DISCOUNT = [1.0 / math.log2(rank + 1) for rank in range(1, K + 1)]
IDCG = [0.0]
for _discount in LOG_DISCOUNT:
    IDCG.append(IDCG[-1] + _discount)


def score_list(recommended: list[int], relevant: set[int], k: int = K) -> tuple[float, float]:
    if not relevant:
        return 0.0, 0.0
    hits = 0
    dcg = 0.0
    for index, item_id in enumerate(recommended[:k]):
        if item_id not in relevant:
            continue
        hits += 1
        dcg += LOG_DISCOUNT[index]
    recall = hits / len(relevant)
    ndcg = dcg / IDCG[min(k, len(relevant))]
    return ndcg, recall


def history_bucket(count: int) -> str:
    if count <= 1:
        return "1"
    if count <= 3:
        return "2_3"
    if count <= 10:
        return "4_10"
    return "gt_10"


def aggregate(
    user_ids: list[int],
    lists: dict[int, tuple[list[int], int]],
    relevant: dict[int, set[int]],
    tail_items: set[int],
    head_items: set[int],
    history_len: dict[int, int] | None = None,
) -> dict:
    ndcg_values: list[float] = []
    recall_values: list[float] = []
    tail_values: list[float] = []
    covered: set[int] = set()
    backfill = 0
    head_slots = 0
    total_slots = 0
    buckets: dict[str, dict[str, list[float]]] = {
        name: {"ndcg": [], "recall": []} for name in ("1", "2_3", "4_10", "gt_10")
    }
    for user_id in user_ids:
        recommended, filled = lists[user_id]
        ndcg, recall = score_list(recommended, relevant[user_id])
        ndcg_values.append(ndcg)
        recall_values.append(recall)
        covered.update(recommended)
        backfill += filled
        total_slots += len(recommended)
        head_slots += sum(item_id in head_items for item_id in recommended)
        tail_rel = relevant[user_id] & tail_items
        if tail_rel:
            tail_ndcg, _tail_recall = score_list(recommended, tail_rel)
            tail_values.append(tail_ndcg)
        if history_len is not None:
            bucket = buckets[history_bucket(history_len[user_id])]
            bucket["ndcg"].append(ndcg)
            bucket["recall"].append(recall)
    n_users = len(user_ids)
    ndcg_arr = np.asarray(ndcg_values, dtype=np.float64)
    recall_arr = np.asarray(recall_values, dtype=np.float64)
    summary = {
        "n": n_users,
        "ndcg@10": float(ndcg_arr.mean()) if n_users else None,
        "recall@10": float(recall_arr.mean()) if n_users else None,
        "hitrate@10": float(np.mean(ndcg_arr > 0)) if n_users else None,
        "coverage_items": len(covered),
        "tail_n": len(tail_values),
        "tail_ndcg@10": float(np.mean(tail_values)) if tail_values else None,
        "mean_backfill": (backfill / n_users) if n_users else None,
        "share_slots_in_global_top10": (head_slots / total_slots) if total_slots else None,
    }
    if history_len is not None:
        by_history = {}
        for name, bucket in buckets.items():
            n_bucket = len(bucket["ndcg"])
            by_history[name] = {
                "n": n_bucket,
                "ndcg@10": float(np.mean(bucket["ndcg"])) if n_bucket else None,
                "recall@10": float(np.mean(bucket["recall"])) if n_bucket else None,
            }
        summary["by_history"] = by_history
    return summary


def _served_ids(row: object) -> list[int]:
    if row is None:
        return []
    ids = row[0] if isinstance(row, tuple) else row
    return [int(item_id) for item_id in list(ids)[:10]]


def reach_slice(
    user_ids: list[int],
    pools: dict,
    lists: dict,
    relevant: dict[int, set[int]],
    keep: set[int],
    depth: int,
) -> dict[str, int]:
    pairs = 0
    in_retrieved = 0
    in_ranker = 0
    in_ten = 0
    ranker_and_ten = 0
    users = 0
    users_ranker = 0
    users_ten = 0
    for user_id in user_ids:
        chosen = relevant[user_id] & keep
        if not chosen:
            continue
        users += 1
        pool = pools.get(user_id)
        retrieved: set[int] = set()
        ranker_ids: set[int] = set()
        if pool is not None:
            retrieved = {int(item_id) for item_id in pool[0]}
            ranker_ids = {int(item_id) for item_id in pool[0][:depth]}
        ten = set(_served_ids(lists.get(user_id)))
        saw_ranker = False
        saw_ten = False
        for item_id in chosen:
            pairs += 1
            got_ranker = item_id in ranker_ids
            got_ten = item_id in ten
            if item_id in retrieved:
                in_retrieved += 1
            if got_ranker:
                in_ranker += 1
                saw_ranker = True
            if got_ten:
                in_ten += 1
                saw_ten = True
            if got_ranker and got_ten:
                ranker_and_ten += 1
        if saw_ranker:
            users_ranker += 1
        if saw_ten:
            users_ten += 1
    return {
        "pairs": pairs,
        "in_retrieved": in_retrieved,
        "in_ranker": in_ranker,
        "in_ten": in_ten,
        "ranker_and_ten": ranker_and_ten,
        "users": users,
        "users_ranker": users_ranker,
        "users_ten": users_ten,
    }


def reach_report(pools: dict, lists: dict, split: dict, depth: int = 100) -> dict:
    tail = split["tail_items"]
    head: set[int] = set()
    for user_id in split["personal_ids"]:
        head |= split["relevant"][user_id] - tail
    return {
        "depth": depth,
        "tail": reach_slice(split["personal_ids"], pools, lists, split["relevant"], tail, depth),
        "head": reach_slice(split["personal_ids"], pools, lists, split["relevant"], head, depth),
    }
