"""Сборка десятки и три бейзлайна."""

from __future__ import annotations

from collections import defaultdict

import pandas as pd

from movie_recsys.metrics import K, aggregate
from movie_recsys.prep import (
    Catalog,
    demo_map_from,
    full_ranking,
    group_rankings,
    log,
    positive_lists,
    positive_mask,
    ranking_ids,
    relevant_sets,
    seen_sets,
)

LIFT_CAP = 40
LIFT_MIN_COUNTS = (5, 10, 20)
LIFT_QUOTAS = (10, 20, 40)


def assemble(
    stages: list[tuple[list[int], bool]],
    seen: set[int] | None,
    genre_of: dict[int, tuple[str, ...]],
    k: int = K,
    cap: int | None = 5,
) -> tuple[list[int], int]:
    sequence: list[tuple[int, int]] = []
    blocked = set(seen or ())
    placed: set[int] = set()
    for item_ids, is_backfill in stages:
        flag = 1 if is_backfill else 0
        for item_id in item_ids:
            if item_id in blocked or item_id in placed:
                continue
            placed.add(item_id)
            sequence.append((item_id, flag))
    chosen: list[tuple[int, int]] = []
    counts: dict[str, int] = {}
    for index, (item_id, flag) in enumerate(sequence):
        if len(chosen) == k:
            break
        if cap is not None and _defer(sequence, index, item_id, counts, genre_of, cap):
            continue
        chosen.append((item_id, flag))
        for genre in genre_of.get(item_id, ()):
            counts[genre] = counts.get(genre, 0) + 1
    return [item_id for item_id, _flag in chosen], sum(flag for _item, flag in chosen)


def _defer(
    sequence: list[tuple[int, int]],
    index: int,
    item_id: int,
    counts: dict[str, int],
    genre_of: dict[int, tuple[str, ...]],
    cap: int,
) -> bool:
    blocked = [genre for genre in genre_of.get(item_id, ()) if counts.get(genre, 0) >= cap]
    if not blocked:
        return False
    for genre in blocked:
        for later_id, _flag in sequence[index + 1 :]:
            if genre not in genre_of.get(later_id, ()):
                return True
    return False


def popularity_stages(
    user_id: int,
    kind: str,
    global_ranking: list[int],
    group_ranking: dict[tuple[str, int], list[int]],
    demo_map: dict[int, tuple[str, int]],
) -> list[tuple[list[int], bool]]:
    if kind == "global":
        return [(global_ranking, False)]
    key = demo_map.get(user_id)
    primary = group_ranking.get(key) if key is not None else None
    if primary:
        return [(primary, False), (global_ranking, True)]
    return [(global_ranking, True)]


def popularity_lists(
    user_ids: list[int],
    kind: str,
    global_ranking: list[int],
    group_ranking: dict[tuple[str, int], list[int]],
    demo_map: dict[int, tuple[str, int]],
    seen: dict[int, set[int]],
    genre_of: dict[int, tuple[str, ...]],
    cap: int | None,
) -> dict[int, tuple[list[int], int]]:
    lists: dict[int, tuple[list[int], int]] = {}
    for user_id in user_ids:
        stages = popularity_stages(user_id, kind, global_ranking, group_ranking, demo_map)
        lists[user_id] = assemble(stages, seen.get(user_id), genre_of, cap=cap)
    return lists


def personal_stages(
    primary: list[int],
    user_id: int,
    global_ranking: list[int],
    group_ranking: dict[tuple[str, int], list[int]],
    demo_map: dict[int, tuple[str, int]],
) -> list[tuple[list[int], bool]]:
    key = demo_map.get(user_id)
    group = group_ranking.get(key) if key is not None else None
    stages: list[tuple[list[int], bool]] = [(primary, False)]
    if group:
        stages.append((group, True))
    stages.append((global_ranking, True))
    return stages


def _cooccurrence(lists: dict[int, list[int]]) -> tuple[dict[tuple[int, int], int], dict[int, int]]:
    counts: dict[tuple[int, int], int] = {}
    popularity: dict[int, int] = defaultdict(int)
    for items in lists.values():
        unique = list(dict.fromkeys(items))
        for item_id in unique:
            popularity[item_id] += 1
        if len(unique) < 2:
            continue
        ordered = sorted(unique)
        for left_index, left in enumerate(ordered):
            for right in ordered[left_index + 1 :]:
                key = (left, right)
                counts[key] = counts.get(key, 0) + 1
    return counts, popularity


def _neighbors(
    counts: dict[tuple[int, int], int],
    popularity: dict[int, int],
    min_count: int,
    quota: int,
) -> dict[int, list[tuple[float, int]]]:
    adjacency: dict[int, list[tuple[int, int]]] = defaultdict(list)
    for (left, right), count in counts.items():
        if count < min_count:
            continue
        adjacency[left].append((right, count))
        adjacency[right].append((left, count))
    neighbors: dict[int, list[tuple[float, int]]] = {}
    for item_id, pairs in adjacency.items():
        own = popularity.get(item_id, 0)
        if own <= 0:
            continue
        scored = [
            (count / (own * popularity[other]), other)
            for other, count in pairs
            if popularity.get(other, 0) > 0
        ]
        scored.sort(key=lambda item: (-item[0], item[1]))
        neighbors[item_id] = scored[:quota]
    return neighbors


def merge_lift(
    history: list[int],
    neighbors: dict[int, list[tuple[float, int]]],
    limit: int = 200,
) -> list[int]:
    best: dict[int, float] = {}
    for source in history[-LIFT_CAP:]:
        for score, other in neighbors.get(source, ()):
            previous = best.get(other)
            if previous is None or score > previous:
                best[other] = score
    ranked = sorted(best, key=lambda item_id: (-best[item_id], item_id))
    return ranked[:limit]


def lift_lists(
    user_ids: list[int],
    histories: dict[int, list[int]],
    neighbors: dict[int, list[tuple[float, int]]],
    split: dict,
    cap: int | None,
) -> dict[int, tuple[list[int], int]]:
    lists: dict[int, tuple[list[int], int]] = {}
    for user_id in user_ids:
        primary = merge_lift(histories.get(user_id, []), neighbors)
        stages = personal_stages(
            primary,
            user_id,
            split["global_ranking"],
            split["groups"],
            split["demo_map"],
        )
        lists[user_id] = assemble(stages, split["seen"].get(user_id), split["genre_of"], cap=cap)
    return lists


def score_method(
    lists: dict[int, tuple[list[int], int]],
    user_ids: list[int],
    split: dict,
    with_history: bool,
) -> dict:
    return aggregate(
        user_ids,
        lists,
        split["relevant"],
        split["tail_items"],
        split["head"],
        split["history_len"] if with_history else None,
    )


def evaluate_split(
    before: pd.DataFrame,
    inside_positive: pd.DataFrame,
    users: pd.DataFrame,
    catalog: Catalog,
) -> dict:
    positive_before = positive_mask(before)
    counts = before.loc[positive_before, "item_id"].value_counts()
    global_ranking = ranking_ids(counts)
    ordered_full = full_ranking(counts)
    relevant = relevant_sets(inside_positive)
    users_before = set(before["user_id"].unique().tolist())
    users_positive = set(before.loc[positive_before, "user_id"].unique().tolist())
    labels = {}
    for user_id in relevant:
        if user_id in users_positive:
            labels[user_id] = "personal"
        elif user_id in users_before:
            labels[user_id] = "below_threshold"
        else:
            labels[user_id] = "no_history"
    all_ids = sorted(relevant)
    personal_ids = [user_id for user_id in all_ids if labels[user_id] == "personal"]
    history_len = (
        before.loc[positive_before]
        .groupby("user_id")
        .size()
        .reindex(personal_ids)
        .fillna(0)
        .astype(int)
    )
    tail_items = set().union(*relevant.values()) - set(ordered_full[:100]) if relevant else set()
    return {
        "global_ranking": global_ranking,
        "head": set(global_ranking[:K]),
        "groups": group_rankings(before, positive_before, users),
        "demo_map": demo_map_from(users),
        "relevant": relevant,
        "labels": labels,
        "all_ids": all_ids,
        "personal_ids": personal_ids,
        "seen": seen_sets(before, set(all_ids)),
        "history_len": {int(key): int(value) for key, value in history_len.items()},
        "tail_items": tail_items,
        "positive_before": positive_before,
        "before": before,
        "genre_of": catalog.genre_of,
    }


def fit_lift_grid(split: dict, cap: int | None = 5) -> tuple[list[dict], dict, dict]:
    histories = positive_lists(split["before"], split["positive_before"], LIFT_CAP)
    counts, popularity = _cooccurrence(histories)
    rows: list[dict] = []
    best_lists: dict = {}
    best_spec = {"min_count": LIFT_MIN_COUNTS[0], "quota": LIFT_QUOTAS[0]}
    best_ndcg = -1.0
    for min_count in LIFT_MIN_COUNTS:
        neighbors = _neighbors(counts, popularity, min_count, max(LIFT_QUOTAS))
        for quota in LIFT_QUOTAS:
            sliced = {item_id: pairs[:quota] for item_id, pairs in neighbors.items()}
            lists = lift_lists(split["personal_ids"], histories, sliced, split, cap)
            metrics = score_method(lists, split["personal_ids"], split, with_history=True)
            ndcg = float(metrics["ndcg@10"])
            rows.append(
                {
                    "min_count": min_count,
                    "quota": quota,
                    **{key: metrics[key] for key in ("ndcg@10", "recall@10", "coverage_items")},
                }
            )
            if ndcg > best_ndcg:
                best_ndcg = ndcg
                best_lists = lists
                best_spec = {"min_count": min_count, "quota": quota}
            log(f"lift порог {min_count}, квота {quota}: NDCG@10 {ndcg:.4f}")
    return rows, best_lists, best_spec
