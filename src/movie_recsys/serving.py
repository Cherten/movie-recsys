"""Снимок рабочего списка и сборка десятки на запрос.

Рабочий контур — общий топ: пороги приемки не пройдены, CatBoost в выдачу не входит.
Отсечка снимка — 26 июля 2021, начало валидации. Тест 9–22 августа в счетчики не входит.

Сборка: python -m movie_recsys.serving
"""

from __future__ import annotations

import pickle
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from movie_recsys.baselines import assemble, evaluate_split, popularity_lists, popularity_stages
from movie_recsys.prep import (
    build_catalog,
    demo_map_from,
    is_blank,
    load_frames,
    log,
    positive_mask,
    windows_from_end,
)

SNAPSHOT_NAME = "serving.pkl"
CONTOUR = "global"
FALLBACK_POSITIVE = "global_top"
GENRE_CAP = 5


@dataclass
class Snapshot:
    cutoff: str
    contour: str
    model_version: str
    global_ranking: list[int]
    groups: dict[tuple[str, int], list[int]]
    demo_ids: np.ndarray
    demo_age: np.ndarray
    demo_kids: np.ndarray
    positive_ids: np.ndarray
    history_ids: np.ndarray
    seen_users: np.ndarray
    seen_offsets: np.ndarray
    seen_items: np.ndarray
    scores: dict[int, int]
    age_rating: dict[int, int]
    genre_of: dict[int, tuple[str, ...]]


def find_root() -> Path:
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "data" / "data_original" / "interactions.csv").exists():
            return parent
    raise SystemExit("Не найден data/data_original/interactions.csv")


def snapshot_path(root: Path) -> Path:
    return root / "artifacts" / SNAPSHOT_NAME


def _assert_bounds(bounds: dict[str, pd.Timestamp]) -> None:
    expected = {
        "ranker_start": pd.Timestamp("2021-07-12"),
        "val_start": pd.Timestamp("2021-07-26"),
        "test_start": pd.Timestamp("2021-08-09"),
    }
    for key, stamp in expected.items():
        if bounds[key] != stamp:
            raise SystemExit(f"Граница {key} равна {bounds[key]}, ожидалась {stamp}")


def _seen_index(frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    watched = frame.loc[frame["watched_pct"].gt(0), ["user_id", "item_id"]]
    watched = watched.drop_duplicates().sort_values(["user_id", "item_id"], kind="mergesort")
    if watched.empty:
        empty = np.zeros(0, dtype=np.int64)
        return empty, np.zeros(1, dtype=np.int64), empty
    user_ids = watched["user_id"].to_numpy(dtype=np.int64)
    item_ids = watched["item_id"].to_numpy(dtype=np.int64)
    change = np.flatnonzero(np.diff(user_ids)) + 1
    starts = np.concatenate([np.asarray([0], dtype=np.int64), change])
    users = user_ids[starts]
    offsets = np.zeros(len(users) + 1, dtype=np.int64)
    offsets[1:-1] = change
    offsets[-1] = len(user_ids)
    return users, offsets, item_ids


def _demo_arrays(users: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    demo = demo_map_from(users)
    ids = np.asarray(sorted(demo), dtype=np.int64)
    age = np.asarray([demo[int(user_id)][0] for user_id in ids], dtype=object)
    kids = np.asarray([demo[int(user_id)][1] for user_id in ids], dtype=np.int64)
    return ids, age, kids


def _age_ratings(items: pd.DataFrame) -> dict[int, int]:
    ratings: dict[int, int] = {}
    for item_id, value in zip(items["item_id"], items["age_rating"], strict=True):
        if is_blank(value):
            continue
        ratings[int(item_id)] = int(float(value))
    return ratings


def _contains(ids: np.ndarray, user_id: int) -> bool:
    pos = int(np.searchsorted(ids, user_id))
    return pos < len(ids) and int(ids[pos]) == user_id


def _demo_key(snapshot: Snapshot, user_id: int) -> tuple[str, int] | None:
    pos = int(np.searchsorted(snapshot.demo_ids, user_id))
    if pos >= len(snapshot.demo_ids) or int(snapshot.demo_ids[pos]) != user_id:
        return None
    return str(snapshot.demo_age[pos]), int(snapshot.demo_kids[pos])


def _seen(snapshot: Snapshot, user_id: int) -> set[int]:
    pos = int(np.searchsorted(snapshot.seen_users, user_id))
    if pos >= len(snapshot.seen_users) or int(snapshot.seen_users[pos]) != user_id:
        return set()
    start = int(snapshot.seen_offsets[pos])
    end = int(snapshot.seen_offsets[pos + 1])
    return {int(item_id) for item_id in snapshot.seen_items[start:end]}


def _filter_ids(
    item_ids: list[int],
    banned: set[int],
    ceiling: int | None,
    age_rating: dict[int, int],
) -> list[int]:
    if not banned and ceiling is None:
        return item_ids
    kept: list[int] = []
    for item_id in item_ids:
        if item_id in banned:
            continue
        if ceiling is not None:
            rating = age_rating.get(item_id)
            if rating is not None and rating > ceiling:
                continue
        kept.append(item_id)
    return kept


def route(snapshot: Snapshot, user_id: int) -> tuple[str, str]:
    if _contains(snapshot.positive_ids, user_id):
        return FALLBACK_POSITIVE, "global"
    if _contains(snapshot.history_ids, user_id):
        return "below_threshold", "demographic"
    return "no_history", "demographic"


def select(
    snapshot: Snapshot,
    user_id: int,
    exclude_item_ids: list[int] | None = None,
    max_age_rating: int | None = None,
) -> dict:
    fallback, kind = route(snapshot, user_id)
    key = _demo_key(snapshot, user_id)
    demo_map = {user_id: key} if key is not None else {}
    stages = popularity_stages(user_id, kind, snapshot.global_ranking, snapshot.groups, demo_map)
    banned = set(exclude_item_ids or ())
    filtered = [
        (_filter_ids(item_ids, banned, max_age_rating, snapshot.age_rating), flag)
        for item_ids, flag in stages
    ]
    chosen, backfill = assemble(
        filtered, _seen(snapshot, user_id), snapshot.genre_of, cap=GENRE_CAP
    )
    return {
        "user_id": user_id,
        "fallback": fallback,
        "backfill_count": backfill,
        "items": [
            {
                "item_id": item_id,
                "position": position,
                "score": int(snapshot.scores.get(item_id, 0)),
            }
            for position, item_id in enumerate(chosen, start=1)
        ],
    }


def _expected_lists(split: dict) -> dict[int, tuple[str, tuple[list[int], int]]]:
    shared = {
        "global_ranking": split["global_ranking"],
        "group_ranking": split["groups"],
        "demo_map": split["demo_map"],
        "seen": split["seen"],
        "genre_of": split["genre_of"],
        "cap": GENRE_CAP,
    }
    global_lists = popularity_lists(split["personal_ids"], "global", **shared)
    others = [user_id for user_id in split["all_ids"] if user_id not in global_lists]
    demo_lists = popularity_lists(others, "demographic", **shared)
    expected: dict[int, tuple[str, tuple[list[int], int]]] = {}
    for user_id in split["personal_ids"]:
        expected[user_id] = (FALLBACK_POSITIVE, global_lists[user_id])
    for user_id in others:
        label = split["labels"][user_id]
        expected[user_id] = (label, demo_lists[user_id])
    return expected


def _seen_matches(snapshot: Snapshot, split: dict) -> None:
    for user_id, items in split["seen"].items():
        if _seen(snapshot, int(user_id)) != items:
            raise SystemExit(f"Журнал просмотров не совпал у пользователя {user_id}")
    for user_id in split["all_ids"]:
        if int(user_id) in split["seen"]:
            continue
        if _seen(snapshot, int(user_id)):
            raise SystemExit(f"У пользователя {user_id} в снимке есть просмотры, в отчете их нет")


def check_matches_validation(snapshot: Snapshot, split: dict) -> None:
    _seen_matches(snapshot, split)
    expected = _expected_lists(split)
    log(f"сверяю списки с валидацией, пользователей {len(expected)}")
    for index, (user_id, (fallback, pair)) in enumerate(expected.items(), start=1):
        got = select(snapshot, int(user_id))
        got_ids = [item["item_id"] for item in got["items"]]
        if got["fallback"] != fallback or got["backfill_count"] != pair[1] or got_ids != pair[0]:
            raise SystemExit(
                f"Список пользователя {user_id} не совпал с отчетом: "
                f"{got['fallback']} {got_ids} против {fallback} {pair[0]}"
            )
        if index % 40000 == 0:
            log(f"сверено {index}/{len(expected)}")
    log(f"списки совпали, пользователей {len(expected)}")


def build_snapshot(root: Path) -> Snapshot:
    log("читаю csv")
    interactions, users, items = load_frames(root / "data" / "data_original")
    bounds = windows_from_end(interactions["last_watch_dt"].max())
    _assert_bounds(bounds)
    catalog = build_catalog(items)
    before = interactions.loc[interactions["last_watch_dt"] < bounds["val_start"]].copy()
    val_positive = interactions.loc[
        (interactions["last_watch_dt"] >= bounds["val_start"])
        & (interactions["last_watch_dt"] < bounds["test_start"])
        & positive_mask(interactions)
    ]
    split = evaluate_split(before, val_positive, users, catalog)
    positive = positive_mask(before)
    counts = before.loc[positive, "item_id"].value_counts()
    scores = {int(item_id): int(count) for item_id, count in counts.items()}
    seen_users, seen_offsets, seen_items = _seen_index(before)
    demo_ids, demo_age, demo_kids = _demo_arrays(users)
    cutoff = str(bounds["val_start"].date())
    snapshot = Snapshot(
        cutoff=cutoff,
        contour=CONTOUR,
        model_version=f"{CONTOUR}-{cutoff}",
        global_ranking=split["global_ranking"],
        groups=split["groups"],
        demo_ids=demo_ids,
        demo_age=demo_age,
        demo_kids=demo_kids,
        positive_ids=np.unique(before.loc[positive, "user_id"].to_numpy(dtype=np.int64)),
        history_ids=np.unique(before["user_id"].to_numpy(dtype=np.int64)),
        seen_users=seen_users,
        seen_offsets=seen_offsets,
        seen_items=seen_items,
        scores=scores,
        age_rating=_age_ratings(items),
        genre_of=catalog.genre_of,
    )
    check_matches_validation(snapshot, split)
    return snapshot


def save_snapshot(snapshot: Snapshot, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as handle:
        pickle.dump(snapshot, handle, protocol=4)
    log(f"снимок {path}, {path.stat().st_size} байт")


def load_snapshot(path: Path) -> Snapshot:
    if not path.exists():
        raise SystemExit(f"Нет снимка {path}. Сначала: python -m movie_recsys.serving")
    with path.open("rb") as handle:
        snapshot = pickle.load(handle)
    if not isinstance(snapshot, Snapshot):
        raise SystemExit(f"В {path} лежит не снимок подборки")
    return snapshot


def main() -> None:
    root = find_root()
    snapshot = build_snapshot(root)
    save_snapshot(snapshot, snapshot_path(root))


if __name__ == "__main__":
    main()
