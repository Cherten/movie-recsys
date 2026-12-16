"""Загрузка среза KION и каталог признаков. Тестовое окно сюда не входит."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass

import numpy as np
import pandas as pd

DAY_ZERO = np.datetime64("2021-03-13", "D")
PCT_MIN = 50.0
DUR_MIN_SECONDS = 600
RANKING_LIMIT = 250
ORIGIN_GENRES = frozenset({"зарубежные", "русские", "советские"})


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def is_blank(value: object) -> bool:
    if value is None:
        return True
    if isinstance(value, float) and math.isnan(value):
        return True
    try:
        if pd.isna(value):
            return True
    except TypeError:
        pass
    text = str(value).strip()
    return text == "" or text.lower() in {"nan", "none", "<na>"}


def split_list(value: object) -> list[str]:
    if is_blank(value):
        return []
    return [part.strip() for part in str(value).split(",") if part.strip()]


def windows_from_end(end: pd.Timestamp) -> dict[str, pd.Timestamp]:
    """Те же границы, что window_bounds в notebooks/01_eda.py. Конец окна не включен."""
    end_day = pd.Timestamp(end).normalize()
    return {
        "ranker_start": end_day - pd.Timedelta(days=41),
        "val_start": end_day - pd.Timedelta(days=27),
        "test_start": end_day - pd.Timedelta(days=13),
        "file_end": end_day,
    }


def load_frames(data_dir) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    interactions = pd.read_csv(data_dir / "interactions.csv", parse_dates=["last_watch_dt"])
    users = pd.read_csv(data_dir / "users.csv")
    items = pd.read_csv(data_dir / "items.csv")
    interactions["user_id"] = interactions["user_id"].astype("int64")
    interactions["item_id"] = interactions["item_id"].astype("int64")
    interactions["total_dur"] = interactions["total_dur"].astype("int64")
    interactions["watched_pct"] = interactions["watched_pct"].astype("float64")
    users["user_id"] = users["user_id"].astype("int64")
    items["item_id"] = items["item_id"].astype("int64")
    for column in ("age", "income", "sex"):
        users[column] = users[column].astype("string").str.strip()
        users.loc[users[column].isin(["", "<NA>", "nan", "None"]), column] = pd.NA
    users["kids_flg"] = pd.to_numeric(users["kids_flg"], errors="coerce").astype("Int64")
    items["content_type"] = items["content_type"].astype("string").str.strip()
    return interactions, users, items


def positive_mask(frame: pd.DataFrame) -> pd.Series:
    return (frame["watched_pct"] >= PCT_MIN) & (frame["total_dur"] >= DUR_MIN_SECONDS)


def demo_map_from(users: pd.DataFrame) -> dict[int, tuple[str, int]]:
    demo = users.loc[
        users["age"].notna() & users["kids_flg"].notna(), ["user_id", "age", "kids_flg"]
    ]
    return {
        int(user_id): (str(age), int(kids))
        for user_id, age, kids in zip(demo["user_id"], demo["age"], demo["kids_flg"], strict=True)
    }


def ranking_ids(counts: pd.Series, limit: int = RANKING_LIMIT) -> list[int]:
    if counts.empty:
        return []
    frame = counts.rename("cnt").reset_index()
    if list(frame.columns) != ["item_id", "cnt"]:
        frame.columns = ["item_id", "cnt"]
    ordered = frame.sort_values(["cnt", "item_id"], ascending=[False, True], kind="mergesort")
    return [int(item_id) for item_id in ordered["item_id"].head(limit).tolist()]


def full_ranking(counts: pd.Series) -> list[int]:
    return ranking_ids(counts, limit=max(int(counts.size), 1))


@dataclass
class Catalog:
    item_ids: np.ndarray
    id_to_index: dict[int, int]
    genre_names: list[str]
    genre_multi: np.ndarray
    genre_of: dict[int, tuple[str, ...]]
    country: np.ndarray
    content: np.ndarray
    rating: np.ndarray
    extra: np.ndarray
    year: np.ndarray
    year_missing: np.ndarray
    n_country: int
    n_content: int
    n_rating: int
    text: list[str]


@dataclass
class DemoVocab:
    age_names: list[str]
    sex_names: list[str]
    income_names: list[str]
    age_of: dict[int, int]
    sex_of: dict[int, int]
    income_of: dict[int, int]
    kids_of: dict[int, int]


@dataclass
class HistoryTable:
    user_ids: np.ndarray
    user_to_row: dict[int, int]
    offset: np.ndarray
    item_index: np.ndarray
    pct: np.ndarray
    log_dur: np.ndarray
    pct_missing: np.ndarray
    day: np.ndarray
    is_positive: np.ndarray

    def span(self, row: int) -> tuple[int, int]:
        return int(self.offset[row]), int(self.offset[row + 1])


def _vocab(values: list[str]) -> list[str]:
    names = sorted({value for value in values if value})
    return ["", *names]


def _index(names: list[str]) -> dict[str, int]:
    return {name: index for index, name in enumerate(names)}


def build_demo_vocab(users: pd.DataFrame) -> DemoVocab:
    age_names = _vocab(["" if is_blank(value) else str(value) for value in users["age"]])
    sex_names = _vocab(["" if is_blank(value) else str(value) for value in users["sex"]])
    income_names = _vocab(["" if is_blank(value) else str(value) for value in users["income"]])
    age_index = _index(age_names)
    sex_index = _index(sex_names)
    income_index = _index(income_names)
    age_of: dict[int, int] = {}
    sex_of: dict[int, int] = {}
    income_of: dict[int, int] = {}
    kids_of: dict[int, int] = {}
    for user_id, age, sex, income, kids in zip(
        users["user_id"],
        users["age"],
        users["sex"],
        users["income"],
        users["kids_flg"],
        strict=True,
    ):
        uid = int(user_id)
        age_of[uid] = age_index["" if is_blank(age) else str(age)]
        sex_of[uid] = sex_index["" if is_blank(sex) else str(sex)]
        income_of[uid] = income_index["" if is_blank(income) else str(income)]
        if is_blank(kids):
            kids_of[uid] = 0
        else:
            kids_of[uid] = 2 if int(kids) == 1 else 1
    return DemoVocab(age_names, sex_names, income_names, age_of, sex_of, income_of, kids_of)


def _item_text(row: pd.Series) -> str:
    parts: list[str] = []
    for column in ("title", "title_orig", "description", "keywords"):
        value = row[column]
        if not is_blank(value):
            parts.append(str(value).strip())
    directors = row["directors"]
    actors = row["actors"]
    if not is_blank(directors):
        parts.append("режиссеры: " + str(directors).strip()[:300])
    if not is_blank(actors):
        parts.append("актеры: " + str(actors).strip()[:300])
    body = ". ".join(parts).strip()
    if not body:
        body = "нет текста"
    return "passage: " + body[:2000]


def build_catalog(items: pd.DataFrame) -> Catalog:
    genre_counts: dict[str, int] = {}
    country_counts: dict[str, int] = {}
    parsed_genres: list[tuple[str, ...]] = []
    countries: list[str] = []
    for genres, country in zip(items["genres"], items["countries"], strict=True):
        names = tuple(part for part in split_list(genres) if part.casefold() not in ORIGIN_GENRES)
        parsed_genres.append(names)
        for name in names:
            genre_counts[name] = genre_counts.get(name, 0) + 1
        first_country = split_list(country)[:1]
        countries.append(first_country[0] if first_country else "")
        if first_country:
            country_counts[first_country[0]] = country_counts.get(first_country[0], 0) + 1
    genre_names = sorted(genre_counts)
    top_countries = [
        name
        for name, _count in sorted(country_counts.items(), key=lambda item: (-item[1], item[0]))[
            :32
        ]
    ]
    country_names = ["", "(прочие)", *top_countries]
    country_index = _index(country_names)
    content_names = ["", *sorted({str(v) for v in items["content_type"] if not is_blank(v)})]
    content_index = _index(content_names)
    rating_values = []
    for value in items["age_rating"]:
        if is_blank(value):
            continue
        rating_values.append(str(int(float(value))))
    rating_names = ["", *sorted(set(rating_values), key=lambda name: int(name))]
    rating_index = _index(rating_names)

    n_items = len(items) + 1
    n_genres = len(genre_names)
    genre_pos = {name: index for index, name in enumerate(genre_names)}
    genre_multi = np.zeros((n_items, n_genres), dtype=np.float32)
    genre_of: dict[int, tuple[str, ...]] = {}
    country = np.zeros(n_items, dtype=np.int64)
    content = np.zeros(n_items, dtype=np.int64)
    rating = np.zeros(n_items, dtype=np.int64)
    extra = np.zeros((n_items, 3), dtype=np.float32)
    year = np.zeros(n_items, dtype=np.float32)
    year_missing = np.ones(n_items, dtype=np.float32)
    item_ids = np.full(n_items, -1, dtype=np.int64)
    id_to_index: dict[int, int] = {}
    texts = [""]
    for row_index, row in enumerate(items.itertuples(index=False), start=1):
        item_id = int(row.item_id)
        item_ids[row_index] = item_id
        id_to_index[item_id] = row_index
        names = parsed_genres[row_index - 1]
        genre_of[item_id] = names
        for name in names:
            genre_multi[row_index, genre_pos[name]] = 1.0
        country_name = countries[row_index - 1]
        if not country_name:
            country[row_index] = 0
        elif country_name in country_index:
            country[row_index] = country_index[country_name]
        else:
            country[row_index] = country_index["(прочие)"]
        content_name = "" if is_blank(row.content_type) else str(row.content_type)
        content[row_index] = content_index.get(content_name, 0)
        if is_blank(row.age_rating):
            rating[row_index] = 0
        else:
            rating[row_index] = rating_index[str(int(float(row.age_rating)))]
        if not is_blank(row.release_year):
            year[row_index] = (float(row.release_year) - 2000.0) / 20.0
            year_missing[row_index] = 0.0
        extra[row_index, 0] = year[row_index]
        extra[row_index, 1] = 1.0 if is_blank(row.studios) else 0.0
        extra[row_index, 2] = 1.0 if is_blank(row.for_kids) else 0.0
        texts.append(_item_text(items.iloc[row_index - 1]))
    return Catalog(
        item_ids=item_ids,
        id_to_index=id_to_index,
        genre_names=genre_names,
        genre_multi=genre_multi,
        genre_of=genre_of,
        country=country,
        content=content,
        rating=rating,
        extra=extra,
        year=year,
        year_missing=year_missing,
        n_country=len(country_names),
        n_content=len(content_names),
        n_rating=len(rating_names),
        text=texts,
    )


def build_history(
    frame: pd.DataFrame,
    catalog: Catalog,
    positive: pd.Series,
) -> HistoryTable:
    order = frame.sort_values(["user_id", "last_watch_dt", "item_id"], kind="mergesort")
    aligned_positive = positive.loc[order.index].to_numpy(dtype=bool)
    mapped = order["item_id"].map(catalog.id_to_index)
    if mapped.isna().any():
        missing = int(order.loc[mapped.isna(), "item_id"].iloc[0])
        raise SystemExit(f"В журнале есть item_id без карточки: {missing}")
    user_ids_arr = order["user_id"].to_numpy(dtype=np.int64)
    change = np.flatnonzero(np.diff(user_ids_arr)) + 1
    starts = np.concatenate([np.asarray([0], dtype=np.int64), change.astype(np.int64)])
    unique_users = user_ids_arr[starts]
    offset = np.zeros(len(unique_users) + 1, dtype=np.int64)
    offset[1:-1] = change
    offset[-1] = len(order)
    days = (order["last_watch_dt"].to_numpy(dtype="datetime64[D]") - DAY_ZERO).astype(np.int16)
    pct = order["watched_pct"].to_numpy(dtype=np.float32)
    missing_pct = np.isnan(pct)
    pct = np.nan_to_num(pct, nan=0.0) / 100.0
    log_dur = np.log1p(order["total_dur"].to_numpy(dtype=np.float32))
    return HistoryTable(
        user_ids=unique_users,
        user_to_row={int(user_id): index for index, user_id in enumerate(unique_users.tolist())},
        offset=offset,
        item_index=mapped.to_numpy(dtype=np.int32),
        pct=pct.astype(np.float32),
        log_dur=log_dur.astype(np.float32),
        pct_missing=missing_pct.astype(np.float32),
        day=days,
        is_positive=aligned_positive,
    )


def crop_span(table: HistoryTable, row: int, maxlen: int) -> tuple[int, int]:
    start, end = table.span(row)
    length = end - start
    if length <= maxlen:
        return start, end
    suffix = end - maxlen
    if table.is_positive[suffix:end].any():
        return suffix, end
    relative = np.flatnonzero(table.is_positive[start:end])
    last = start + int(relative[-1])
    return max(start, last - maxlen + 1), last + 1


def seen_sets(
    frame: pd.DataFrame,
    user_ids: set[int],
) -> dict[int, set[int]]:
    rows = frame.loc[
        frame["watched_pct"].gt(0) & frame["user_id"].isin(user_ids), ["user_id", "item_id"]
    ]
    seen: dict[int, set[int]] = {}
    for user_id, item_id in zip(
        rows["user_id"].to_numpy(), rows["item_id"].to_numpy(), strict=True
    ):
        seen.setdefault(int(user_id), set()).add(int(item_id))
    return seen


def relevant_sets(frame: pd.DataFrame) -> dict[int, set[int]]:
    relevant: dict[int, set[int]] = {}
    if frame.empty:
        return relevant
    for user_id, item_id in zip(
        frame["user_id"].to_numpy(), frame["item_id"].to_numpy(), strict=True
    ):
        relevant.setdefault(int(user_id), set()).add(int(item_id))
    return relevant


def group_rankings(
    frame: pd.DataFrame,
    positive: pd.Series,
    users: pd.DataFrame,
) -> dict[tuple[str, int], list[int]]:
    demo = users.loc[
        users["age"].notna() & users["kids_flg"].notna(), ["user_id", "age", "kids_flg"]
    ].copy()
    demo["kids_flg"] = demo["kids_flg"].astype(int)
    demo["age"] = demo["age"].astype(str)
    rows = frame.loc[positive, ["user_id", "item_id"]]
    merged = rows.merge(demo, on="user_id", how="inner")
    if merged.empty:
        return {}
    counts = merged.groupby(["age", "kids_flg", "item_id"], sort=False).size()
    rankings: dict[tuple[str, int], list[int]] = {}
    for (age, kids_flg), group_counts in counts.groupby(level=[0, 1], sort=False):
        item_counts = group_counts.droplevel([0, 1])
        rankings[(str(age), int(kids_flg))] = ranking_ids(item_counts)
    return rankings


def positive_lists(frame: pd.DataFrame, positive: pd.Series, cap: int) -> dict[int, list[int]]:
    rows = frame.loc[positive, ["user_id", "item_id", "last_watch_dt"]]
    rows = rows.sort_values(["user_id", "last_watch_dt", "item_id"], kind="mergesort")
    lists: dict[int, list[int]] = {}
    current: int | None = None
    bucket: list[int] = []
    for user_id, item_id in zip(
        rows["user_id"].to_numpy(), rows["item_id"].to_numpy(), strict=True
    ):
        uid = int(user_id)
        if current is None:
            current = uid
        if uid != current:
            lists[current] = bucket[-cap:]
            bucket = []
            current = uid
        bucket.append(int(item_id))
    if current is not None and bucket:
        lists[current] = bucket[-cap:]
    return lists
