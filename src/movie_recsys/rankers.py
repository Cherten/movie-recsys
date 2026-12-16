"""Признаки ранкера без сырого числа досмотров, списочная сеть и CatBoost YetiRank."""

from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from movie_recsys.prep import Catalog, DemoVocab, HistoryTable, log

RANKER_POOL = 100
MLP_EPOCHS = 4


@dataclass
class RankerBatch:
    user_ids: np.ndarray
    item_ids: np.ndarray
    features: np.ndarray
    labels: np.ndarray
    mask: np.ndarray
    names: list[str]


class ListMLP(nn.Module):
    def __init__(self, n_features: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_features, 64),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(64, 1),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.net(features).squeeze(-1)


def _feature_names(age_names: list[str]) -> list[str]:
    names = [
        "retriever_score",
        "history_similarity",
        "genre_overlap",
        "same_content_type",
        "release_year",
        "year_missing",
        "kids",
        "kids_missing",
    ]
    names.extend(f"age_{name or 'missing'}" for name in age_names)
    return names


def build_ranker_batch(
    user_ids: list[int],
    pools: dict[int, tuple[np.ndarray, np.ndarray]],
    relevant: dict[int, set[int]],
    table: HistoryTable,
    catalog: Catalog,
    demo: DemoVocab,
    item_vecs: np.ndarray,
    width: int = RANKER_POOL,
) -> RankerBatch:
    names = _feature_names(demo.age_names)
    n_features = len(names)
    n_users = len(user_ids)
    features = np.zeros((n_users, width, n_features), dtype=np.float32)
    item_ids = np.full((n_users, width), -1, dtype=np.int64)
    labels = np.zeros((n_users, width), dtype=np.float32)
    mask = np.zeros((n_users, width), dtype=bool)
    n_age = len(demo.age_names)
    for row, user_id in enumerate(user_ids):
        pool = pools.get(user_id)
        if pool is None:
            continue
        ids, scores = pool
        take = min(width, len(ids))
        if take == 0:
            continue
        ids = ids[:take]
        scores = scores[:take]
        history_row = table.user_to_row.get(user_id)
        if history_row is None:
            continue
        start, end = table.span(history_row)
        positive = table.is_positive[start:end]
        positive_index = table.item_index[start:end][positive][-40:]
        user_genres = np.zeros(catalog.genre_multi.shape[1], dtype=np.float32)
        if len(positive_index):
            user_genres = catalog.genre_multi[positive_index].max(axis=0)
        user_genre_count = float(user_genres.sum())
        candidate_index = np.asarray(
            [catalog.id_to_index[int(item_id)] for item_id in ids], dtype=np.int64
        )
        if len(positive_index):
            similarity = item_vecs[candidate_index] @ item_vecs[positive_index].T
            history_similarity = similarity.max(axis=1)
            last_content = int(catalog.content[int(positive_index[-1])])
        else:
            history_similarity = np.zeros(take, dtype=np.float32)
            last_content = 0
        candidate_genres = catalog.genre_multi[candidate_index]
        if user_genre_count:
            overlap = (candidate_genres * user_genres).sum(axis=1) / user_genre_count
        else:
            overlap = np.zeros(take, dtype=np.float32)
        same_type = np.zeros(take, dtype=np.float32)
        if last_content:
            same_type = (catalog.content[candidate_index] == last_content).astype(np.float32)
        kids_code = demo.kids_of.get(user_id, 0)
        age_index = demo.age_of.get(user_id, 0)
        age_one_hot = np.zeros(n_age, dtype=np.float32)
        age_one_hot[age_index] = 1.0
        block = np.column_stack(
            [
                scores.astype(np.float32),
                history_similarity.astype(np.float32),
                overlap,
                same_type,
                catalog.year[candidate_index],
                catalog.year_missing[candidate_index],
                np.full(take, 1.0 if kids_code == 2 else 0.0, dtype=np.float32),
                np.full(take, 1.0 if kids_code == 0 else 0.0, dtype=np.float32),
                np.repeat(age_one_hot[None, :], take, axis=0),
            ]
        )
        features[row, :take] = block
        item_ids[row, :take] = ids
        labels[row, :take] = [
            1.0 if int(item_id) in relevant.get(user_id, ()) else 0.0 for item_id in ids
        ]
        mask[row, :take] = True
    return RankerBatch(
        user_ids=np.asarray(user_ids, dtype=np.int64),
        item_ids=item_ids,
        features=features,
        labels=labels,
        mask=mask,
        names=names,
    )


def _trainable(batch: RankerBatch) -> np.ndarray:
    positives = (batch.labels > 0) & batch.mask
    negatives = (batch.labels == 0) & batch.mask
    return positives.any(axis=1) & negatives.any(axis=1)


def _scale(train: RankerBatch) -> tuple[np.ndarray, np.ndarray]:
    flat = train.features[train.mask]
    mean = flat.mean(axis=0)
    std = np.maximum(flat.std(axis=0), 1e-6)
    return mean.astype(np.float32), std.astype(np.float32)


def train_mlp(
    batch: RankerBatch,
    mean: np.ndarray,
    std: np.ndarray,
    device: torch.device,
) -> ListMLP:
    keep = np.flatnonzero(_trainable(batch))
    log(f"списочная сеть: {len(keep)} пользователей")
    if len(keep) == 0:
        raise SystemExit("Нет групп для списочной сети")
    model = ListMLP(batch.features.shape[-1]).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    features = torch.from_numpy((batch.features[keep] - mean) / std).to(device)
    labels = torch.from_numpy(batch.labels[keep]).to(device)
    mask = torch.from_numpy(batch.mask[keep]).to(device)
    rng = np.random.default_rng(0)
    model.train()
    for epoch in range(MLP_EPOCHS):
        order = rng.permutation(len(keep))
        total = 0.0
        seen = 0
        for start in range(0, len(order), 256):
            chosen = order[start : start + 256]
            optimizer.zero_grad(set_to_none=True)
            logits = model(features[chosen])
            logits = logits.masked_fill(~mask[chosen], -1e9)
            log_prob = torch.log_softmax(logits, dim=1)
            positive = labels[chosen] > 0
            loss = -(log_prob[positive]).mean()
            loss.backward()
            optimizer.step()
            total += float(loss.item()) * int(positive.sum())
            seen += int(positive.sum())
        log(f"списочная сеть эпоха {epoch + 1}: loss {total / max(seen, 1):.4f}")
    model.eval()
    return model


@torch.no_grad()
def predict_mlp(
    model: ListMLP,
    batch: RankerBatch,
    mean: np.ndarray,
    std: np.ndarray,
    device: torch.device,
) -> np.ndarray:
    model.eval()
    features = torch.from_numpy((batch.features - mean) / std).to(device)
    scores = np.empty(batch.features.shape[:2], dtype=np.float32)
    for start in range(0, len(batch.user_ids), 512):
        stop = min(start + 512, len(batch.user_ids))
        scores[start:stop] = model(features[start:stop]).cpu().numpy()
    scores = np.where(batch.mask, scores, -1e9)
    return scores


def train_catboost(batch: RankerBatch):
    from catboost import CatBoostRanker, Pool

    keep = np.flatnonzero(_trainable(batch))
    log(f"CatBoost: {len(keep)} пользователей")
    if len(keep) == 0:
        raise SystemExit("Нет групп для CatBoost")
    rows = []
    labels = []
    groups = []
    for group, row in enumerate(keep.tolist()):
        taken = batch.mask[row]
        rows.append(batch.features[row, taken])
        labels.append(batch.labels[row, taken])
        groups.append(np.full(int(taken.sum()), group, dtype=np.int32))
    pool = Pool(
        data=np.concatenate(rows), label=np.concatenate(labels), group_id=np.concatenate(groups)
    )
    model = CatBoostRanker(
        loss_function="YetiRank",
        iterations=120,
        learning_rate=0.12,
        depth=6,
        l2_leaf_reg=3.0,
        random_seed=0,
        thread_count=min(8, os.cpu_count() or 1),
        allow_writing_files=False,
        verbose=50,
    )
    model.fit(pool)
    return model


def predict_catboost(model, batch: RankerBatch) -> np.ndarray:
    flat_mask = batch.mask.reshape(-1)
    scores = np.full(batch.mask.shape, -1e9, dtype=np.float32)
    if flat_mask.any():
        predicted = model.predict(batch.features.reshape(-1, batch.features.shape[-1])[flat_mask])
        scores.reshape(-1)[flat_mask] = np.asarray(predicted, dtype=np.float32)
    return scores


def order_lists(batch: RankerBatch, scores: np.ndarray) -> dict[int, list[int]]:
    ordered: dict[int, list[int]] = {}
    for row, user_id in enumerate(batch.user_ids.tolist()):
        if not batch.mask[row].any():
            ordered[int(user_id)] = []
            continue
        rank = np.lexsort((batch.item_ids[row], -scores[row]))
        ordered[int(user_id)] = [
            int(batch.item_ids[row, index]) for index in rank if batch.mask[row, index]
        ]
    return ordered


def feature_importance(model, names: list[str]) -> list[dict[str, float | str]]:
    values = model.get_feature_importance(type="PredictionValuesChange")
    pairs = sorted(zip(names, values, strict=True), key=lambda item: -float(item[1]))
    return [{"feature": name, "importance": float(value)} for name, value in pairs]
