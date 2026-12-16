"""Двухбашенный ретривер: трансформер по истории и контрастный лосс с поправкой на популярность."""

from __future__ import annotations

import os

import numpy as np
import torch
from torch import nn

from movie_recsys.prep import Catalog, DemoVocab, HistoryTable, crop_span, log

DIM = 64
LAYERS = 2
HEADS = 2
MAXLEN = 50
EPOCHS = 6
MAX_TARGETS = 500_000
BATCH = 512
MAX_QUERIES = 10
PER_STATE = 60


class Retriever(nn.Module):
    def __init__(
        self, catalog: Catalog, demo: DemoVocab, text: np.ndarray, log_pop: np.ndarray
    ) -> None:
        super().__init__()
        n_items = len(catalog.item_ids)
        self.maxlen = MAXLEN
        self.id_emb = nn.Embedding(n_items, DIM, padding_idx=0)
        self.text_proj = nn.Linear(text.shape[1], DIM)
        self.genre_emb = nn.Embedding(max(len(catalog.genre_names), 1), DIM)
        self.country_emb = nn.Embedding(catalog.n_country, DIM)
        self.content_emb = nn.Embedding(catalog.n_content, DIM)
        self.rating_emb = nn.Embedding(catalog.n_rating, DIM)
        self.extra_proj = nn.Linear(3, DIM)
        self.item_norm = nn.LayerNorm(DIM)
        self.step_proj = nn.Linear(4, DIM)
        self.pos = nn.Embedding(MAXLEN + 1, DIM)
        self.age_emb = nn.Embedding(len(demo.age_names), DIM)
        self.sex_emb = nn.Embedding(len(demo.sex_names), DIM)
        self.income_emb = nn.Embedding(len(demo.income_names), DIM)
        self.kids_emb = nn.Embedding(3, DIM)
        layer = nn.TransformerEncoderLayer(
            d_model=DIM,
            nhead=HEADS,
            dim_feedforward=DIM * 4,
            dropout=0.1,
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=LAYERS, enable_nested_tensor=False)
        self.register_buffer("text", torch.from_numpy(text))
        self.register_buffer("genre_table", torch.from_numpy(catalog.genre_multi))
        self.register_buffer("country", torch.from_numpy(catalog.country))
        self.register_buffer("content", torch.from_numpy(catalog.content))
        self.register_buffer("rating", torch.from_numpy(catalog.rating))
        self.register_buffer("extra", torch.from_numpy(catalog.extra))
        self.register_buffer("log_pop", torch.from_numpy(log_pop.astype(np.float32)))

    def item_vectors(self, index: torch.Tensor) -> torch.Tensor:
        shape = index.shape
        flat = index.reshape(-1)
        genre = self.genre_table[flat] @ self.genre_emb.weight
        vectors = (
            self.id_emb(flat)
            + self.text_proj(self.text[flat])
            + genre
            + self.country_emb(self.country[flat])
            + self.content_emb(self.content[flat])
            + self.rating_emb(self.rating[flat])
            + self.extra_proj(self.extra[flat])
        )
        return self.item_norm(vectors).view(*shape, DIM)

    def encode(
        self,
        item_index: torch.Tensor,
        steps: torch.Tensor,
        pad: torch.Tensor,
        age: torch.Tensor,
        sex: torch.Tensor,
        income: torch.Tensor,
        kids: torch.Tensor,
    ) -> torch.Tensor:
        events = self.item_vectors(item_index) + self.step_proj(steps)
        events = events.masked_fill(pad.unsqueeze(-1), 0.0)
        demo = self.age_emb(age) + self.sex_emb(sex) + self.income_emb(income) + self.kids_emb(kids)
        hidden = torch.cat([demo.unsqueeze(1), events], dim=1)
        positions = torch.arange(hidden.shape[1], device=hidden.device)
        hidden = hidden + self.pos(positions)[None, :, :]
        pad_full = torch.cat(
            [torch.zeros(pad.shape[0], 1, dtype=torch.bool, device=pad.device), pad],
            dim=1,
        )
        length = hidden.shape[1]
        causal = torch.triu(
            torch.ones(length, length, dtype=torch.bool, device=hidden.device), diagonal=1
        )
        return self.encoder(hidden, mask=causal, src_key_padding_mask=pad_full)


def _log_pop(catalog: Catalog, counts: dict[int, int]) -> np.ndarray:
    values = np.zeros(len(catalog.item_ids), dtype=np.float32)
    for item_id, count in counts.items():
        index = catalog.id_to_index.get(int(item_id))
        if index is not None and count > 0:
            values[index] = np.log(count + 1.0)
    return values


def _targets(table: HistoryTable, limit: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rows: list[int] = []
    positions: list[int] = []
    for row, user_start, user_end in zip(
        range(len(table.user_ids)), table.offset[:-1], table.offset[1:], strict=True
    ):
        positive_at = np.flatnonzero(table.is_positive[user_start:user_end])
        for local in positive_at:
            if local == 0:
                continue
            rows.append(row)
            positions.append(int(user_start) + int(local))
    row_arr = np.asarray(rows, dtype=np.int32)
    pos_arr = np.asarray(positions, dtype=np.int32)
    if len(row_arr) > limit:
        taken = np.random.default_rng(seed).choice(len(row_arr), size=limit, replace=False)
        taken.sort()
        row_arr = row_arr[taken]
        pos_arr = pos_arr[taken]
    return row_arr, pos_arr


def _batch_tensors(
    table: HistoryTable,
    demo: DemoVocab,
    rows: np.ndarray,
    positions: np.ndarray,
    cutoff_day: int,
    device: torch.device,
) -> tuple[torch.Tensor, ...]:
    batch = len(rows)
    lengths = []
    prefixes: list[tuple[int, int]] = []
    for row, position in zip(rows.tolist(), positions.tolist(), strict=True):
        user_start, _user_end = table.span(int(row))
        prefix_start = max(user_start, int(position) - MAXLEN)
        prefixes.append((prefix_start, int(position)))
        lengths.append(int(position) - prefix_start)
    width = max(lengths)
    item_index = np.zeros((batch, width), dtype=np.int64)
    steps = np.zeros((batch, width, 4), dtype=np.float32)
    pad = np.ones((batch, width), dtype=bool)
    age = np.zeros(batch, dtype=np.int64)
    sex = np.zeros(batch, dtype=np.int64)
    income = np.zeros(batch, dtype=np.int64)
    kids = np.zeros(batch, dtype=np.int64)
    targets = np.zeros(batch, dtype=np.int64)
    for index, (row, (start, end), length) in enumerate(
        zip(rows.tolist(), prefixes, lengths, strict=True)
    ):
        user_id = int(table.user_ids[row])
        item_index[index, :length] = table.item_index[start:end]
        steps[index, :length, 0] = table.pct[start:end]
        steps[index, :length, 1] = table.log_dur[start:end] / 10.0
        steps[index, :length, 2] = (cutoff_day - table.day[start:end].astype(np.int32)) / 180.0
        steps[index, :length, 3] = table.pct_missing[start:end]
        pad[index, :length] = False
        age[index] = demo.age_of.get(user_id, 0)
        sex[index] = demo.sex_of.get(user_id, 0)
        income[index] = demo.income_of.get(user_id, 0)
        kids[index] = demo.kids_of.get(user_id, 0)
        targets[index] = int(table.item_index[end])
    tensors = [
        torch.from_numpy(item_index),
        torch.from_numpy(steps),
        torch.from_numpy(pad),
        torch.from_numpy(age),
        torch.from_numpy(sex),
        torch.from_numpy(income),
        torch.from_numpy(kids),
        torch.from_numpy(targets),
        torch.tensor(lengths, dtype=torch.long),
    ]
    return tuple(tensor.to(device) for tensor in tensors)


def train_retriever(
    catalog: Catalog,
    demo: DemoVocab,
    text: np.ndarray,
    table: HistoryTable,
    counts: dict[int, int],
    cutoff_day: int,
    device: torch.device,
) -> Retriever:
    torch.manual_seed(0)
    model = Retriever(catalog, demo, text, _log_pop(catalog, counts)).to(device)
    rows, positions = _targets(table, MAX_TARGETS, seed=0)
    log(f"ретривер: {len(rows)} целей, {EPOCHS} эпох, устройство {device.type}")
    if len(rows) == 0:
        raise SystemExit("Нет целей для ретривера")
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    order = np.arange(len(rows))
    rng = np.random.default_rng(0)
    catalog_index = torch.arange(model.log_pop.shape[0], device=device)
    model.train()
    for epoch in range(EPOCHS):
        rng.shuffle(order)
        total = 0.0
        seen = 0
        last_dot = None
        for start in range(0, len(order), BATCH):
            batch_ids = order[start : start + BATCH]
            item_index, steps, pad, age, sex, income, kids, targets, lengths = _batch_tensors(
                table, demo, rows[batch_ids], positions[batch_ids], cutoff_day, device
            )
            optimizer.zero_grad(set_to_none=True)
            hidden = model.encode(item_index, steps, pad, age, sex, income, kids)
            query = hidden[torch.arange(len(batch_ids), device=device), lengths]
            all_vecs = model.item_vectors(catalog_index)
            logits = query @ all_vecs.T - model.log_pop
            logits[:, 0] = -1e9
            loss = nn.functional.cross_entropy(logits, targets)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total += float(loss.item()) * len(batch_ids)
            seen += len(batch_ids)
            last_dot = (query.detach() * all_vecs.detach()[targets]).sum(dim=-1)
        dot_mean = 0.0 if last_dot is None else float(last_dot.mean())
        log(f"ретривер эпоха {epoch + 1}: loss {total / seen:.4f}, dot {dot_mean:.2f}")
    model.eval()
    return model


def _inference_batch(
    table: HistoryTable,
    demo: DemoVocab,
    user_rows: list[int],
    cutoff_day: int,
    device: torch.device,
) -> tuple[torch.Tensor, ...]:
    spans = [crop_span(table, row, MAXLEN) for row in user_rows]
    lengths = [end - start for start, end in spans]
    width = max(lengths)
    batch = len(user_rows)
    item_index = np.zeros((batch, width), dtype=np.int64)
    steps = np.zeros((batch, width, 4), dtype=np.float32)
    pad = np.ones((batch, width), dtype=bool)
    age = np.zeros(batch, dtype=np.int64)
    sex = np.zeros(batch, dtype=np.int64)
    income = np.zeros(batch, dtype=np.int64)
    kids = np.zeros(batch, dtype=np.int64)
    query_pos: list[list[int]] = []
    for index, (row, (start, end), length) in enumerate(
        zip(user_rows, spans, lengths, strict=True)
    ):
        user_id = int(table.user_ids[row])
        item_index[index, :length] = table.item_index[start:end]
        steps[index, :length, 0] = table.pct[start:end]
        steps[index, :length, 1] = table.log_dur[start:end] / 10.0
        steps[index, :length, 2] = (cutoff_day - table.day[start:end].astype(np.int32)) / 180.0
        steps[index, :length, 3] = table.pct_missing[start:end]
        pad[index, :length] = False
        age[index] = demo.age_of.get(user_id, 0)
        sex[index] = demo.sex_of.get(user_id, 0)
        income[index] = demo.income_of.get(user_id, 0)
        kids[index] = demo.kids_of.get(user_id, 0)
        local = np.flatnonzero(table.is_positive[start:end])
        if len(local) == 0:
            local = np.asarray([length - 1], dtype=np.int64)
        local = local[-MAX_QUERIES:]
        query_pos.append((local + 1).astype(np.int64).tolist())
    tensors = [
        torch.from_numpy(array).to(device)
        for array in (item_index, steps, pad, age, sex, income, kids)
    ]
    return (*tensors, query_pos)


@torch.no_grad()
def retrieve(
    model: Retriever,
    catalog: Catalog,
    table: HistoryTable,
    demo: DemoVocab,
    user_ids: list[int],
    seen: dict[int, set[int]],
    cutoff_day: int,
    pool: int,
    device: torch.device,
    *,
    subtract_popularity: bool = True,
) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    model.eval()
    item_vecs = model.item_vectors(torch.arange(len(catalog.item_ids), device=device))
    found: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    batch_size = 128
    present = [user_id for user_id in user_ids if user_id in table.user_to_row]
    for start in range(0, len(present), batch_size):
        batch_users = present[start : start + batch_size]
        rows = [table.user_to_row[user_id] for user_id in batch_users]
        item_index, steps, pad, age, sex, income, kids, query_pos = _inference_batch(
            table, demo, rows, cutoff_day, device
        )
        hidden = model.encode(item_index, steps, pad, age, sex, income, kids)
        max_queries = max(len(positions) for positions in query_pos)
        queries = torch.zeros(len(batch_users), max_queries, hidden.shape[-1], device=device)
        query_mask = torch.zeros(len(batch_users), max_queries, dtype=torch.bool, device=device)
        for local, positions in enumerate(query_pos):
            queries[local, : len(positions)] = hidden[local, positions]
            query_mask[local, : len(positions)] = True
        scores = torch.matmul(queries, item_vecs.T)
        if subtract_popularity:
            scores = scores - model.log_pop
        scores = scores.masked_fill(~query_mask.unsqueeze(-1), -1e9)
        scores[:, :, 0] = -1e9
        for local, user_id in enumerate(batch_users):
            user_scores = scores[local]
            blocked = seen.get(user_id, ())
            if blocked:
                blocked_index = [
                    catalog.id_to_index[item_id]
                    for item_id in blocked
                    if item_id in catalog.id_to_index
                ]
                if blocked_index:
                    user_scores = user_scores.clone()
                    user_scores[:, blocked_index] = -1e9
            merged: dict[int, float] = {}
            width = min(PER_STATE, user_scores.shape[1])
            top_scores, top_index = torch.topk(user_scores, k=width, dim=1)
            for score_row, index_row in zip(top_scores.tolist(), top_index.tolist(), strict=True):
                for score, item_index_value in zip(score_row, index_row, strict=True):
                    if score < -1e8:
                        continue
                    previous = merged.get(item_index_value)
                    if previous is None or score > previous:
                        merged[item_index_value] = score
            ranked = sorted(
                merged.items(),
                key=lambda item: (-item[1], int(catalog.item_ids[item[0]])),
            )[:pool]
            if not ranked:
                continue
            ids = np.asarray(
                [int(catalog.item_ids[index]) for index, _score in ranked], dtype=np.int64
            )
            values = np.asarray([score for _index, score in ranked], dtype=np.float32)
            found[user_id] = (ids, values)
        if start == 0 or (start // batch_size) % 20 == 0:
            log(f"ретривер выдача {min(start + batch_size, len(present))}/{len(present)}")
    return found


@torch.no_grad()
def history_neighbors(
    item_vecs: np.ndarray,
    table: HistoryTable,
    catalog: Catalog,
    user_ids: list[int],
    seen: dict[int, set[int]],
    pool: int,
    device: torch.device,
    history: int = 40,
) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    """Ближайшие тайтлы к последним позитивам по скалярному произведению, без популярности."""
    vecs = torch.from_numpy(np.ascontiguousarray(item_vecs)).to(device)
    found: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    batch_size = 32
    present = [user_id for user_id in user_ids if user_id in table.user_to_row]
    for start in range(0, len(present), batch_size):
        batch_users = present[start : start + batch_size]
        queries = torch.zeros(len(batch_users), history, vecs.shape[1], device=device)
        query_mask = torch.zeros(len(batch_users), history, dtype=torch.bool, device=device)
        for local, user_id in enumerate(batch_users):
            row = table.user_to_row[user_id]
            span_start, span_end = table.span(row)
            positive = table.is_positive[span_start:span_end]
            positive_index = table.item_index[span_start:span_end][positive][-history:]
            if len(positive_index) == 0:
                continue
            index = torch.from_numpy(np.asarray(positive_index, dtype=np.int64)).to(device)
            queries[local, : len(index)] = vecs[index]
            query_mask[local, : len(index)] = True
        dots = torch.matmul(queries, vecs.T)
        dots = dots.masked_fill(~query_mask.unsqueeze(-1), -1e9)
        scores = dots.max(dim=1).values
        scores[:, 0] = -1e9
        width = min(pool, scores.shape[1])
        for local, user_id in enumerate(batch_users):
            if not bool(query_mask[local].any()):
                continue
            row_scores = scores[local]
            blocked = seen.get(user_id, ())
            if blocked:
                blocked_index = [
                    catalog.id_to_index[item_id]
                    for item_id in blocked
                    if item_id in catalog.id_to_index
                ]
                if blocked_index:
                    row_scores = row_scores.clone()
                    row_scores[blocked_index] = -1e9
            top_scores, top_index = torch.topk(row_scores, k=width)
            ranked = sorted(
                (
                    (int(index), float(score))
                    for score, index in zip(top_scores.tolist(), top_index.tolist(), strict=True)
                    if score > -1e8
                ),
                key=lambda item: (-item[1], int(catalog.item_ids[item[0]])),
            )
            if not ranked:
                continue
            ids = np.asarray(
                [int(catalog.item_ids[index]) for index, _score in ranked], dtype=np.int64
            )
            values = np.asarray([score for _index, score in ranked], dtype=np.float32)
            found[user_id] = (ids, values)
        if start == 0 or (start // batch_size) % 40 == 0:
            log(f"соседи {min(start + batch_size, len(present))}/{len(present)}")
    return found


def mix_pools(
    base: dict[int, tuple[np.ndarray, np.ndarray]],
    extra: dict[int, tuple[np.ndarray, np.ndarray]],
    user_ids: list[int],
    depth: int,
    quota: int,
) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    """В первой сотне оставляет место квоте соседей, дальше идет объединение пулов."""
    mixed: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    keep = depth - quota
    for user_id in user_ids:
        base_pool = base.get(user_id)
        extra_pool = extra.get(user_id)
        base_ids = [] if base_pool is None else [int(item_id) for item_id in base_pool[0]]
        extra_ids = [] if extra_pool is None else [int(item_id) for item_id in extra_pool[0]]
        chosen: list[int] = []
        seen_ids: set[int] = set()
        for item_id in base_ids[:keep]:
            if item_id not in seen_ids:
                chosen.append(item_id)
                seen_ids.add(item_id)
        for item_id in extra_ids:
            if len(chosen) >= depth:
                break
            if item_id not in seen_ids:
                chosen.append(item_id)
                seen_ids.add(item_id)
        for item_id in [*base_ids[keep:], *extra_ids]:
            if item_id not in seen_ids:
                chosen.append(item_id)
                seen_ids.add(item_id)
        if not chosen:
            continue
        mixed[user_id] = (
            np.asarray(chosen, dtype=np.int64),
            np.zeros(len(chosen), dtype=np.float32),
        )
    return mixed


def cpu_threads() -> None:
    threads = min(8, os.cpu_count() or 1)
    torch.set_num_threads(threads)
