"""Дообучение верхних слоев multilingual-e5. Нижние слои и тестовое окно не трогаем."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import torch
from torch import nn

from movie_recsys.prep import Catalog, HistoryTable, log
from movie_recsys.retriever import _targets
from movie_recsys.textvec import MODEL_NAME

UNFREEZE_LAYERS = 4
EPOCHS = 2
BATCH = 48
MAX_PAIRS = 200_000
TEMPERATURE = 20.0
QUERY_LENGTH = 96
PASSAGE_LENGTH = 192


def _paths(root: Path) -> tuple[Path, Path]:
    folder = root / "data" / "text"
    folder.mkdir(parents=True, exist_ok=True)
    return folder / "e5-tuned-256.npy", folder / "e5-tuned-256-ids.npy"


def _body(text: str) -> str:
    prefix = "passage: "
    if text.startswith(prefix):
        text = text[len(prefix) :]
    return text[:240]


def _query_text(catalog: Catalog, table: HistoryTable, row: int, position: int) -> str:
    user_start, _user_end = table.span(row)
    positive = table.is_positive[user_start:position]
    indexes = table.item_index[user_start:position][positive][-3:]
    if len(indexes) == 0 and position > user_start:
        indexes = table.item_index[position - 1 : position]
    chunks = [_body(catalog.text[int(index)]) for index in indexes if int(index) > 0]
    if not chunks:
        chunks = ["нет истории"]
    return "query: " + " / ".join(chunks)


def _encode(
    encoder: nn.Module,
    tokenizer,
    texts: list[str],
    max_length: int,
    device: torch.device,
) -> torch.Tensor:
    tokens = tokenizer(
        texts,
        padding=True,
        truncation=True,
        max_length=max_length,
        return_tensors="pt",
    )
    tokens = {key: value.to(device) for key, value in tokens.items()}
    output = encoder(**tokens)
    mask = tokens["attention_mask"].unsqueeze(-1).to(output.last_hidden_state.dtype)
    return (output.last_hidden_state * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)


def _unfreeze_top(encoder: nn.Module) -> None:
    for parameter in encoder.parameters():
        parameter.requires_grad = False
    if not hasattr(encoder, "encoder") or not hasattr(encoder.encoder, "layer"):
        raise SystemExit("У текстового энкодера нет encoder.layer")
    layers = encoder.encoder.layer
    if len(layers) <= UNFREEZE_LAYERS:
        raise SystemExit(f"В энкодере {len(layers)} слоев, ждали больше {UNFREEZE_LAYERS}")
    for layer in layers[-UNFREEZE_LAYERS:]:
        for parameter in layer.parameters():
            parameter.requires_grad = True
    opened = (parameter for parameter in encoder.parameters() if parameter.requires_grad)
    trainable = sum(parameter.numel() for parameter in opened)
    log(f"разморожены верхние {UNFREEZE_LAYERS} слоя e5, параметров {trainable}")


def _export(
    encoder: nn.Module,
    tokenizer,
    catalog: Catalog,
    device: torch.device,
    vec_path: Path,
    ids_path: Path,
) -> np.ndarray:
    encoder.eval()
    hidden = int(encoder.config.hidden_size)
    vectors = np.zeros((len(catalog.item_ids), hidden), dtype=np.float32)
    texts = catalog.text
    with torch.no_grad():
        for start in range(1, len(texts), BATCH):
            batch = texts[start : start + BATCH]
            pooled = _encode(encoder, tokenizer, batch, PASSAGE_LENGTH, device)
            vectors[start : start + len(batch)] = pooled.float().cpu().numpy()
    np.save(vec_path, vectors)
    np.save(ids_path, catalog.item_ids)
    return vectors


def tuned_item_vectors(
    catalog: Catalog,
    table: HistoryTable,
    log_pop: np.ndarray,
    root: Path,
    device: torch.device,
) -> np.ndarray:
    vec_path, ids_path = _paths(root)
    if vec_path.exists() and ids_path.exists():
        cached_ids = np.load(ids_path)
        if np.array_equal(cached_ids, catalog.item_ids):
            log("дообученные текстовые векторы беру из файла")
            return np.load(vec_path)

    os.environ.setdefault("HF_HOME", str(root / "data" / "hf"))
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    from transformers import AutoModel, AutoTokenizer

    rows, positions = _targets(table, MAX_PAIRS, seed=0)
    if len(rows) == 0:
        raise SystemExit("Нет пар для дообучения текста")
    queries = [
        _query_text(catalog, table, int(row), int(position))
        for row, position in zip(rows.tolist(), positions.tolist(), strict=True)
    ]
    targets = table.item_index[positions]
    passages = [catalog.text[int(index)] for index in targets.tolist()]
    target_index = torch.from_numpy(targets.astype(np.int64))
    pop = torch.from_numpy(log_pop.astype(np.float32))
    log(f"текст: {len(queries)} пар, {EPOCHS} эпохи, устройство {device.type}")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    encoder = AutoModel.from_pretrained(MODEL_NAME).to(device)
    _unfreeze_top(encoder)
    optimizer = torch.optim.AdamW(
        (parameter for parameter in encoder.parameters() if parameter.requires_grad),
        lr=2e-5,
    )
    scaler = torch.amp.GradScaler(device.type, enabled=device.type == "cuda")
    order = np.arange(len(queries))
    rng = np.random.default_rng(0)
    encoder.train()
    for epoch in range(EPOCHS):
        rng.shuffle(order)
        total = 0.0
        seen = 0
        for start in range(0, len(order), BATCH):
            batch_ids = order[start : start + BATCH]
            query_batch = [queries[int(index)] for index in batch_ids]
            passage_batch = [passages[int(index)] for index in batch_ids]
            batch_targets = target_index[batch_ids].to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device.type, enabled=device.type == "cuda"):
                query_vec = nn.functional.normalize(
                    _encode(encoder, tokenizer, query_batch, QUERY_LENGTH, device),
                    dim=-1,
                )
                passage_vec = nn.functional.normalize(
                    _encode(encoder, tokenizer, passage_batch, PASSAGE_LENGTH, device),
                    dim=-1,
                )
                logits = TEMPERATURE * (query_vec @ passage_vec.T) - pop.to(device)[batch_targets]
                labels = torch.arange(len(batch_ids), device=device)
                loss = nn.functional.cross_entropy(logits, labels)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(
                (parameter for parameter in encoder.parameters() if parameter.requires_grad),
                1.0,
            )
            scaler.step(optimizer)
            scaler.update()
            total += float(loss.item()) * len(batch_ids)
            seen += len(batch_ids)
            if start == 0 or (start // BATCH) % 200 == 0:
                log(f"текст эпоха {epoch + 1}: шаг {start + len(batch_ids)}/{len(order)}")
        log(f"текст эпоха {epoch + 1}: loss {total / seen:.4f}")
    vectors = _export(encoder, tokenizer, catalog, device, vec_path, ids_path)
    log(f"текстовые векторы записаны в {vec_path.name}")
    return vectors
