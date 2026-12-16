"""Замороженный multilingual-e5-small. Проекция поверх векторов учится в ретривере."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from movie_recsys.prep import Catalog, log

MODEL_NAME = "intfloat/multilingual-e5-small"
MAX_LENGTH = 256


def _cache_paths(root: Path) -> tuple[Path, Path]:
    folder = root / "data" / "text"
    folder.mkdir(parents=True, exist_ok=True)
    return folder / "e5-small-256.npy", folder / "e5-small-256-ids.npy"


def encode_items(catalog: Catalog, root: Path) -> np.ndarray:
    vec_path, ids_path = _cache_paths(root)
    if vec_path.exists() and ids_path.exists():
        cached_ids = np.load(ids_path)
        if np.array_equal(cached_ids, catalog.item_ids):
            log("текстовые векторы беру из кэша")
            return np.load(vec_path)

    os.environ.setdefault("HF_HOME", str(root / "data" / "hf"))
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    import torch
    from transformers import AutoModel, AutoTokenizer

    log(f"считаю {MODEL_NAME}, обрезка {MAX_LENGTH} токенов")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    encoder = AutoModel.from_pretrained(MODEL_NAME)
    encoder.eval()
    hidden = int(encoder.config.hidden_size)
    vectors = np.zeros((len(catalog.item_ids), hidden), dtype=np.float32)
    batch_size = 32
    texts = catalog.text
    with torch.no_grad():
        for start in range(1, len(texts), batch_size):
            batch = texts[start : start + batch_size]
            tokens = tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=MAX_LENGTH,
                return_tensors="pt",
            )
            output = encoder(**tokens)
            mask = tokens["attention_mask"].unsqueeze(-1).to(output.last_hidden_state.dtype)
            pooled = (output.last_hidden_state * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
            vectors[start : start + len(batch)] = pooled.cpu().numpy()
            if start == 1 or (start // batch_size) % 50 == 0:
                log(f"текст {start + len(batch) - 1}/{len(texts) - 1}")
    np.save(vec_path, vectors)
    np.save(ids_path, catalog.item_ids)
    return vectors
