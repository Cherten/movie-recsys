"""Дообучение верхних слоев e5 на GPU. Тест 9–22 августа не читается.

Запуск из корня репозитория, нужен CUDA:

    python notebooks/04_gpu_train.py

Отчет пишется в reports/gpu_validation.md. Замороженные векторы e5 не перезаписываются.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
DEPS = ROOT / ".pydeps"
if DEPS.exists():
    sys.path.append(str(DEPS))

from movie_recsys.gpu_train import main  # noqa: E402

if __name__ == "__main__":
    main()
