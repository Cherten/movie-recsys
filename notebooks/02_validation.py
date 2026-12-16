"""Обучение бейзлайнов и моделей на валидационном окне.

Запуск из корня репозитория:

    python notebooks/02_validation.py

Нужна группа зависимостей train. Csv лежат в data/data_original/.
Скрипт отбрасывает строки с 9 августа 2021 и пишет reports/validation.md.
Веса остаются в artifacts/ и в git не входят.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
DEPS = ROOT / ".pydeps"
if DEPS.exists():
    sys.path.append(str(DEPS))

from movie_recsys.validate import main  # noqa: E402

if __name__ == "__main__":
    main()
