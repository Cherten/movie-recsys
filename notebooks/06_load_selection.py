"""Нагрузка POST /v1/selection и сверка ручки со снимком.

Снимок собирается заново, если его еще нет: сверка со списками валидации
сидит внутри сборки. Тест 9–22 августа не считается.

    python notebooks/06_load_selection.py
"""

from __future__ import annotations

import contextlib
import json
import os
import platform
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
DEPS = ROOT / ".pydeps"
if DEPS.exists():
    sys.path.append(str(DEPS))

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from movie_recsys.prep import log  # noqa: E402
from movie_recsys.serving import (  # noqa: E402
    build_snapshot,
    load_snapshot,
    route,
    save_snapshot,
    select,
    snapshot_path,
)

WORKERS = (1, 2, 4, 8)
REQUESTS = 1500
WARMUP = 100


def machine_label() -> str:
    brand = platform.machine()
    with contextlib.suppress(OSError, subprocess.CalledProcessError):
        brand = subprocess.check_output(
            ["sysctl", "-n", "machdep.cpu.brand_string"], text=True
        ).strip()
    return f"{brand}, ядер {os.cpu_count()}"


def check_filters(snapshot) -> None:
    cold = int(snapshot.history_ids[-1]) + 1
    plain = select(snapshot, cold)
    if select(snapshot, cold) != plain:
        raise SystemExit("Повторный запрос дал другой список")
    if plain["fallback"] != "no_history":
        raise SystemExit(f"Холодный пользователь получил {plain['fallback']}")
    first = plain["items"][0]["item_id"]
    excluded = select(snapshot, cold, exclude_item_ids=[first])
    if any(item["item_id"] == first for item in excluded["items"]):
        raise SystemExit("exclude_item_ids не убрал тайтл")
    limited = select(snapshot, cold, max_age_rating=18)
    for item in limited["items"]:
        rating = snapshot.age_rating.get(item["item_id"])
        if rating is not None and rating > 18:
            raise SystemExit(f"max_age_rating пропустил {item['item_id']} с рейтингом {rating}")
    high = [
        item["item_id"]
        for item in plain["items"]
        if snapshot.age_rating.get(item["item_id"], -1) > 18
    ]
    if high and [item["item_id"] for item in limited["items"]] == [
        item["item_id"] for item in plain["items"]
    ]:
        raise SystemExit("Потолок возраста не изменил десятку, хотя в ней есть рейтинг выше 18")
    below = next(
        int(user_id)
        for user_id in snapshot.history_ids
        if route(snapshot, int(user_id))[0] == "below_threshold"
    )
    if route(snapshot, int(snapshot.positive_ids[0]))[0] != "global_top":
        raise SystemExit("Пользователь с позитивом не получил общий топ")
    if select(snapshot, below)["fallback"] != "below_threshold":
        raise SystemExit("История ниже порога получила другую метку")
    log(f"фильтры сошлись, холодный {cold}, ниже порога {below}")


def post(url: str, payload: dict) -> tuple[int, float, dict]:
    data = json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    started = time.perf_counter()
    try:
        with urllib.request.urlopen(request, timeout=5) as response:
            body = json.loads(response.read().decode("utf-8"))
            status = int(response.status)
    except urllib.error.HTTPError as exc:
        body = json.loads(exc.read().decode("utf-8"))
        status = int(exc.code)
    return status, (time.perf_counter() - started) * 1000.0, body


def wait_until_ready(url: str) -> None:
    for _attempt in range(100):
        try:
            with urllib.request.urlopen(url, timeout=1) as response:
                if response.status == 200:
                    return
        except (urllib.error.URLError, TimeoutError):
            time.sleep(0.1)
    raise SystemExit("Сервис не поднялся")


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def start_server(port: int) -> subprocess.Popen:
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT / "src") + os.pathsep + env.get("PYTHONPATH", "")
    log_path = ROOT / "artifacts" / "serve.log"
    handle = log_path.open("w", encoding="utf-8")
    process = subprocess.Popen(
        [sys.executable, "-m", "movie_recsys.api", "--port", str(port)],
        cwd=ROOT,
        env=env,
        stdout=handle,
        stderr=subprocess.STDOUT,
    )
    process._log_handle = handle  # type: ignore[attr-defined]
    return process


def stop_server(process: subprocess.Popen) -> None:
    process.terminate()
    try:
        process.wait(timeout=5)
    except subprocess.TimeoutExpired:
        process.kill()
    handle = getattr(process, "_log_handle", None)
    if handle is not None:
        handle.close()


def http_matches(url: str, snapshot, user_id: int) -> None:
    status, _elapsed, body = post(url, {"user_id": user_id, "k": 10})
    if status != 200 or body != select(snapshot, user_id):
        raise SystemExit(f"Ручка не повторила снимок для {user_id}: {status} {body}")


def payloads_for(snapshot) -> list[dict]:
    rng = np.random.default_rng(0)
    positive = rng.choice(snapshot.positive_ids, size=REQUESTS, replace=True)
    payloads = []
    banned = [int(item_id) for item_id in snapshot.global_ranking[:2]]
    for index, user_id in enumerate(positive.tolist()):
        payload: dict = {"user_id": int(user_id), "k": 10}
        if index % 10 == 0:
            payload["exclude_item_ids"] = banned
            payload["max_age_rating"] = 18
        payloads.append(payload)
    return payloads


def run_level(url: str, payloads: list[dict], workers: int) -> dict:
    latencies: list[float] = []
    errors = 0
    started = time.perf_counter()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(post, url, payload) for payload in payloads]
        for future in futures:
            status, elapsed, _body = future.result()
            if status != 200:
                errors += 1
                continue
            latencies.append(elapsed)
    wall = time.perf_counter() - started
    values = np.asarray(latencies, dtype=np.float64)
    return {
        "workers": workers,
        "n": len(payloads),
        "errors": errors,
        "p50_ms": round(float(np.percentile(values, 50)), 2),
        "p95_ms": round(float(np.percentile(values, 95)), 2),
        "p99_ms": round(float(np.percentile(values, 99)), 2),
        "mean_ms": round(float(values.mean()), 2),
        "rps": round(len(payloads) / wall, 1),
    }


def draw(rows: list[dict], path: Path) -> None:
    plt.rcParams["font.family"] = "DejaVu Sans"
    workers = [row["workers"] for row in rows]
    figure, axis = plt.subplots(figsize=(7.2, 4.2))
    axis.plot(workers, [row["p50_ms"] for row in rows], marker="o", label="p50")
    axis.plot(workers, [row["p95_ms"] for row in rows], marker="o", label="p95")
    axis.plot(workers, [row["p99_ms"] for row in rows], marker="o", label="p99")
    axis.set_xlabel("Одновременных запросов")
    axis.set_ylabel("Задержка, мс")
    axis.set_title("POST /v1/selection, один процесс")
    axis.set_xticks(workers)
    axis.legend()
    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=120)
    plt.close(figure)


def write_report(summary: dict, path: Path) -> None:
    lines = [
        "# Нагрузка POST /v1/selection",
        "",
        "Скрипт `notebooks/06_load_selection.py`. Сервис — один процесс на 127.0.0.1, "
        f"снимок `{summary['model_version']}`. Тест 9–22 августа не открывался. "
        "Клиент мерит время от отправки json до чтения ответа, сеть — петля на той же машине.",
        "",
        f"Машина — {summary['machine']}. Запросов на уровень — {summary['requests']}. "
        f"Ошибок — {sum(row['errors'] for row in summary['levels'])}.",
        "",
        "| Потоков | p50, мс | p95, мс | p99, мс | Запросов в секунду |",
        "| ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in summary["levels"]:
        lines.append(
            f"| {row['workers']} | {row['p50_ms']:.2f} | {row['p95_ms']:.2f} "
            f"| {row['p99_ms']:.2f} | {row['rps']:.1f} |"
        )
    lines.extend(
        [
            "",
            "Каждый десятый запрос передает два `exclude_item_ids` и `max_age_rating` 18. "
            "Остальные спрашивают десятку пользователя с позитивом до 26 июля.",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    path = snapshot_path(ROOT)
    if path.exists():
        snapshot = load_snapshot(path)
        log(f"снимок уже есть, {path.stat().st_size} байт")
    else:
        snapshot = build_snapshot(ROOT)
        save_snapshot(snapshot, path)
    check_filters(snapshot)
    port = free_port()
    process = start_server(port)
    base = f"http://127.0.0.1:{port}"
    try:
        wait_until_ready(base + "/health")
        http_matches(base + "/v1/selection", snapshot, int(snapshot.positive_ids[0]))
        cold = int(snapshot.history_ids[-1]) + 1
        http_matches(base + "/v1/selection", snapshot, cold)
        status, _elapsed, body = post(base + "/v1/selection", {"user_id": cold, "k": 5})
        if status != 400:
            raise SystemExit(f"k=5 вернуло {status}: {body}")
        log("ручка повторяет снимок")
        level_payloads = payloads_for(snapshot)
        for _index in range(WARMUP):
            post(base + "/v1/selection", level_payloads[_index % len(level_payloads)])
        rows = [run_level(base + "/v1/selection", level_payloads, workers) for workers in WORKERS]
    finally:
        stop_server(process)
    for row in rows:
        log(
            f"потоков {row['workers']}: p50 {row['p50_ms']} мс, "
            f"p95 {row['p95_ms']} мс, {row['rps']} запр/с, ошибок {row['errors']}"
        )
    summary = {
        "model_version": snapshot.model_version,
        "cutoff": snapshot.cutoff,
        "contour": snapshot.contour,
        "machine": machine_label(),
        "requests": REQUESTS,
        "snapshot_bytes": path.stat().st_size,
        "levels": rows,
    }
    report_dir = ROOT / "reports"
    (report_dir / "load_selection.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    write_report(summary, report_dir / "load_selection.md")
    draw(rows, report_dir / "figures" / "load_selection.png")
    log("отчет reports/load_selection.md")


if __name__ == "__main__":
    main()
