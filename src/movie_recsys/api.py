"""Ручка POST /v1/selection. Снимок читается при старте, на запрос башни не вызываются.

Запуск из корня репозитория:

    python -m movie_recsys.api
"""

from __future__ import annotations

import argparse
import json
import threading
import traceback
from datetime import UTC, datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from movie_recsys.serving import Snapshot, find_root, load_snapshot, select, snapshot_path

MAX_BODY = 65_536
MAX_EXCLUDE = 1000
LOG_NAME = "selection_log.jsonl"


class SelectionServer(ThreadingHTTPServer):
    snapshot: Snapshot
    log_path: Path
    log_lock: threading.Lock


class Handler(BaseHTTPRequestHandler):
    server: SelectionServer
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt: str, *args: object) -> None:
        return

    def do_GET(self) -> None:  # noqa: N802
        if self.path != "/health":
            self._send(404, {"error": "Неизвестный путь"})
            return
        snapshot = self.server.snapshot
        self._send(
            200,
            {
                "status": "ok",
                "model_version": snapshot.model_version,
                "cutoff": snapshot.cutoff,
                "contour": snapshot.contour,
            },
        )

    def do_POST(self) -> None:  # noqa: N802
        if self.path != "/v1/selection":
            self._send(404, {"error": "Неизвестный путь"})
            return
        try:
            payload = self._read_json()
            user_id, exclude, ceiling = _parse(payload)
            body = select(
                self.server.snapshot,
                user_id,
                exclude_item_ids=exclude,
                max_age_rating=ceiling,
            )
            _append_log(self.server, body)
        except ValueError as exc:
            self._send(400, {"error": str(exc)})
            return
        except Exception:
            traceback.print_exc()
            self._send(500, {"error": "Внутренняя ошибка"})
            return
        self._send(200, body)

    def _read_json(self) -> dict:
        length = self.headers.get("Content-Length")
        if length is None or not length.isdigit():
            raise ValueError("Нужен Content-Length")
        size = int(length)
        if size > MAX_BODY:
            raise ValueError("Тело запроса длиннее 64 КБ")
        raw = self.rfile.read(size)
        try:
            payload = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError("Тело запроса не json") from exc
        if not isinstance(payload, dict):
            raise ValueError("Тело запроса — объект")
        return payload

    def _send(self, status: int, payload: dict) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def _parse(payload: dict) -> tuple[int, list[int], int | None]:
    if "user_id" not in payload:
        raise ValueError("Нужен user_id")
    user_id = payload["user_id"]
    if isinstance(user_id, bool) or not isinstance(user_id, int):
        raise ValueError("user_id — целое число")
    k = payload.get("k", 10)
    if isinstance(k, bool) or k != 10:
        raise ValueError("k в этой итерации равен 10")
    exclude = payload.get("exclude_item_ids", [])
    if not isinstance(exclude, list) or len(exclude) > MAX_EXCLUDE:
        raise ValueError("exclude_item_ids — список не длиннее 1000")
    cleaned: list[int] = []
    for item_id in exclude:
        if isinstance(item_id, bool) or not isinstance(item_id, int):
            raise ValueError("exclude_item_ids содержит не целое число")
        cleaned.append(item_id)
    ceiling = payload.get("max_age_rating")
    if ceiling is not None and (isinstance(ceiling, bool) or not isinstance(ceiling, int)):
        raise ValueError("max_age_rating — целое число или null")
    return user_id, cleaned, ceiling


def _append_log(server: SelectionServer, body: dict) -> None:
    record = {
        "ts": datetime.now(UTC).isoformat(timespec="milliseconds"),
        "user_id": body["user_id"],
        "item_ids": [item["item_id"] for item in body["items"]],
        "model_version": server.snapshot.model_version,
        "fallback": body["fallback"],
    }
    line = json.dumps(record, ensure_ascii=False) + "\n"
    with server.log_lock, server.log_path.open("a", encoding="utf-8") as handle:
        handle.write(line)


def serve(host: str, port: int, root: Path) -> None:
    snapshot = load_snapshot(snapshot_path(root))
    server = SelectionServer((host, port), Handler)
    server.snapshot = snapshot
    server.log_path = root / "artifacts" / LOG_NAME
    server.log_lock = threading.Lock()
    server.log_path.parent.mkdir(parents=True, exist_ok=True)
    print(
        f"POST http://{host}:{port}/v1/selection, версия {snapshot.model_version}",
        flush=True,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    serve(args.host, args.port, find_root())


if __name__ == "__main__":
    main()
