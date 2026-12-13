"""Тесты HTTP-приёмника webhook-уведомлений Alertmanager."""

from __future__ import annotations

import http.client
import json
import threading
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, Iterator

import pytest

from hw4.webhook_receiver import (
    AlertsHTTPServer,
    append_alerts,
    create_server,
    extract_alerts,
)


@contextmanager
def _running_server(log_file: Path) -> Iterator[AlertsHTTPServer]:
    """Поднять сервер на свободном порту в фоновом потоке и корректно погасить.

    Args:
        log_file: Путь к JSONL-журналу алертов.

    Yields:
        Запущенный сервер (адрес и порт доступны в ``server.server_address``).
    """
    # Порт 0 — ОС сама выберет свободный, тесты не конфликтуют между собой.
    server = create_server("127.0.0.1", 0, log_file)
    thread = threading.Thread(
        target=server.serve_forever,
        # Меньший poll_interval ускоряет остановку после shutdown().
        kwargs={"poll_interval": 0.05},
        daemon=True,
    )
    thread.start()
    try:
        yield server
    finally:
        # shutdown() должен вызываться из другого потока, чем serve_forever().
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
        assert not thread.is_alive(), "Фоновый поток сервера не остановился"


def _request(
    server: AlertsHTTPServer,
    method: str,
    path: str,
    body: bytes | None = None,
    headers: dict[str, str] | None = None,
) -> tuple[int, Any]:
    """Выполнить HTTP-запрос к тестовому серверу.

    Args:
        server: Запущенный сервер.
        method: HTTP-метод.
        path: Путь запроса.
        body: Тело запроса в байтах.
        headers: Дополнительные заголовки.

    Returns:
        Пара ``(status_code, разобранный_json_или_None)``.
    """
    host, port = server.server_address[0], server.server_address[1]
    connection = http.client.HTTPConnection(host, port, timeout=5)
    try:
        connection.request(method, path, body=body, headers=headers or {})
        response = connection.getresponse()
        raw = response.read()
        payload = json.loads(raw.decode("utf-8")) if raw else None
        return response.status, payload
    finally:
        connection.close()


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    """Прочитать JSONL-журнал в список объектов."""
    lines = path.read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def test_health_endpoint(tmp_path: Path) -> None:
    """GET /health отвечает 200 и статусом ok."""
    with _running_server(tmp_path / "alerts.jsonl") as server:
        status, payload = _request(server, "GET", "/health")

    assert status == 200
    assert payload == {"status": "ok"}


def test_unknown_paths_return_404(tmp_path: Path) -> None:
    """Неизвестные пути возвращают 404 и для GET, и для POST."""
    with _running_server(tmp_path / "alerts.jsonl") as server:
        get_status, _ = _request(server, "GET", "/nope")
        post_status, _ = _request(
            server,
            "POST",
            "/wrong",
            body=b"{}",
            headers={"Content-Type": "application/json"},
        )

    assert get_status == 404
    assert post_status == 404


def test_post_alerts_writes_jsonl(tmp_path: Path) -> None:
    """POST /alerts пишет каждый алерт строкой с timestamp и отвечает 200."""
    log_file = tmp_path / "nested" / "alerts.jsonl"
    payload = {
        "version": "4",
        "status": "firing",
        "alerts": [
            {
                "status": "firing",
                "labels": {
                    "alertname": "CreditModelF1Drop",
                    "scenario": "age_shift",
                    "severity": "critical",
                },
                "annotations": {"summary": "F1 упал"},
            },
            {
                "status": "resolved",
                "labels": {
                    "alertname": "CreditDatasetDrift",
                    "scenario": "target_shift",
                    "severity": "warning",
                },
            },
        ],
    }
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")

    with _running_server(log_file) as server:
        status, response = _request(
            server,
            "POST",
            "/alerts",
            body=body,
            headers={"Content-Type": "application/json"},
        )

    assert status == 200
    assert response == {"status": "ok"}

    records = _read_jsonl(log_file)
    assert len(records) == 2
    # Каждая запись содержит время приёма и исходный объект алерта.
    for record in records:
        assert isinstance(record["received_at"], str)
        datetime.fromisoformat(record["received_at"])
        assert record["alert"]["labels"]["alertname"].startswith("Credit")
    names = [record["alert"]["labels"]["alertname"] for record in records]
    assert names == ["CreditModelF1Drop", "CreditDatasetDrift"]
    # Кириллица сохраняется в читаемом виде (ensure_ascii=False).
    assert "F1 упал" in log_file.read_text(encoding="utf-8")


def test_post_alerts_accepts_plain_list(tmp_path: Path) -> None:
    """Допускается и «голый» список алертов без обёртки Alertmanager."""
    log_file = tmp_path / "alerts.jsonl"
    body = json.dumps(
        [{"labels": {"alertname": "CreditTargetDrift"}}],
    ).encode("utf-8")

    with _running_server(log_file) as server:
        status, _ = _request(
            server,
            "POST",
            "/alerts",
            body=body,
            headers={"Content-Type": "application/json"},
        )

    assert status == 200
    records = _read_jsonl(log_file)
    assert len(records) == 1
    assert records[0]["alert"]["labels"]["alertname"] == "CreditTargetDrift"


def test_invalid_json_returns_400(tmp_path: Path) -> None:
    """Битый JSON и неверная структура дают 400, журнал не создаётся."""
    log_file = tmp_path / "alerts.jsonl"

    with _running_server(log_file) as server:
        bad_json_status, _ = _request(
            server,
            "POST",
            "/alerts",
            body=b"{oops",
            headers={"Content-Type": "application/json"},
        )
        no_alerts_status, _ = _request(
            server,
            "POST",
            "/alerts",
            body=b'{"foo": "bar"}',
            headers={"Content-Type": "application/json"},
        )
        empty_status, _ = _request(
            server,
            "POST",
            "/alerts",
            body=b"",
            headers={"Content-Type": "application/json"},
        )

    assert bad_json_status == 400
    assert no_alerts_status == 400
    assert empty_status == 400
    # Ни одна неуспешная попытка не должна оставить строк в журнале.
    assert not log_file.exists() or _read_jsonl(log_file) == []


def test_append_alerts_creates_parent_and_timestamps(tmp_path: Path) -> None:
    """append_alerts создаёт папки и использует переданный timestamp."""
    log_file = tmp_path / "deep" / "dir" / "alerts.jsonl"

    written = append_alerts(
        log_file,
        [
            {"labels": {"alertname": "A"}},
            {"labels": {"alertname": "B"}},
        ],
        received_at="2026-01-01T00:00:00+00:00",
    )

    assert written == 2
    records = _read_jsonl(log_file)
    assert [record["received_at"] for record in records] == [
        "2026-01-01T00:00:00+00:00",
        "2026-01-01T00:00:00+00:00",
    ]
    assert [record["alert"]["labels"]["alertname"] for record in records] == [
        "A",
        "B",
    ]


def test_extract_alerts_validation() -> None:
    """extract_alerts понимает оба формата и отвергает мусор."""
    assert extract_alerts([{"labels": {}}]) == [{"labels": {}}]
    assert extract_alerts({"alerts": [{"labels": {}}]}) == [{"labels": {}}]

    with pytest.raises(ValueError):
        extract_alerts({"foo": "bar"})
    with pytest.raises(ValueError):
        extract_alerts([1, 2, 3])
    with pytest.raises(ValueError):
        extract_alerts("just a string")
