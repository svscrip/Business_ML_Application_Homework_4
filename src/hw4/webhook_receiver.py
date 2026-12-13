"""HTTP-приёмник webhook-уведомлений Alertmanager.

Сервер написан на стандартной библиотеке (``ThreadingHTTPServer`` +
``BaseHTTPRequestHandler``), без FastAPI и других веб-фреймворков.

Эндпоинты:

* ``POST /alerts`` — принять JSON от Alertmanager и дописать каждый алерт
  отдельной строкой в JSONL-журнал;
* ``GET /health`` — проверка работоспособности;
* любой другой путь — ``404``.

Запуск::

    python -m hw4.webhook_receiver --port 5001 \
        --log-file artifacts/alerts.jsonl
"""

from __future__ import annotations

import argparse
import json
import logging
import threading
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Iterable, Mapping
from urllib.parse import urlsplit

LOGGER = logging.getLogger("hw4.webhook")

DEFAULT_PORT = 5001
DEFAULT_LOG_FILE = Path("artifacts/alerts.jsonl")

# Ограничение на размер тела запроса: защищает от случайного/злонамеренного
# «мегабайтного» POST. Alertmanager-пакеты обычно весят единицы килобайт.
MAX_BODY_BYTES = 5 * 1024 * 1024

# Блокировка на время записи в файл: ThreadingHTTPServer обрабатывает запросы
# параллельно, и без неё строки JSONL могли бы перемешаться.
_WRITE_LOCK = threading.Lock()


def _utc_now_iso() -> str:
    """Вернуть текущее время UTC в формате ISO 8601 с секундами.

    Returns:
        Строка вида ``2026-01-01T00:00:00+00:00``.
    """
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def append_alerts(
    log_file: Path,
    alerts: Iterable[Mapping[str, Any]],
    received_at: str | None = None,
) -> int:
    """Дописать алерты в JSONL-журнал.

    Каждая строка журнала — отдельный JSON-объект с полями ``received_at``
    (время приёма) и ``alert`` (исходный объект алерта Alertmanager).

    Args:
        log_file: Путь к JSONL-файлу; родительские папки создаются.
        alerts: Последовательность алертов (словарей).
        received_at: Метка времени приёма; по умолчанию — текущее UTC-время.

    Returns:
        Количество записанных алертов.
    """
    log_file = Path(log_file)
    log_file.parent.mkdir(parents=True, exist_ok=True)
    stamp = received_at or _utc_now_iso()

    written = 0
    # Держим блокировку на всё время записи, чтобы параллельные запросы
    # не перемешали строки между собой.
    with _WRITE_LOCK, log_file.open("a", encoding="utf-8") as fh:
        for alert in alerts:
            record = {"received_at": stamp, "alert": dict(alert)}
            # ensure_ascii=False сохраняет кириллицу в читаемом виде.
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
            written += 1
    return written


def extract_alerts(payload: Any) -> list[dict[str, Any]]:
    """Извлечь список алертов из тела webhook-запроса Alertmanager.

    Поддерживаются оба варианта:

    * стандартный пакет Alertmanager — объект с ключом ``alerts`` (список);
    * «голый» список алертов (удобно для ручной проверки через curl).

    Args:
        payload: Разобранный JSON из тела запроса.

    Returns:
        Список алертов-словарей.

    Raises:
        ValueError: Если структура не соответствует ожидаемой или содержит
            элементы, не являющиеся JSON-объектами.
    """
    if isinstance(payload, list):
        items = payload
    elif isinstance(payload, dict) and isinstance(payload.get("alerts"), list):
        items = payload["alerts"]
    else:
        raise ValueError("Ожидался список алертов или объект с полем 'alerts'")

    alerts: list[dict[str, Any]] = []
    for item in items:
        if not isinstance(item, dict):
            raise ValueError("Каждый алерт должен быть JSON-объектом")
        alerts.append(item)
    return alerts


class AlertsHTTPServer(ThreadingHTTPServer):
    """HTTP-сервер, хранящий путь к JSONL-журналу для обработчика.

    Настройки живут на объекте сервера, а не в глобальных переменных:
    так тесты могут поднимать несколько независимых серверов.
    """

    daemon_threads = True
    allow_reuse_address = True

    def __init__(
        self,
        server_address: tuple[str, int],
        log_file: Path,
        handler_class: type[BaseHTTPRequestHandler] | None = None,
    ) -> None:
        """Создать сервер.

        Args:
            server_address: Пара ``(host, port)``; порт 0 — выбрать свободный.
            log_file: Путь к JSONL-журналу алертов.
            handler_class: Класс обработчика (по умолчанию ``AlertsHandler``).
        """
        self.log_file = Path(log_file)
        super().__init__(server_address, handler_class or AlertsHandler)


class AlertsHandler(BaseHTTPRequestHandler):
    """Обработчик HTTP-запросов приёмника алертов."""

    # Сужаем тип, чтобы обращаться к настройкам сервера без приведения типов.
    server: AlertsHTTPServer

    # Не раскрываем версию Python в заголовке Server.
    server_version = "Hw4AlertsReceiver/0.1"
    sys_version = ""

    def do_GET(self) -> None:  # noqa: N802 - имя задано базовым классом
        """Обработать GET: ``/health`` — 200, остальное — 404."""
        path = urlsplit(self.path).path
        if path == "/health":
            self._send_json(200, {"status": "ok"})
            return
        self._send_json(404, {"status": "error", "detail": "not found"})

    def do_POST(self) -> None:  # noqa: N802 - имя задано базовым классом
        """Обработать POST: ``/alerts`` — принять алерты, остальное — 404."""
        path = urlsplit(self.path).path
        if path != "/alerts":
            # Вычитываем тело до ответа: иначе на Windows клиент может
            # получить RST вместо 404 (соединение закроется с непрочитанным
            # телом запроса).
            self._discard_body()
            self._send_json(404, {"status": "error", "detail": "not found"})
            return

        try:
            payload = self._read_json_body()
            alerts = extract_alerts(payload)
            written = append_alerts(self.server.log_file, alerts)
        except ValueError as exc:
            # Ошибки формата тела запроса: клиент прислал не то, что ждём.
            LOGGER.warning("Некорректный webhook-запрос: %s", exc)
            self._send_json(400, {"status": "error", "detail": str(exc)})
            return
        except OSError as exc:
            # Ошибки файловой системы (нет прав, диск заполнен и т.п.).
            LOGGER.error("Не удалось записать алерты в журнал: %s", exc)
            self._send_json(500, {"status": "error", "detail": "log write failed"})
            return

        # Кратко логируем каждый алерт: имя, статус и сценарий (если есть).
        for alert in alerts:
            labels = alert.get("labels")
            labels = labels if isinstance(labels, dict) else {}
            LOGGER.info(
                "Алерт %s: status=%s scenario=%s",
                labels.get("alertname", "<unknown>"),
                alert.get("status", "<unknown>"),
                labels.get("scenario", "-"),
            )
        LOGGER.info(
            "Принято алертов: %d, журнал: %s",
            written,
            self.server.log_file,
        )
        self._send_json(200, {"status": "ok"})

    def _discard_body(self) -> None:
        """Прочитать и отбросить тело запроса, не отправляя ответ.

        Нужен для неизвестных POST-путей: если ответить и закрыть соединение,
        не вычитав тело, клиент на Windows может получить ConnectionAborted
        вместо корректного 404. Ошибки заголовка игнорируются — в этом случае
        ответ всё равно будет отправлен, а соединение закроется штатно.
        """
        raw_length = self.headers.get("Content-Length")
        if raw_length is None:
            return
        try:
            length = int(raw_length)
        except (TypeError, ValueError):
            return
        if 0 < length <= MAX_BODY_BYTES:
            self.rfile.read(length)

    def _read_json_body(self) -> Any:
        """Прочитать и распарсить JSON из тела запроса.

        Returns:
            Результат ``json.loads``.

        Raises:
            ValueError: Если размер тела отсутствует/некорректен, тело пустое
                или содержит невалидный JSON/не-UTF-8.
        """
        raw_length = self.headers.get("Content-Length")
        if raw_length is None:
            raise ValueError("Отсутствует заголовок Content-Length")
        try:
            length = int(raw_length)
        except (TypeError, ValueError) as exc:
            raise ValueError("Некорректный Content-Length") from exc

        if length <= 0:
            raise ValueError("Пустое тело запроса")
        if length > MAX_BODY_BYTES:
            raise ValueError("Тело запроса слишком большое")

        body = self.rfile.read(length)
        try:
            return json.loads(body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError(f"Некорректный JSON: {exc}") from exc

    def _send_json(self, status_code: int, payload: Mapping[str, Any]) -> None:
        """Отправить JSON-ответ с корректным Content-Length.

        Args:
            status_code: HTTP-код ответа.
            payload: Объект, который нужно сериализовать в JSON.
        """
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status_code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format: str, *args: Any) -> None:
        """Перенаправить стандартный лог сервера в ``logging``.

        Args:
            format: Формат сообщения (имя аргумента задано базовым классом).
            *args: Аргументы форматирования.
        """
        LOGGER.debug("%s - %s", self.address_string(), format % args)


def create_server(
    host: str,
    port: int,
    log_file: Path,
) -> AlertsHTTPServer:
    """Создать (но не запустить) HTTP-сервер приёмника алертов.

    Args:
        host: Адрес прослушивания, например ``127.0.0.1``.
        port: Порт; ``0`` — выбрать свободный (удобно в тестах).
        log_file: Путь к JSONL-журналу алертов.

    Returns:
        Готовый к ``serve_forever()`` сервер.
    """
    return AlertsHTTPServer((host, port), log_file)


def main(argv: list[str] | None = None) -> int:
    """Точка входа CLI приёмника алертов.

    Args:
        argv: Аргументы командной строки без имени программы. ``None`` —
        взять ``sys.argv[1:]``.

    Returns:
        Код возврата 0 после штатной остановки по Ctrl+C.
    """
    parser = argparse.ArgumentParser(
        description="Webhook-приёмник алертов Alertmanager (JSONL-журнал).",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=DEFAULT_PORT,
        help="Порт HTTP-сервера (по умолчанию: %(default)s).",
    )
    parser.add_argument(
        "--log-file",
        type=Path,
        default=DEFAULT_LOG_FILE,
        help="JSONL-файл журнала алертов (по умолчанию: %(default)s).",
    )
    parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="Адрес прослушивания (по умолчанию: %(default)s).",
    )
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    log_file = Path(args.log_file)
    # Создаём папку заранее, чтобы первый POST не падал из-за её отсутствия.
    log_file.parent.mkdir(parents=True, exist_ok=True)

    server = create_server(args.host, args.port, log_file)
    host, port = server.server_address[0], server.server_address[1]
    LOGGER.info(
        "Webhook-приёмник запущен: http://%s:%s/alerts (журнал: %s)",
        host,
        port,
        log_file,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        LOGGER.info("Получен Ctrl+C, останавливаю сервер")
    finally:
        # server_close освобождает сокет; shutdown() не нужен, так как
        # serve_forever уже завершился.
        server.server_close()
    return 0


if __name__ == "__main__":  # pragma: no cover - ручной запуск
    raise SystemExit(main())
