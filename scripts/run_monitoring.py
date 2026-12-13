"""Локальный запуск мониторингового стека ДЗ 4 без Docker.

Скрипт поднимает четыре процесса:

* ``hw4.webhook_receiver`` — приёмник алертов Alertmanager (JSONL-журнал);
* ``hw4.exporter`` — Prometheus-экспортёр ``artifacts/metrics.json``;
* Prometheus — сбор метрик и вычисление правил алертинга;
* Alertmanager — маршрутизация алертов в webhook.

stdout/stderr каждого сервиса пишутся в отдельный файл
``artifacts/logs/<service>.log``, чтобы выводы не смешивались. Остановка —
Ctrl+C: все процессы получают ``terminate()``, затем при необходимости
``kill()``.

Запуск::

    .venv/Scripts/python.exe scripts/run_monitoring.py

Перед запуском должен быть выполнен пайплайн, иначе экспортёр будет отдавать
пустой набор метрик (лаунчер об этом предупредит, но продолжит работу).
"""

from __future__ import annotations

import logging
import os
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import IO

# Корень проекта: scripts/ лежит непосредственно в нём.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"

# Добавляем src-layout в путь импорта, чтобы скрипт работал и без
# установленного пакета (например, сразу после клонирования репозитория).
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from hw4.config import AppConfig, load_config  # noqa: E402

LOGGER = logging.getLogger("hw4.run_monitoring")

#: Шаблоны поиска исполняемых файлов относительно корня проекта.
PROMETHEUS_EXE_GLOB = "tools/prometheus*/prometheus.exe"
ALERTMANAGER_EXE_GLOB = "tools/alertmanager*/alertmanager.exe"

#: Файл метрик, который читает экспортёр.
METRICS_FILE = PROJECT_ROOT / "artifacts" / "metrics.json"

#: Каталог с логами сервисов.
LOGS_DIR = PROJECT_ROOT / "artifacts" / "logs"

#: Сколько секунд ждать штатного завершения процесса перед kill().
STOP_TIMEOUT_SECONDS = 10.0


@dataclass(frozen=True)
class ServiceSpec:
    """Описание запускаемого сервиса.

    Attributes:
        name: Короткое имя; используется в имени лог-файла.
        title: Человекочитаемое название для сообщений.
        command: Командная строка для :class:`subprocess.Popen`.
        cwd: Рабочий каталог процесса.
        url: Адрес сервиса для сообщения пользователю.
    """

    name: str
    title: str
    command: list[str]
    cwd: Path
    url: str


def _find_executable(pattern: str) -> Path | None:
    """Найти исполняемый файл по glob-шаблону внутри проекта.

    Args:
        pattern: Шаблон относительно корня проекта, например
            ``tools/prometheus*/prometheus.exe`` (подходит и для версионированной
            папки, и для ``tools/prometheus`` из download-скрипта).

    Returns:
        Абсолютный путь к найденному файлу или ``None``, если ничего нет.
    """
    candidates = sorted(PROJECT_ROOT.glob(pattern))
    if not candidates:
        return None
    if len(candidates) > 1:
        # Обычно установлена одна версия; если их несколько, берём последнюю
        # по лексикографической сортировке и явно предупреждаем пользователя.
        LOGGER.warning(
            "По шаблону %s найдено несколько файлов (%s); использую %s",
            pattern,
            ", ".join(str(path) for path in candidates),
            candidates[-1],
        )
    return candidates[-1].resolve()


def _build_env() -> dict[str, str]:
    """Скопировать окружение и добавить ``src`` в ``PYTHONPATH``.

    Дочерние процессы запускаются через ``python -m hw4.*``; добавление
    ``src`` в путь импорта делает запуск независимым от того, установлен ли
    пакет в текущее виртуальное окружение.

    Returns:
        Копия ``os.environ`` с дополненным ``PYTHONPATH``.
    """
    env = os.environ.copy()
    existing = env.get("PYTHONPATH", "")
    parts = [str(SRC_DIR)]
    if existing:
        parts.append(existing)
    env["PYTHONPATH"] = os.pathsep.join(parts)
    return env


def _check_metrics_file() -> None:
    """Предупредить, если ``metrics.json`` ещё не создан пайплайном.

    Экспортёр умеет работать с отсутствующим файлом (отдаёт пустой набор
    метрик), поэтому это именно предупреждение, а не ошибка запуска.
    """
    if METRICS_FILE.exists():
        LOGGER.info("Файл метрик найден: %s", METRICS_FILE)
        return
    LOGGER.warning(
        "Файл %s не найден. Сначала запустите пайплайн: "
        "PYTHONPATH=src .venv/Scripts/python.exe -m hw4.pipeline. "
        "Экспортёр пока будет отдавать пустой набор метрик.",
        METRICS_FILE,
    )


def _build_services(
    config: AppConfig,
    prometheus_exe: Path,
    alertmanager_exe: Path,
) -> list[ServiceSpec]:
    """Собрать описания всех сервисов стека.

    Args:
        config: Конфигурация с портами webhook и экспортёра.
        prometheus_exe: Абсолютный путь к ``prometheus.exe``.
        alertmanager_exe: Абсолютный путь к ``alertmanager.exe``.

    Returns:
        Список сервисов в порядке запуска: сначала python-сервисы, затем
        Prometheus и Alertmanager.
    """
    return [
        ServiceSpec(
            name="webhook_receiver",
            title="Webhook-приёмник Alertmanager",
            command=[
                sys.executable,
                "-m",
                "hw4.webhook_receiver",
                "--port",
                str(config.webhook_port),
                "--log-file",
                "artifacts/alerts.jsonl",
            ],
            cwd=PROJECT_ROOT,
            url=f"http://127.0.0.1:{config.webhook_port}/alerts",
        ),
        ServiceSpec(
            name="exporter",
            title="Prometheus-экспортёр",
            command=[
                sys.executable,
                "-m",
                "hw4.exporter",
                "--metrics-file",
                "artifacts/metrics.json",
                "--port",
                str(config.prometheus_port),
            ],
            cwd=PROJECT_ROOT,
            url=f"http://127.0.0.1:{config.prometheus_port}/metrics",
        ),
        ServiceSpec(
            name="prometheus",
            title="Prometheus",
            # Относительные пути (alerts.yml, storage) разрешаются от cwd,
            # поэтому Prometheus запускается из своей папки.
            command=[
                str(prometheus_exe),
                "--config.file=prometheus.yml",
                "--storage.tsdb.path=../tools/prometheus-data",
                "--web.listen-address=127.0.0.1:9090",
            ],
            cwd=PROJECT_ROOT / "prometheus",
            url="http://127.0.0.1:9090",
        ),
        ServiceSpec(
            name="alertmanager",
            title="Alertmanager",
            command=[
                str(alertmanager_exe),
                "--config.file=alertmanager.yml",
                "--storage.path=../tools/alertmanager-data",
                "--web.listen-address=127.0.0.1:9093",
            ],
            cwd=PROJECT_ROOT / "alertmanager",
            url="http://127.0.0.1:9093",
        ),
    ]


def _wait_for_services(
    processes: list[tuple[ServiceSpec, subprocess.Popen[bytes]]],
) -> int:
    """Ждать Ctrl+C, контролируя, что сервисы продолжают работать.

    Args:
        processes: Пары «описание сервиса — запущенный процесс».

    Returns:
        ``0`` при штатном прерывании по Ctrl+C (исключение ловится выше);
        ``1``, если какой-то сервис завершился сам.
    """
    while True:
        for spec, process in processes:
            code = process.poll()
            if code is not None:
                LOGGER.warning(
                    "%s завершился с кодом %s; останавливаю стек",
                    spec.title,
                    code,
                )
                return 1
        # Небольшая пауза, чтобы не крутить цикл на 100% CPU.
        time.sleep(1.0)


def _stop_services(
    processes: list[tuple[ServiceSpec, subprocess.Popen[bytes]]],
) -> None:
    """Корректно остановить все процессы стека.

    Сначала всем живым процессам отправляется ``terminate()``, затем каждый
    ожидается не дольше :data:`STOP_TIMEOUT_SECONDS`; не успевшие завершиться
    процессы добиваются через ``kill()``.

    Args:
        processes: Пары «описание сервиса — запущенный процесс».
    """
    for spec, process in processes:
        if process.poll() is None:
            LOGGER.info("Останавливаю %s (PID %d)", spec.title, process.pid)
            process.terminate()
    for spec, process in processes:
        try:
            process.wait(timeout=STOP_TIMEOUT_SECONDS)
        except subprocess.TimeoutExpired:
            LOGGER.warning(
                "%s не завершился за %.0f с — принудительное завершение",
                spec.title,
                STOP_TIMEOUT_SECONDS,
            )
            process.kill()
            try:
                process.wait(timeout=STOP_TIMEOUT_SECONDS)
            except subprocess.TimeoutExpired:  # pragma: no cover - крайний случай
                LOGGER.error("%s не удалось завершить", spec.title)


def _run(prometheus_exe: Path, alertmanager_exe: Path) -> int:
    """Запустить стек, дождаться Ctrl+C и корректно всё остановить.

    Args:
        prometheus_exe: Абсолютный путь к ``prometheus.exe``.
        alertmanager_exe: Абсолютный путь к ``alertmanager.exe``.

    Returns:
        ``0`` при остановке по Ctrl+C, ``1`` при аварийном завершении
        какого-либо сервиса.
    """
    config = load_config()
    LOGGER.info(
        "Порты: webhook=%d, exporter=%d",
        config.webhook_port,
        config.prometheus_port,
    )
    _check_metrics_file()
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    env = _build_env()
    services = _build_services(config, prometheus_exe, alertmanager_exe)

    processes: list[tuple[ServiceSpec, subprocess.Popen[bytes]]] = []
    handles: list[IO[bytes]] = []
    try:
        for spec in services:
            log_path = LOGS_DIR / f"{spec.name}.log"
            # Бинарный режим: дочерний процесс пишет байты напрямую в fd,
            # поэтому кодировка и переводы строк не искажаются.
            handle = log_path.open("wb")
            try:
                process = subprocess.Popen(
                    spec.command,
                    cwd=str(spec.cwd),
                    env=env,
                    stdout=handle,
                    stderr=subprocess.STDOUT,
                )
            except OSError:
                handle.close()
                raise
            handles.append(handle)
            processes.append((spec, process))
            LOGGER.info(
                "%s запущен: %s (PID %d, лог: %s)",
                spec.title,
                spec.url,
                process.pid,
                log_path,
            )
        LOGGER.info(
            "Все сервисы запущены. Prometheus: http://127.0.0.1:9090, "
            "Alertmanager: http://127.0.0.1:9093. Для остановки нажмите Ctrl+C."
        )
        return _wait_for_services(processes)
    except KeyboardInterrupt:
        LOGGER.info("Получен Ctrl+C, останавливаю сервисы")
        return 0
    finally:
        # finally выполняется и при ошибке запуска: уже поднятые процессы
        # не останутся висеть в фоне.
        _stop_services(processes)
        for handle in handles:
            handle.close()


def main() -> int:
    """Точка входа локального лаунчера.

    Returns:
        Код возврата: ``0`` после штатной остановки, ``1`` при отсутствии
        бинарников или ошибке запуска.
    """
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    prometheus_exe = _find_executable(PROMETHEUS_EXE_GLOB)
    alertmanager_exe = _find_executable(ALERTMANAGER_EXE_GLOB)
    if prometheus_exe is None or alertmanager_exe is None:
        missing = [
            title
            for title, path in (
                ("Prometheus", prometheus_exe),
                ("Alertmanager", alertmanager_exe),
            )
            if path is None
        ]
        LOGGER.error(
            "Не найдены исполняемые файлы: %s. Скачайте их командой: "
            "python scripts/download_monitoring_tools.py",
            ", ".join(missing),
        )
        return 1

    try:
        return _run(prometheus_exe, alertmanager_exe)
    except Exception:
        LOGGER.exception("Не удалось запустить мониторинговый стек")
        return 1


if __name__ == "__main__":  # pragma: no cover - ручной запуск
    raise SystemExit(main())
