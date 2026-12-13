"""Статические проверки Docker-упаковки ДЗ 4 (без Docker daemon).

Тесты читают compose-файл, конфиги Prometheus/Alertmanager, Dockerfile и
``.dockerignore`` как текст/YAML. Они ловят опечатки в портах, DNS-именах,
командах запуска и забытые исключения контекста сборки ещё до запуска
``docker compose build``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
COMPOSE_PATH = PROJECT_ROOT / "docker-compose.yml"
DOCKERFILE_PATH = PROJECT_ROOT / "Dockerfile"
DOCKERIGNORE_PATH = PROJECT_ROOT / ".dockerignore"
PROMETHEUS_PATH = PROJECT_ROOT / "docker" / "prometheus" / "prometheus.yml"
ALERTMANAGER_PATH = PROJECT_ROOT / "docker" / "alertmanager" / "alertmanager.yml"

#: Сервисы, которые обязаны присутствовать в compose-файле.
EXPECTED_SERVICES = {
    "pipeline",
    "exporter",
    "webhook",
    "prometheus",
    "alertmanager",
}

#: Сервисы, порты которых публикуются только на loopback.
LOOPBACK_SERVICES = ("exporter", "webhook", "prometheus", "alertmanager")


def _load_yaml(path: Path) -> dict[str, Any]:
    """Прочитать YAML-файл и вернуть верхнеуровневый словарь.

    Args:
        path: Путь к YAML-файлу.

    Returns:
        Разобранный документ.

    Raises:
        AssertionError: Если верхнеуровневый элемент не является словарём.
    """
    with path.open(encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    assert isinstance(data, dict), f"{path} должен содержать YAML-словарь"
    return data


def _read_lines(path: Path) -> list[str]:
    """Прочитать файл и вернуть значимые строки без комментариев.

    Args:
        path: Путь к текстовому файлу.

    Returns:
        Строки без пробелов по краям, пустые и комментарии отброшены.
    """
    lines = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        stripped = raw.strip()
        if stripped and not stripped.startswith("#"):
            lines.append(stripped)
    return lines


def _command(service: dict[str, Any]) -> list[str]:
    """Вернуть command сервиса в виде списка строк.

    Args:
        service: Описание сервиса из compose-файла.

    Returns:
        Список аргументов команды; пустой список, если command не задан.
    """
    command = service.get("command", [])
    if isinstance(command, str):
        return command.split()
    return [str(part) for part in command]


def _port_bindings(service: dict[str, Any]) -> list[tuple[str, str]]:
    """Разобрать ports сервиса в пары (host_ip, container_port).

    Args:
        service: Описание сервиса из compose-файла.

    Returns:
        Список пар; для короткого синтаксиса ``host_ip:host_port:container``
        возвращается ``(host_ip, container_port)``.

    Raises:
        AssertionError: Если запись ports имеет неожиданный формат.
    """
    bindings: list[tuple[str, str]] = []
    for entry in service.get("ports", []):
        if isinstance(entry, str):
            parts = entry.split(":")
            assert len(parts) == 3, f"Ожидался host_ip:host_port:container: {entry}"
            bindings.append((parts[0], parts[2]))
        elif isinstance(entry, dict):
            bindings.append(
                (str(entry.get("host_ip", "")), str(entry.get("target", "")))
            )
        else:
            raise AssertionError(f"Неизвестный формат ports: {entry!r}")
    return bindings


def test_compose_declares_expected_services() -> None:
    """Compose содержит pipeline, exporter, webhook, Prometheus, Alertmanager."""
    compose = _load_yaml(COMPOSE_PATH)
    services = compose.get("services", {})

    assert EXPECTED_SERVICES <= set(services)
    # One-shot пайплайн не должен перезапускаться после успешного прогона.
    assert services["pipeline"].get("restart") == "no"


def test_app_services_share_image_and_build_context() -> None:
    """App-сервисы используют общий образ и контекст сборки."""
    services = _load_yaml(COMPOSE_PATH)["services"]

    for name in ("pipeline", "exporter", "webhook"):
        service = services[name]
        assert service.get("image") == "hw4-credit-drift:local"
        assert service.get("build", {}).get("context") == "."


def test_service_ports_are_bound_to_loopback() -> None:
    """Опубликованные порты привязаны строго к 127.0.0.1."""
    services = _load_yaml(COMPOSE_PATH)["services"]

    for name in LOOPBACK_SERVICES:
        bindings = _port_bindings(services[name])
        assert bindings, f"У сервиса {name} нет опубликованных портов"
        for host_ip, _container_port in bindings:
            assert (
                host_ip == "127.0.0.1"
            ), f"Сервис {name} опубликован не только на loopback: {host_ip!r}"


def test_exporter_command_listens_on_all_interfaces() -> None:
    """Экспортёр в контейнере слушает 0.0.0.0, иначе DNS compose не работает."""
    command = _command(_load_yaml(COMPOSE_PATH)["services"]["exporter"])

    assert "--host" in command
    assert "--port" in command
    host_index = command.index("--host")
    assert command[host_index + 1] == "0.0.0.0"


def test_webhook_command_listens_on_all_interfaces() -> None:
    """Webhook-приёмник в контейнере слушает 0.0.0.0."""
    command = _command(_load_yaml(COMPOSE_PATH)["services"]["webhook"])

    assert "--host" in command
    assert command[command.index("--host") + 1] == "0.0.0.0"


def test_exporter_waits_for_successful_pipeline() -> None:
    """Экспортёр стартует только после успешного завершения пайплайна."""
    services = _load_yaml(COMPOSE_PATH)["services"]

    dependency = services["exporter"]["depends_on"]["pipeline"]
    assert dependency["condition"] == "service_completed_successfully"
    assert services["prometheus"]["depends_on"]["exporter"]["condition"] == (
        "service_healthy"
    )
    assert services["alertmanager"]["depends_on"]["webhook"]["condition"] == (
        "service_healthy"
    )


def test_app_services_have_healthchecks() -> None:
    """У exporter и webhook заданы HTTP-healthcheck'и через python urllib."""
    services = _load_yaml(COMPOSE_PATH)["services"]

    for name, path in (("exporter", "/metrics"), ("webhook", "/health")):
        test = services[name]["healthcheck"]["test"]
        assert test[0] == "CMD"
        assert any(path in part for part in test if isinstance(part, str))


def test_named_volumes_are_declared() -> None:
    """Для Prometheus и Alertmanager объявлены именованные volume'ы."""
    compose = _load_yaml(COMPOSE_PATH)
    volumes = compose.get("volumes", {})

    assert {"prometheus_data", "alertmanager_data"} <= set(volumes)


def test_docker_prometheus_config_uses_service_dns() -> None:
    """Docker-конфиг Prometheus скрапит exporter и шлёт алерты в alertmanager."""
    prometheus = _load_yaml(PROMETHEUS_PATH)

    scrape_targets = [
        target
        for job in prometheus["scrape_configs"]
        for static in job["static_configs"]
        for target in static["targets"]
    ]
    assert "exporter:8000" in scrape_targets

    alert_targets = [
        target
        for manager in prometheus["alerting"]["alertmanagers"]
        for static in manager["static_configs"]
        for target in static["targets"]
    ]
    assert "alertmanager:9093" in alert_targets
    assert "/etc/prometheus/alerts.yml" in prometheus["rule_files"]


def test_docker_alertmanager_config_uses_webhook_service() -> None:
    """Docker-конфиг Alertmanager отправляет алерты на webhook:5001."""
    alertmanager = _load_yaml(ALERTMANAGER_PATH)
    route = alertmanager["route"]

    assert route["group_by"] == ["alertname", "scenario"]

    urls = [
        config["url"]
        for receiver in alertmanager["receivers"]
        for config in receiver["webhook_configs"]
    ]
    assert "http://webhook:5001/alerts" in urls

    webhook_config = alertmanager["receivers"][0]["webhook_configs"][0]
    assert webhook_config["send_resolved"] is True


def test_monitoring_services_have_explicit_config_commands() -> None:
    """Prometheus/Alertmanager явно получают пути к смонтированным конфигам.

    Это важно и для официальных образов, и для локальных заменителей: без
    явного command сервис может искать prometheus.yml/alertmanager.yml
    относительно текущего каталога и не найти смонтированный файл.
    """
    services = _load_yaml(COMPOSE_PATH)["services"]

    prometheus_command = _command(services["prometheus"])
    assert "--config.file=/etc/prometheus/prometheus.yml" in prometheus_command
    assert "--storage.tsdb.path=/prometheus" in prometheus_command

    alertmanager_command = _command(services["alertmanager"])
    assert "--config.file=/etc/alertmanager/alertmanager.yml" in alertmanager_command
    assert "--storage.path=/alertmanager" in alertmanager_command


def test_dockerfile_is_multistage_and_has_runtime_requirements() -> None:
    """Dockerfile ставит main-зависимости Poetry и runtime libgomp1."""
    text = DOCKERFILE_PATH.read_text(encoding="utf-8")

    assert text.count("FROM python:3.12-slim") == 2
    assert "libgomp1" in text
    assert "poetry install --only main" in text
    assert "ENV PATH=/app/.venv/bin:$PATH" in text
    assert "PYTHONPATH=/app/src" in text
    assert 'CMD ["python", "-m", "hw4.pipeline"]' in text
    # В образ копируются только исходники, конфиг и venv без dev-группы.
    assert "COPY tests" not in text
    assert "COPY tools" not in text


def test_dockerignore_excludes_dev_and_generated_files() -> None:
    """Контекст сборки не содержит venv, tools и сгенерированные артефакты."""
    ignored = set(_read_lines(DOCKERIGNORE_PATH))

    for pattern in (
        ".git",
        ".venv",
        "__pycache__",
        ".pytest_cache",
        ".coverage",
        "dist",
        "build",
        "artifacts",
        "data",
        "models",
        "reports",
        "tools",
        "tests",
        "scripts",
        "docker",
        ".github",
        ".pre-commit-config.yaml",
        ".flake8",
        "*.log",
    ):
        assert pattern in ignored, f"{pattern} должен быть в .dockerignore"

    # Эти файлы обязательны для сборки и не должны исключаться.
    for required in (
        "README.md",
        "pyproject.toml",
        "poetry.lock",
        "poetry.toml",
        "config.yaml",
        "src",
    ):
        assert required not in ignored
