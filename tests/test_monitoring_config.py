"""Тесты согласованности статических конфигов мониторинга и config.yaml.

Prometheus не умеет читать `config.yaml` напрямую, поэтому порог F1 и порты
продублированы в YAML-файлах. Эти тесты ловят расхождение, из-за которого
алерт или scrape-цель молча перестанут соответствовать пайплайну.
"""

from __future__ import annotations

from pathlib import Path

import yaml

from hw4.config import PROJECT_ROOT, load_config


def _load_yaml(path: Path) -> dict:
    """Прочитать YAML-файл и вернуть словарь.

    Args:
        path: Путь к YAML-файлу.

    Returns:
        Разобранный YAML-документ.
    """
    with path.open(encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    assert isinstance(data, dict)
    return data


def test_f1_alert_threshold_matches_config() -> None:
    """Порог в Prometheus-правиле совпадает с f1_alert_threshold."""
    config = load_config(PROJECT_ROOT / "config.yaml")
    rules = _load_yaml(PROJECT_ROOT / "prometheus" / "alerts.yml")

    group = rules["groups"][0]
    f1_rule = next(
        rule for rule in group["rules"] if rule["alert"] == "CreditModelF1Drop"
    )
    # Выражение записано строкой; проверяем именно числовой порог.
    assert f"< {config.f1_alert_threshold:.2f}" in f1_rule["expr"]


def test_prometheus_scrape_target_matches_config() -> None:
    """Prometheus скрапит экспортёр на порту из config.yaml."""
    config = load_config(PROJECT_ROOT / "config.yaml")
    prometheus = _load_yaml(PROJECT_ROOT / "prometheus" / "prometheus.yml")

    targets = [
        target
        for job in prometheus["scrape_configs"]
        for static in job["static_configs"]
        for target in static["targets"]
    ]
    assert f"127.0.0.1:{config.prometheus_port}" in targets
    # Файл с правилами должен быть подключён, иначе алерты не загрузятся.
    assert "alerts.yml" in prometheus["rule_files"]


def test_alertmanager_webhook_matches_config() -> None:
    """Alertmanager отправляет алерты на порт webhook из config.yaml."""
    config = load_config(PROJECT_ROOT / "config.yaml")
    alertmanager = _load_yaml(PROJECT_ROOT / "alertmanager" / "alertmanager.yml")

    receiver = alertmanager["receivers"][0]
    url = receiver["webhook_configs"][0]["url"]
    assert f"127.0.0.1:{config.webhook_port}/alerts" in url
