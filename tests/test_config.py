"""Тесты конфигурации проекта."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest
import yaml

from hw4.config import PROJECT_ROOT, AppConfig, ensure_directories, load_config


def test_app_config_defaults() -> None:
    """Значения по умолчанию соответствуют ожиданиям проекта."""
    config = AppConfig()

    assert config.seed == 42
    assert config.test_size == 0.3
    assert config.age_shift_years == 5
    # Доля плохих клиентов и порог алерта заданы требованиями ДЗ.
    assert config.target_bad_ratio == 0.1
    assert config.f1_alert_threshold == 0.50
    assert config.drift_share == 0.04
    assert config.prometheus_port == 8000
    assert config.webhook_port == 5001
    assert config.target_column == "class"
    assert config.prediction_column == "prediction"
    assert config.positive_label == "bad"
    # Каталоги по умолчанию размещаются в корне проекта.
    assert config.data_dir == PROJECT_ROOT / "data"
    assert config.model_dir == PROJECT_ROOT / "models"
    assert config.reports_dir == PROJECT_ROOT / "reports"
    assert config.artifacts_dir == PROJECT_ROOT / "artifacts"


def test_load_config_overrides_and_ignores_unknown_keys(
    tmp_path: Path,
) -> None:
    """YAML переопределяет известные поля, игнорируя неизвестные ключи."""
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        yaml.safe_dump(
            {
                "seed": 7,
                "test_size": 0.2,
                "target_bad_ratio": 0.25,
                "data_dir": "custom_data",
                "model_dir": "custom_models",
                "unknown_option": "ignored",
            },
            allow_unicode=True,
        ),
        encoding="utf-8",
    )

    config = load_config(config_path)

    assert config.seed == 7
    assert config.test_size == pytest.approx(0.2)
    assert config.target_bad_ratio == pytest.approx(0.25)
    # Относительные пути разрешаются относительно корня проекта.
    assert config.data_dir == PROJECT_ROOT / "custom_data"
    assert config.model_dir == PROJECT_ROOT / "custom_models"
    # Неизвестный ключ не превращается в поле конфигурации.
    assert not hasattr(config, "unknown_option")
    # Непереопределённые поля сохраняют значения по умолчанию.
    assert config.f1_alert_threshold == 0.50
    assert config.reports_dir == PROJECT_ROOT / "reports"


@pytest.mark.parametrize(
    "override",
    [
        pytest.param({"test_size": 0}, id="test_size_zero"),
        pytest.param({"target_bad_ratio": 1.5}, id="target_bad_ratio_too_large"),
        pytest.param({"age_shift_years": 0}, id="age_shift_years_zero"),
    ],
)
def test_load_config_rejects_invalid_values(
    tmp_path: Path, override: dict[str, float | int]
) -> None:
    """Невалидные значения из YAML приводят к ValueError."""
    config_path = tmp_path / "invalid.yaml"
    config_path.write_text(yaml.safe_dump(override), encoding="utf-8")

    with pytest.raises(ValueError):
        load_config(config_path)


def test_ensure_directories_creates_all_directories(tmp_path: Path) -> None:
    """ensure_directories создаёт все четыре рабочих каталога."""
    config = replace(
        AppConfig(),
        data_dir=tmp_path / "data",
        model_dir=tmp_path / "models",
        reports_dir=tmp_path / "reports",
        artifacts_dir=tmp_path / "artifacts",
    )

    ensure_directories(config)

    for directory in (
        config.data_dir,
        config.model_dir,
        config.reports_dir,
        config.artifacts_dir,
    ):
        assert directory.is_dir()

    # Повторный вызов не должен падать: каталоги уже существуют.
    ensure_directories(config)
