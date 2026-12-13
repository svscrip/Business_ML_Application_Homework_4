"""Конфигурация проекта ДЗ 4.

Модуль содержит неизменяемый dataclass :class:`AppConfig` с настройками по
умолчанию, а также функции для загрузки переопределений из YAML-файла и
создания рабочих каталогов.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, fields, replace
from pathlib import Path
from typing import Any

import yaml

# Корень репозитория. Файл лежит в <root>/src/hw4/config.py, поэтому
# parents[0] == hw4, parents[1] == src, parents[2] == корень проекта.
PROJECT_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class AppConfig:
    """Настройки приложения.

    Все поля имеют значения по умолчанию, поэтому конфигурацию можно
    использовать без YAML-файла. Экземпляр неизменяем: после создания поля
    нельзя переопределить (frozen=True).

    Attributes:
        seed: Глобальный random seed для воспроизводимости.
        test_size: Доля тестовой выборки (строго между 0 и 1).
        age_shift_years: Сдвиг возраста для имитации дрейфа данных.
        target_bad_ratio: Целевая доля плохих клиентов при ресемплинге.
        f1_alert_threshold: Порог F1, ниже которого срабатывает алерт.
        drift_share: Доля признаков, изменение которых считается дрейфом.
        prometheus_port: Порт для экспортёра метрик Prometheus.
        webhook_port: Порт HTTP-приёмника алертов.
        target_column: Имя целевой колонки в датасете.
        prediction_column: Имя колонки с предсказаниями.
        positive_label: Метка «плохого» класса.
        data_dir: Каталог с данными.
        model_dir: Каталог с обученными моделями.
        reports_dir: Каталог с отчётами.
        artifacts_dir: Каталог с артефактами пайплайна.
    """

    seed: int = 42
    test_size: float = 0.3
    age_shift_years: int = 5
    target_bad_ratio: float = 0.1
    f1_alert_threshold: float = 0.50
    drift_share: float = 0.04
    prometheus_port: int = 8000
    webhook_port: int = 5001
    target_column: str = "class"
    prediction_column: str = "prediction"
    positive_label: str = "bad"
    data_dir: Path = PROJECT_ROOT / "data"
    model_dir: Path = PROJECT_ROOT / "models"
    reports_dir: Path = PROJECT_ROOT / "reports"
    artifacts_dir: Path = PROJECT_ROOT / "artifacts"


# Наборы имён полей, для которых нужна специальная обработка при чтении YAML.
_KNOWN_FIELDS: frozenset[str] = frozenset(field.name for field in fields(AppConfig))
_PATH_FIELDS: frozenset[str] = frozenset(
    {"data_dir", "model_dir", "reports_dir", "artifacts_dir"}
)
_INT_FIELDS: frozenset[str] = frozenset(
    {"seed", "age_shift_years", "prometheus_port", "webhook_port"}
)
_FLOAT_FIELDS: frozenset[str] = frozenset(
    {"test_size", "target_bad_ratio", "f1_alert_threshold", "drift_share"}
)


def _resolve_path(value: Any) -> Path:
    """Привести значение из YAML к абсолютному пути.

    Относительные пути трактуются относительно :data:`PROJECT_ROOT`, чтобы
    конфигурация не зависела от текущего рабочего каталога.

    Args:
        value: Строка или Path из YAML-конфигурации.

    Returns:
        Абсолютный путь внутри проекта (или исходный абсолютный путь).
    """
    path = Path(value)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path


def _coerce_value(name: str, value: Any) -> Any:
    """Привести значение поля к ожидаемому типу.

    YAML не гарантирует типы (например, число может быть записано строкой),
    поэтому числовые поля и пути нормализуются явно. Остальные значения
    возвращаются без изменений — валидация типов на этом уровне не нужна.

    Args:
        name: Имя поля :class:`AppConfig`.
        value: Значение из YAML.

    Returns:
        Значение, приведённое к типу поля.
    """
    if name in _PATH_FIELDS:
        return _resolve_path(value)
    if name in _INT_FIELDS:
        return int(value)
    if name in _FLOAT_FIELDS:
        return float(value)
    return value


def _validate(config: AppConfig) -> None:
    """Проверить допустимые диапазоны числовых настроек.

    Args:
        config: Собранная конфигурация.

    Raises:
        ValueError: Если какая-либо настройка выходит за допустимый диапазон.
    """
    if not 0 < config.test_size < 1:
        raise ValueError(
            f"test_size должен быть в интервале (0, 1), получено {config.test_size!r}"
        )
    if not 0 < config.target_bad_ratio < 1:
        raise ValueError(
            "target_bad_ratio должен быть в интервале (0, 1), "
            f"получено {config.target_bad_ratio!r}"
        )
    if config.age_shift_years <= 0:
        raise ValueError(
            "age_shift_years должен быть положительным, "
            f"получено {config.age_shift_years!r}"
        )


def load_config(path: Path | None = None) -> AppConfig:
    """Загрузить конфигурацию из YAML или вернуть значения по умолчанию.

    Если ``path`` задан и существует, читается указанный файл. Если ``path``
    не задан, выполняется поиск файла ``PROJECT_ROOT / "config.yaml"``. Во
    всех остальных случаях используются значения по умолчанию.

    Переопределяются только известные поля :class:`AppConfig`; неизвестные
    ключи молча игнорируются. Пути из YAML, заданные относительными,
    разрешаются относительно :data:`PROJECT_ROOT`.

    Args:
        path: Необязательный путь к YAML-файлу.

    Returns:
        Проверенная конфигурация приложения.

    Raises:
        ValueError: Если YAML содержит не отображение (mapping) или значения
            выходят за допустимые диапазоны.
    """
    config_path: Path | None
    if path is not None:
        # Явно переданный путь используем только если он существует.
        candidate = Path(path)
        config_path = candidate if candidate.exists() else None
    else:
        # Без явного пути ищем стандартный config.yaml в корне проекта.
        candidate = PROJECT_ROOT / "config.yaml"
        config_path = candidate if candidate.exists() else None

    overrides: dict[str, Any] = {}
    if config_path is not None:
        raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        # Пустой YAML-файл возвращает None — трактуем его как пустой словарь.
        if raw is None:
            raw = {}
        if not isinstance(raw, Mapping):
            raise ValueError(
                f"Конфигурация {config_path} должна быть отображением (mapping)"
            )
        for name in _KNOWN_FIELDS:
            if name not in raw or raw[name] is None:
                continue
            overrides[name] = _coerce_value(name, raw[name])

    # replace создаёт новый frozen-экземпляр, сохраняя defaults для
    # непереопределённых полей.
    config = replace(AppConfig(), **overrides)
    _validate(config)
    return config


def ensure_directories(config: AppConfig) -> None:
    """Создать рабочие каталоги, определённые в конфигурации.

    Args:
        config: Конфигурация с путями к каталогам данных, моделей, отчётов и
            артефактов.
    """
    for directory in (
        config.data_dir,
        config.model_dir,
        config.reports_dir,
        config.artifacts_dir,
    ):
        directory.mkdir(parents=True, exist_ok=True)
