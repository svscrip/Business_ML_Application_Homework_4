"""Тесты Prometheus-экспортёра метрик модели credit-g."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import pytest
from prometheus_client import generate_latest
from prometheus_client.parser import text_string_to_metric_families

from hw4.exporter import build_registry, main

# Ключ выборки: (имя метрики, неизменяемый набор лейблов).
SampleKey = tuple[str, frozenset[tuple[str, str]]]


def _payload() -> dict[str, Any]:
    """Собрать тестовый metrics.json строго по схеме пайплайна."""
    return {
        "generated_at": "2026-01-01T00:00:00",
        "positive_label": "bad",
        "reference": {
            "metrics": {
                "f1_bad": 0.62,
                "f1_macro": 0.71,
                "precision_bad": 0.6,
                "recall_bad": 0.65,
                "roc_auc": 0.78,
                "accuracy": 0.74,
                "n_samples": 300,
                "positive_rate": 0.3,
            },
            "fairness": {
                "demographic_parity_difference": 0.1,
                "demographic_parity_ratio": 0.8,
                "equalized_odds_difference": 0.15,
            },
        },
        "scenarios": {
            "age_shift": {
                "metrics": {
                    "f1_bad": 0.61,
                    "f1_macro": 0.70,
                    "precision_bad": 0.59,
                    "recall_bad": 0.64,
                    "roc_auc": 0.77,
                    "accuracy": 0.73,
                    "n_samples": 300,
                    "positive_rate": 0.31,
                },
                "drift": {
                    "dataset_drift": True,
                    "target_drift": False,
                    "prediction_drift": False,
                    "drifted_columns": ["age"],
                    "per_column": {
                        "age": {
                            "p_value": 0.0001,
                            "drift_detected": True,
                        }
                    },
                },
                "fairness": {
                    "demographic_parity_difference": 0.11,
                    "demographic_parity_ratio": 0.79,
                    "equalized_odds_difference": 0.16,
                },
            },
            "target_shift": {
                "metrics": {
                    "f1_bad": 0.45,
                    "f1_macro": 0.60,
                    "precision_bad": 0.5,
                    "recall_bad": 0.42,
                    "roc_auc": 0.66,
                    "accuracy": 0.70,
                    "n_samples": 300,
                    "positive_rate": 0.45,
                },
                "drift": {
                    "dataset_drift": True,
                    "target_drift": True,
                    "prediction_drift": True,
                    "drifted_columns": ["age", "purpose"],
                    "per_column": {
                        "age": {
                            "p_value": 0.001,
                            "drift_detected": True,
                        },
                        "purpose": {
                            "p_value": 0.2,
                            "drift_detected": False,
                        },
                    },
                },
                "fairness": {
                    "demographic_parity_difference": 0.2,
                    "demographic_parity_ratio": 0.7,
                    "equalized_odds_difference": 0.25,
                },
            },
        },
    }


def _write_payload(path: Path, payload: dict[str, Any]) -> Path:
    """Записать payload в JSON-файл и вернуть путь."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    return path


def _collect(path: Path) -> tuple[str, dict[SampleKey, float]]:
    """Сгенерировать текстовый формат Prometheus и разобрать его обратно.

    Args:
        path: Путь к metrics.json.

    Returns:
        Пара ``(сырой_текст, словарь_выборок)``. Словарь позволяет не
        зависеть от порядка лейблов в текстовом выводе prometheus_client.
    """
    text = generate_latest(build_registry(path)).decode("utf-8")
    samples: dict[SampleKey, float] = {}
    for family in text_string_to_metric_families(text):
        for sample in family.samples:
            key: SampleKey = (
                sample.name,
                frozenset(sample.labels.items()),
            )
            samples[key] = sample.value
    return text, samples


def _key(name: str, **labels: str) -> SampleKey:
    """Собрать ключ выборки из имени метрики и лейблов."""
    return name, frozenset(labels.items())


def test_reference_and_scenario_metrics(tmp_path: Path) -> None:
    """Проверить наличие ключевых серий и их значения."""
    path = _write_payload(tmp_path / "metrics.json", _payload())
    text, samples = _collect(path)

    # Точные подстроки из задания: одиночный лейбл выводится предсказуемо.
    assert 'credit_model_f1_bad{scenario="reference"} 0.62' in text
    assert 'credit_dataset_drift{scenario="age_shift"} 1.0' in text
    assert 'credit_target_drift{scenario="target_shift"} 1.0' in text

    # Референсный F1 без лейблов присутствует отдельной метрикой.
    assert samples[_key("credit_model_f1_bad_reference")] == pytest.approx(0.62)

    # Метрики качества по сценариям.
    assert samples[_key("credit_model_f1_bad", scenario="age_shift")] == (
        pytest.approx(0.61)
    )
    assert samples[_key("credit_model_f1_macro", scenario="age_shift")] == (
        pytest.approx(0.70)
    )
    assert samples[_key("credit_model_precision_bad", scenario="target_shift")] == (
        pytest.approx(0.5)
    )
    assert samples[_key("credit_model_recall_bad", scenario="target_shift")] == (
        pytest.approx(0.42)
    )
    assert samples[_key("credit_model_roc_auc", scenario="age_shift")] == (
        pytest.approx(0.77)
    )
    assert samples[_key("credit_model_accuracy", scenario="age_shift")] == (
        pytest.approx(0.73)
    )

    # Флаги дрифта и дрифт по признакам. Порядок лейблов в тексте может быть
    # алфавитным, поэтому проверяем через разобранные выборки.
    assert samples[_key("credit_dataset_drift", scenario="target_shift")] == 1.0
    assert samples[_key("credit_prediction_drift", scenario="age_shift")] == 0.0
    assert (
        samples[_key("credit_feature_drift", scenario="age_shift", feature="age")]
        == 1.0
    )
    assert (
        samples[
            _key("credit_feature_drift", scenario="target_shift", feature="purpose")
        ]
        == 0.0
    )

    # Fairness для reference и сценариев.
    assert samples[
        _key(
            "credit_fairness_demographic_parity_difference",
            scenario="reference",
        )
    ] == pytest.approx(0.1)
    assert samples[
        _key("credit_fairness_demographic_parity_ratio", scenario="age_shift")
    ] == pytest.approx(0.79)
    assert samples[
        _key("credit_fairness_equalized_odds_difference", scenario="target_shift")
    ] == pytest.approx(0.25)

    # У reference нет drift-блока, поэтому серий дрифта с этим лейблом нет.
    assert _key("credit_dataset_drift", scenario="reference") not in samples


def test_none_and_nan_values_are_skipped(tmp_path: Path) -> None:
    """None и NaN не должны попадать в экспорт (NaN ломает Prometheus)."""
    payload = _payload()
    metrics = payload["scenarios"]["age_shift"]["metrics"]
    metrics["roc_auc"] = float("nan")
    metrics["f1_macro"] = None
    metrics["accuracy"] = "not-a-number"
    # В reference тоже проверим NaN.
    payload["reference"]["metrics"]["f1_bad"] = float("nan")
    path = _write_payload(tmp_path / "metrics.json", payload)

    text, samples = _collect(path)

    assert _key("credit_model_roc_auc", scenario="age_shift") not in samples
    assert _key("credit_model_f1_macro", scenario="age_shift") not in samples
    assert _key("credit_model_accuracy", scenario="age_shift") not in samples
    # Остальные метрики сценария на месте.
    assert _key("credit_model_f1_bad", scenario="age_shift") in samples
    # NaN reference F1 пропущен и в обычной, и в отдельной reference-метрике.
    assert _key("credit_model_f1_bad", scenario="reference") not in samples
    assert _key("credit_model_f1_bad_reference") not in samples
    assert "nan" not in text.lower()


def test_file_is_reloaded_on_every_scrape(tmp_path: Path) -> None:
    """Коллектор должен перечитывать файл, а не кэшировать его при старте."""
    path = tmp_path / "metrics.json"
    payload = _payload()
    _write_payload(path, payload)

    registry = build_registry(path)
    first = generate_latest(registry).decode("utf-8")
    assert 'credit_model_f1_bad{scenario="reference"} 0.62' in first

    # Имитируем перезапись файла пайплайном.
    payload["reference"]["metrics"]["f1_bad"] = 0.5
    payload["scenarios"]["age_shift"]["metrics"]["f1_bad"] = 0.4
    _write_payload(path, payload)

    second = generate_latest(registry).decode("utf-8")
    assert 'credit_model_f1_bad{scenario="reference"} 0.5' in second
    assert 'credit_model_f1_bad{scenario="age_shift"} 0.4' in second


def test_missing_file_gives_empty_metrics(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Отсутствующий файл не роняет scrape, но пишет предупреждение."""
    path = tmp_path / "absent.json"
    with caplog.at_level(logging.WARNING, logger="hw4.exporter"):
        text = generate_latest(build_registry(path)).decode("utf-8")

    assert "credit_model_" not in text
    assert any("не найден" in record.message for record in caplog.records)


def test_broken_json_gives_empty_metrics(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Битый JSON не роняет scrape, но пишет предупреждение."""
    path = tmp_path / "metrics.json"
    path.write_text("{not a json", encoding="utf-8")

    with caplog.at_level(logging.WARNING, logger="hw4.exporter"):
        text = generate_latest(build_registry(path)).decode("utf-8")

    assert "credit_model_" not in text
    assert any("JSON" in record.message for record in caplog.records)


def test_main_once_prints_metrics(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Режим --once печатает снимок метрик и возвращает 0."""
    path = _write_payload(tmp_path / "metrics.json", _payload())

    exit_code = main(["--once", "--metrics-file", str(path)])

    captured = capsys.readouterr()
    assert exit_code == 0
    assert 'credit_model_f1_bad{scenario="reference"} 0.62' in captured.out
    assert "credit_model_f1_bad_reference 0.62" in captured.out
