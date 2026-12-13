"""Тесты вспомогательных функций сквозного пайплайна (``hw4.pipeline``).

Тесты намеренно не запускают полный пайплайн: не обучают CatBoost, не
ходят в сеть и не строят отчёты Evidently. Проверяются только чистые
функции подготовки JSON и сборки таблиц, поэтому набор остаётся быстрым.
"""

from __future__ import annotations

import json
from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd
import pytest

from hw4.pipeline import _build_payload, _json_safe, _skipped_drift_summary, build_frame


class _FixedPredictModel:
    """Заглушка модели CatBoost для проверки :func:`build_frame`.

    Возвращает постоянную вероятность ``bad = 0.9``, поэтому все строки
    должны получить предсказание ``"bad"``. Настоящая модель не нужна,
    благодаря чему тест не тратит время на обучение.
    """

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Вернуть массив вероятностей ``[P(good), P(bad)]``.

        Args:
            X: Признаки; используется только их количество.

        Returns:
            Массив формы ``(n_rows, 2)`` с вероятностями 0.1 и 0.9.
        """
        size = len(X)
        return np.column_stack([np.full(size, 0.1), np.full(size, 0.9)])


def test_json_safe_converts_numpy_scalars() -> None:
    """numpy-числа становятся обычными int/float, np.bool_ — bool."""
    payload = {
        "int": np.int64(7),
        "float": np.float64(0.25),
        "flag": np.bool_(True),
        "array": np.array([1, 2, 3]),
    }

    safe = _json_safe(payload)

    assert safe == {"int": 7, "float": 0.25, "flag": True, "array": [1, 2, 3]}
    # Типы проверяем отдельно: json.dumps не отличает np.int64 от int.
    assert type(safe["int"]) is int
    assert type(safe["float"]) is float
    assert type(safe["flag"]) is bool
    json.dumps(safe, allow_nan=False)


@pytest.mark.parametrize(
    "value",
    [
        float("nan"),
        float("inf"),
        float("-inf"),
        np.float64("nan"),
        np.float32("inf"),
    ],
)
def test_json_safe_maps_non_finite_to_none(value: Any) -> None:
    """NaN и бесконечности заменяются на None, чтобы JSON оставался строгим."""
    safe = _json_safe({"value": value})

    assert safe == {"value": None}
    json.dumps(safe, allow_nan=False)


def test_json_safe_handles_nested_structures_and_missing() -> None:
    """Вложенные структуры обходятся рекурсивно, pd.NA превращается в None."""
    payload = {
        "list": [np.int32(1), {"inner": np.float32(2.5)}],
        "tuple": (np.float64(3.5),),
        "missing": pd.NA,
        "none": None,
    }

    safe = _json_safe(payload)

    assert safe == {
        "list": [1, {"inner": 2.5}],
        "tuple": [3.5],
        "missing": None,
        "none": None,
    }
    json.dumps(safe, ensure_ascii=False, allow_nan=False)


def test_build_payload_has_reference_and_scenarios() -> None:
    """Payload повторяет схему metrics.json и сразу пригоден для JSON."""
    payload = _build_payload(
        positive_label="bad",
        reference_metrics={
            "f1_bad": np.float64(0.6),
            "roc_auc": float("nan"),
        },
        reference_fairness={
            "demographic_parity_difference": np.float64(0.05),
        },
        scenario_blocks={
            "age_shift": {
                "metrics": {"f1_bad": np.float64(0.58)},
                "drift": {"dataset_drift": True, "target_drift": False},
                "fairness": {"demographic_parity_difference": None},
            },
            "target_shift": {
                "metrics": {"f1_bad": np.float64(0.2)},
                "drift": {"dataset_drift": True, "target_drift": True},
                "fairness": {"demographic_parity_difference": np.float64(0.3)},
            },
        },
        generated_at="2026-01-01T00:00:00+00:00",
    )

    assert set(payload) == {
        "generated_at",
        "positive_label",
        "reference",
        "scenarios",
    }
    assert payload["generated_at"] == "2026-01-01T00:00:00+00:00"
    assert payload["positive_label"] == "bad"
    assert payload["reference"]["metrics"]["f1_bad"] == 0.6
    # NaN уже нормализован в None, а не остался float("nan").
    assert payload["reference"]["metrics"]["roc_auc"] is None
    assert list(payload["scenarios"]) == ["age_shift", "target_shift"]
    for block in payload["scenarios"].values():
        assert set(block) == {"metrics", "drift", "fairness"}
    # Строгая сериализация — финальная проверка контракта.
    json.dumps(payload, ensure_ascii=False, allow_nan=False)


def test_build_payload_sets_iso_utc_timestamp_by_default() -> None:
    """Без явного generated_at подставляется текущее UTC-время в ISO 8601."""
    payload = _build_payload(
        positive_label="bad",
        reference_metrics={},
        reference_fairness={},
        scenario_blocks={},
    )

    generated_at = payload["generated_at"]

    assert isinstance(generated_at, str)
    assert generated_at.endswith("+00:00")
    # fromisoformat подтверждает, что строка действительно ISO 8601.
    assert datetime.fromisoformat(generated_at).utcoffset() is not None


def test_skipped_drift_summary_keeps_exporter_schema() -> None:
    """Заглушка --skip-reports сохраняет ключи, которые читает экспортёр."""
    reference = pd.DataFrame({"age": [20, 30, 40]})
    current = pd.DataFrame({"age": [25, 35]})

    summary = _skipped_drift_summary("age_shift", reference, current)

    assert summary["scenario"] == "age_shift"
    assert summary["skipped"] is True
    for key in ("dataset_drift", "target_drift", "prediction_drift"):
        assert key in summary
        assert summary[key] is None
    assert summary["per_column"] == {}
    assert summary["drifted_columns"] == []
    assert summary["n_reference_rows"] == 3
    assert summary["n_current_rows"] == 2
    json.dumps(_json_safe(summary), allow_nan=False)


def test_build_frame_adds_target_prediction_and_sex() -> None:
    """build_frame добавляет target, prediction и sex, не меняя входные данные."""
    X_part = pd.DataFrame(
        {
            "age": [25, 40],
            "personal_status": ["male single", "female div/dep/mar"],
        }
    )
    # Индекс y_part намеренно не совпадает с X_part: target должен
    # добавляться позиционно, а не по меткам индекса.
    y_part = pd.Series(["good", "bad"], index=[10, 20], name="class")

    frame = build_frame(X_part, y_part, _FixedPredictModel())

    assert list(frame.columns) == [
        "age",
        "personal_status",
        "class",
        "prediction",
        "sex",
    ]
    assert frame["class"].tolist() == ["good", "bad"]
    assert frame["prediction"].tolist() == ["bad", "bad"]
    assert frame["sex"].tolist() == ["male", "female"]
    # Исходные объекты не должны изменяться.
    assert "class" not in X_part.columns
    assert "prediction" not in X_part.columns
    assert "sex" not in X_part.columns
