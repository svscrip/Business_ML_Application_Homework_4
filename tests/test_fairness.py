"""Тесты расчёта fairness-метрик (``hw4.fairness``)."""

from __future__ import annotations

import json

import pandas as pd
import pytest

from hw4.fairness import compute_fairness


def _make_fairness_frame() -> pd.DataFrame:
    """Собрать данные с заранее известными fairness-метриками.

    Устройство выборки (по 100 строк на группу):

    * ``male``: 50 ``bad`` / 50 ``good``, предсказано 80 ``bad``
      (40 верных, 40 ложных) → selection rate 0.8, TPR 0.8, FPR 0.8;
    * ``female``: 50 ``bad`` / 50 ``good``, предсказано 20 ``bad``
      (все — верные) → selection rate 0.2, TPR 0.4, FPR 0.0.

    Returns:
        ``DataFrame`` с колонками ``sex``, ``class``, ``prediction``.
    """
    male = pd.DataFrame(
        {
            "sex": ["male"] * 100,
            "class": ["bad"] * 50 + ["good"] * 50,
            "prediction": ["bad"] * 40 + ["good"] * 10 + ["bad"] * 40 + ["good"] * 10,
        }
    )
    female = pd.DataFrame(
        {
            "sex": ["female"] * 100,
            "class": ["bad"] * 50 + ["good"] * 50,
            "prediction": ["bad"] * 20 + ["good"] * 30 + ["good"] * 50,
        }
    )
    return pd.concat([male, female], ignore_index=True)


def test_counts_and_group_sizes() -> None:
    """Размеры групп попадают в ``counts`` как обычные ``int``."""
    frame = _make_fairness_frame()

    result = compute_fairness(
        frame["class"], frame["prediction"], frame["sex"], scenario="reference"
    )

    assert result["scenario"] == "reference"
    assert result["sensitive_feature"] == "sex"
    assert result["positive_label"] == "bad"
    assert result["counts"] == {"female": 100, "male": 100}
    # Приведение типов: никаких numpy-объектов наружу.
    assert isinstance(result["counts"]["male"], int)


def test_metrics_by_group_are_correct() -> None:
    """Selection rate, TPR и FPR совпадают с построенной выборкой."""
    frame = _make_fairness_frame()

    result = compute_fairness(frame["class"], frame["prediction"], frame["sex"])

    male = result["metrics_by_group"]["male"]
    female = result["metrics_by_group"]["female"]

    assert male["selection_rate"] == pytest.approx(0.8)
    assert female["selection_rate"] == pytest.approx(0.2)
    assert male["tpr"] == pytest.approx(0.8)
    assert female["tpr"] == pytest.approx(0.4)
    assert male["fpr"] == pytest.approx(0.8)
    assert female["fpr"] == pytest.approx(0.0)
    # Accuracy по группе: male — 40+10=50 верных из 100, female — 20+50=70.
    assert male["accuracy"] == pytest.approx(0.5)
    assert female["accuracy"] == pytest.approx(0.7)


def test_overall_metrics_present() -> None:
    """Суммарные метрики считаются по объединённой выборке."""
    frame = _make_fairness_frame()

    result = compute_fairness(frame["class"], frame["prediction"], frame["sex"])

    assert set(result["overall"]) == {
        "selection_rate",
        "tpr",
        "fpr",
        "accuracy",
        "f1_bad",
    }
    # Всего предсказано 100 «плохих» из 200.
    assert result["overall"]["selection_rate"] == pytest.approx(0.5)


def test_demographic_parity_difference_and_ratio() -> None:
    """Разрыв долей = 0.6, отношение = 0.25."""
    frame = _make_fairness_frame()

    result = compute_fairness(frame["class"], frame["prediction"], frame["sex"])

    assert result["demographic_parity_difference"] == pytest.approx(0.6, abs=1e-9)
    assert result["demographic_parity_ratio"] == pytest.approx(0.25, abs=1e-9)


def test_equalized_odds_difference_is_non_negative() -> None:
    """Equalized odds difference посчитан и неотрицателен."""
    frame = _make_fairness_frame()

    result = compute_fairness(frame["class"], frame["prediction"], frame["sex"])

    eo_difference = result["equalized_odds_difference"]
    assert eo_difference is not None
    assert eo_difference >= 0.0
    # Худший разрыв — по FPR: 0.8 против 0.0.
    assert eo_difference == pytest.approx(0.8, abs=1e-9)


def test_note_explains_result() -> None:
    """В ``note`` есть пояснение про нарушение «правила 80%»."""
    frame = _make_fairness_frame()

    result = compute_fairness(frame["class"], frame["prediction"], frame["sex"])

    assert isinstance(result["note"], str)
    assert result["note"]
    assert "80" in result["note"]


def test_result_is_json_serializable() -> None:
    """Результат без проблем сериализуется в JSON."""
    frame = _make_fairness_frame()

    result = compute_fairness(frame["class"], frame["prediction"], frame["sex"])

    encoded = json.dumps(result, ensure_ascii=False)
    decoded = json.loads(encoded)
    assert decoded["counts"] == result["counts"]
    assert decoded["metrics_by_group"]["male"]["selection_rate"] == pytest.approx(0.8)


def test_single_group_returns_none_metrics() -> None:
    """Одна группа: fairness-метрики — ``None``, падения нет."""
    frame = pd.DataFrame(
        {
            "sex": ["male", "male", "male", "male"],
            "class": ["bad", "good", "bad", "good"],
            "prediction": ["bad", "good", "good", "good"],
        }
    )

    result = compute_fairness(frame["class"], frame["prediction"], frame["sex"])

    assert result["counts"] == {"male": 4}
    assert result["metrics_by_group"] == {}
    assert result["overall"] == {}
    assert result["demographic_parity_difference"] is None
    assert result["demographic_parity_ratio"] is None
    assert result["equalized_odds_difference"] is None
    assert "Недостаточно групп" in result["note"]
    # Результат по-прежнему сериализуем.
    json.dumps(result, ensure_ascii=False)


def test_empty_or_unknown_sensitive_values_are_filtered() -> None:
    """Пустые, ``NaN`` и ``unknown`` значения не образуют отдельную группу."""
    frame = pd.DataFrame(
        {
            "sex": ["male", "female", "unknown", None, pd.NA, "", " female "],
            "class": ["bad", "bad", "bad", "bad", "bad", "bad", "bad"],
            "prediction": ["bad", "bad", "bad", "bad", "bad", "bad", "good"],
        }
    )

    result = compute_fairness(frame["class"], frame["prediction"], frame["sex"])

    # Пробелы вокруг значения нормализуются, "female" и " female " — одна группа.
    assert result["counts"] == {"female": 2, "male": 1}
    assert result["metrics_by_group"]["female"]["selection_rate"] == pytest.approx(0.5)


def test_numeric_labels_with_positive_label_one() -> None:
    """Числовые метки 0/1 работают при ``positive_label=1``."""
    y_true = [1, 0, 1, 0, 1, 0]
    y_pred = [1, 1, 0, 0, 1, 0]
    sensitive = ["male", "male", "male", "female", "female", "female"]

    result = compute_fairness(y_true, y_pred, sensitive, positive_label=1)

    assert result["positive_label"] == 1
    assert result["counts"] == {"female": 3, "male": 3}
    assert result["metrics_by_group"]["male"]["selection_rate"] == pytest.approx(2 / 3)


def test_length_mismatch_raises() -> None:
    """Разные длины входов — ``ValueError``."""
    with pytest.raises(ValueError, match="Длины"):
        compute_fairness(["bad", "good"], ["bad"], ["male", "female"])
