"""Тесты обучения, предсказания и оценки модели CatBoost."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest
from catboost import CatBoostClassifier

from hw4.data import get_categorical_features, split_dataset
from hw4.model import (
    TrainedModel,
    evaluate_predictions,
    load_model,
    predict_labels,
    predict_proba_bad,
    save_model,
    train_model,
)

# Полный набор ключей, который обязана возвращать evaluate_predictions.
EXPECTED_METRIC_KEYS = {
    "f1_bad",
    "f1_macro",
    "precision_bad",
    "recall_bad",
    "roc_auc",
    "accuracy",
    "n_samples",
    "positive_rate",
}


@pytest.fixture()
def synthetic_dataset() -> tuple[pd.DataFrame, pd.Series]:
    """Синтетический датасет из 120 строк с числовым и категориальным признаком."""
    n_rows = 120
    rng = np.random.default_rng(42)
    age = rng.integers(20, 70, size=n_rows)
    # Простая закономерность: возраст от 45 лет считается плохим клиентом.
    labels = np.where(age >= 45, "bad", "good")
    purposes = np.array(["car", "radio", "education"])[np.arange(n_rows) % 3]

    X = pd.DataFrame({"age": age, "purpose": purposes})
    y = pd.Series(labels, name="class")
    return X, y


def test_train_model_metrics_and_predictions(
    synthetic_dataset: tuple[pd.DataFrame, pd.Series],
) -> None:
    """Модель обучается, возвращает метрики и корректные предсказания."""
    X, y = synthetic_dataset
    X_train, X_test, y_train, y_test = split_dataset(X, y, test_size=0.3, seed=42)
    cat_features = get_categorical_features(X_train)
    assert cat_features == ["purpose"]

    trained = train_model(
        X_train,
        y_train,
        X_test,
        y_test,
        cat_features,
        seed=42,
        iterations=10,
    )

    assert isinstance(trained, TrainedModel)
    assert isinstance(trained.model, CatBoostClassifier)
    assert trained.cat_features == ["purpose"]

    # Набор ключей метрик строго фиксирован.
    assert set(trained.metrics) == EXPECTED_METRIC_KEYS
    for name, value in trained.metrics.items():
        if name == "n_samples":
            assert value == len(y_test)
        else:
            # Все метрики, включая долю позитивного класса, лежат в [0, 1].
            assert 0.0 <= value <= 1.0

    predictions = predict_labels(trained.model, X_test)
    assert predictions.dtype == object
    assert len(predictions) == len(X_test)
    assert set(predictions).issubset({"good", "bad"})

    probabilities = predict_proba_bad(trained.model, X_test)
    assert probabilities.shape == (len(X_test),)
    assert np.all(probabilities >= 0.0)
    assert np.all(probabilities <= 1.0)


def test_save_and_load_model_preserves_predictions(
    synthetic_dataset: tuple[pd.DataFrame, pd.Series], tmp_path
) -> None:
    """После сохранения и загрузки модель даёт те же предсказания."""
    X, y = synthetic_dataset
    X_train, X_test, y_train, y_test = split_dataset(X, y, test_size=0.3, seed=42)
    cat_features = get_categorical_features(X_train)
    trained = train_model(
        X_train,
        y_train,
        X_test,
        y_test,
        cat_features,
        seed=42,
        iterations=10,
    )

    # Вложенный путь проверяет автоматическое создание каталога.
    model_path = tmp_path / "nested" / "model.cbm"
    save_model(trained.model, model_path)
    assert model_path.exists()

    loaded = load_model(model_path)
    assert isinstance(loaded, CatBoostClassifier)

    np.testing.assert_array_equal(
        predict_labels(trained.model, X_test),
        predict_labels(loaded, X_test),
    )
    np.testing.assert_allclose(
        predict_proba_bad(trained.model, X_test),
        predict_proba_bad(loaded, X_test),
        rtol=1e-10,
        atol=1e-12,
    )


def test_evaluate_predictions_known_values() -> None:
    """Метрики совпадают с ручным расчётом на маленьком примере."""
    y_true = ["bad", "bad", "good", "good"]
    y_pred = ["bad", "good", "good", "good"]
    y_proba = np.array([0.9, 0.1, 0.2, 0.1])

    metrics = evaluate_predictions(y_true, y_pred, y_proba)

    # Для bad: TP=1, FP=0, FN=1, TN=2.
    f1_bad_expected = 2 * 1.0 * 0.5 / (1.0 + 0.5)
    # Для good: точность 2/3, полнота 1.0.
    f1_good_expected = 2 * (2 / 3) * 1.0 / ((2 / 3) + 1.0)

    assert metrics["n_samples"] == 4.0
    assert metrics["accuracy"] == pytest.approx(0.75)
    assert metrics["precision_bad"] == pytest.approx(1.0)
    assert metrics["recall_bad"] == pytest.approx(0.5)
    assert metrics["f1_bad"] == pytest.approx(f1_bad_expected)
    assert metrics["f1_macro"] == pytest.approx(
        (f1_bad_expected + f1_good_expected) / 2
    )
    assert metrics["roc_auc"] == pytest.approx(0.625)
    assert metrics["positive_rate"] == pytest.approx(0.25)


def test_evaluate_predictions_without_probabilities() -> None:
    """Без вероятностей ROC AUC равен NaN."""
    metrics = evaluate_predictions(["bad", "good"], ["bad", "good"])

    assert math.isnan(metrics["roc_auc"])
    assert metrics["accuracy"] == 1.0


def test_evaluate_predictions_zero_division() -> None:
    """При отсутствии предсказаний bad метрики не падают и равны нулю."""
    metrics = evaluate_predictions(["bad", "good"], ["good", "good"])

    assert metrics["precision_bad"] == 0.0
    assert metrics["recall_bad"] == 0.0
    assert metrics["f1_bad"] == 0.0
    assert metrics["positive_rate"] == 0.0
