"""Тесты загрузки и подготовки данных credit-g."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from hw4.data import (
    add_sex_column,
    derive_sex,
    get_categorical_features,
    load_credit_g,
    split_dataset,
)


@pytest.mark.parametrize(
    ("raw_value", "expected"),
    [
        # Числовые коды personal_status.
        ("A91", "male"),
        ("A92", "female"),
        ("A93", "male"),
        ("A94", "male"),
        # Текстовые значения из credit-g.
        ("male single", "male"),
        ("female div/dep/mar", "female"),
        ("male div/sep", "male"),
        ("male mar/wid", "male"),
        # Регистр и лишние пробелы нормализуются.
        ("  MALE SINGLE  ", "male"),
        ("a92", "female"),
        # Нераспознанные значения дают unknown.
        ("not a status", "unknown"),
        ("", "unknown"),
    ],
)
def test_derive_sex_values(raw_value: str, expected: str) -> None:
    """Пол определяется по коду и по текстовому описанию статуса."""
    result = derive_sex(pd.Series([raw_value], index=[7]))

    assert result.tolist() == [expected]
    assert result.name == "sex"
    assert result.index.tolist() == [7]


def test_derive_sex_preserves_index_and_handles_missing() -> None:
    """Индекс сохраняется, а пропуски трактуются как unknown."""
    statuses = pd.Series(["A91", None, "female div/dep/mar"], index=[10, 11, 12])

    result = derive_sex(statuses)

    assert result.tolist() == ["male", "unknown", "female"]
    assert result.index.tolist() == [10, 11, 12]
    assert result.name == "sex"


def test_add_sex_column_does_not_mutate_source() -> None:
    """Добавление пола не меняет исходный DataFrame."""
    source = pd.DataFrame({"personal_status": ["A91", "A92"], "age": [30, 40]})
    original = source.copy(deep=True)

    result = add_sex_column(source)

    assert list(result.columns) == ["personal_status", "age", "sex"]
    assert result["sex"].tolist() == ["male", "female"]
    # Исходная таблица осталась прежней.
    pd.testing.assert_frame_equal(source, original)
    assert "sex" not in source.columns


def test_add_sex_column_requires_personal_status() -> None:
    """Без колонки personal_status выбрасывается ValueError."""
    with pytest.raises(ValueError, match="personal_status"):
        add_sex_column(pd.DataFrame({"age": [30]}))


def test_split_dataset_is_stratified_and_reproducible() -> None:
    """Разбиение сохраняет доли классов и воспроизводится при одном seed."""
    n_rows = 100
    X = pd.DataFrame(
        {
            "feature": np.arange(n_rows),
            "noise": np.random.default_rng(0).normal(size=n_rows),
        }
    )
    y = pd.Series(["good", "bad"] * (n_rows // 2), name="class")

    X_train, X_test, y_train, y_test = split_dataset(X, y, test_size=0.3, seed=42)

    assert len(X_train) == 70
    assert len(X_test) == 30
    assert set(y_train) == {"good", "bad"}
    assert set(y_test) == {"good", "bad"}
    # Стратификация при равных классах даёт ровно по половине в каждой части.
    assert float((y_train == "bad").mean()) == pytest.approx(0.5)
    assert float((y_test == "bad").mean()) == pytest.approx(0.5)

    # Повторный вызов с тем же seed даёт идентичные выборки.
    X_train_2, X_test_2, y_train_2, y_test_2 = split_dataset(
        X, y, test_size=0.3, seed=42
    )
    pd.testing.assert_frame_equal(X_train, X_train_2)
    pd.testing.assert_frame_equal(X_test, X_test_2)
    pd.testing.assert_series_equal(y_train, y_train_2)
    pd.testing.assert_series_equal(y_test, y_test_2)


def test_get_categorical_features_with_exclude() -> None:
    """Категориальные колонки возвращаются в исходном порядке без exclude."""
    X = pd.DataFrame(
        {
            "age": [30, 40],
            "purpose": ["car", "radio"],
            "personal_status": pd.Categorical(["A91", "A92"]),
            "note": ["x", "y"],
        }
    )

    assert get_categorical_features(X) == ["purpose", "personal_status", "note"]
    assert get_categorical_features(X, exclude=["note"]) == [
        "purpose",
        "personal_status",
    ]


def test_load_credit_g_prepares_frame(monkeypatch: pytest.MonkeyPatch) -> None:
    """load_credit_g отделяет class, оставляет sex в стороне и приводит к str."""
    raw_frame = pd.DataFrame(
        {
            "age": [25, 45, 35],
            "purpose": ["car", "radio", "education"],
            "personal_status": ["A91", "A92", "A93"],
            "class": ["good", "bad", "good"],
        }
    )
    # Проверяем и category-dtype: после подготовки он должен стать object-str.
    raw_frame["purpose"] = raw_frame["purpose"].astype("category")
    raw_frame["class"] = raw_frame["class"].astype("category")
    captured: dict[str, object] = {}

    def fake_fetch_openml(**kwargs: object) -> SimpleNamespace:
        captured.update(kwargs)
        return SimpleNamespace(frame=raw_frame.copy())

    # Сеть не используется: подменяем загрузчик OpenML.
    monkeypatch.setattr("hw4.data.fetch_openml", fake_fetch_openml)

    X, y = load_credit_g()

    assert captured == {
        "name": "credit-g",
        "version": 1,
        "as_frame": True,
        "parser": "auto",
    }
    assert "class" not in X.columns
    assert "sex" not in X.columns
    assert y.name == "class"
    assert y.tolist() == ["good", "bad", "good"]
    assert all(isinstance(value, str) for value in y)

    # Числовой признак остаётся числовым, категориальные стали строками.
    assert pd.api.types.is_integer_dtype(X["age"])
    assert X["purpose"].dtype == object
    assert X["personal_status"].dtype == object
    assert all(isinstance(value, str) for value in X["purpose"])
    assert all(isinstance(value, str) for value in X["personal_status"])
    assert len(X) == len(y) == 3
