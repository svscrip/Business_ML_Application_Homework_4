"""Тесты утилит имитации дрифта (``hw4.drift``)."""

from __future__ import annotations

import pandas as pd
import pytest

from hw4.drift import distribution_summary, shift_age, shift_target_distribution


def _make_frame(n_good: int = 150, n_bad: int = 50) -> pd.DataFrame:
    """Собрать простой датасет с заданным числом хороших и плохих строк.

    Parameters:
        n_good: Количество строк класса ``"good"``.
        n_bad: Количество строк класса ``"bad"``.

    Returns:
        ``DataFrame`` с колонками ``age`` и ``class``.
    """
    rows = [{"age": 20 + index % 40, "class": "good"} for index in range(n_good)]
    rows += [{"age": 30 + index % 40, "class": "bad"} for index in range(n_bad)]
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# shift_age
# ---------------------------------------------------------------------------


def test_shift_age_adds_exactly_years() -> None:
    """Возраст увеличивается ровно на ``years``."""
    frame = pd.DataFrame({"age": [20, 35, 60], "other": [1, 2, 3]})

    shifted = shift_age(frame, years=5)

    assert list(shifted["age"]) == [25, 40, 65]
    # Остальные колонки не затронуты.
    assert list(shifted["other"]) == [1, 2, 3]


def test_shift_age_does_not_modify_input() -> None:
    """Исходный ``DataFrame`` остаётся прежним, вернулся новый объект."""
    frame = pd.DataFrame({"age": [20, 35, 60]})
    original = frame.copy(deep=True)

    shifted = shift_age(frame, years=10)

    assert shifted is not frame
    pd.testing.assert_frame_equal(frame, original)


def test_shift_age_custom_column_name() -> None:
    """Работает с произвольным именем колонки возраста."""
    frame = pd.DataFrame({"client_age": [30, 40]})

    shifted = shift_age(frame, years=2, age_column="client_age")

    assert list(shifted["client_age"]) == [32, 42]


def test_shift_age_missing_column_raises() -> None:
    """Отсутствие колонки возраста — ``ValueError``."""
    frame = pd.DataFrame({"other": [1, 2]})

    with pytest.raises(ValueError, match="age"):
        shift_age(frame)


@pytest.mark.parametrize("years", [0, -1, -10])
def test_shift_age_non_positive_years_raises(years: int) -> None:
    """Нулевой и отрицательный сдвиг запрещены."""
    frame = pd.DataFrame({"age": [20, 30]})

    with pytest.raises(ValueError, match="years"):
        shift_age(frame, years=years)


# ---------------------------------------------------------------------------
# shift_target_distribution
# ---------------------------------------------------------------------------


def test_shift_target_distribution_keeps_length_and_ratio() -> None:
    """Число строк сохраняется, доля ``bad`` становится равной ``bad_ratio``."""
    frame = _make_frame(n_good=150, n_bad=50)

    shifted = shift_target_distribution(frame, bad_ratio=0.5, seed=42)

    assert len(shifted) == len(frame)
    bad_share = float((shifted["class"] == "bad").mean())
    assert bad_share == pytest.approx(0.5, abs=1e-6)


def test_shift_target_distribution_supports_other_ratios() -> None:
    """Доля ``bad`` соблюдается и для «неудобных» значений вроде 0.3."""
    frame = _make_frame(n_good=70, n_bad=30)

    shifted = shift_target_distribution(frame, bad_ratio=0.3, seed=7)

    assert len(shifted) == 100
    assert float((shifted["class"] == "bad").mean()) == pytest.approx(0.3, abs=1e-6)


def test_shift_target_distribution_is_reproducible() -> None:
    """Одинаковый seed даёт идентичный результат."""
    frame = _make_frame(n_good=80, n_bad=20)

    first = shift_target_distribution(frame, bad_ratio=0.5, seed=123)
    second = shift_target_distribution(frame, bad_ratio=0.5, seed=123)

    pd.testing.assert_frame_equal(first, second)


def test_shift_target_distribution_does_not_modify_input() -> None:
    """Исходный ``DataFrame`` не меняется."""
    frame = _make_frame(n_good=60, n_bad=40)
    original = frame.copy(deep=True)

    _ = shift_target_distribution(frame, bad_ratio=0.8, seed=1)

    pd.testing.assert_frame_equal(frame, original)


def test_shift_target_distribution_upsamples_minority_class() -> None:
    """Класс ``bad`` при нехватке строк семплируется с возвращением (дубли)."""
    frame = _make_frame(n_good=90, n_bad=10)

    shifted = shift_target_distribution(frame, bad_ratio=0.5, seed=3)

    bad_rows = shifted[shifted["class"] == "bad"]
    # Нужно 50 плохих строк, а в исходнике их 10 — без дублей не обойтись.
    assert len(bad_rows) == 50
    assert bad_rows["age"].duplicated().any()


@pytest.mark.parametrize("bad_ratio", [0.0, 1.0, -0.5, 1.5])
def test_shift_target_distribution_invalid_ratio_raises(bad_ratio: float) -> None:
    """Доля вне интервала (0, 1) запрещена."""
    frame = _make_frame(n_good=10, n_bad=10)

    with pytest.raises(ValueError, match="bad_ratio"):
        shift_target_distribution(frame, bad_ratio=bad_ratio)


def test_shift_target_distribution_missing_column_raises() -> None:
    """Отсутствие целевой колонки — ``ValueError``."""
    frame = pd.DataFrame({"age": [20, 30]})

    with pytest.raises(ValueError, match="class"):
        shift_target_distribution(frame)


def test_shift_target_distribution_without_bad_class_raises() -> None:
    """Если класса ``bad`` нет совсем, ресэмплировать нечего."""
    frame = pd.DataFrame({"age": [20, 30], "class": ["good", "good"]})

    with pytest.raises(ValueError, match="bad"):
        shift_target_distribution(frame)


# ---------------------------------------------------------------------------
# distribution_summary
# ---------------------------------------------------------------------------


def test_distribution_summary_counts_and_shares() -> None:
    """Счётчики и доли считаются корректно."""
    frame = pd.DataFrame({"class": ["good"] * 7 + ["bad"] * 3})

    summary = distribution_summary(frame)

    assert summary["n_rows"] == 10
    assert summary["n_classes"] == 2
    assert summary["count_good"] == 7
    assert summary["count_bad"] == 3
    assert summary["share_good"] == pytest.approx(0.7)
    assert summary["share_bad"] == pytest.approx(0.3)


def test_distribution_summary_single_class() -> None:
    """Один класс: второй ключ не появляется, доля равна 1.0."""
    frame = pd.DataFrame({"class": ["good", "good"]})

    summary = distribution_summary(frame)

    assert summary["n_classes"] == 1
    assert summary["share_good"] == pytest.approx(1.0)
    assert "count_bad" not in summary


def test_distribution_summary_missing_column_raises() -> None:
    """Отсутствие целевой колонки — ``ValueError``."""
    with pytest.raises(ValueError, match="class"):
        distribution_summary(pd.DataFrame({"age": [1, 2]}))
