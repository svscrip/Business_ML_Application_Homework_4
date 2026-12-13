"""Расчёт fairness-метрик модели по чувствительному признаку (полу).

Используется ``fairlearn``:

* ``MetricFrame`` — метрики в разрезе групп (selection rate, TPR, FPR,
  accuracy, F1 по «плохому» классу);
* ``demographic_parity_difference`` / ``demographic_parity_ratio`` —
  разрыв и отношение долей положительных предсказаний между группами;
* ``equalized_odds_difference`` — максимальный разрыв TPR/FPR
  (вариант ``worst_case``).

Все наружу возвращается в «чистых» питоновских типах: ``numpy``-числа
приводятся к ``float``/``int``, ``NaN`` — к ``None``, чтобы результат можно
было безопасно писать в JSON и Prometheus.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from functools import partial
from typing import Any, Final

import pandas as pd
from fairlearn.metrics import (
    MetricFrame,
    demographic_parity_difference,
    demographic_parity_ratio,
    equalized_odds_difference,
    false_positive_rate,
    selection_rate,
    true_positive_rate,
)
from sklearn.metrics import accuracy_score, f1_score

#: Значения чувствительного признака, которые считаются отсутствующими.
MISSING_SENSITIVE_VALUES: Final[frozenset[str]] = frozenset({"", "unknown", "nan"})

#: Имя чувствительного признака по умолчанию (если Series безымянный).
DEFAULT_SENSITIVE_FEATURE: Final[str] = "sex"

#: Порог «правила 80%»: ratio ниже него говорит о существенном неравенстве.
EIGHTY_PERCENT_RULE: Final[float] = 0.8


def _as_series(values: pd.Series | Sequence[Any], name: str) -> pd.Series:
    """Привести вход к ``pd.Series`` с непрерывным индексом 0..n-1.

    Parameters:
        values: ``Series`` или любой последовательности значений.
        name: Имя для сообщений об ошибках.

    Returns:
        ``Series`` с сброшенным индексом (позиционное выравнивание строк).

    Raises:
        ValueError: Если значение нельзя привести к ``Series``.
    """
    try:
        series = values if isinstance(values, pd.Series) else pd.Series(values)
    except (TypeError, ValueError) as error:  # pragma: no cover - защитный код
        raise ValueError(
            f"Не удалось привести {name} к pandas.Series: {error}"
        ) from error
    # reset_index важен: сравнивать будем позиционно, а не по меткам индекса.
    return series.reset_index(drop=True)


def _binarize(values: pd.Series, positive_label: Any) -> pd.Series:
    """Привести метки к бинарному виду: 1 — ``positive_label``, иначе 0.

    Сравнение идёт по строковому представлению, чтобы одинаково работать
    и со строковыми метками (``"bad"``), и с числовыми (``1``).

    Parameters:
        values: Исходные метки (истинные или предсказанные).
        positive_label: Позитивная метка класса.

    Returns:
        ``Series`` из 0/1 типа ``int64``.
    """
    # astype(str) превращает NaN в "nan" — он гарантированно не совпадёт
    # с осмысленной меткой и попадёт в класс 0.
    mask = values.astype(str) == str(positive_label)
    return mask.astype("int64")


def _to_float(value: Any) -> float | None:
    """Привести значение к ``float``, заменив ``NaN``/``inf`` на ``None``.

    Parameters:
        value: Любое значение из ``fairlearn``/``MetricFrame``.

    Returns:
        ``float`` либо ``None``, если значение не число или не определено.
    """
    if value is None:
        return None
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    if math.isnan(result) or math.isinf(result):
        return None
    return result


def _metric_frame_dicts(
    y_true: pd.Series,
    y_pred: pd.Series,
    groups: pd.Series,
) -> tuple[dict[str, dict[str, float | None]], dict[str, float | None]]:
    """Посчитать метрики по группам и суммарно через ``MetricFrame``.

    Для ``selection_rate``, ``true_positive_rate`` и ``false_positive_rate``
    используются обёртки с явным ``pos_label=1``: после бинаризации
    позитивный класс — это 1, и мы не хотим зависеть от значений по
    умолчанию в разных версиях fairlearn.

    Parameters:
        y_true: Бинарные истинные метки (0/1).
        y_pred: Бинарные предсказания (0/1).
        groups: Значения чувствительного признака для каждой строки.

    Returns:
        Кортеж ``(metrics_by_group, overall)``, где оба словаря содержат
        метрики ``selection_rate``, ``tpr``, ``fpr``, ``accuracy``, ``f1_bad``.
    """
    metrics = {
        # Доля положительных предсказаний в группе.
        "selection_rate": partial(selection_rate, pos_label=1),
        # True Positive Rate (recall по «плохому» классу).
        "tpr": partial(true_positive_rate, pos_label=1),
        # False Positive Rate — как часто «хороших» ошибочно называют «плохими».
        "fpr": partial(false_positive_rate, pos_label=1),
        "accuracy": accuracy_score,
        # F1 именно по интересующему нас классу (а не macro/weighted).
        "f1_bad": partial(f1_score, pos_label=1, zero_division=0),
    }

    frame = MetricFrame(
        metrics=metrics,
        y_true=y_true,
        y_pred=y_pred,
        sensitive_features=groups,
    )

    by_group_frame = frame.by_group
    metrics_by_group: dict[str, dict[str, float | None]] = {}
    for group in by_group_frame.index:
        row = by_group_frame.loc[group]
        metrics_by_group[str(group)] = {
            str(metric_name): _to_float(row[metric_name]) for metric_name in metrics
        }

    overall: dict[str, float | None] = {
        str(metric_name): _to_float(frame.overall[metric_name])
        for metric_name in metrics
    }
    return metrics_by_group, overall


def _build_note(
    counts: dict[str, int],
    dp_difference: float | None,
    dp_ratio: float | None,
    eo_difference: float | None,
    filtered_rows: int,
) -> str:
    """Собрать короткую интерпретацию fairness-метрик.

    Parameters:
        counts: Размеры групп после фильтрации.
        dp_difference: Разрыв demographic parity.
        dp_ratio: Отношение demographic parity.
        eo_difference: Разрыв equalized odds.
        filtered_rows: Сколько строк было отброшено (пустой/unknown пол).

    Returns:
        Одно-два предложения с выводами и предупреждениями.
    """
    parts: list[str] = []

    if dp_ratio is None:
        parts.append(
            "Demographic parity ratio не определён (например, во всех группах "
            "нулевая доля положительных предсказаний) — судить о неравенстве "
            "по нему нельзя."
        )
    elif dp_ratio < EIGHTY_PERCENT_RULE:
        parts.append(
            f"Demographic parity ratio {dp_ratio:.3f} ниже порога "
            f"{EIGHTY_PERCENT_RULE:.2f} («правило 80%»): доля положительных "
            "предсказаний существенно различается между группами."
        )
    else:
        parts.append(
            f"Demographic parity ratio {dp_ratio:.3f} не ниже порога "
            f"{EIGHTY_PERCENT_RULE:.2f}: явного разрыва долей положительных "
            "предсказаний не видно."
        )

    if eo_difference is not None:
        parts.append(
            f"Максимальный разрыв equalized odds (worst case) — "
            f"{eo_difference:.3f}; он учитывает и TPR, и FPR."
        )

    if dp_difference is not None:
        parts.append(f"Абсолютный разрыв demographic parity — {dp_difference:.3f}.")

    if filtered_rows:
        parts.append(f"Отброшено строк с пустым/unknown полом: {filtered_rows}.")

    parts.append(
        "Метрики посчитаны на одной выборке без бутстрэпа, "
        "поэтому являются описательными, а не статистическим тестом."
    )
    return " ".join(parts)


def compute_fairness(
    y_true: pd.Series | Sequence[Any],
    y_pred: pd.Series | Sequence[Any],
    sensitive: pd.Series | Sequence[Any],
    positive_label: str = "bad",
    scenario: str = "reference",
) -> dict[str, Any]:
    """Посчитать fairness-метрики по чувствительному признаку.

    Порядок работы:

    1. ``y_true``/``y_pred`` бинаризуются: 1 — ``positive_label``, 0 — прочее.
    2. Строки с пустым, ``NaN`` или ``"unknown"`` значением чувствительного
       признака отбрасываются — иначе появилась бы фиктивная «группа».
    3. Если после фильтрации осталось меньше двух групп, метрики неравенства
       не считаются: возвращается словарь с ``None`` и пояснением.
    4. Иначе через ``MetricFrame`` считаются метрики по группам и суммарно,
       а также demographic parity (difference/ratio) и equalized odds
       difference.

    Parameters:
        y_true: Истинные метки (строки ``"bad"``/``"good"`` или 0/1).
        y_pred: Предсказания модели в том же формате.
        sensitive: Значения чувствительного признака (например, пол).
        positive_label: Метка позитивного («плохого») класса.
        scenario: Имя сценария для трассировки в отчёте.

    Returns:
        Словарь::

            {
                "scenario": str,
                "sensitive_feature": str,
                "positive_label": str,
                "counts": {group: int},
                "metrics_by_group": {group: {metric: float | None}},
                "overall": {metric: float | None},
                "demographic_parity_difference": float | None,
                "demographic_parity_ratio": float | None,
                "equalized_odds_difference": float | None,
                "note": str,
            }

    Raises:
        ValueError: Если длины входных последовательностей не совпадают.
    """
    true_series = _as_series(y_true, name="y_true")
    pred_series = _as_series(y_pred, name="y_pred")
    sensitive_series = _as_series(sensitive, name="sensitive")

    if not (len(true_series) == len(pred_series) == len(sensitive_series)):
        raise ValueError(
            "Длины y_true, y_pred и sensitive должны совпадать: "
            f"{len(true_series)}, {len(pred_series)}, {len(sensitive_series)}"
        )

    # Имя признака: у Series оно чаще всего уже задано (например, "sex").
    sensitive_name = getattr(sensitive, "name", None)
    sensitive_feature = (
        str(sensitive_name).strip()
        if isinstance(sensitive_name, str) and sensitive_name.strip()
        else DEFAULT_SENSITIVE_FEATURE
    )

    true_bin = _binarize(true_series, positive_label)
    pred_bin = _binarize(pred_series, positive_label)

    def _is_valid_sensitive(value: Any) -> bool:
        """Проверить, что значение признака пригодно для группировки."""
        if value is None:
            return False
        if isinstance(value, str):
            text = value.strip()
            return bool(text) and text.lower() not in MISSING_SENSITIVE_VALUES
        # Для нестроковых значений (NaN, pd.NA) проверяем «пропущенность»;
        # неожиданные типы (например, list) просто считаем невалидными.
        try:
            is_missing = bool(pd.isna(value))
        except (TypeError, ValueError):
            return False
        if is_missing:
            return False
        text = str(value).strip()
        return bool(text) and text.lower() not in MISSING_SENSITIVE_VALUES

    valid_mask = sensitive_series.map(_is_valid_sensitive).astype(bool)
    # Нормализуем значения: убираем пробелы, чтобы " male " и "male"
    # не превращались в две разные группы.
    groups = sensitive_series[valid_mask].map(lambda value: str(value).strip())

    filtered_rows = int(len(sensitive_series) - len(groups))
    group_counts = groups.value_counts()
    # Сортируем группы по имени — детерминированный порядок ключей.
    counts: dict[str, int] = {
        str(group): int(group_counts[group])
        for group in sorted(group_counts.index, key=str)
    }

    def _empty_result(note: str) -> dict[str, Any]:
        """Собрать результат без fairness-метрик (групп недостаточно)."""
        return {
            "scenario": scenario,
            "sensitive_feature": sensitive_feature,
            "positive_label": positive_label,
            "counts": counts,
            "metrics_by_group": {},
            "overall": {},
            "demographic_parity_difference": None,
            "demographic_parity_ratio": None,
            "equalized_odds_difference": None,
            "note": note,
        }

    # Меньше двух групп — сравнивать нечего (например, в выборке только мужчины).
    if len(counts) < 2:
        return _empty_result(
            "Недостаточно групп для расчёта fairness-метрик: после фильтрации "
            f"пустых/unknown значений осталось групп: {len(counts)} "
            f"(нужно минимум 2). {_build_note(counts, None, None, None, filtered_rows)}"
        )

    # Оставляем только строки с валидным чувствительным признаком,
    # выравнивая индексы по позиции.
    y_true_clean = true_bin[valid_mask].reset_index(drop=True)
    y_pred_clean = pred_bin[valid_mask].reset_index(drop=True)
    groups = groups.reset_index(drop=True)

    metrics_by_group, overall = _metric_frame_dicts(
        y_true=y_true_clean,
        y_pred=y_pred_clean,
        groups=groups,
    )

    # Разрыв долей положительных предсказаний между группами.
    dp_difference = _to_float(
        demographic_parity_difference(
            y_true_clean,
            y_pred_clean,
            sensitive_features=groups,
            method="between_groups",
        )
    )
    # Отношение min/max долей: 1.0 — полное равенство, чем меньше, тем хуже.
    dp_ratio = _to_float(
        demographic_parity_ratio(
            y_true_clean,
            y_pred_clean,
            sensitive_features=groups,
            method="between_groups",
        )
    )
    # Максимальный разрыв TPR/FPR (worst case) — штрафует худшую метрику.
    eo_difference = _to_float(
        equalized_odds_difference(
            y_true_clean,
            y_pred_clean,
            sensitive_features=groups,
            method="between_groups",
            agg="worst_case",
        )
    )

    return {
        "scenario": scenario,
        "sensitive_feature": sensitive_feature,
        "positive_label": positive_label,
        "counts": counts,
        "metrics_by_group": metrics_by_group,
        "overall": overall,
        "demographic_parity_difference": dp_difference,
        "demographic_parity_ratio": dp_ratio,
        "equalized_odds_difference": eo_difference,
        "note": _build_note(
            counts=counts,
            dp_difference=dp_difference,
            dp_ratio=dp_ratio,
            eo_difference=eo_difference,
            filtered_rows=filtered_rows,
        ),
    }
