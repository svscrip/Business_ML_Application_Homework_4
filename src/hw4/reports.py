"""Запуск отчётов Evidently и извлечение флагов дрифта.

Модуль инкапсулирует работу с Evidently 0.7 (новый API ``Report``/``Dataset``):

* строит основной отчёт (дрифт признаков + метрики классификации);
* отдельно строит отчёт о дрифте target/prediction — основной
  ``DataDriftPreset`` исключает эти колонки, потому что они объявлены в
  ``DataDefinition`` как target и предсказание;
* сохраняет HTML/JSON-артефакты и краткую сводку ``summary.json``;
* возвращает сводку в виде обычного (JSON-сериализуемого) словаря, чтобы её
  мог использовать пайплайн/экспортёр метрик.

Все значения из Evidently приводятся к «питоновским» типам: ``np.float64``
и ``NaN`` не должны попадать ни в JSON, ни в Prometheus.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Final

import pandas as pd
from evidently import DataDefinition, Dataset, Report
from evidently.core.datasets import BinaryClassification
from evidently.presets import ClassificationPreset, DataDriftPreset

# Полное имя типа метрики «дрифт одной колонки» в Evidently 0.7.
_VALUE_DRIFT_TYPE: Final[str] = "evidently:metric_v2:ValueDrift"
# Полное имя метрики «сколько колонок дрейфует».
_DRIFTED_COLUMNS_COUNT_TYPE: Final[str] = "evidently:metric_v2:DriftedColumnsCount"
# Порог p-value по умолчанию, если Evidently не передал его в config метрики.
_DEFAULT_DRIFT_THRESHOLD: Final[float] = 0.05
# Символы, недопустимые в имени сценария (используется в именах файлов).
_INVALID_SCENARIO_CHARS: Final[frozenset[str]] = frozenset('<>:"/\\|?*')


def _as_float(value: Any) -> float | None:
    """Привести значение к ``float`` или ``None``.

    Evidently возвращает ``numpy``-числа, а для «непосчитанных» метрик —
    ``None``/``NaN``. В JSON ``NaN`` писать нельзя, поэтому такие значения
    превращаются в ``None``.

    Parameters:
        value: Любое значение из отчёта Evidently.

    Returns:
        Обычный ``float`` либо ``None``, если значение отсутствует/не число.
    """
    if value is None:
        return None
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    # NaN и бесконечности несериализуемы в строгий JSON.
    if math.isnan(result) or math.isinf(result):
        return None
    return result


def extract_metric_values(snapshot_dict: dict[str, Any]) -> dict[str, Any]:
    """Достать из словаря снимка Evidently значения нужных метрик.

    Поддерживаются две метрики:

    * ``ValueDrift`` — p-value дрифта конкретной колонки;
    * ``DriftedColumnsCount`` — агрегат ``{"count": ..., "share": ...}``.

    Parameters:
        snapshot_dict: Результат ``Snapshot.dict()`` (ключ ``"metrics"``).

    Returns:
        Словарь вида::

            {
                "value_drift": {
                    "<column>": {
                        "p_value": float | None,
                        "drift_detected": bool,
                        "method": str,
                        "threshold": float,
                    },
                    ...
                },
                "drifted_columns_count": {"count": float, "share": float} | None,
            }
    """
    metrics = snapshot_dict.get("metrics") or []
    value_drift: dict[str, dict[str, Any]] = {}
    drifted_count: dict[str, Any] | None = None

    for metric in metrics:
        if not isinstance(metric, dict):
            # Защита от неожиданного формата: молча пропускаем.
            continue
        config = metric.get("config") or {}
        metric_type = config.get("type")

        if metric_type == _VALUE_DRIFT_TYPE:
            column = config.get("column")
            if column is None:
                continue
            # Порог приходит из Evidently; 0.0 — валидное значение,
            # поэтому проверяем именно на None.
            threshold = _as_float(config.get("threshold"))
            if threshold is None:
                threshold = _DEFAULT_DRIFT_THRESHOLD
            p_value = _as_float(metric.get("value"))
            value_drift[str(column)] = {
                "p_value": p_value,
                # Если p-value не посчитан (None), дрифт не подтверждён —
                # падать из-за этого нельзя, отчёт должен строиться всегда.
                "drift_detected": p_value is not None and p_value < threshold,
                "method": str(config.get("method") or ""),
                "threshold": threshold,
            }
        elif metric_type == _DRIFTED_COLUMNS_COUNT_TYPE:
            value = metric.get("value") or {}
            if isinstance(value, dict):
                drifted_count = {
                    "count": _as_float(value.get("count")),
                    "share": _as_float(value.get("share")),
                }

    return {
        "value_drift": value_drift,
        "drifted_columns_count": drifted_count,
    }


def _split_feature_columns(
    df: pd.DataFrame,
    target_column: str,
    prediction_column: str,
) -> tuple[list[str], list[str]]:
    """Разделить признаки на числовые и категориальные.

    Target и prediction исключаются: они описываются отдельно через
    ``BinaryClassification`` и не должны попадать в дрифт признаков.

    Parameters:
        df: Данные (reference или current).
        target_column: Имя целевой колонки.
        prediction_column: Имя колонки с предсказаниями.

    Returns:
        Кортеж ``(numerical_columns, categorical_columns)``.
    """
    excluded = {target_column, prediction_column}
    numerical: list[str] = []
    categorical: list[str] = []

    for column in df.columns:
        if column in excluded:
            continue
        series = df[column]
        # bool — по смыслу категориальный признак, хотя pandas считает его
        # числовым (является подтипом int8).
        if pd.api.types.is_bool_dtype(series):
            categorical.append(column)
        elif pd.api.types.is_numeric_dtype(series):
            numerical.append(column)
        else:
            categorical.append(column)

    return numerical, categorical


def _validate_inputs(
    reference_df: pd.DataFrame,
    current_df: pd.DataFrame,
    scenario: str,
    target_column: str,
    prediction_column: str,
) -> None:
    """Проверить корректность входных данных до запуска Evidently.

    Ранняя валидация даёт понятную ошибку вместо невнятного исключения
    внутри Evidently.

    Parameters:
        reference_df: Эталонные данные.
        current_df: Текущие данные.
        scenario: Имя сценария (используется в именах файлов).
        target_column: Имя целевой колонки.
        prediction_column: Имя колонки с предсказаниями.

    Raises:
        ValueError: При пустом сценарии/данных или отсутствии колонок.
    """
    if not scenario or not scenario.strip():
        raise ValueError("scenario не может быть пустым")
    if _INVALID_SCENARIO_CHARS.intersection(scenario):
        # Имя сценария попадает в имя файла — запрещаем разделители путей.
        raise ValueError(f"scenario содержит недопустимые символы: {scenario!r}")

    for name, frame in (("reference_df", reference_df), ("current_df", current_df)):
        if frame.empty:
            raise ValueError(f"{name} пуст — строить отчёт о дрифте не из чего")
        missing = [
            column
            for column in (target_column, prediction_column)
            if column not in frame.columns
        ]
        if missing:
            raise ValueError(
                f"В {name} отсутствуют обязательные колонки: {missing}; "
                f"доступные колонки: {list(frame.columns)}"
            )


def run_drift_reports(
    reference_df: pd.DataFrame,
    current_df: pd.DataFrame,
    scenario: str,
    output_dir: str | Path,
    target_column: str = "class",
    prediction_column: str = "prediction",
    positive_label: str = "bad",
    drift_share: float = 0.04,
) -> dict[str, Any]:
    """Построить отчёты Evidently и вернуть сводку о дрифте.

    Порядок работы:

    1. Признаки делятся на числовые и категориальные (target и prediction
       исключаются).
    2. Собирается ``DataDefinition`` с ``BinaryClassification``, чтобы
       Evidently корректно считал метрики качества.
    3. Основной отчёт ``DataDriftPreset + ClassificationPreset`` запускается
       на ``Dataset``-обёртках и сохраняется в HTML и JSON.
    4. Отдельный отчёт ``DataDriftPreset(columns=[target, prediction])``
       строится на «сырых» ``DataFrame``: основной пресет исключает эти
       колонки, поэтому дрифт target/prediction берётся только отсюда.
    5. Из снимков извлекаются p-value и флаги дрифта, формируется сводка,
       которая дополнительно пишется в ``evidently_{scenario}_summary.json``.

    Parameters:
        reference_df: Эталонные (обучающие) данные.
        current_df: Текущие данные (например, со сдвигом).
        scenario: Имя сценария; используется в именах файлов отчётов.
        output_dir: Каталог для артефактов (создаётся при необходимости).
        target_column: Имя целевой колонки.
        prediction_column: Имя колонки с предсказаниями модели.
        positive_label: Позитивная метка класса (для fairness/classification).
        drift_share: Доля дрейфующих признаков, при которой датасет
            считается дрейфующим.

    Returns:
        Словарь со сводкой: флаг дрифта датасета, доля и список дрейфующих
        колонок, детали по каждой колонке, дрифт target/prediction, размеры
        выборок и пути к сохранённым файлам.

    Raises:
        ValueError: Если данные пусты, колонок не хватает или некорректны
            ``scenario``/``drift_share``.
    """
    _validate_inputs(
        reference_df=reference_df,
        current_df=current_df,
        scenario=scenario,
        target_column=target_column,
        prediction_column=prediction_column,
    )
    if not 0.0 <= drift_share <= 1.0:
        raise ValueError(f"drift_share должен быть в [0, 1], получено: {drift_share}")

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # --- 1. Признаки и описание датасета -----------------------------------
    numerical_columns, categorical_columns = _split_feature_columns(
        reference_df, target_column=target_column, prediction_column=prediction_column
    )
    feature_columns = numerical_columns + categorical_columns

    definition = DataDefinition(
        numerical_columns=numerical_columns,
        categorical_columns=categorical_columns,
        classification=[
            BinaryClassification(
                target=target_column,
                prediction_labels=prediction_column,
                pos_label=positive_label,
            )
        ],
    )

    # --- 2. Основной отчёт: дрифт признаков + качество ---------------------
    reference_dataset = Dataset.from_pandas(reference_df, data_definition=definition)
    current_dataset = Dataset.from_pandas(current_df, data_definition=definition)

    main_report = Report(
        metrics=[DataDriftPreset(drift_share=drift_share), ClassificationPreset()]
    )
    snapshot = main_report.run(
        current_data=current_dataset,
        reference_data=reference_dataset,
    )

    report_html = output_path / f"evidently_{scenario}.html"
    report_json = output_path / f"evidently_{scenario}.json"
    snapshot.save_html(str(report_html))
    snapshot.save_json(str(report_json))

    # --- 3. Отдельный отчёт о дрифте target/prediction ---------------------
    # DataDefinition исключает target/prediction из основного пресета,
    # поэтому дрифт этих колонок считаем отдельным отчётом на «сырых» данных.
    target_report = Report(
        metrics=[
            DataDriftPreset(
                columns=[target_column, prediction_column],
                drift_share=0.5,
            )
        ]
    )
    target_snapshot = target_report.run(
        current_data=current_df,
        reference_data=reference_df,
    )

    target_report_html = output_path / f"evidently_{scenario}_target.html"
    target_report_json = output_path / f"evidently_{scenario}_target.json"
    target_snapshot.save_html(str(target_report_html))
    target_snapshot.save_json(str(target_report_json))

    # --- 4. Разбор результатов --------------------------------------------
    main_metrics = extract_metric_values(snapshot.dict())["value_drift"]
    target_metrics = extract_metric_values(target_snapshot.dict())["value_drift"]

    # В сводку по колонкам попадают только признаки основного отчёта.
    per_column: dict[str, dict[str, Any]] = {}
    drifted_columns: list[str] = []
    for column in feature_columns:
        info = main_metrics.get(
            column,
            {"p_value": None, "drift_detected": False, "method": ""},
        )
        per_column[column] = {
            "p_value": info["p_value"],
            "drift_detected": info["drift_detected"],
            "method": info["method"],
        }
        if info["drift_detected"]:
            drifted_columns.append(column)

    # Доля дрейфующих признаков; при отсутствии признаков — 0.0.
    share_of_drifted_columns = (
        len(drifted_columns) / len(feature_columns) if feature_columns else 0.0
    )
    # Допуск 1e-9 гасит погрешность деления (например, 1/3 vs 0.05).
    dataset_drift = share_of_drifted_columns + 1e-9 >= drift_share

    target_info = target_metrics.get(target_column, {})
    prediction_info = target_metrics.get(prediction_column, {})

    summary: dict[str, Any] = {
        "scenario": scenario,
        "dataset_drift": bool(dataset_drift),
        "share_of_drifted_columns": float(share_of_drifted_columns),
        "drifted_columns": sorted(drifted_columns),
        "per_column": per_column,
        "target_drift": bool(target_info.get("drift_detected", False)),
        "target_p_value": target_info.get("p_value"),
        "prediction_drift": bool(prediction_info.get("drift_detected", False)),
        "prediction_p_value": prediction_info.get("p_value"),
        "n_reference_rows": int(len(reference_df)),
        "n_current_rows": int(len(current_df)),
        "report_html": str(report_html),
        "report_json": str(report_json),
        "target_report_html": str(target_report_html),
        "target_report_json": str(target_report_json),
    }

    # --- 5. Сохранение сводки ---------------------------------------------
    summary_path = output_path / f"evidently_{scenario}_summary.json"
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    return summary
