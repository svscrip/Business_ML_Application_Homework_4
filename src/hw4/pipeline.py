"""Сквозной пайплайн ДЗ 4: CatBoost, дрифт, fairness и метрики.

Модуль связывает готовые части проекта в единый сценарий:

1. читает конфигурацию и создаёт рабочие каталоги;
2. загружает датасет ``credit-g`` и сохраняет исходную таблицу;
3. делит данные на train/test и обучает CatBoost;
4. собирает reference-набор (train) и два current-набора:
   ``age_shift`` (сдвиг возраста) и ``target_shift`` (ресэмплинг класса);
5. считает метрики качества и fairness для всех наборов;
6. строит отчёты Evidently (можно отключить флагом ``--skip-reports``);
7. сохраняет CSV-наборы, ``artifacts/metrics.json`` и
   ``artifacts/pipeline_summary.json``.

Запуск::

    PYTHONPATH=src python -m hw4.pipeline
    PYTHONPATH=src python -m hw4.pipeline --skip-reports --iterations 200

Модуль не изменяет готовые компоненты (``data``/``model``/``drift``/
``fairness``/``reports``), а только оркестрирует их вызовы.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
from collections.abc import Mapping
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier

from hw4.config import AppConfig, ensure_directories, load_config
from hw4.data import (
    add_sex_column,
    get_categorical_features,
    load_credit_g,
    save_dataframe,
    split_dataset,
)
from hw4.drift import shift_age, shift_target_distribution
from hw4.fairness import compute_fairness
from hw4.model import (
    evaluate_predictions,
    predict_labels,
    predict_proba_bad,
    save_model,
    train_model,
)

LOGGER = logging.getLogger("hw4.pipeline")

#: Имена файлов, которые создаёт пайплайн.
METRICS_FILENAME = "metrics.json"
SUMMARY_FILENAME = "pipeline_summary.json"
MODEL_FILENAME = "catboost.cbm"

#: Имена сценариев дрифта. Порядок важен для читаемой сводки.
AGE_SCENARIO = "age_shift"
TARGET_SCENARIO = "target_shift"


def _utc_now_iso() -> str:
    """Вернуть текущее время UTC в формате ISO 8601 с секундами.

    Returns:
        Строка вида ``2026-01-01T12:00:00+00:00``.
    """
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _float_or_none(value: float) -> float | None:
    """Привести число к ``float``, заменив ``NaN``/``inf`` на ``None``.

    Args:
        value: Исходное число с плавающей точкой.

    Returns:
        Обычный ``float`` либо ``None``, если значение не определено.
    """
    number = float(value)
    if math.isnan(number) or math.isinf(number):
        return None
    return number


def _json_safe(value: Any) -> Any:
    """Рекурсивно привести значение к строгому JSON-совместимому виду.

    ``json.dump(..., allow_nan=False)`` запрещает ``NaN``/``inf`` и не умеет
    сериализовать ``numpy``-типы, поэтому все значения нормализуются заранее:

    * ``numpy``-целые -> ``int``, ``numpy``-дробные -> ``float``;
    * ``numpy.bool_`` -> ``bool``;
    * ``NaN``, ``inf``, ``pd.NA``, ``NaT`` -> ``None``;
    * ``numpy``-массивы и кортежи -> ``list``;
    * вложенные словари обрабатываются рекурсивно, ключи приводятся к ``str``;
    * ``Path`` и даты приводятся к строкам.

    Args:
        value: Любое значение из конфигурации, метрик или отчётов.

    Returns:
        Значение, которое можно передать в ``json.dump`` с
        ``allow_nan=False``.
    """
    if value is None:
        return None
    # bool проверяем раньше int: в Python bool является подклассом int,
    # а np.bool_ не является подклассом np.integer, но требует отдельной ветки.
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return _float_or_none(value)
    if isinstance(value, int):
        return int(value)
    if isinstance(value, str):
        return value
    if isinstance(value, Mapping):
        # JSON требует строковых ключей, поэтому приводим их явно.
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, np.ndarray):
        return [_json_safe(item) for item in value.tolist()]
    if isinstance(value, (list, tuple, set, frozenset)):
        return [_json_safe(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    # pd.NA/NaT и прочие «пропущенные» скаляры превращаем в None.
    try:
        if bool(pd.isna(value)):
            return None
    except (TypeError, ValueError):
        # Для объектных значений pd.isna может вернуть массив — игнорируем.
        pass
    # Неизвестный скалярный тип: строковое представление гарантирует, что
    # строгий json.dump не упадёт из-за несериализуемого объекта.
    return str(value)


def build_frame(
    X_part: pd.DataFrame,
    y_part: pd.Series,
    model: CatBoostClassifier,
    target_column: str = "class",
    prediction_column: str = "prediction",
) -> pd.DataFrame:
    """Собрать таблицу для Evidently из признаков, target, предсказаний и пола.

    Порядок колонок: исходные признаки ``X_part``, затем целевая колонка,
    предсказание и восстановленный из ``personal_status`` пол ``sex``.
    Исходные объекты не изменяются.

    Args:
        X_part: Признаки без target и без ``sex``; ровно тот набор колонок,
            на котором обучалась модель.
        y_part: Истинные метки. Значения добавляются позиционно (через
            ``to_numpy``), поэтому индексы ``X_part`` и ``y_part`` могут не
            совпадать.
        model: Обученный CatBoost-классификатор.
        target_column: Имя целевой колонки в результате.
        prediction_column: Имя колонки с предсказаниями в результате.

    Returns:
        Новый ``DataFrame`` с признаками, target, prediction и sex.

    Raises:
        ValueError: Если в ``X_part`` нет колонки ``personal_status``
            (требуется для :func:`hw4.data.add_sex_column`).
    """
    frame = X_part.copy()
    # to_numpy отбрасывает индекс Series: строки выравниваются по позиции,
    # что критично после ресэмплинга в target-сценарии.
    frame[target_column] = y_part.to_numpy()
    # Предсказание считается по «чистым» признакам, без target/prediction/sex.
    frame[prediction_column] = predict_labels(model, X_part)
    # add_sex_column возвращает копию, поэтому исходный frame не меняется.
    return add_sex_column(frame)


def _skipped_drift_summary(
    scenario: str,
    reference_frame: pd.DataFrame,
    current_frame: pd.DataFrame,
) -> dict[str, Any]:
    """Собрать заглушку drift-блока для запуска с ``--skip-reports``.

    Схема остаётся совместимой с экспортёром: обязательные ключи
    ``dataset_drift``/``target_drift``/``prediction_drift``/``per_column``
    присутствуют, но равны ``None``/пустым значениям, поэтому Prometheus
    просто не публикует соответствующие серии.

    Args:
        scenario: Имя сценария (``age_shift`` или ``target_shift``).
        reference_frame: Эталонные данные (нужны только для размеров).
        current_frame: Текущие данные сценария (нужны только для размеров).

    Returns:
        Словарь с флагами дрифта, установленными в ``None``, и
        ``"skipped": True``.
    """
    return {
        "scenario": scenario,
        "skipped": True,
        "dataset_drift": None,
        "share_of_drifted_columns": None,
        "drifted_columns": [],
        "per_column": {},
        "target_drift": None,
        "target_p_value": None,
        "prediction_drift": None,
        "prediction_p_value": None,
        "n_reference_rows": int(len(reference_frame)),
        "n_current_rows": int(len(current_frame)),
        "report_html": None,
        "report_json": None,
        "target_report_html": None,
        "target_report_json": None,
    }


def _build_payload(
    *,
    positive_label: str,
    reference_metrics: Mapping[str, Any],
    reference_fairness: Mapping[str, Any],
    scenario_blocks: Mapping[str, Mapping[str, Any]],
    generated_at: str | None = None,
) -> dict[str, Any]:
    """Собрать payload для ``metrics.json`` и ``pipeline_summary.json``.

    Итоговая структура повторяет контракт экспортёра::

        {
            "generated_at": "ISO-8601 UTC",
            "positive_label": "bad",
            "reference": {"metrics": ..., "fairness": ...},
            "scenarios": {
                "<name>": {"metrics": ..., "drift": ..., "fairness": ...},
            },
        }

    Результат сразу прогоняется через :func:`_json_safe`, поэтому его можно
    писать строгим JSON (``allow_nan=False``) без дополнительной обработки.

    Args:
        positive_label: Метка положительного класса (``bad``).
        reference_metrics: Метрики качества на reference-наборе.
        reference_fairness: Fairness-метрики на reference-наборе.
        scenario_blocks: Блоки сценариев; каждый обязан содержать ключи
            ``metrics``, ``drift`` и ``fairness``.
        generated_at: Необязательная метка времени; по умолчанию — текущее
            UTC-время.

    Returns:
        Payload, приведённый к строгому JSON-совместимому виду.

    Raises:
        KeyError: Если в блоке сценария отсутствует один из трёх ключей.
    """
    payload: dict[str, Any] = {
        "generated_at": generated_at or _utc_now_iso(),
        "positive_label": positive_label,
        "reference": {
            "metrics": reference_metrics,
            "fairness": reference_fairness,
        },
        "scenarios": {
            str(name): {
                "metrics": block["metrics"],
                "drift": block["drift"],
                "fairness": block["fairness"],
            }
            for name, block in scenario_blocks.items()
        },
    }
    return _json_safe(payload)


def _write_json(payload: Mapping[str, Any], path: Path) -> None:
    """Записать payload в файл строгим JSON (без ``NaN``/``inf``).

    Args:
        payload: JSON-совместимый словарь.
        path: Путь к файлу; родительский каталог создаётся автоматически.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")


def _format_float(value: Any, digits: int = 4) -> str:
    """Отформатировать число для консольной сводки.

    Args:
        value: Значение из payload (может быть ``None``/``NaN``).
        digits: Количество знаков после запятой.

    Returns:
        Число с фиксированной точностью либо ``"n/a"``.
    """
    if value is None:
        return "n/a"
    try:
        number = float(value)
    except (TypeError, ValueError):
        return str(value)
    if math.isnan(number) or math.isinf(number):
        return "n/a"
    return f"{number:.{digits}f}"


def _format_flag(value: Any) -> str:
    """Отформатировать булев флаг дрифта для консольной сводки.

    Args:
        value: ``True``/``False``/``None`` из payload.

    Returns:
        ``"true"``, ``"false"`` либо ``"n/a"``.
    """
    if value is None:
        return "n/a"
    return "true" if bool(value) else "false"


def _print_summary(
    payload: Mapping[str, Any],
    config: AppConfig,
    reports_skipped: bool,
) -> None:
    """Напечатать читаемую сводку по результатам пайплайна.

    Сводка строится по уже нормализованному payload, поэтому напечатанные
    числа совпадают с содержимым ``metrics.json``.

    Args:
        payload: Payload, возвращённый :func:`_build_payload`.
        config: Конфигурация с путями к артефактам.
        reports_skipped: Был ли использован флаг ``--skip-reports``.
    """
    reference = payload["reference"]
    reference_metrics = reference["metrics"]
    scenarios = payload["scenarios"]

    lines: list[str] = [
        "",
        "=" * 72,
        "Итоги пайплайна ДЗ 4",
        "=" * 72,
        (
            "Baseline (test): "
            f"F1 bad = {_format_float(reference_metrics.get('f1_bad'))}, "
            f"F1 macro = {_format_float(reference_metrics.get('f1_macro'))}, "
            f"ROC AUC = {_format_float(reference_metrics.get('roc_auc'))}"
        ),
    ]

    for name in (AGE_SCENARIO, TARGET_SCENARIO):
        block = scenarios[name]
        drift = block["drift"]
        metrics = block["metrics"]
        lines.append(
            f"{name}: "
            f"dataset_drift = {_format_flag(drift.get('dataset_drift'))}, "
            f"target_drift = {_format_flag(drift.get('target_drift'))}, "
            f"F1 bad = {_format_float(metrics.get('f1_bad'))}"
        )

    # Demographic parity difference: 0 — полное равенство групп.
    dp_parts = [
        "reference = "
        f"{_format_float(reference['fairness'].get('demographic_parity_difference'))}"
    ]
    for name in (AGE_SCENARIO, TARGET_SCENARIO):
        fairness = scenarios[name]["fairness"]
        dp_parts.append(
            f"{name} = "
            f"{_format_float(fairness.get('demographic_parity_difference'))}"
        )
    lines.append("Fairness DP difference: " + ", ".join(dp_parts))

    if reports_skipped:
        lines.append("Отчёты Evidently: пропущены (--skip-reports)")
    else:
        lines.append(f"Отчёты Evidently: {config.reports_dir}")
    lines.append(f"Модель: {config.model_dir / MODEL_FILENAME}")
    lines.append(f"CSV-наборы: {config.data_dir}")
    lines.append(f"Метрики: {config.artifacts_dir / METRICS_FILENAME}")
    lines.append("=" * 72)

    # print, а не logging: сводка — основной пользовательский вывод пайплайна.
    print("\n".join(lines))


def _run_pipeline(
    config_path: Path | None,
    iterations: int,
    skip_reports: bool,
) -> int:
    """Выполнить все шаги пайплайна.

    Args:
        config_path: Путь к YAML-конфигурации или ``None`` для ``config.yaml``
            в корне проекта.
        iterations: Количество итераций CatBoost.
        skip_reports: Пропустить построение отчётов Evidently.

    Returns:
        Код возврата: ``0`` при успешном завершении.

    Raises:
        Exception: Любая ошибка шага пробрасывается в :func:`main`, где
            логируется с traceback и превращается в код возврата ``1``.
    """
    # --- 1. Конфигурация и каталоги ---------------------------------------
    config = load_config(config_path)
    ensure_directories(config)
    LOGGER.info(
        "Конфигурация загружена: seed=%d, test_size=%.2f, каталоги готовы",
        config.seed,
        config.test_size,
    )

    # --- 2. Данные ---------------------------------------------------------
    X, y = load_credit_g()
    LOGGER.info(
        "credit-g загружен: %d строк, %d признаков",
        len(X),
        X.shape[1],
    )
    # Исходная таблица = признаки + целевая колонка (без sex и prediction).
    original = X.copy()
    original[config.target_column] = y.to_numpy()
    original_path = config.data_dir / "credit_g.csv"
    save_dataframe(original, original_path)
    LOGGER.info("Исходные данные сохранены: %s", original_path)

    # --- 3. Train/test -----------------------------------------------------
    X_train, X_test, y_train, y_test = split_dataset(
        X,
        y,
        config.test_size,
        config.seed,
    )
    LOGGER.info(
        "Разбиение: train=%d, test=%d (стратификация по target)",
        len(X_train),
        len(X_test),
    )

    # --- 4. Обучение модели ------------------------------------------------
    cat_features = get_categorical_features(X_train)
    LOGGER.info("Категориальные признаки (%d): %s", len(cat_features), cat_features)
    trained = train_model(
        X_train,
        y_train,
        X_test,
        y_test,
        cat_features,
        seed=config.seed,
        iterations=iterations,
    )
    model = trained.model
    model_path = config.model_dir / MODEL_FILENAME
    save_model(model, model_path)
    LOGGER.info(
        "Модель обучена (%d итераций) и сохранена: %s; baseline F1 bad=%.4f",
        iterations,
        model_path,
        trained.metrics["f1_bad"],
    )

    # --- 5. Reference и base current --------------------------------------
    reference_frame = build_frame(
        X_train,
        y_train,
        model,
        target_column=config.target_column,
        prediction_column=config.prediction_column,
    )
    base_frame = build_frame(
        X_test,
        y_test,
        model,
        target_column=config.target_column,
        prediction_column=config.prediction_column,
    )
    LOGGER.info(
        "Собраны reference (%d строк) и base current (%d строк)",
        len(reference_frame),
        len(base_frame),
    )

    # --- 6. Сценарий age_shift --------------------------------------------
    # Используем готовую функцию drift.shift_age: она проверяет наличие
    # колонки и положительность сдвига, а также не мутирует X_test.
    age_X = shift_age(X_test, config.age_shift_years)
    age_frame = build_frame(
        age_X,
        y_test,
        model,
        target_column=config.target_column,
        prediction_column=config.prediction_column,
    )
    LOGGER.info(
        "Сценарий %s: age увеличен на %d лет",
        AGE_SCENARIO,
        config.age_shift_years,
    )

    # --- 7. Сценарий target_shift -----------------------------------------
    target_frame = shift_target_distribution(
        base_frame,
        target_column=config.target_column,
        bad_ratio=config.target_bad_ratio,
        seed=config.seed,
    )
    # После ресэмплинга предсказания устарели: убираем target/prediction/sex,
    # пересчитываем модель на «чистых» признаках и возвращаем предсказания.
    target_X = target_frame.drop(
        columns=[
            config.target_column,
            config.prediction_column,
            "sex",
        ]
    )
    target_proba = predict_proba_bad(model, target_X)
    target_pred = predict_labels(model, target_X)
    target_frame[config.prediction_column] = target_pred
    target_y = target_frame[config.target_column]
    LOGGER.info(
        "Сценарий %s: доля bad=%.3f, предсказания пересчитаны",
        TARGET_SCENARIO,
        float((target_y == config.positive_label).mean()),
    )

    # --- 8. Метрики качества ----------------------------------------------
    base_proba = predict_proba_bad(model, X_test)
    base_pred = predict_labels(model, X_test)
    base_metrics = evaluate_predictions(y_test, base_pred, base_proba)

    age_proba = predict_proba_bad(model, age_X)
    age_pred = predict_labels(model, age_X)
    age_metrics = evaluate_predictions(y_test, age_pred, age_proba)

    target_metrics = evaluate_predictions(target_y, target_pred, target_proba)
    LOGGER.info(
        "Метрики посчитаны: baseline F1 bad=%.4f, age F1 bad=%.4f, "
        "target F1 bad=%.4f",
        base_metrics["f1_bad"],
        age_metrics["f1_bad"],
        target_metrics["f1_bad"],
    )

    # --- 9. Fairness -------------------------------------------------------
    base_fairness = compute_fairness(
        y_test,
        base_pred,
        base_frame["sex"],
        positive_label=config.positive_label,
        scenario="reference",
    )
    age_fairness = compute_fairness(
        y_test,
        age_pred,
        age_frame["sex"],
        positive_label=config.positive_label,
        scenario=AGE_SCENARIO,
    )
    target_fairness = compute_fairness(
        target_y,
        target_pred,
        target_frame["sex"],
        positive_label=config.positive_label,
        scenario=TARGET_SCENARIO,
    )
    LOGGER.info(
        "Fairness посчитан: DP difference reference=%s, age=%s, target=%s",
        base_fairness["demographic_parity_difference"],
        age_fairness["demographic_parity_difference"],
        target_fairness["demographic_parity_difference"],
    )

    # --- 10. Отчёты Evidently ---------------------------------------------
    if skip_reports:
        LOGGER.info("Отчёты Evidently пропущены (--skip-reports)")
        age_summary = _skipped_drift_summary(
            AGE_SCENARIO,
            reference_frame,
            age_frame,
        )
        target_summary = _skipped_drift_summary(
            TARGET_SCENARIO,
            reference_frame,
            target_frame,
        )
    else:
        # Evidently импортируется лениво: при --skip-reports тяжёлая
        # зависимость не загружается вовсе.
        from hw4.reports import run_drift_reports

        LOGGER.info("Строю отчёт Evidently для %s", AGE_SCENARIO)
        age_summary = run_drift_reports(
            reference_frame,
            age_frame,
            AGE_SCENARIO,
            config.reports_dir,
            target_column=config.target_column,
            prediction_column=config.prediction_column,
            positive_label=config.positive_label,
            drift_share=config.drift_share,
        )
        LOGGER.info("Строю отчёт Evidently для %s", TARGET_SCENARIO)
        target_summary = run_drift_reports(
            reference_frame,
            target_frame,
            TARGET_SCENARIO,
            config.reports_dir,
            target_column=config.target_column,
            prediction_column=config.prediction_column,
            positive_label=config.positive_label,
            drift_share=config.drift_share,
        )
        LOGGER.info(
            "Отчёты сохранены: %s",
            config.reports_dir,
        )

    # --- 11. CSV-наборы ----------------------------------------------------
    csv_frames = {
        "reference.csv": reference_frame,
        "current_base.csv": base_frame,
        "current_age_shift.csv": age_frame,
        "current_target_shift.csv": target_frame,
    }
    for filename, frame in csv_frames.items():
        save_dataframe(frame, config.data_dir / filename)
    LOGGER.info("CSV-наборы сохранены в %s", config.data_dir)

    # --- 12. Payload и JSON-артефакты -------------------------------------
    payload = _build_payload(
        positive_label=config.positive_label,
        reference_metrics=base_metrics,
        reference_fairness=base_fairness,
        scenario_blocks={
            AGE_SCENARIO: {
                "metrics": age_metrics,
                "drift": age_summary,
                "fairness": age_fairness,
            },
            TARGET_SCENARIO: {
                "metrics": target_metrics,
                "drift": target_summary,
                "fairness": target_fairness,
            },
        },
    )
    metrics_path = config.artifacts_dir / METRICS_FILENAME
    _write_json(payload, metrics_path)
    # Тот же payload сохраняем отдельным именем: так проще смотреть итоги
    # прогона, не заглядывая в metrics.json, который читает экспортёр.
    _write_json(payload, config.artifacts_dir / SUMMARY_FILENAME)
    LOGGER.info("Метрики записаны: %s", metrics_path)

    # --- 13. Читаемая сводка ----------------------------------------------
    _print_summary(payload, config, reports_skipped=skip_reports)
    return 0


def main(argv: list[str] | None = None) -> int:
    """Точка входа CLI пайплайна.

    Args:
        argv: Аргументы командной строки без имени программы. ``None`` —
        взять ``sys.argv[1:]``.

    Returns:
        Код возврата: ``0`` при успехе, ``1`` при ошибке шага и ``130`` при
        прерывании по Ctrl+C.
    """
    parser = argparse.ArgumentParser(
        prog="hw4-pipeline",
        description=(
            "Сквозной пайплайн ДЗ 4: CatBoost, сценарии дрифта, "
            "fairness и metrics.json."
        ),
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help=(
            "Путь к YAML-конфигурации (по умолчанию config.yaml в корне " "проекта)."
        ),
    )
    parser.add_argument(
        "--iterations",
        type=int,
        default=500,
        help="Количество итераций CatBoost (по умолчанию: %(default)s).",
    )
    parser.add_argument(
        "--skip-reports",
        action="store_true",
        help="Пропустить отчёты Evidently и записать drift-заглушки.",
    )
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    if args.iterations <= 0:
        LOGGER.error(
            "--iterations должен быть положительным, получено: %d",
            args.iterations,
        )
        return 1

    try:
        return _run_pipeline(
            config_path=args.config,
            iterations=args.iterations,
            skip_reports=args.skip_reports,
        )
    except KeyboardInterrupt:
        LOGGER.warning("Пайплайн прерван пользователем (Ctrl+C)")
        return 130
    except Exception:
        # logging.exception сохраняет полный traceback в логе, но не
        # выбрасывает его в виде необработанного исключения наружу.
        LOGGER.exception("Пайплайн завершился с ошибкой")
        return 1


if __name__ == "__main__":  # pragma: no cover - ручной запуск
    raise SystemExit(main())
