"""Обучение, предсказание и оценка модели CatBoost.

Модуль содержит обёртку над :class:`catboost.CatBoostClassifier` для задачи
бинарной классификации кредитного риска (``good``/``bad``), функции
предсказания, расчёта метрик и сохранения/загрузки модели.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

# Метки классов и служебные константы.
POSITIVE_LABEL = "bad"
NEGATIVE_LABEL = "good"
NAN_CATEGORY = "missing"
DECISION_THRESHOLD = 0.5


@dataclass
class TrainedModel:
    """Результат обучения модели вместе с метаданными.

    Attributes:
        model: Обученный классификатор CatBoost.
        cat_features: Имена категориальных признаков в порядке передачи в
            модель (полезно для последующей подготовки данных).
        metrics: Метрики качества на тестовой выборке.
    """

    model: CatBoostClassifier
    cat_features: list[str]
    metrics: dict[str, float]


def _prepare_categorical_features(
    X: pd.DataFrame, cat_features: list[str]
) -> pd.DataFrame:
    """Подготовить категориальные колонки к передаче в CatBoost.

    В копии таблицы пропуски в категориальных колонках заменяются строкой
    ``"missing"``, а сами значения приводятся к строковому типу. Исходный
    DataFrame не изменяется.

    Args:
        X: Исходная таблица признаков.
        cat_features: Имена категориальных колонок.

    Returns:
        Новая таблица с подготовленными категориальными колонками.

    Raises:
        ValueError: Если какая-либо колонка из ``cat_features`` отсутствует.
    """
    prepared = X.copy()
    for column in cat_features:
        if column not in prepared.columns:
            raise ValueError(f"Категориальная колонка {column!r} отсутствует в X")
        # astype(object) позволяет безопасно заполнить пропуски и для
        # category-dtype, и для обычных object-колонок.
        series = prepared[column].astype(object).fillna(NAN_CATEGORY)
        prepared[column] = series.astype(str)
    return prepared


def _labels_from_probabilities(probabilities: np.ndarray) -> np.ndarray:
    """Преобразовать вероятность класса ``bad`` в строковые метки.

    Args:
        probabilities: Одномерный массив вероятностей класса ``bad``.

    Returns:
        Массив object со значениями ``"bad"`` или ``"good"``.
    """
    return np.where(
        probabilities >= DECISION_THRESHOLD, POSITIVE_LABEL, NEGATIVE_LABEL
    ).astype(object)


def train_model(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    cat_features: list[str],
    seed: int = 42,
    iterations: int = 500,
) -> TrainedModel:
    """Обучить CatBoost и посчитать метрики на тестовой выборке.

    Категориальные признаки передаются в CatBoost как индексы колонок, чтобы
    не зависеть от имён, а их имена сохраняются в :class:`TrainedModel`.
    Целевая переменная кодируется бинарно: ``"bad"`` -> 1, остальное -> 0.

    Args:
        X_train: Обучающие признаки.
        y_train: Обучающие метки (``"good"``/``"bad"``).
        X_test: Тестовые признаки с тем же набором и порядком колонок.
        y_test: Тестовые метки.
        cat_features: Имена категориальных колонок.
        seed: Random seed CatBoost.
        iterations: Количество итераций бустинга.

    Returns:
        :class:`TrainedModel` с обученной моделью, именами категориальных
        признаков и метриками на тесте.
    """
    # Работаем на копиях, чтобы не менять данные вызывающего кода.
    train_frame = _prepare_categorical_features(X_train, cat_features)
    test_frame = _prepare_categorical_features(X_test, cat_features)

    y_bin = (y_train.astype(str) == POSITIVE_LABEL).astype(int)

    # Индексы колонок надёжнее имён: CatBoost не привязывается к схеме имён.
    cat_indices = [train_frame.columns.get_loc(column) for column in cat_features]

    model = CatBoostClassifier(
        iterations=iterations,
        learning_rate=0.05,
        depth=6,
        loss_function="Logloss",
        random_seed=seed,
        verbose=False,
        allow_writing_files=False,
        thread_count=-1,
    )
    model.fit(train_frame, y_bin, cat_features=cat_indices)

    # Предсказания считаем один раз: метки выводятся из тех же вероятностей.
    probabilities = predict_proba_bad(model, test_frame)
    pred_labels = _labels_from_probabilities(probabilities)
    metrics = evaluate_predictions(y_test, pred_labels, probabilities)

    return TrainedModel(
        model=model,
        cat_features=list(cat_features),
        metrics=metrics,
    )


def predict_proba_bad(model: CatBoostClassifier, X: pd.DataFrame) -> np.ndarray:
    """Вернуть вероятность класса ``bad`` для каждого объекта.

    Args:
        model: Обученная модель CatBoost.
        X: Признаки с тем же набором и порядком колонок, что при обучении.

    Returns:
        Одномерный массив вероятностей класса ``bad``.
    """
    probabilities = np.asarray(model.predict_proba(X), dtype=float)
    return probabilities[:, 1].flatten()


def predict_labels(model: CatBoostClassifier, X: pd.DataFrame) -> np.ndarray:
    """Предсказать строковые метки классов.

    Объект относится к ``"bad"``, если вероятность плохого класса не меньше
    0.5, иначе к ``"good"``.

    Args:
        model: Обученная модель CatBoost.
        X: Признаки с тем же набором и порядком колонок, что при обучении.

    Returns:
        Одномерный массив object со значениями ``"bad"``/``"good"``.
    """
    return _labels_from_probabilities(predict_proba_bad(model, X))


def evaluate_predictions(
    y_true: pd.Series | np.ndarray,
    y_pred: pd.Series | np.ndarray,
    y_proba: np.ndarray | None = None,
) -> dict[str, float]:
    """Рассчитать метрики бинарной классификации.

    Все метрики считаются для положительного класса ``"bad"``. Если
    ``y_proba`` не передан, ``roc_auc`` равен ``NaN``. При отсутствии
    предсказаний положительного класса precision/recall/F1 равны 0
    (``zero_division=0``).

    Args:
        y_true: Истинные метки.
        y_pred: Предсказанные метки.
        y_proba: Необязательный массив вероятностей класса ``bad``.

    Returns:
        Словарь с ключами ``f1_bad``, ``f1_macro``, ``precision_bad``,
        ``recall_bad``, ``roc_auc``, ``accuracy``, ``n_samples``,
        ``positive_rate``.

    Raises:
        ValueError: Если длины входных массивов не совпадают.
    """
    true_labels = np.asarray(y_true)
    pred_labels = np.asarray(y_pred)
    if len(true_labels) != len(pred_labels):
        raise ValueError(
            "Длины y_true и y_pred должны совпадать: "
            f"{len(true_labels)} != {len(pred_labels)}"
        )

    # Бинарное представление удобно для zero_division и ROC AUC.
    true_bin = (true_labels.astype(str) == POSITIVE_LABEL).astype(int)
    pred_bin = (pred_labels.astype(str) == POSITIVE_LABEL).astype(int)

    roc_auc = float("nan")
    if y_proba is not None:
        scores = np.asarray(y_proba, dtype=float).flatten()
        if len(scores) != len(true_labels):
            raise ValueError(
                "Длина y_proba должна совпадать с y_true: "
                f"{len(scores)} != {len(true_labels)}"
            )
        # ROC AUC не определён, если в батче присутствует только один класс;
        # для мониторинга дрейфа это допустимая ситуация, возвращаем NaN.
        if len(np.unique(true_bin)) > 1:
            roc_auc = float(roc_auc_score(true_bin, scores))

    return {
        "f1_bad": float(f1_score(true_bin, pred_bin, pos_label=1, zero_division=0)),
        "f1_macro": float(
            f1_score(true_bin, pred_bin, average="macro", zero_division=0)
        ),
        "precision_bad": float(
            precision_score(true_bin, pred_bin, pos_label=1, zero_division=0)
        ),
        "recall_bad": float(
            recall_score(true_bin, pred_bin, pos_label=1, zero_division=0)
        ),
        "roc_auc": roc_auc,
        "accuracy": float(accuracy_score(true_bin, pred_bin)),
        "n_samples": float(len(true_labels)),
        "positive_rate": float(pred_bin.mean()) if len(pred_bin) else 0.0,
    }


def save_model(model: CatBoostClassifier, path: Path) -> None:
    """Сохранить модель CatBoost в файл.

    Родительский каталог создаётся автоматически.

    Args:
        model: Обученная модель.
        path: Путь к файлу модели (формат CBM).
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    model.save_model(str(path))


def load_model(path: Path) -> CatBoostClassifier:
    """Загрузить модель CatBoost из файла.

    Args:
        path: Путь к файлу модели (формат CBM).

    Returns:
        Загруженная модель CatBoost.
    """
    model = CatBoostClassifier()
    model.load_model(str(Path(path)))
    return model
