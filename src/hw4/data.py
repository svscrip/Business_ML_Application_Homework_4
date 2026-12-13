"""Загрузка и подготовка данных credit-g.

Модуль инкапсулирует работу с датасетом OpenML ``credit-g``: загрузку,
приведение категориальных признаков к строкам, восстановление пола клиента
из ``personal_status``, разбиение на train/test и сохранение таблиц в CSV.
"""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd
from pandas.api.types import is_object_dtype
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split

# Регулярные выражения выделяют именно слова male/female. Обычная проверка
# подстроки здесь опасна: "female" содержит "male" как суффикс.
_FEMALE_PATTERN = re.compile(r"\bfemale\b")
_MALE_PATTERN = re.compile(r"\bmale\b")

# Коды personal_status из German Credit: A92 — женщина, остальные — мужчина.
_FEMALE_CODES = frozenset({"a92"})
_MALE_CODES = frozenset({"a91", "a93", "a94"})


def load_credit_g() -> tuple[pd.DataFrame, pd.Series]:
    """Загрузить датасет credit-g и разделить его на признаки и цель.

    Целевая колонка ``class`` извлекается в отдельный Series, а все
    категориальные колонки (object/category) приводятся к строкам. Колонка
    ``sex`` намеренно не добавляется: она восстанавливается отдельно через
    :func:`add_sex_column` и не должна попадать в обучающие признаки.

    Returns:
        Кортеж ``(X, y)``, где ``X`` — DataFrame признаков, а ``y`` — Series
        с именем ``"class"`` и строковыми метками.

    Raises:
        ValueError: Если в полученном датафрейме отсутствует колонка ``class``.
    """
    dataset = fetch_openml(
        name="credit-g",
        version=1,
        as_frame=True,
        parser="auto",
    )
    # Копия нужна, чтобы pop не изменял объект, возвращённый fetch_openml.
    frame = dataset.frame.copy()
    if "class" not in frame.columns:
        raise ValueError("В датасете credit-g отсутствует колонка 'class'")

    y = frame.pop("class").astype(str)
    # pop сохраняет имя исходной колонки, но задаём его явно для надёжности.
    y.name = "class"
    X = frame.copy()

    # CatBoost умеет работать с категориями только строкового типа, поэтому
    # любые object/category колонки приводим к str.
    for column in X.columns:
        if is_object_dtype(X[column].dtype) or isinstance(
            X[column].dtype, pd.CategoricalDtype
        ):
            X[column] = X[column].astype(str)

    return X, y


def _status_to_sex(value: object) -> str:
    """Определить пол по одному значению ``personal_status``.

    Поддерживаются коды A91/A92/A93/A94 (регистр не важен) и текстовые
    значения вида ``"male single"``, ``"female div/dep/mar"`` и т. п.
    Регистр и повторяющиеся пробелы нормализуются.

    Args:
        value: Значение из колонки ``personal_status``.

    Returns:
        ``"female"``, ``"male"`` или ``"unknown"`` для нераспознанных значений.
    """
    # Нестроковые значения (например, NaN) не могут быть распознаны.
    if not isinstance(value, str):
        return "unknown"

    normalized = " ".join(value.strip().lower().split())
    if normalized in _FEMALE_CODES or _FEMALE_PATTERN.search(normalized):
        return "female"
    if normalized in _MALE_CODES or _MALE_PATTERN.search(normalized):
        return "male"
    return "unknown"


def derive_sex(personal_status: pd.Series) -> pd.Series:
    """Восстановить пол клиента по колонке ``personal_status``.

    Args:
        personal_status: Series со статусами A91–A94 или текстовыми
            описаниями семейного положения.

    Returns:
        Series с именем ``"sex"`` и тем же индексом, что у входа. Значения —
        ``"female"``, ``"male"`` или ``"unknown"``.
    """
    sex = personal_status.map(_status_to_sex)
    sex.name = "sex"
    return sex


def add_sex_column(df: pd.DataFrame) -> pd.DataFrame:
    """Вернуть копию DataFrame с добавленной колонкой ``sex``.

    Исходный DataFrame не изменяется.

    Args:
        df: Таблица, содержащая колонку ``personal_status``.

    Returns:
        Новая таблица с дополнительной колонкой ``sex``.

    Raises:
        ValueError: Если колонка ``personal_status`` отсутствует.
    """
    if "personal_status" not in df.columns:
        raise ValueError("Для вычисления пола требуется колонка 'personal_status'")

    result = df.copy()
    result["sex"] = derive_sex(result["personal_status"])
    return result


def split_dataset(
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float = 0.3,
    seed: int = 42,
    stratify: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Разбить данные на обучающую и тестовую выборки.

    Args:
        X: Матрица признаков.
        y: Целевая переменная.
        test_size: Доля тестовой выборки.
        seed: Random seed для воспроизводимости.
        stratify: Сохранять ли пропорции классов (стратификация по ``y``).

    Returns:
        Кортеж ``(X_train, X_test, y_train, y_test)``.
    """
    return train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=seed,
        stratify=y if stratify else None,
    )


def get_categorical_features(
    X: pd.DataFrame, exclude: list[str] | None = None
) -> list[str]:
    """Найти категориальные колонки в порядке их следования в DataFrame.

    Args:
        X: Таблица признаков.
        exclude: Необязательный список колонок, которые нужно исключить.

    Returns:
        Список имён колонок с dtype object или category (кроме исключённых).
    """
    excluded = set(exclude) if exclude else set()
    return [
        column
        for column in X.columns
        if column not in excluded
        and (
            is_object_dtype(X[column].dtype)
            or isinstance(X[column].dtype, pd.CategoricalDtype)
        )
    ]


def save_dataframe(df: pd.DataFrame, path: Path) -> None:
    """Сохранить DataFrame в CSV без индекса.

    Родительский каталог создаётся автоматически.

    Args:
        df: Сохраняемая таблица.
        path: Путь к CSV-файлу.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)


def load_dataframe(path: Path) -> pd.DataFrame:
    """Прочитать DataFrame из CSV-файла.

    Args:
        path: Путь к CSV-файлу.

    Returns:
        Прочитанная таблица.
    """
    return pd.read_csv(Path(path))
