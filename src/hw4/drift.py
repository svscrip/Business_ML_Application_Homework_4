"""Утилиты имитации дрифта для сценариев ДЗ 4.

Модуль не содержит «магии» Evidently: это чистые функции над ``pandas``,
которые готовят текущие (current) данные для отчётов о дрифте.

Используются два осознанно простых сценария:

* ``shift_age`` — сдвиг числового признака (имитация изменения популяции
  заёмщиков со временем);
* ``shift_target_distribution`` — изменение доли плохих заёмщиков
  (имитация изменения экономической ситуации в портфеле).

Все функции возвращают новые объекты и никогда не модифицируют входные
``DataFrame`` — это важно, чтобы reference-данные оставались неизменными.
"""

from __future__ import annotations

import pandas as pd

#: Метка «плохого» класса в датасете credit-g.
BAD_LABEL: str = "bad"


def shift_age(
    df: pd.DataFrame,
    years: int = 5,
    age_column: str = "age",
) -> pd.DataFrame:
    """Сдвинуть числовой признак возраста на ``years`` лет.

    Каждая строка получает ``age + years``; порядок строк, индексы и
    остальные колонки сохраняются. Такой сдвиг меняет только распределение
    одного признака и почти наверняка обнаруживается тестом KS (сильный
    искусственный дрифт, удобный для демонстрации).

    Parameters:
        df: Исходный ``DataFrame``; не модифицируется.
        years: Величина сдвига в годах, строго больше нуля.
        age_column: Имя колонки с возрастом.

    Returns:
        Новый ``DataFrame`` (копия) со сдвинутым возрастом.

    Raises:
        ValueError: Если колонки ``age_column`` нет в ``df``
            или ``years <= 0``.
    """
    if age_column not in df.columns:
        raise ValueError(
            f"Колонка '{age_column}' отсутствует в DataFrame; "
            f"доступные колонки: {list(df.columns)}"
        )
    # Отрицательный или нулевой сдвиг не имеет смысла: результат совпадёт
    # с исходными данными (при 0) либо «омолодит» заёмщиков (при < 0).
    if years <= 0:
        raise ValueError(f"years должно быть положительным, получено: {years}")

    # deep=True копия: дальше мы меняем значения колонки в новом объекте.
    shifted = df.copy()
    shifted[age_column] = shifted[age_column] + years
    return shifted


def _resample_class(
    subset: pd.DataFrame,
    n_rows: int,
    seed: int,
) -> pd.DataFrame:
    """Случайно отобрать ``n_rows`` строк из ``subset`` с учётом нехватки.

    Если требуется больше строк, чем есть, выборка делается с возвращением
    (``replace=True``) — строки начнут дублироваться, что для имитации
    сдвига распределения класса приемлемо.

    Parameters:
        subset: Строки одного класса.
        n_rows: Сколько строк нужно получить.
        seed: Зерно генератора для воспроизводимости.

    Returns:
        ``DataFrame`` без переиндексации (индексы сбрасываются позже,
        после объединения и перемешивания).
    """
    if n_rows == 0:
        # Пустая выборка нужного класса: сохраняем схему столбцов.
        return subset.iloc[0:0]
    # Выборка с возвращением нужна только при дефиците строк.
    replace = n_rows > len(subset)
    return subset.sample(n=n_rows, replace=replace, random_state=seed)


def shift_target_distribution(
    df: pd.DataFrame,
    target_column: str = "class",
    bad_ratio: float = 0.5,
    seed: int = 42,
) -> pd.DataFrame:
    """Пересэмплировать строки под заданную долю «плохого» класса.

    Алгоритм:

    1. Считаем целевое количество плохих строк ``round(bad_ratio * len(df))``;
       остаток отдаём «хорошим», поэтому общее число строк не меняется.
    2. Для каждого класса берём случайную подвыборку нужного размера
       (с возвращением, если строк не хватает).
    3. Объединяем части и перемешиваем результат — иначе все плохие строки
       лежали бы в конце.

    .. warning::
        Часть строк может продублироваться (в том числе внутри одного
        класса). Это осознанное упрощение: задача — сдвинуть именно
        распределение target. Побочный эффект — немного меняется
        совместное распределение признаков (эмпирические распределения
        чуть «зашумляются» из-за дублей), а метрики качества на таких
        данных считаются с повторами. Для сценария дрифта этого достаточно,
        но полученный набор нельзя использовать как независимую выборку.

    Parameters:
        df: Исходный ``DataFrame``; не модифицируется.
        target_column: Имя целевой колонки со значениями ``"bad"``/``"good"``.
        bad_ratio: Желаемая доля класса ``"bad"``, строго внутри (0, 1).
        seed: Зерно генератора для воспроизводимости результата.

    Returns:
        Новый ``DataFrame`` с тем же числом строк, но другой долей target.

    Raises:
        ValueError: Если колонки нет, ``bad_ratio`` вне интервала (0, 1)
            либо в данных отсутствует один из классов.
    """
    if target_column not in df.columns:
        raise ValueError(
            f"Колонка '{target_column}' отсутствует в DataFrame; "
            f"доступные колонки: {list(df.columns)}"
        )
    # Строгие границы: 0 и 1 сделали бы один из классов пустым и сломали
    # последующее обучение/отчёты.
    if not 0.0 < bad_ratio < 1.0:
        raise ValueError(
            f"bad_ratio должен быть в интервале (0, 1), получено: {bad_ratio}"
        )

    mask_bad = df[target_column] == BAD_LABEL
    if not bool(mask_bad.any()):
        raise ValueError(f"В колонке '{target_column}' нет класса '{BAD_LABEL}'")

    bad_rows = df.loc[mask_bad]
    good_rows = df.loc[~mask_bad]

    total = len(df)
    n_bad = int(round(bad_ratio * total))
    n_good = total - n_bad

    # Если все строки оказались плохими, «хорошую» часть взять неоткуда.
    if n_good > 0 and good_rows.empty:
        raise ValueError(
            f"В колонке '{target_column}' нет строк, отличных от '{BAD_LABEL}', "
            "невозможно сформировать второй класс"
        )

    bad_part = _resample_class(bad_rows, n_bad, seed=seed)
    # Другой seed для второй части — чтобы выборки не были «синхронными».
    good_part = _resample_class(good_rows, n_good, seed=seed + 1)

    combined = pd.concat([bad_part, good_part], axis=0, ignore_index=True)
    # Перемешиваем: после concat все плохие строки шли бы подряд.
    shuffled = combined.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    return shuffled


def distribution_summary(
    df: pd.DataFrame,
    target_column: str = "class",
) -> dict[str, float | int]:
    """Краткая сводка по распределению целевого класса.

    Результат — «плоский» словарь (ключи — простые строки, значения —
    ``int``/``float``), который удобно писать в лог или отдавать в
    Prometheus как отдельные gauge-метрики.

    Ключи результата:

    * ``n_rows`` — число строк;
    * ``n_classes`` — число различных значений target (включая NaN);
    * ``count_<label>`` — абсолютное количество строк класса;
    * ``share_<label>`` — доля класса (0.0 при пустом ``df``).

    Parameters:
        df: Данные для анализа; не модифицируется.
        target_column: Имя целевой колонки.

    Returns:
        Словарь с размером выборки, счётчиками и долями классов.

    Raises:
        ValueError: Если колонки ``target_column`` нет в ``df``.
    """
    if target_column not in df.columns:
        raise ValueError(
            f"Колонка '{target_column}' отсутствует в DataFrame; "
            f"доступные колонки: {list(df.columns)}"
        )

    total = len(df)
    # dropna=False: пропуски — тоже «класс», который полезно видеть в сводке.
    counts = df[target_column].value_counts(dropna=False)

    summary: dict[str, float | int] = {
        "n_rows": int(total),
        "n_classes": int(len(counts)),
    }
    # Сортируем метки, чтобы порядок ключей был детерминированным.
    for label in sorted(counts.index, key=str):
        key = str(label)
        count = int(counts[label])
        summary[f"count_{key}"] = count
        summary[f"share_{key}"] = float(count / total) if total else 0.0
    return summary
