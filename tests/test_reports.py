"""Тесты запуска отчётов Evidently (``hw4.reports``).

Тесты используют только синтетические данные и локальный каталог
``tmp_path`` — сеть не нужна.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from hw4.reports import run_drift_reports


@pytest.fixture(autouse=True)
def _disable_evidently_telemetry(monkeypatch: pytest.MonkeyPatch) -> None:
    """Запретить Evidently отправлять телеметрию во время тестов.

    Evidently читает переменную окружения ``DO_NOT_TRACK`` в момент отправки
    события, поэтому установки её в фикстуре достаточно. Это гарантия, что
    тесты принципиально не делают сетевых запросов.

    Parameters:
        monkeypatch: Фикстура pytest для временного изменения окружения.
    """
    monkeypatch.setenv("DO_NOT_TRACK", "1")


#: Колонки-признаки синтетического датасета.
FEATURE_COLUMNS = ("age", "purpose", "sex")

#: Обязательные ключи сводки, которую возвращает ``run_drift_reports``.
SUMMARY_KEYS = {
    "scenario",
    "dataset_drift",
    "share_of_drifted_columns",
    "drifted_columns",
    "per_column",
    "target_drift",
    "target_p_value",
    "prediction_drift",
    "prediction_p_value",
    "n_reference_rows",
    "n_current_rows",
    "report_html",
    "report_json",
    "target_report_html",
    "target_report_json",
}


def _make_reference(n_rows: int = 400) -> pd.DataFrame:
    """Собрать синтетический reference-набор, похожий на credit-g.

    Parameters:
        n_rows: Число строк.

    Returns:
        ``DataFrame`` с колонками ``age``, ``purpose``, ``sex``, ``class``,
        ``prediction``. Доля ``bad`` около 25%, предсказание коррелирует
        с целевой переменной, но содержит ошибки.
    """
    rng = np.random.default_rng(2024)
    age = np.clip(rng.normal(loc=38.0, scale=10.0, size=n_rows), 18.0, 80.0).round(1)
    purpose = rng.choice(
        ["car", "radio/tv", "education", "furniture"],
        size=n_rows,
        p=[0.4, 0.3, 0.2, 0.1],
    )
    sex = rng.choice(["male", "female"], size=n_rows, p=[0.7, 0.3])
    target = np.where(rng.random(n_rows) < 0.25, "bad", "good")
    noise = rng.random(n_rows)
    # Плохих заёмщиков модель ловит в 70% случаев, хороших ошибочно
    # называет плохими в 10% случаев.
    prediction = np.where(
        ((target == "bad") & (noise < 0.7)) | ((target == "good") & (noise > 0.9)),
        "bad",
        "good",
    )
    return pd.DataFrame(
        {
            "age": age,
            "purpose": purpose,
            "sex": sex,
            "class": target,
            "prediction": prediction,
        }
    )


def _resample_target(
    frame: pd.DataFrame,
    bad_ratio: float = 0.5,
    seed: int = 2024,
) -> pd.DataFrame:
    """Пересэмплировать строки под долю ``bad`` = ``bad_ratio``.

    В отличие от ``hw4.drift.shift_target_distribution``, реализация
    продублирована локально: тест отчётов не должен зависеть от корректности
    другого модуля.

    Parameters:
        frame: Исходные данные.
        bad_ratio: Желаемая доля класса ``"bad"``.
        seed: Зерно генератора.

    Returns:
        Новый ``DataFrame`` с тем же числом строк.
    """
    n_rows = len(frame)
    n_bad = int(round(bad_ratio * n_rows))
    bad_rows = frame[frame["class"] == "bad"]
    good_rows = frame[frame["class"] == "good"]
    parts = [
        bad_rows.sample(n=n_bad, replace=n_bad > len(bad_rows), random_state=seed),
        good_rows.sample(
            n=n_rows - n_bad,
            replace=(n_rows - n_bad) > len(good_rows),
            random_state=seed + 1,
        ),
    ]
    combined = pd.concat(parts, ignore_index=True)
    return combined.sample(frac=1.0, random_state=seed + 2).reset_index(drop=True)


@pytest.fixture(scope="module")
def reports(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    """Один раз прогнать оба сценария дрифта и раздать результаты тестам.

    Evidently считает отчёты не мгновенно, поэтому результаты кешируются
    на уровне модуля.

    Parameters:
        tmp_path_factory: Встроенная фикстура pytest для временных каталогов.

    Returns:
        Словарь с reference-данными, каталогом артефактов и сводками
        по сценариям ``age`` и ``target``.
    """
    output_dir = tmp_path_factory.mktemp("evidently_reports")
    reference = _make_reference()

    # Сценарий 1: сильный сдвиг возраста (+10 лет), target и prediction
    # остаются прежними — дрифта target быть не должно.
    current_age = reference.copy()
    current_age["age"] = current_age["age"] + 10

    # Сценарий 2: меняется только баланс классов (25% -> 50% bad).
    current_target = _resample_target(reference, bad_ratio=0.5)

    age_summary = run_drift_reports(
        reference_df=reference,
        current_df=current_age,
        scenario="age_shift",
        output_dir=output_dir,
        drift_share=0.05,
    )
    target_summary = run_drift_reports(
        reference_df=reference,
        current_df=current_target,
        scenario="target_shift",
        output_dir=output_dir,
        drift_share=0.05,
    )

    return {
        "output_dir": output_dir,
        "reference": reference,
        "current_age": current_age,
        "current_target": current_target,
        "age": age_summary,
        "target": target_summary,
    }


@pytest.mark.parametrize("scenario", ["age_shift", "target_shift"])
def test_report_files_are_created(reports: dict[str, Any], scenario: str) -> None:
    """Все артефакты (HTML/JSON/summary) сохранены и непустые."""
    output_dir: Path = reports["output_dir"]

    expected = [
        output_dir / f"evidently_{scenario}.html",
        output_dir / f"evidently_{scenario}.json",
        output_dir / f"evidently_{scenario}_target.html",
        output_dir / f"evidently_{scenario}_target.json",
        output_dir / f"evidently_{scenario}_summary.json",
    ]
    for path in expected:
        assert path.exists(), f"Не создан файл отчёта: {path}"
        assert path.stat().st_size > 0, f"Пустой файл отчёта: {path}"


def test_html_report_contains_html(reports: dict[str, Any]) -> None:
    """HTML-файл действительно содержит HTML-разметку."""
    html_path = Path(reports["age"]["report_html"])

    content = html_path.read_text(encoding="utf-8", errors="ignore").lower()

    assert "<html" in content
    assert len(content) > 1000


@pytest.mark.parametrize("scenario", ["age", "target"])
def test_summary_has_required_keys(reports: dict[str, Any], scenario: str) -> None:
    """В сводке присутствуют все обязательные ключи."""
    summary = reports[scenario]

    missing = SUMMARY_KEYS - set(summary)
    assert not missing, f"В сводке нет ключей: {sorted(missing)}"
    assert summary["scenario"] == f"{scenario}_shift"
    assert isinstance(summary["dataset_drift"], bool)
    assert isinstance(summary["drifted_columns"], list)
    assert isinstance(summary["per_column"], dict)


def test_age_scenario_detects_age_drift(reports: dict[str, Any]) -> None:
    """Сдвиг возраста на 10 лет обнаруживается, признак попадает в дрейфующие."""
    summary = reports["age"]

    assert "age" in summary["drifted_columns"]
    per_column = summary["per_column"]
    assert per_column["age"]["p_value"] is not None
    assert per_column["age"]["p_value"] < 0.05
    assert per_column["age"]["drift_detected"] is True
    assert isinstance(per_column["age"]["method"], str)
    # Признаки, которые не менялись, дрейфовать не должны.
    assert per_column["sex"]["drift_detected"] is False
    assert per_column["purpose"]["drift_detected"] is False
    assert summary["dataset_drift"] is True


def test_age_scenario_has_no_target_drift(reports: dict[str, Any]) -> None:
    """Target и prediction не менялись — дрифта target быть не должно."""
    summary = reports["age"]

    assert summary["target_drift"] is False
    assert summary["prediction_drift"] is False
    assert summary["target_p_value"] is not None
    assert summary["target_p_value"] > 0.05
    # Колонки target/prediction не попадают в per_column признаков.
    assert "class" not in summary["per_column"]
    assert "prediction" not in summary["per_column"]


def test_target_scenario_detects_target_drift(reports: dict[str, Any]) -> None:
    """Изменение доли bad с 25% до 50% даёт дрифт target."""
    summary = reports["target"]

    assert summary["target_drift"] is True
    assert summary["target_p_value"] is not None
    assert summary["target_p_value"] < 0.05


def test_row_counts_and_share_are_consistent(reports: dict[str, Any]) -> None:
    """Размеры выборок и доля дрейфующих колонок согласованы со списком."""
    reference = reports["reference"]

    for scenario, current_key in (("age", "current_age"), ("target", "current_target")):
        summary = reports[scenario]
        assert summary["n_reference_rows"] == len(reference)
        assert summary["n_current_rows"] == len(reports[current_key])

        drifted = summary["drifted_columns"]
        expected_share = len(drifted) / len(FEATURE_COLUMNS)
        assert summary["share_of_drifted_columns"] == pytest.approx(expected_share)
        # Флаг dataset_drift должен соответствовать правилу drift_share=0.05.
        assert summary["dataset_drift"] is (expected_share + 1e-9 >= 0.05)
        # Список дрейфующих колонок отсортирован и не содержит дублей.
        assert drifted == sorted(set(drifted))


def test_saved_summary_matches_returned(reports: dict[str, Any]) -> None:
    """Файл ``*_summary.json`` содержит ту же сводку, что вернула функция."""
    summary = reports["target"]
    summary_path = (
        Path(reports["output_dir"]) / f"evidently_{summary['scenario']}_summary.json"
    )

    saved = json.loads(summary_path.read_text(encoding="utf-8"))

    assert saved["scenario"] == summary["scenario"]
    assert saved["target_drift"] == summary["target_drift"]
    assert saved["drifted_columns"] == summary["drifted_columns"]
    assert set(saved) == set(summary)


def test_missing_column_raises(tmp_path: Path) -> None:
    """Без колонки предсказаний отчёт не строится — ``ValueError``."""
    reference = _make_reference(50).drop(columns=["prediction"])

    with pytest.raises(ValueError, match="prediction"):
        run_drift_reports(
            reference_df=reference,
            current_df=reference.copy(),
            scenario="broken",
            output_dir=tmp_path,
        )


def test_empty_scenario_raises(tmp_path: Path) -> None:
    """Пустое имя сценария запрещено."""
    reference = _make_reference(50)

    with pytest.raises(ValueError, match="scenario"):
        run_drift_reports(
            reference_df=reference,
            current_df=reference.copy(),
            scenario="   ",
            output_dir=tmp_path,
        )
