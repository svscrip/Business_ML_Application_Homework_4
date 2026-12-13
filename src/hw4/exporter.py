"""Prometheus-экспортёр метрик качества, дрифта и fairness модели credit-g.

Модуль читает JSON-файл, сформированный пайплайном (по умолчанию
``artifacts/metrics.json``), и публикует его содержимое в формате Prometheus.
Файл перечитывается на каждый scrape, поэтому перезапуск экспортёра после
очередного запуска пайплайна не требуется.

Запуск::

    python -m hw4.exporter --metrics-file artifacts/metrics.json --port 8000
    python -m hw4.exporter --host 0.0.0.0 --port 8000  # внутри контейнера
    python -m hw4.exporter --once  # один раз напечатать метрики в stdout
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import sys
import time
from pathlib import Path
from typing import Any, Callable, Iterator

from prometheus_client import CollectorRegistry, generate_latest, start_http_server
from prometheus_client.core import GaugeMetricFamily, Metric
from prometheus_client.registry import Collector

LOGGER = logging.getLogger("hw4.exporter")

# Пути и параметры по умолчанию вынесены в константы, чтобы их было удобно
# переиспользовать в тестах и в CLI.
DEFAULT_METRICS_FILE = Path("artifacts/metrics.json")
DEFAULT_PORT = 8000
# По умолчанию слушаем только loopback: локальные метрики не должны быть
# доступны из LAN. В Docker передаётся --host 0.0.0.0, иначе порт контейнера
# не будет доступен другим сервисам compose и проброшенному наружу порту.
DEFAULT_HOST = "127.0.0.1"

# Имя «сценария», под которым публикуются метрики референсного набора.
REFERENCE_SCENARIO = "reference"

# Минимальный интервал между одинаковыми предупреждениями (в секундах), чтобы
# при отсутствующем или битом файле не засорять лог на каждом scrape.
DEFAULT_WARN_INTERVAL = 60.0

# Соответствие полей ``metrics`` в metrics.json и семейств метрик Prometheus.
# Формат: поле JSON -> (имя метрики, help-строка).
QUALITY_METRICS: dict[str, tuple[str, str]] = {
    "f1_bad": (
        "credit_model_f1_bad",
        "F1 по положительному классу (bad) на сценарии.",
    ),
    "f1_macro": (
        "credit_model_f1_macro",
        "Macro-усреднённый F1 на сценарии.",
    ),
    "precision_bad": (
        "credit_model_precision_bad",
        "Precision по положительному классу (bad) на сценарии.",
    ),
    "recall_bad": (
        "credit_model_recall_bad",
        "Recall по положительному классу (bad) на сценарии.",
    ),
    "roc_auc": (
        "credit_model_roc_auc",
        "ROC AUC на сценарии.",
    ),
    "accuracy": (
        "credit_model_accuracy",
        "Accuracy на сценарии.",
    ),
}

# Метрики fairness: поле JSON -> (имя метрики, help-строка).
FAIRNESS_METRICS: dict[str, tuple[str, str]] = {
    "demographic_parity_difference": (
        "credit_fairness_demographic_parity_difference",
        "Разница demographic parity между чувствительными группами.",
    ),
    "demographic_parity_ratio": (
        "credit_fairness_demographic_parity_ratio",
        "Отношение demographic parity между чувствительными группами.",
    ),
    "equalized_odds_difference": (
        "credit_fairness_equalized_odds_difference",
        "Разница equalized odds между чувствительными группами.",
    ),
}

# Булевы флаги дрифта: поле JSON -> (имя метрики, help-строка).
DRIFT_FLAGS: dict[str, tuple[str, str]] = {
    "dataset_drift": (
        "credit_dataset_drift",
        "Обнаружен ли дрифт датасета (1 — да, 0 — нет).",
    ),
    "target_drift": (
        "credit_target_drift",
        "Обнаружен ли дрифт целевой переменной (1 — да, 0 — нет).",
    ),
    "prediction_drift": (
        "credit_prediction_drift",
        "Обнаружен ли дрифт предсказаний (1 — да, 0 — нет).",
    ),
}

# Имя семейства для референсного F1 без лейблов: удобно сравнивать
# ``credit_model_f1_bad{scenario!="reference"}`` с базовым значением напрямую.
REFERENCE_F1_METRIC = "credit_model_f1_bad_reference"

# Фабрика семейств метрик: (имя, help, имена лейблов) -> семейство.
FamilyFactory = Callable[[str, str, tuple[str, ...]], GaugeMetricFamily]


def _as_float(value: Any) -> float | None:
    """Привести значение из JSON к ``float``.

    Args:
        value: Произвольное значение из JSON (число, bool, None, строка).

    Returns:
        Число с плавающей точкой либо ``None``, если значение отсутствует,
        имеет неподдерживаемый тип или является NaN. NaN нельзя публиковать
        в Prometheus, поэтому такие значения трактуются как «метрики нет».
    """
    # None означает, что метрика не была посчитана (например, класс отсутствует
    # в выборке), поэтому просто пропускаем её.
    if value is None:
        return None
    # bool в JSON встречается в fairness/drift-блоках; для числовых метрик это
    # редкий случай, но приведение к 0.0/1.0 безопасно и предсказуемо.
    if isinstance(value, bool):
        return 1.0 if value else 0.0
    if isinstance(value, (int, float)):
        result = float(value)
        if math.isnan(result):
            return None
        return result
    # Строки и объекты в числовых метриках не ожидаются: молча пропускаем,
    # чтобы не ломать весь scrape из-за одной некорректной записи.
    return None


def _as_flag(value: Any) -> float | None:
    """Привести булев/числовой флаг дрифта к ``1.0``/``0.0``.

    Args:
        value: Значение флага из JSON (bool, число или None).

    Returns:
        ``1.0`` для истины, ``0.0`` для лжи, ``None``, если значение
        отсутствует или не является числом/булевым.
    """
    if value is None:
        return None
    if isinstance(value, bool):
        return 1.0 if value else 0.0
    if isinstance(value, (int, float)):
        if math.isnan(float(value)):
            return None
        return 1.0 if value else 0.0
    return None


class MetricsFileCollector(Collector):
    """Коллектор Prometheus, читающий метрики из JSON-файла на каждом scrape.

    Файл намеренно не кэшируется: пайплайн перезаписывает ``metrics.json``
    после каждого запуска, и следующий scrape должен отдавать уже новые данные.
    Ошибки чтения/парсинга не роняют коллектор, а приводят к пустому набору
    метрик и записи предупреждения в лог (с троттлингом).
    """

    def __init__(
        self,
        metrics_file: Path,
        warn_interval: float = DEFAULT_WARN_INTERVAL,
    ) -> None:
        """Инициализировать коллектор.

        Args:
            metrics_file: Путь к JSON-файлу с метриками пайплайна.
            warn_interval: Минимальный интервал между повторяющимися
                предупреждениями в секундах.
        """
        self.metrics_file = Path(metrics_file)
        self.warn_interval = max(warn_interval, 0.0)
        # Время (monotonic) последнего предупреждения по каждому ключу.
        self._last_warnings: dict[str, float] = {}

    def collect(self) -> Iterator[Metric]:
        """Сформировать семейства метрик из актуального содержимого файла.

        Yields:
            Семейства ``GaugeMetricFamily`` в порядке: reference, затем
            сценарии в порядке их следования в JSON.
        """
        payload = self._read_payload()
        if payload is None:
            # Файла нет или он битый: отдаём пустой набор, экспортёр продолжает
            # работать, а Prometheus увидит отсутствие серий.
            return
        yield from self._build_families(payload)

    def _warn(self, key: str, message: str, *args: Any) -> None:
        """Залогировать предупреждение не чаще ``warn_interval`` секунд.

        Args:
            key: Уникальный ключ группы предупреждений (например, ``missing``).
            message: Формат сообщения для ``logging``.
            *args: Аргументы форматирования.
        """
        now = time.monotonic()
        last = self._last_warnings.get(key, 0.0)
        # При warn_interval=0 предупреждаем каждый раз — удобно в отладке.
        if now - last >= self.warn_interval:
            self._last_warnings[key] = now
            LOGGER.warning(message, *args)

    def _read_payload(self) -> dict[str, Any] | None:
        """Прочитать и распарсить JSON-файл с метриками.

        Returns:
            Словарь с данными пайплайна либо ``None``, если файл отсутствует,
            недоступен, содержит битый JSON или верхнеуровневый не-объект.
        """
        try:
            raw = self.metrics_file.read_text(encoding="utf-8")
        except FileNotFoundError:
            self._warn(
                "missing_file",
                "Файл метрик не найден: %s (экспортёр отдаёт пустой набор)",
                self.metrics_file,
            )
            return None
        except (OSError, UnicodeDecodeError) as exc:
            self._warn(
                "read_error",
                "Не удалось прочитать файл метрик %s: %s",
                self.metrics_file,
                exc,
            )
            return None

        try:
            payload = json.loads(raw)
        except json.JSONDecodeError as exc:
            self._warn(
                "json_error",
                "Некорректный JSON в файле метрик %s: %s",
                self.metrics_file,
                exc,
            )
            return None

        if not isinstance(payload, dict):
            self._warn(
                "non_object",
                "Ожидался JSON-объект в %s, получено %s",
                self.metrics_file,
                type(payload).__name__,
            )
            return None
        return payload

    def _build_families(self, payload: dict[str, Any]) -> Iterator[Metric]:
        """Построить все семейства метрик из разобранного JSON.

        Args:
            payload: Верхнеуровневый объект metrics.json.

        Yields:
            Заполненные семейства метрик Prometheus.
        """
        families: dict[str, GaugeMetricFamily] = {}

        def family(
            name: str,
            documentation: str,
            labels: tuple[str, ...] = ("scenario",),
        ) -> GaugeMetricFamily:
            """Вернуть (при необходимости создать) семейство с данным именем."""
            existing = families.get(name)
            if existing is None:
                existing = GaugeMetricFamily(
                    name,
                    documentation,
                    labels=list(labels),
                )
                families[name] = existing
            return existing

        # 1. Референсный набор: метрики качества и fairness, дрифта у него нет.
        reference = payload.get("reference")
        if isinstance(reference, dict):
            self._add_quality(reference, REFERENCE_SCENARIO, family)
            self._add_fairness(reference, REFERENCE_SCENARIO, family)
            self._add_reference_f1(reference, family)
        else:
            self._warn(
                "no_reference",
                "В файле метрик отсутствует блок reference; reference-метрики "
                "будут пропущены",
            )

        # 2. Сценарии в том порядке, в котором они записаны в JSON.
        scenarios = payload.get("scenarios")
        if isinstance(scenarios, dict):
            for scenario, block in scenarios.items():
                if scenario == REFERENCE_SCENARIO:
                    # Такое не ожидается схемой, но дубль лейблов сломал бы
                    # scrape, поэтому защищаемся и предупреждаем.
                    self._warn(
                        "scenario_reference_duplicate",
                        "Сценарий %r в scenarios конфликтует с reference и " "пропущен",
                        scenario,
                    )
                    continue
                if not isinstance(block, dict):
                    self._warn(
                        "bad_scenario_block",
                        "Блок сценария %r имеет тип %s и пропущен",
                        scenario,
                        type(block).__name__,
                    )
                    continue
                self._add_quality(block, str(scenario), family)
                self._add_drift(block, str(scenario), family)
                self._add_fairness(block, str(scenario), family)
        elif scenarios is not None:
            self._warn(
                "bad_scenarios",
                "Блок scenarios имеет тип %s и пропущен",
                type(scenarios).__name__,
            )

        yield from families.values()

    def _add_quality(
        self,
        block: dict[str, Any],
        scenario: str,
        family: FamilyFactory,
    ) -> None:
        """Добавить метрики качества модели для одного сценария.

        Args:
            block: Блок сценария (или reference) с полем ``metrics``.
            scenario: Значение лейбла ``scenario``.
            family: Фабрика семейств метрик.
        """
        metrics = block.get("metrics")
        if not isinstance(metrics, dict):
            self._warn(
                f"no_metrics_{scenario}",
                "У сценария %r отсутствует блок metrics; метрики качества " "пропущены",
                scenario,
            )
            return

        for field_name, (metric_name, documentation) in QUALITY_METRICS.items():
            value = _as_float(metrics.get(field_name))
            if value is None:
                # None/NaN/нечисловое значение: серию не публикуем.
                continue
            family(metric_name, documentation).add_metric([scenario], value)

    def _add_reference_f1(
        self,
        reference: dict[str, Any],
        family: FamilyFactory,
    ) -> None:
        """Опубликовать референсный F1 отдельной метрикой без лейблов.

        Args:
            reference: Блок ``reference`` из metrics.json.
            family: Фабрика семейств метрик.
        """
        metrics = reference.get("metrics")
        if not isinstance(metrics, dict):
            return
        value = _as_float(metrics.get("f1_bad"))
        if value is None:
            return
        family(
            REFERENCE_F1_METRIC,
            "F1 по положительному классу (bad) на референсном наборе.",
            labels=(),
        ).add_metric([], value)

    def _add_drift(
        self,
        block: dict[str, Any],
        scenario: str,
        family: FamilyFactory,
    ) -> None:
        """Добавить метрики дрифта для одного сценария.

        Args:
            block: Блок сценария с полем ``drift``.
            scenario: Значение лейбла ``scenario``.
            family: Фабрика семейств метрик.
        """
        drift = block.get("drift")
        if not isinstance(drift, dict):
            # У reference дрифта нет — это нормальный случай, не предупреждаем.
            return

        # Общие флаги: dataset/target/prediction drift.
        for field_name, (metric_name, documentation) in DRIFT_FLAGS.items():
            flag = _as_flag(drift.get(field_name))
            if flag is None:
                continue
            family(metric_name, documentation).add_metric([scenario], flag)

        # Дрифт по отдельным признакам: credit_feature_drift{scenario,feature}.
        per_column = drift.get("per_column")
        if not isinstance(per_column, dict):
            return
        for feature, column_info in per_column.items():
            if isinstance(column_info, dict):
                flag = _as_flag(column_info.get("drift_detected"))
            else:
                # На случай нестандартного формата принимаем и «голое» значение.
                flag = _as_flag(column_info)
            if flag is None:
                continue
            family(
                "credit_feature_drift",
                "Обнаружен ли дрифт признака (1 — да, 0 — нет).",
                labels=("scenario", "feature"),
            ).add_metric([scenario, str(feature)], flag)

    def _add_fairness(
        self,
        block: dict[str, Any],
        scenario: str,
        family: FamilyFactory,
    ) -> None:
        """Добавить метрики fairness для одного сценария.

        Args:
            block: Блок сценария (или reference) с полем ``fairness``.
            scenario: Значение лейбла ``scenario``.
            family: Фабрика семейств метрик.
        """
        fairness = block.get("fairness")
        if not isinstance(fairness, dict):
            return
        for field_name, (metric_name, documentation) in FAIRNESS_METRICS.items():
            value = _as_float(fairness.get(field_name))
            if value is None:
                continue
            family(metric_name, documentation).add_metric([scenario], value)


def build_registry(
    metrics_file: Path,
    warn_interval: float = DEFAULT_WARN_INTERVAL,
) -> CollectorRegistry:
    """Создать изолированный реестр Prometheus с файловым коллектором.

    Использование отдельного ``CollectorRegistry`` (а не глобального)
    упрощает тестирование и не смешивает метрики с process/platform
    коллекторами по умолчанию.

    Args:
        metrics_file: Путь к JSON-файлу с метриками пайплайна.
        warn_interval: Интервал троттлинга предупреждений в секундах.

    Returns:
        Реестр, готовый к ``generate_latest()`` или ``start_http_server()``.
    """
    registry = CollectorRegistry()
    registry.register(MetricsFileCollector(metrics_file, warn_interval))
    return registry


def main(argv: list[str] | None = None) -> int:
    """Точка входа CLI экспортёра.

    Args:
        argv: Аргументы командной строки без имени программы. ``None`` —
        взять ``sys.argv[1:]``.

    Returns:
        Код возврата: 0 при успехе (в режиме ``--once``) и после остановки
        по Ctrl+C.
    """
    parser = argparse.ArgumentParser(
        description="Prometheus-экспортёр метрик модели credit-g.",
    )
    parser.add_argument(
        "--metrics-file",
        type=Path,
        default=DEFAULT_METRICS_FILE,
        help="Путь к JSON с метриками пайплайна (по умолчанию: %(default)s).",
    )
    parser.add_argument(
        "--host",
        default=DEFAULT_HOST,
        help="Адрес прослушивания (по умолчанию: %(default)s).",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=DEFAULT_PORT,
        help="Порт HTTP-сервера /metrics (по умолчанию: %(default)s).",
    )
    parser.add_argument(
        "--once",
        action="store_true",
        help="Напечатать метрики в stdout и выйти, не поднимая HTTP-сервер.",
    )
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    registry = build_registry(args.metrics_file)
    if not args.metrics_file.exists():
        LOGGER.warning(
            "Файл метрик %s пока отсутствует: экспортёр будет отдавать пустой "
            "набор до появления файла",
            args.metrics_file,
        )

    if args.once:
        # Режим проверки: печатаем текущий снимок метрик и выходим.
        sys.stdout.write(generate_latest(registry).decode("utf-8"))
        return 0

    # start_http_server поднимает демонический поток; основной поток ждёт Ctrl+C.
    # По умолчанию биндимся только на loopback: метрики модели не должны быть
    # доступны из LAN. В контейнере явно передаётся --host 0.0.0.0.
    start_http_server(args.port, addr=args.host, registry=registry)
    LOGGER.info(
        "Экспортёр запущен: http://%s:%d/metrics (файл: %s)",
        args.host,
        args.port,
        args.metrics_file,
    )
    try:
        while True:
            time.sleep(1.0)
    except KeyboardInterrupt:
        LOGGER.info("Получен Ctrl+C, останавливаю экспортёр")
    return 0


if __name__ == "__main__":  # pragma: no cover - ручной запуск
    raise SystemExit(main())
