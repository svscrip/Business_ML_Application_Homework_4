# ДЗ 4. CatBoost + Evidently + fairness + Prometheus

Учебный проект по дисциплине «Бизнес-применение ML»: сквозной пайплайн
мониторинга кредитной модели на датасете `credit-g`.

## Что реализовано

1. Загрузка датасета `credit-g` из OpenML (`fetch_openml`).
2. Обучение `CatBoostClassifier` с категориальными признаками.
3. Два независимых сценария дрифта:
   - сдвиг возраста `age` на +5 лет;
   - изменение распределения целевого класса `bad` (30% → 10%).
4. Отчёты Evidently с поиском дрифта признаков, target и prediction.
5. Fairness-метрики по полу: demographic parity difference/ratio и
   equalized odds difference. Пол восстанавливается из `personal_status`,
   потому что отдельной колонки `sex` в `credit-g` нет.
6. Экспорт F1 (класс `bad` и macro) в Prometheus, правила алертинга и
   локальный Alertmanager с webhook-приёмником.
7. Poetry, black, isort, flake8, pre-commit, pytest и GitHub Actions CI/CD.
8. Подробные комментарии и docstring'и на русском языке во всём коде.

## Структура проекта

```
.
├── config.yaml                  # параметры пайплайна
├── pyproject.toml               # зависимости, скрипты, настройки инструментов
├── poetry.lock
├── .pre-commit-config.yaml
├── .flake8
├── Dockerfile                   # multi-stage образ для всего стека
├── docker-compose.yml           # pipeline + exporter + webhook + monitoring
├── .dockerignore
├── .github/workflows/ci.yml
├── src/hw4/
│   ├── config.py                # AppConfig и загрузка YAML
│   ├── data.py                  # credit-g, восстановление пола, split
│   ├── model.py                 # CatBoost, метрики, сохранение модели
│   ├── drift.py                 # два сценария дрифта
│   ├── reports.py               # Evidently: отчёты и извлечение флагов
│   ├── fairness.py              # fairlearn: fairness по sex
│   ├── exporter.py              # Prometheus-экспортёр metrics.json
│   ├── webhook_receiver.py      # приёмник алертов Alertmanager
│   ├── pipeline.py              # сквозной пайплайн
│   └── __main__.py              # python -m hw4
├── tests/                       # unit/smoke-тесты
├── prometheus/
│   ├── prometheus.yml
│   └── alerts.yml
├── alertmanager/
│   └── alertmanager.yml
├── docker/
│   ├── prometheus/prometheus.yml   # конфиг для compose (service DNS)
│   └── alertmanager/alertmanager.yml
├── scripts/
│   ├── download_monitoring_tools.py
│   └── run_monitoring.py        # локальный запуск всего стека
├── data/                        # сгенерированные данные (gitignore)
├── models/                      # catboost.cbm (gitignore)
├── reports/                     # Evidently HTML/JSON (gitignore)
├── artifacts/                   # metrics.json, alerts.jsonl (gitignore)
└── tools/                       # Prometheus/Alertmanager/CAs (gitignore)
```

## Установка

Требуется Python 3.12 и Poetry 2.x.

```bash
poetry install
```

## Запуск пайплайна

```bash
poetry run python -m hw4.pipeline
# на путях без кириллицы работает и консольная команда:
# poetry run hw4-pipeline
```

Пайплайн выполняет шаги:

1. Загружает `credit-g` (1000 строк, 20 признаков, target 700 good / 300 bad).
2. Делит данные стратифицированно на train/test (70/30, seed 42).
3. Обучает CatBoost на train.
4. Считает baseline-метрики на тесте.
5. Формирует два current-набора:
   - `age_shift`: `age += 5`, предсказания пересчитываются;
   - `target_shift`: ресэмплинг до доли `bad = 0.1`, предсказания
     пересчитываются.
6. Строит отчёты Evidently: `reference = train`, `current = сценарий`.
7. Считает fairness по sex для baseline и обоих сценариев.
8. Сохраняет `artifacts/metrics.json` для Prometheus-экспортёра.

Артефакты:

- `data/credit_g.csv` — исходная таблица;
- `models/catboost.cbm` — обученная модель;
- `reports/evidently_age_shift.html|json` — отчёт по сдвигу возраста;
- `reports/evidently_age_shift_target.html|json` — target/prediction drift;
- `reports/evidently_target_shift.html|json` — отчёт по сдвигу target;
- `reports/evidently_target_shift_target.html|json`;
- `artifacts/metrics.json` — метрики качества, дрифта и fairness.

## Сценарии дрифта

### 1. Сдвиг возраста

`age` увеличивается на 5 лет у всех объектов тестовой выборки. Остальные
признаки и target не меняются. Evidently использует K-S тест для числовых
колонок; ожидается дрейф `age` и, как следствие, `dataset_drift = true`
при `drift_share = 0.04`.

### 2. Сдвиг распределения target

Строки ресэмплируются так, чтобы доля `bad` стала 10% вместо исходных 30%.
Размер выборки сохраняется, seed фиксирован. Такой сдвиг меняет и target, и
совместное распределение признаков, потому что профили good/bad различаются.
Target drift проверяется отдельным отчётом Evidently по колонкам `class` и
`prediction`; ожидается `target_drift = true`.

## Evidently

Используется Evidently 0.7.x:

- `DataDriftPreset(drift_share=...)` + `ClassificationPreset()` — дрифт
  признаков и качество классификации;
- отдельный `DataDriftPreset(columns=["class", "prediction"])` — target и
  prediction drift (в основном отчёте target исключается `DataDefinition`);
- `Dataset.from_pandas` + `DataDefinition` + `BinaryClassification` —
  корректное указание target, prediction и положительного класса `bad`.

Из JSON-отчёта извлекаются p-value по каждой колонке (`ValueDrift`) и
флаги `dataset_drift`, `target_drift`, `prediction_drift`.

## Fairness

Пол восстанавливается из `personal_status`:

- `female div/dep/mar` (A92) → `female`;
- `male single`, `male div/sep`, `male mar/wid` (A91/A93/A94) → `male`.

Считаются:

- **demographic parity difference** — разница долей положительных
  предсказаний между группами;
- **demographic parity ratio** — отношение минимальной доли к максимальной;
- **equalized odds difference** — худшая разница TPR/FPR между группами.

Метрики считаются на baseline-тесте и на обоих drift-сценариях. На малых
группах (особенно после target shift) оценки TPR/FPR могут быть шумными —
это отражено в отчёте.

## Prometheus и Alertmanager (локально, без Docker)

Скачать Windows-сборки:

```bash
python scripts/download_monitoring_tools.py
```

Запустить весь стек одной командой:

```bash
python scripts/run_monitoring.py
```

Либо вручную, в отдельных терминалах:

```bash
# 1. Приёмник webhook'ов Alertmanager
poetry run python -m hw4.webhook_receiver --port 5001 --log-file artifacts/alerts.jsonl

# 2. Экспортёр метрик модели
poetry run python -m hw4.exporter --metrics-file artifacts/metrics.json --port 8000

# 3. Prometheus (запускать из папки prometheus, чтобы нашёлся alerts.yml)
cd prometheus
../tools/prometheus-3.17.0.windows-amd64/prometheus.exe \
  --config.file=prometheus.yml \
  --storage.tsdb.path=../tools/prometheus-data \
  --web.listen-address=127.0.0.1:9090

# 4. Alertmanager (из папки alertmanager)
cd alertmanager
../tools/alertmanager-0.35.1.windows-amd64/alertmanager.exe \
  --config.file=alertmanager.yml \
  --storage.path=../tools/alertmanager-data \
  --web.listen-address=127.0.0.1:9093
```

Проверка:

```bash
curl http://127.0.0.1:8000/metrics | grep credit_model_f1_bad
curl http://127.0.0.1:9090/api/v1/targets
curl http://127.0.0.1:9090/api/v1/alerts
curl http://127.0.0.1:9093/api/v2/alerts
tail -n 5 artifacts/alerts.jsonl
```

Интерфейсы:

- Prometheus: http://127.0.0.1:9090
- Alertmanager: http://127.0.0.1:9093

### Метрики экспортёра

- `credit_model_f1_bad{scenario}` — F1 класса `bad`;
- `credit_model_f1_macro{scenario}` — macro-F1;
- `credit_model_f1_bad_reference` — baseline F1 без label;
- `credit_model_precision_bad`, `credit_model_recall_bad`,
  `credit_model_roc_auc`, `credit_model_accuracy`;
- `credit_dataset_drift{scenario}` — 1/0;
- `credit_target_drift{scenario}` — 1/0;
- `credit_prediction_drift{scenario}` — 1/0;
- `credit_feature_drift{scenario, feature}` — 1/0;
- `credit_fairness_demographic_parity_difference{scenario}`;
- `credit_fairness_demographic_parity_ratio{scenario}`;
- `credit_fairness_equalized_odds_difference{scenario}`.

### Алерты

`prometheus/alerts.yml`:

- `CreditModelF1Drop`: `credit_model_f1_bad{scenario!="reference"} < 0.50`
  в течение 10 секунд (в продакшене — 5 минут);
- `CreditDatasetDrift`: `credit_dataset_drift{scenario!="reference"} == 1`;
- `CreditTargetDrift`: `credit_target_drift{scenario!="reference"} == 1`.

Порог F1 откалиброван по baseline: baseline F1 bad = 0.571, target shift
снижает его до 0.333, age shift — до 0.543. Порог 0.50 ловит сильную
деградацию target-сценария и не срабатывает на умеренном падении из-за
сдвига возраста; age-сценарий остаётся на drift-алертах.

## Docker

Вся система (пайплайн, экспортёр, webhook-приёмник, Prometheus и
Alertmanager) упакована в `docker-compose.yml` (Compose v2, имя проекта
`hw4-credit-monitoring`). App-сервисы используют общий образ
`hw4-credit-drift:local`, собранный multi-stage `Dockerfile` на
`python:3.12-slim`: в builder ставятся только main-зависимости Poetry, в
runtime добавляется `libgomp1` для CatBoost.

Локальный сценарий без Docker продолжает работать: конфиги в `prometheus/` и
`alertmanager/` с адресами `127.0.0.1` не менялись. Для compose используются
отдельные конфиги в `docker/`, где сервисы обращаются друг к другу по
DNS-именам compose (`exporter:8000`, `webhook:5001`, `alertmanager:9093`).
Результаты пайплайна (`artifacts/`, `data/`, `models/`, `reports/`)
смонтированы в контейнеры через bind mounts, поэтому остаются на хосте.

### Запуск

```bash
docker compose up --build -d
docker compose logs -f pipeline
```

Если на Windows с кириллическим путём Compose v5.3.1 падает на этапе
buildx/bake (`x-docker-expose-session-sharedkey ... non-printable ASCII`),
соберите образ напрямую и поднимите стек без повторной сборки:

```bash
docker build -t hw4-credit-drift:local .
docker compose up -d --no-build
```

`pipeline` — one-shot сервис: он обучает модель, строит отчёты и завершается.
`exporter` стартует автоматически только после его успешного завершения
(`service_completed_successfully`), а Prometheus и Alertmanager ждут
healthcheck'и exporter и webhook.

Первый запуск pipeline требует доступ к OpenML: датасет `credit-g` не входит
в образ и скачивается через `fetch_openml`. Дальше модель и отчёты остаются
в bind-mounted каталогах, а `metrics.json` перечитывается экспортёром.

### Проверка

```bash
curl http://127.0.0.1:8000/metrics | grep credit_model_f1_bad
curl http://127.0.0.1:9090/api/v1/targets
curl http://127.0.0.1:9090/api/v1/alerts
curl http://127.0.0.1:9093/api/v2/alerts
tail -n 5 artifacts/alerts.jsonl
```

Интерфейсы:

- экспортёр метрик: http://127.0.0.1:8000/metrics
- Prometheus: http://127.0.0.1:9090
- Alertmanager: http://127.0.0.1:9093

Порты опубликованы только на `127.0.0.1`, поэтому сервисы доступны с хоста,
но не из локальной сети. Внутри compose-сети ограничений нет — там общение
идёт по DNS-именам сервисов.

### Что проверено в Docker

- образ `hw4-credit-drift:local` собирается multi-stage Dockerfile;
- пайплайн отработал внутри контейнера с теми же метриками:
  F1 bad 0.5714 / 0.5430 / 0.3333, оба drift-сценария и fairness на месте;
- exporter и webhook healthy, Prometheus видит target `exporter:8000` (up);
- правила `CreditModelF1Drop`, `CreditDatasetDrift`, `CreditTargetDrift`
  переходят в firing, Alertmanager показывает их active, а webhook пишет
  уведомления в `artifacts/alerts.jsonl`.

На машине с очень медленным Docker Hub образы Prometheus/Alertmanager были
локально собраны из тех же Linux-бинарников релизов; в репозитории compose
по-прежнему использует официальные `prom/prometheus:v3.17.0` и
`prom/alertmanager:v0.35.1`.

### Повторный прогон пайплайна

```bash
docker compose run --rm pipeline
```

Экспортёр перечитывает `artifacts/metrics.json` на каждый scrape, поэтому
перезапускать его после нового прогона не нужно.

### Остановка

```bash
docker compose down
# вместе с named volume'ами Prometheus/Alertmanager:
docker compose down -v
```

`docker compose down` без `-v` сохраняет данные мониторинга в именованных
volume'ах `prometheus_data` и `alertmanager_data`; bind-mounted артефакты
остаются на хосте в любом случае.

## CI/CD и качество кода

- pre-commit: black, isort, flake8, проверки YAML/больших файлов;
- GitHub Actions `.github/workflows/ci.yml`:
  - `lint-test`: `pre-commit run --all-files` + `pytest --cov`;
  - `build`: `poetry build` + выгрузка `dist/`;
  - `docker-build`: `docker compose config` + сборка образа без публикации.
- Локально:

```bash
poetry run pre-commit install
poetry run pre-commit run --all-files
poetry run pytest --cov=hw4 --cov-report=term-missing
```

## Результаты

Полный прогон на `credit-g` (seed 42, CatBoost 500 итераций):

| Сценарий | F1 bad | F1 macro | ROC AUC | dataset drift | target drift | prediction drift |
|---|---:|---:|---:|---|---|---|
| baseline (test) | 0.571 | 0.712 | 0.781 | — | — | — |
| `age +5` | 0.543 | 0.695 | 0.774 | true (share 0.143) | false (p=1.0) | true (p=0.0257) |
| `target = 10% bad` | 0.333 | 0.625 | 0.751 | true (share 0.286) | true (p=1.15e-11) | true (p=1.94e-07) |

Дрифт признаков:

- `age_shift`: `age` p=1.13e-10; дополнительно `credit_history` p=0.033 и
  `savings_status` p=0.021 — на 20 признаках это ожидаемые ложноположительные
  срабатывания при множественных проверках, но `age` доминирует.
- `target_shift`: дрейфуют `checking_status`, `employment`, `existing_credits`,
  `num_dependents`, `purpose`, `savings_status`; это следствие ресэмплинга
  строк и разного профиля good/bad.

Fairness по полу (`sex` восстановлен из `personal_status`):

| Сценарий | DP difference | DP ratio | EO difference | female / male |
|---|---:|---:|---:|---|
| baseline | 0.0074 | 0.966 | 0.054 | 96 / 204 |
| `age +5` | 0.0080 | 0.961 | 0.049 | 96 / 204 |
| `target = 10% bad` | 0.0250 | 0.805 | 0.048 | 97 / 203 |

Во всех сценариях DP ratio остаётся около или выше 0.8 («правило 80%»);
в target-сценарии он равен 0.805 — уже близко к границе, поэтому при
промышленном использовании стоит добавить доверительные интервалы и
отдельный fairness-алерт.

При локальном запуске стека на этих метриках сработали:

- `CreditDatasetDrift` для `age_shift` и `target_shift`;
- `CreditTargetDrift` для `target_shift`;
- `CreditModelF1Drop` для `target_shift` (F1 0.333 < 0.50).

Все четыре уведомления дошли до Alertmanager и были записаны webhook-приёмником
в `artifacts/alerts.jsonl`.

## Ограничения и замечания

- `credit-g` небольшой (1000 строк), поэтому fairness-метрики по полу и
  drift-тесты имеют заметную статистическую погрешность.
- Ресэмплинг target shift дублирует строки; это осознанная имитация сдвига
  распределения, а не «чистый» label shift.
- F1 класса `bad` зависит от prevalence: при росте доли `bad` F1 может
  расти, поэтому F1-алерт — дополнение к drift-алертам, а не их замена.
- Порог `drift_share = 0.04` выбран так, чтобы один дрейфующий признак из 21
  (20 исходных + восстановленный `sex`) уже помечал датасет как дрейфующий:
  1/21 ≈ 0.0476 > 0.04. В продакшене порог нужно подбирать под стоимость
  ложных срабатываний.

## Troubleshooting (Windows, кириллица, Kaspersky)

На этой машине встретились две локальные особенности:

1. **Poetry + кириллический путь пользователя.** `findpython` запускает
   `python -Ic` и читает вывод как UTF-8, а дочерний Python пишет в cp1251.
   Перед командами Poetry помогает `unset PYTHONUTF8`. Дополнительно
   `poetry run hw4-pipeline` может не найти entry point из-за кодировки
   пути; используйте `poetry run python -m hw4.pipeline` (и аналогично
   `python -m hw4.exporter`, `python -m hw4.webhook_receiver`).
2. **Kaspersky подменяет TLS-сертификат.** Poetry использует certifi и не
   доверяет корпоративному/антивирусному корню. Решение: экспортировать
   корневой сертификат из Windows Store, собрать bundle
   `certifi + kaspersky-root.pem` и указать
   `REQUESTS_CA_BUNDLE=tools/certs/bundle.pem` для команд Poetry. Сам
   сертификат в репозиторий не коммитится.

В GitHub Actions (Ubuntu) эти обходы не нужны.
