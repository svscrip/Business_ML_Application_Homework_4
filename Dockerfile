# Multi-stage образ ДЗ 4: catboost + evidently + fairness + Prometheus.
#
# Stage 1 (builder) ставит только main-зависимости Poetry во venv внутри /app.
# Stage 2 (runtime) копирует готовый venv и исходники, добавляет libgomp1
# (runtime-зависимость CatBoost) и запускает пайплайн по умолчанию.

FROM python:3.12-slim AS builder

# Poetry фиксируем по версии, которой сгенерирован poetry.lock.
ENV POETRY_VERSION=2.5.3 \
    POETRY_VIRTUALENVS_IN_PROJECT=true \
    POETRY_NO_INTERACTION=1 \
    POETRY_CACHE_DIR=/tmp/poetry-cache \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1

RUN python -m pip install "poetry==${POETRY_VERSION}"

WORKDIR /app

# Сначала только файлы, влияющие на зависимости: слой с установкой пакетов
# переиспользуется, пока не изменились pyproject.toml/poetry.lock.
COPY pyproject.toml poetry.lock poetry.toml README.md ./

# --no-root: сам пакет hw4 не кладём в site-packages. В runtime он берётся
# из /app/src через PYTHONPATH, зато слой зависимостей не инвалидируется
# при каждом изменении исходников.
# --only main исключает dev-группу (pytest, black, isort, flake8, pre-commit).
# --no-ansi делает лог сборки читаемым в CI.
RUN poetry install --only main --no-root --no-interaction --no-ansi \
    && rm -rf "${POETRY_CACHE_DIR}"


FROM python:3.12-slim AS runtime

# libgomp1 — OpenMP runtime, без него CatBoost падает при импорте/обучении.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# venv из builder'а имеет приоритет над системным Python из-за PATH.
# PYTHONPATH указывает на src-layout, чтобы работал `python -m hw4.*`.
ENV PATH=/app/.venv/bin:$PATH \
    PYTHONPATH=/app/src \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

WORKDIR /app

COPY --from=builder /app/.venv /app/.venv
COPY src ./src
COPY config.yaml ./config.yaml

# По умолчанию — полный прогон пайплайна (one-shot сервис pipeline в compose).
CMD ["python", "-m", "hw4.pipeline"]
