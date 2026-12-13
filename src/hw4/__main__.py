"""Точка входа ``python -m hw4``.

Позволяет запускать сквозной пайплайн без указания модуля::

    PYTHONPATH=src python -m hw4
    PYTHONPATH=src python -m hw4 --skip-reports

Аргументы командной строки полностью совпадают с :mod:`hw4.pipeline`.
"""

from __future__ import annotations

from hw4.pipeline import main

if __name__ == "__main__":
    raise SystemExit(main())
