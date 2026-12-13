"""Скачивание Prometheus и Alertmanager для Windows (amd64) с GitHub Releases.

Скрипт обращается к GitHub API за последним релизом, находит архив
``*windows-amd64.zip``, скачивает его во временный файл, распаковывает и
копирует ``.exe`` в целевую папку:

* ``<dest>/prometheus/prometheus.exe`` (плюс ``promtool.exe``);
* ``<dest>/alertmanager/alertmanager.exe`` (плюс ``amtool.exe``).

Уже установленные инструменты повторно не скачиваются (см. ``--force``).

Запуск::

    python scripts/download_monitoring_tools.py
    python scripts/download_monitoring_tools.py --dest tools --force

Корпоративный/антивирусный прокси может подменять TLS-сертификат. В этом
случае достаточно указать путь к CA-бандлу в переменной окружения
``REQUESTS_CA_BUNDLE`` — он будет использован как ``cafile`` для SSL-контекста.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import ssl
import sys
import tempfile
import urllib.error
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

# GitHub API требует User-Agent, иначе отвечает 403.
USER_AGENT = "hw4-monitoring-tools-downloader/0.1"

# Таймаут на каждый сетевой запрос (секунды).
TIMEOUT_SECONDS = 60

GITHUB_API_TEMPLATE = "https://api.github.com/repos/{repo}/releases/latest"

# Подстрока в имени asset, по которой выбираем сборку под Windows amd64.
# Имена архивов у обоих проектов оканчиваются на ``windows-amd64.zip``.
ASSET_MARKER = "windows-amd64.zip"


@dataclass(frozen=True)
class ToolSpec:
    """Описание скачиваемого инструмента.

    Attributes:
        name: Имя подпапки внутри ``--dest`` (``prometheus``/``alertmanager``).
        repo: Репозиторий GitHub в формате ``owner/name``.
        executable: Имя главного исполняемого файла в целевой папке.
        title: Человекочитаемое название для сообщений.
    """

    name: str
    repo: str
    executable: str
    title: str


# Порядок важен только для порядка сообщений в консоли.
TOOLS: tuple[ToolSpec, ...] = (
    ToolSpec(
        name="prometheus",
        repo="prometheus/prometheus",
        executable="prometheus.exe",
        title="Prometheus",
    ),
    ToolSpec(
        name="alertmanager",
        repo="prometheus/alertmanager",
        executable="alertmanager.exe",
        title="Alertmanager",
    ),
)


def build_ssl_context() -> ssl.SSLContext:
    """Создать SSL-контекст с учётом корпоративного CA-бандла.

    Если задана переменная окружения ``REQUESTS_CA_BUNDLE``, её значение
    используется как ``cafile``. Иначе берётся стандартный набор доверенных
    сертификатов ОС/Python.

    Returns:
        Готовый SSL-контекст для ``urllib.request.urlopen``.

    Raises:
        FileNotFoundError: Если ``REQUESTS_CA_BUNDLE`` указывает на
            несуществующий файл.
    """
    ca_bundle = os.environ.get("REQUESTS_CA_BUNDLE")
    if ca_bundle:
        ca_path = Path(ca_bundle)
        if not ca_path.is_file():
            raise FileNotFoundError(
                f"REQUESTS_CA_BUNDLE указывает на несуществующий файл: {ca_path}"
            )
        return ssl.create_default_context(cafile=str(ca_path))
    return ssl.create_default_context()


def _open_url(url: str, accept: str = "*/*") -> Any:
    """Открыть URL с обязательным User-Agent, таймаутом и SSL-контекстом.

    Args:
        url: Адрес для запроса.
        accept: Значение заголовка ``Accept``.

    Returns:
        Контекстный менеджер ответа ``urllib`` (использовать в ``with``).
    """
    request = urllib.request.Request(
        url,
        headers={
            "User-Agent": USER_AGENT,
            "Accept": accept,
        },
    )
    return urllib.request.urlopen(
        request,
        timeout=TIMEOUT_SECONDS,
        context=build_ssl_context(),
    )


def fetch_json(url: str) -> dict[str, Any]:
    """Скачать JSON по URL (используется для GitHub API).

    Args:
        url: Адрес JSON-ресурса.

    Returns:
        Разобранный JSON-объект.

    Raises:
        RuntimeError: Если ответ не является JSON-объектом.
        json.JSONDecodeError: Если тело ответа — невалидный JSON.
    """
    with _open_url(url, accept="application/vnd.github+json") as response:
        raw = response.read()
    payload = json.loads(raw.decode("utf-8"))
    if not isinstance(payload, dict):
        raise RuntimeError(f"Ожидался JSON-объект от {url}")
    return payload


def fetch_latest_release(repo: str) -> dict[str, Any]:
    """Получить описание последнего релиза репозитория через GitHub API.

    Args:
        repo: Репозиторий в формате ``owner/name``.

    Returns:
        JSON-объект релиза (нас интересуют ``tag_name`` и ``assets``).
    """
    return fetch_json(GITHUB_API_TEMPLATE.format(repo=repo))


def find_windows_asset(release: Mapping[str, Any]) -> tuple[str, str]:
    """Найти в релизе asset со сборкой под Windows amd64.

    Args:
        release: JSON-объект релиза GitHub.

    Returns:
        Пара ``(имя_файла, url_для_скачивания)``.

    Raises:
        RuntimeError: Если подходящий asset не найден.
    """
    assets = release.get("assets")
    if not isinstance(assets, list):
        raise RuntimeError("В ответе GitHub отсутствует список assets")

    for asset in assets:
        if not isinstance(asset, dict):
            continue
        name = asset.get("name")
        url = asset.get("browser_download_url")
        if (
            isinstance(name, str)
            and isinstance(url, str)
            and ASSET_MARKER in name.lower()
        ):
            return name, url

    tag = release.get("tag_name", "<unknown>")
    raise RuntimeError(f"В релизе {tag} не найден asset с подстрокой {ASSET_MARKER!r}")


def download_file(url: str, destination: Path) -> None:
    """Скачать файл по URL в указанный путь (потоково, без загрузки в память).

    Args:
        url: Адрес файла.
        destination: Куда сохранить файл.
    """
    with _open_url(url) as response, destination.open("wb") as fh:
        # copyfileobj читает блоками, поэтому большие архивы не занимают
        # память целиком.
        shutil.copyfileobj(response, fh)


def safe_extract(archive: zipfile.ZipFile, target_dir: Path) -> None:
    """Распаковать zip, не позволяя членам выйти за пределы ``target_dir``.

    Защита от path traversal (``../`` в именах) полезна даже для доверенных
    источников: архив — это внешние данные.

    Args:
        archive: Открытый zip-архив.
        target_dir: Каталог назначения.

    Raises:
        RuntimeError: Если какой-то член архива выходит за пределы каталога.
    """
    target_root = target_dir.resolve()
    for member in archive.infolist():
        member_path = (target_dir / member.filename).resolve()
        # is_relative_to доступен начиная с Python 3.9.
        if not member_path.is_relative_to(target_root):
            raise RuntimeError(f"Небезопасный путь в архиве: {member.filename!r}")
    archive.extractall(target_dir)


def install_tool(
    spec: ToolSpec,
    dest_root: Path,
    force: bool = False,
) -> Path:
    """Скачать, распаковать и установить один инструмент.

    Args:
        spec: Описание инструмента.
        dest_root: Корневая папка установки (обычно ``tools``).
        force: Переустановить, даже если исполняемый файл уже существует.

    Returns:
        Путь к главному исполняемому файлу.

    Raises:
        RuntimeError: Если в архиве нет ``.exe`` или отсутствует ожидаемый
            исполняемый файл.
        OSError: При ошибках файловой системы.
        urllib.error.URLError: При сетевых ошибках.
        zipfile.BadZipFile: Если скачанный файл не является zip-архивом.
    """
    target_dir = dest_root / spec.name
    target_exe = target_dir / spec.executable

    # Повторное использование: если инструмент уже установлен, ничего не
    # скачиваем. --force нужен для обновления до свежего релиза.
    if target_exe.is_file() and not force:
        print(f"[skip] {spec.title}: уже установлен -> {target_exe}")
        return target_exe

    target_dir.mkdir(parents=True, exist_ok=True)

    release = fetch_latest_release(spec.repo)
    tag = release.get("tag_name", "<unknown>")
    asset_name, asset_url = find_windows_asset(release)
    print(f"[download] {spec.title} {tag}: {asset_name}")

    # Временный zip и папка распаковки живут рядом с целевой установкой,
    # чтобы не зависеть от свободного места на системном диске.
    fd, tmp_zip_name = tempfile.mkstemp(
        prefix=f".{spec.name}-",
        suffix=".zip",
        dir=dest_root,
    )
    os.close(fd)
    tmp_zip = Path(tmp_zip_name)
    extract_dir = Path(tempfile.mkdtemp(prefix=f".{spec.name}-", dir=dest_root))

    try:
        download_file(asset_url, tmp_zip)
        with zipfile.ZipFile(tmp_zip) as archive:
            safe_extract(archive, extract_dir)

        # В архивах Prometheus/Alertmanager exe лежат внутри каталога с версией,
        # поэтому ищем рекурсивно, а не только в корне.
        executables = sorted(
            path for path in extract_dir.rglob("*.exe") if path.is_file()
        )
        if not executables:
            raise RuntimeError(f"В архиве {asset_name} не найдено ни одного .exe")

        # Копируем все exe: кроме основного бинарника это promtool/amtool.
        for executable in executables:
            destination = target_dir / executable.name
            shutil.copy2(executable, destination)
            print(f"[install] {destination}")

        if not target_exe.is_file():
            found = ", ".join(path.name for path in executables)
            raise RuntimeError(f"В архиве нет {spec.executable} (найдено: {found})")
    finally:
        # Чистим временные артефакты при любом исходе.
        tmp_zip.unlink(missing_ok=True)
        shutil.rmtree(extract_dir, ignore_errors=True)

    return target_exe


def main(argv: list[str] | None = None) -> int:
    """Точка входа скрипта.

    Args:
        argv: Аргументы командной строки без имени программы. ``None`` —
        взять ``sys.argv[1:]``.

    Returns:
        0, если все инструменты установлены, иначе 1.
    """
    parser = argparse.ArgumentParser(
        description="Скачать Prometheus и Alertmanager для Windows amd64.",
    )
    parser.add_argument(
        "--dest",
        type=Path,
        default=Path("tools"),
        help="Куда устанавливать инструменты (по умолчанию: %(default)s).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Переустановить инструменты, даже если они уже есть.",
    )
    args = parser.parse_args(argv)

    dest_root: Path = args.dest
    dest_root.mkdir(parents=True, exist_ok=True)

    exit_code = 0
    for spec in TOOLS:
        try:
            installed_path = install_tool(spec, dest_root, force=args.force)
        except (
            OSError,
            RuntimeError,
            ValueError,
            zipfile.BadZipFile,
            urllib.error.URLError,
        ) as exc:
            # Не прерываем установку второго инструмента из-за первого:
            # сообщаем об ошибке и продолжаем.
            print(f"[error] {spec.title}: {exc}", file=sys.stderr)
            exit_code = 1
        else:
            print(f"[ok] {spec.title}: {installed_path}")

    return exit_code


if __name__ == "__main__":  # pragma: no cover - ручной запуск
    raise SystemExit(main())
