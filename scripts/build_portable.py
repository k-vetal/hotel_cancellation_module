"""Сборка портативной демо-версии для защиты ВКР (Windows x64, без установки Python).

Порядок работы:
  1. Проверки: Python 3.11 x64, артефакты модели, снимок БД, автотесты pytest.
  2. Официальный Windows embeddable Python 3.11.9 (кэш portable/cache) -> <out>/python.
  3. Правка python311._pth: Lib\\site-packages + import site.
  4. Колёса из requirements-dev.txt (кэш portable/cache/wheels) ставятся в
     <out>/python/Lib/site-packages: --target, --no-index, --only-binary, --no-compile.
  5. Копирование проекта по белому списку: код, docs, tests, models (активные + v{n}),
     снимок БД, baseline CSV, requirements, demo.bat/reset_demo.bat.
  6. ПРОЧТИ_МЕНЯ.txt, zip-архив рядом с каталогом и контрольная сумма SHA256.

Запуск из корня репозитория (Windows):
    py scripts/build_portable.py                  # полная сборка dist/nika_demo + zip
    py scripts/build_portable.py --dry-run        # только проверки и план
    py scripts/build_portable.py --no-install --no-zip --out dist_test   # проверка состава
"""
from __future__ import annotations

import argparse
import hashlib
import os
import platform
import shutil
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PY_VERSION = "3.11.9"
PY_TAG = "311"
EMBED_NAME = f"python-{PY_VERSION}-embed-amd64.zip"
EMBED_URL = f"https://www.python.org/ftp/python/{PY_VERSION}/{EMBED_NAME}"
CACHE_DIR = ROOT / "portable" / "cache"
WHEELS_DIR = CACHE_DIR / "wheels"
DEFAULT_OUT = ROOT / "dist" / "nika_demo"

# Белый список поставки: только нужное для показа и проверки (без .git, logs, бэкапов).
ROOT_FILES = ("run.py", "demo.bat", "reset_demo.bat", "README.md",
              "requirements.txt", "requirements-dev.txt", "pytest.ini")
PROJECT_DIRS = ("app", "src", "panel", "scripts", "tests", "docs", "notebooks")
MODEL_FILES = ("xgb_model.pkl", "label_encoders.pkl", "feature_columns.pkl",
               "model_meta.json")
SNAPSHOT = ROOT / "data" / "snapshots" / "demo_start.db"
BASELINE = ROOT / "data" / "raw" / "hotel_bookings.csv"


# ----------------------------- вспомогательное -----------------------------
def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _dir_size(path: Path) -> int:
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


def _mb(size: int) -> str:
    return f"{size / 1048576:.1f} МБ"


def _ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def _pth_lines(tag: str = PY_TAG) -> list[str]:
    """Содержимое python311._pth: stdlib, корень интерпретатора, site-packages, import site."""
    return [f"python{tag}.zip", ".", r"Lib\site-packages", "import site"]


def _is_version_dir(name: str) -> bool:
    """models/v{n} — историческая версия дообучения; бэкапы v1.0-backup_* не в счёт."""
    return name.startswith("v") and name[1:].isdigit()


def _remove_out(out: Path) -> None:
    """Удаляет прежний каталог сборки, отказываясь трогать корень проекта или диска."""
    out, root = out.resolve(), ROOT.resolve()
    if out == root or out in root.parents or out == Path(out.anchor):
        raise SystemExit(f"✗ Отказ удалять каталог {out}: это корень проекта/диска")
    if out.exists():
        shutil.rmtree(out)


# ----------------------------- сборка -----------------------------
def copy_project(out: Path) -> None:
    """Копирует проект по белому списку (код, docs, tests, модели, снимок)."""
    for name in ROOT_FILES:
        if (ROOT / name).exists():
            shutil.copy2(ROOT / name, out / name)
    ignore = shutil.ignore_patterns("__pycache__", "*.pyc", ".pytest_cache",
                                    ".ipynb_checkpoints", "*.log")
    for name in PROJECT_DIRS:
        if (ROOT / name).is_dir():
            shutil.copytree(ROOT / name, out / name, ignore=ignore)

    models_out = _ensure_dir(out / "models")
    for name in MODEL_FILES:
        if (ROOT / "models" / name).exists():
            shutil.copy2(ROOT / "models" / name, models_out / name)
    current = ROOT / "models" / "current"
    if (current / "model_meta.json").exists():
        shutil.copytree(current, models_out / "current", dirs_exist_ok=True)
    for ver in sorted((ROOT / "models").glob("v*")):
        if ver.is_dir() and _is_version_dir(ver.name):
            shutil.copytree(ver, models_out / ver.name, dirs_exist_ok=True)

    shutil.copy2(SNAPSHOT, _ensure_dir(out / "data" / "snapshots") / SNAPSHOT.name)
    if BASELINE.exists():
        shutil.copy2(BASELINE, _ensure_dir(out / "data" / "raw") / BASELINE.name)
    print(f"• Проект и данные скопированы: {_mb(_dir_size(out))}")


def fetch_embed_zip(embed_zip: Path | None, embed_sha256: str | None) -> Path:
    """Официальный Windows embeddable Python 3.11.9: из кэша или скачать (+ SHA256)."""
    if embed_zip is not None:
        path = Path(embed_zip)
        if not path.exists():
            raise SystemExit(f"✗ Не найден указанный embeddable zip: {path}")
        digest = _sha256(path)
        if embed_sha256 and digest != embed_sha256.strip().lower():
            raise SystemExit(f"✗ SHA256 не совпадает: {digest} != {embed_sha256}")
        print(f"• Embeddable Python: {path} ({_mb(path.stat().st_size)}, sha256 {digest[:16]}…)")
        return path

    _ensure_dir(CACHE_DIR)
    path = CACHE_DIR / EMBED_NAME
    sha_file = path.with_name(path.name + ".sha256")
    if not path.exists():
        print(f"• Скачиваю {EMBED_URL} …")
        tmp = path.with_name(path.name + ".part")
        urllib.request.urlretrieve(EMBED_URL, tmp)
        tmp.replace(path)
    digest = _sha256(path)
    known = embed_sha256 or (sha_file.read_text(encoding="utf-8").strip()
                             if sha_file.exists() else None)
    if known and digest != known.strip().lower():
        raise SystemExit(f"✗ SHA256 {EMBED_NAME} не совпадает: {digest} != {known}")
    sha_file.write_text(digest, encoding="utf-8")
    print(f"• Embeddable Python: {path.name} ({_mb(path.stat().st_size)}, sha256 {digest[:16]}…)")
    return path


def _pip(args: list[str]) -> None:
    """Запуск pip текущим интерпретатором; при ошибке — остановка сборки.

    PYTHONUTF8=1: pip читает requirements в локали ОС (cp1251 на русской Windows) —
    дочернему pip принудительно задаём UTF-8, чтобы файлы читались одинаково везде.
    """
    env = os.environ | {"PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8"}
    result = subprocess.run([sys.executable, "-m", "pip", *args], cwd=ROOT, env=env)
    if result.returncode != 0:
        raise SystemExit(f"✗ pip завершился с кодом {result.returncode}: pip {' '.join(args[:3])} …")


def install_python(out: Path, embed_zip: Path) -> None:
    """Распаковывает embeddable Python, правит ._pth и ставит колёса в site-packages."""
    py_dir = _ensure_dir(out / "python")
    with zipfile.ZipFile(embed_zip) as zf:
        zf.extractall(py_dir)
    (py_dir / f"python{PY_TAG}._pth").write_text(
        "\r\n".join(_pth_lines()) + "\r\n", encoding="utf-8")
    site = _ensure_dir(py_dir / "Lib" / "site-packages")
    req = ROOT / "requirements-dev.txt"

    _ensure_dir(WHEELS_DIR)
    print("• Скачиваю колёса зависимостей в portable/cache/wheels …")
    _pip(["download", "--only-binary=:all:", "--disable-pip-version-check",
          "--dest", str(WHEELS_DIR), "-r", str(req)])
    print("• Устанавливаю колёса в python/Lib/site-packages …")
    _pip(["install", "--no-index", "--find-links", str(WHEELS_DIR),
          "--only-binary=:all:", "--no-compile", "--no-warn-script-location",
          "--disable-pip-version-check", "--upgrade", "--target", str(site),
          "-r", str(req)])
    print(f"  пакеты: {_mb(_dir_size(site))}")


READ_ME = """ПОРТАТИВНАЯ ДЕМО-ВЕРСИЯ: модуль прогнозирования отмены бронирований (гостиница «Ника»)

1. Скопируйте папку nika_demo на локальный диск, например C:\\nika_demo
   (путь — латиницей, без пробелов; не запускайте прямо с флешки и из OneDrive).
2. Запустите demo.bat — поднимутся ML-сервис (:8001) и панель (:8501),
   браузер откроется сам. Вход: admin / admin123 (второй оператор — reception / reception123).
3. Если порт 8001 или 8501 занят: demo.bat --api-port 8011 --panel-port 8511
4. Сброс демо-состояния (120 закрытых заявок прошлых недель): reset_demo.bat
5. Диагностика: python\\python.exe run.py --check
6. Документация: docs\\portable_demo.md, docs\\defense_5min.md (сценарий и план Б),
   docs\\operator_guide.md, docs\\technical_description.md.
Интернет и установленный Python не нужны; ОС — Windows x64.
"""


def write_readme_txt(out: Path) -> None:
    """Короткая инструкция для чужого ПК (UTF-8 с BOM — читается Блокнотом)."""
    (out / "ПРОЧТИ_МЕНЯ.txt").write_text(READ_ME, encoding="utf-8-sig")


def make_zip(out: Path) -> Path:
    """Zip-архив рядом с каталогом поставки + файл контрольной суммы SHA256."""
    archive = out.with_name(out.name + ".zip")
    if archive.exists():
        archive.unlink()
    print(f"• Упаковываю {archive.name} …")
    shutil.make_archive(str(out), "zip", root_dir=str(out.parent), base_dir=out.name)
    digest = _sha256(archive)
    archive.with_name(archive.name + ".sha256").write_text(
        f"{digest}  {archive.name}\n", encoding="utf-8")
    print(f"  архив: {archive} ({_mb(archive.stat().st_size)}), sha256 {digest}")
    return archive


def preflight(*, run_tests: bool, refresh_snapshot: bool) -> None:
    """Проверки перед сборкой: платформа, артефакты, pytest, демо-снимок."""
    problems: list[str] = []
    if platform.system() != "Windows" or platform.machine().lower() not in ("amd64", "x86_64"):
        problems.append("сборка рассчитана на Windows x64")
    if sys.version_info[:2] != (3, 11):
        problems.append(f"нужен Python 3.11 (сейчас {sys.version.split()[0]})")
    for name in ("run.py", "demo.bat", "reset_demo.bat"):
        if not (ROOT / name).exists():
            problems.append(f"нет {name}")
    for name in MODEL_FILES[:3]:
        if not (ROOT / "models" / name).exists():
            problems.append(f"нет models/{name}")
    if problems:
        raise SystemExit("✗ Проверка не пройдена: " + "; ".join(problems))
    print("• Артефакты модели на месте: " + ", ".join(MODEL_FILES))

    if run_tests:
        print("• Автотесты (pytest -q) …")
        result = subprocess.run([sys.executable, "-m", "pytest", "-q"], cwd=ROOT)
        if result.returncode != 0:
            raise SystemExit("✗ Автотесты не прошли — сборка остановлена (есть --skip-tests)")

    if refresh_snapshot or not SNAPSHOT.exists():
        print("• Собираю демо-снимок БД …")
        result = subprocess.run(
            [sys.executable, str(ROOT / "scripts" / "make_demo_snapshot.py")], cwd=ROOT)
        if result.returncode != 0 or not SNAPSHOT.exists():
            raise SystemExit("✗ Не удалось собрать демо-снимок data/snapshots/demo_start.db")
    print(f"• Демо-снимок: {SNAPSHOT.relative_to(ROOT)} ({_mb(SNAPSHOT.stat().st_size)})")
    if not BASELINE.exists():
        print("! Baseline data/raw/hotel_bookings.csv не найден — дообучение в поставке пойдёт "
              "только по исходам отеля (≥100; в снимке 120), метрики будут отличаться от сценария.")


def _console() -> None:
    """UTF-8 в консоли и при перенаправлении вывода: русский текст не превращается в кракозябры."""
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)
        except (AttributeError, ValueError):
            pass


def main(argv=None) -> int:
    _console()
    parser = argparse.ArgumentParser(
        description="Сборка портативной демо-версии (Windows embeddable Python + проект).")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT,
                        help="каталог поставки (по умолчанию dist/nika_demo)")
    parser.add_argument("--embed-zip", type=Path, default=None,
                        help="готовый python-3.11.9-embed-amd64.zip (иначе скачать/кэш)")
    parser.add_argument("--embed-sha256", default=None,
                        help="ожидаемый SHA256 embeddable zip (проверка целостности)")
    parser.add_argument("--no-install", action="store_true",
                        help="без Python и пакетов: только состав поставки (проверка сборки)")
    parser.add_argument("--no-zip", action="store_true", help="не упаковывать zip-архив")
    parser.add_argument("--skip-tests", action="store_true", help="не запускать pytest")
    parser.add_argument("--refresh-snapshot", action="store_true",
                        help="пересобрать демо-снимок БД перед сборкой")
    parser.add_argument("--dry-run", action="store_true",
                        help="только проверки и план, ничего не записывать")
    args = parser.parse_args(argv)

    out = args.out if args.out.is_absolute() else ROOT / args.out
    print("=== Портативная демо-сборка «Ника» ===")
    preflight(run_tests=not args.skip_tests, refresh_snapshot=args.refresh_snapshot)
    if args.dry_run:
        mode = "без Python/пакетов" if args.no_install else f"Python {PY_VERSION} embeddable + пакеты"
        print(f"• План: {out} ({mode}); zip: {'нет' if args.no_zip else 'да'}")
        print("  dry-run: файлы не создаются")
        return 0

    _remove_out(out)
    _ensure_dir(out)
    copy_project(out)
    if not args.no_install:
        embed = fetch_embed_zip(args.embed_zip, args.embed_sha256)
        install_python(out, embed)
    write_readme_txt(out)
    print(f"• Готово: {out} — {_mb(_dir_size(out))}")
    if not args.no_zip:
        make_zip(out)
    print("• Запуск на целевом ПК: скопировать папку на диск и выполнить demo.bat")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
