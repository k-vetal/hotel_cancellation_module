"""Тесты сборщика портативной демо-версии (scripts/build_portable.py).

Проверяются чистые функции (без скачивания Python и запуска pip): состав
python311._pth и фильтр каталогов models/v{n} (бэкапы не должны попадать в нумерацию).
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
_SPEC = importlib.util.spec_from_file_location("build_portable", ROOT / "scripts" / "build_portable.py")
portable = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(portable)


def test_pth_enables_site_and_site_packages():
    lines = portable._pth_lines()
    assert lines[0] == "python311.zip"
    assert r"Lib\site-packages" in lines
    assert lines[-1] == "import site"


def test_version_dir_filter_skips_backups():
    assert portable._is_version_dir("v1") is True
    assert portable._is_version_dir("v12") is True
    assert portable._is_version_dir("v1.0-backup_20261217_135848") is False
    assert portable._is_version_dir("current") is False


def test_requirements_files_are_ascii():
    """pip читает requirements в локали ОС (cp1251 на русской Windows) — только ASCII."""
    for name in ("requirements.txt", "requirements-dev.txt"):
        (ROOT / name).read_text(encoding="ascii")
