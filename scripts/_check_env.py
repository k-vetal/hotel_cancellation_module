"""Служебный скрипт: диагностика окружения проекта (версии пакетов, файлы).

Запуск: py scripts/_check_env.py
Результат: файл env_report.txt в корне проекта.
"""
from __future__ import annotations

import importlib
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "env_report.txt"

MODS = ["pandas", "numpy", "sklearn", "xgboost", "joblib", "fastapi", "uvicorn",
        "streamlit", "requests", "bcrypt", "apscheduler", "pytest", "shap",
        "plotly", "pydantic"]

lines: list[str] = []
lines.append(f"Python: {sys.version}")
lines.append(f"Executable: {sys.executable}")
lines.append("")
lines.append("--- Пакеты ---")
for m in MODS:
    try:
        mod = importlib.import_module(m)
        lines.append(f"{m:12s} OK   {getattr(mod, '__version__', '?')}")
    except Exception as e:  # noqa: BLE001
        lines.append(f"{m:12s} FAIL {type(e).__name__}: {e}")

lines.append("")
lines.append("--- Файлы проекта ---")
skip_dirs = {"__pycache__", ".git", ".venv", "venv", "node_modules"}
for dirpath, dirnames, filenames in os.walk(ROOT):
    dirnames[:] = [d for d in dirnames if d not in skip_dirs]
    for fn in sorted(filenames):
        p = Path(dirpath) / fn
        rel = p.relative_to(ROOT)
        try:
            size = p.stat().st_size
        except OSError:
            size = -1
        lines.append(f"{str(rel):60s} {size}")

OUT.write_text("\n".join(lines), encoding="utf-8")
print(f"Отчёт записан: {OUT}")
