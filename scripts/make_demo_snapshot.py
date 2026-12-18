"""Сборка чистого демо-снимка БД (data/snapshots/demo_start.db).

Снимок повторяет штатную подготовку стенда к защите: пустая база (схема,
настройки по умолчанию, bcrypt-пользователи, первая точка графика качества из
models/model_meta.json) + 120 закрытых заявок прошлых недель (seed_history.py,
зерно 42: 43 отмены, 77 заездов). Нужен для `py run.py --demo` / `--fresh` и
портативной сборки (scripts/build_portable.py): показ и сброс начинаются из
одинакового состояния.

Запуск: py scripts/make_demo_snapshot.py [--n 120] [--out data/snapshots/demo_start.db]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from src import database  # noqa: E402
import seed_history  # noqa: E402

DEFAULT_OUT = ROOT / "data" / "snapshots" / "demo_start.db"


def build_snapshot(n: int = 120, out: Path = DEFAULT_OUT) -> Path:
    """Создаёт снимок: временно переключает database.DB_PATH и наполняет историю."""
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        out.unlink()
    previous = database.DB_PATH
    database.DB_PATH = out  # connect()/init_db() читают DB_PATH из модуля src.database
    try:
        seed_history.main(n)
        with database.connect() as conn:
            stats = {
                "всего заявок": conn.execute("SELECT COUNT(*) FROM bookings").fetchone()[0],
                "отмен": conn.execute(
                    "SELECT COUNT(*) FROM bookings WHERE status='canceled'").fetchone()[0],
                "заездов": conn.execute(
                    "SELECT COUNT(*) FROM bookings WHERE status='checked_in'").fetchone()[0],
                "активных": conn.execute(
                    "SELECT COUNT(*) FROM bookings WHERE status IN ('new','confirmed')"
                ).fetchone()[0],
                "задач": conn.execute("SELECT COUNT(*) FROM tasks").fetchone()[0],
                "версий модели": conn.execute(
                    "SELECT COUNT(*) FROM model_versions").fetchone()[0],
                "история прогнозов": conn.execute(
                    "SELECT COUNT(*) FROM predictions").fetchone()[0],
            }
    finally:
        database.DB_PATH = previous

    shown = out.relative_to(ROOT) if out.resolve().is_relative_to(ROOT) else out
    print(f"• снимок: {shown} ({out.stat().st_size / 1024:.0f} КБ)")
    print("  состав: " + ", ".join(f"{key}={value}" for key, value in stats.items()))
    if stats["отмен"] + stats["заездов"] != n:
        raise SystemExit(f"✗ история наполнилась не полностью: {stats['отмен'] + stats['заездов']} из {n}")
    return out


def _console() -> None:
    """UTF-8 в консоли и при перенаправлении вывода: русский текст не превращается в кракозябры."""
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)
        except (AttributeError, ValueError):
            pass


def main(argv=None) -> int:
    _console()
    parser = argparse.ArgumentParser(description="Сборка чистого демо-снимка БД.")
    parser.add_argument("--n", type=int, default=120, help="сколько закрытых заявок в истории")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="куда сохранить снимок")
    args = parser.parse_args(argv)
    build_snapshot(args.n, args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
