"""Наполнение истории «Ники» закрытыми заявками (демо петли дообучения).

Генерирует N синтетических заявок и сразу фиксирует исход (checked_in/canceled),
датируя их прошлыми неделями — как будто отель уже накопил историю заездов.
Это позволяет продемонстрировать дообучение без baseline-датасета
(data/raw/hotel_bookings.csv), которому нужно ≥100 размеченных исходов.

Запуск: py scripts/seed_history.py [N]      (по умолчанию 120)
"""
from __future__ import annotations

import random
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT))

from src.database import connect, init_db  # noqa: E402
from src.generator import _base_rates, _enabled_channels, gen_booking, insert_booking  # noqa: E402


def main(n: int = 120) -> None:
    init_db()
    rng = random.Random(42)  # фиксированное зерно — воспроизводимая демо-история
    with connect() as conn:
        rates = _base_rates(conn)
        channels = _enabled_channels(conn)

    created = {"canceled": 0, "checked_in": 0}
    with connect() as conn:
        for _ in range(n):
            b, label = gen_booking(rng, base_rates=rates, channels=channels)
            code = insert_booking(conn, b, label)  # статус new, коммит внутри
            status = "canceled" if label else "checked_in"
            days_ago = rng.randint(3, 90)
            stamp = (datetime.now(timezone.utc) - timedelta(days=days_ago)).isoformat(timespec="seconds")
            # планировщик отмен не должен трогать историю
            conn.execute(
                "UPDATE bookings SET status=?, created_at=?, updated_at=?, outcome_at=?, "
                "cancel_after_hours=NULL WHERE booking_code=?",
                (status, stamp, stamp, stamp, code))
            conn.commit()
            created[status] += 1

        labeled = conn.execute(
            "SELECT COUNT(*) c FROM bookings WHERE status IN ('canceled','checked_in','no_show')"
        ).fetchone()["c"]

    print(f"добавлено истории: {n} (отменено {created['canceled']}, "
          f"заездов {created['checked_in']})")
    print(f"всего размеченных исходов в БД: {labeled}")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 120)
