"""Быстрый снимок состояния: baseline, заявки, размеченные исходы."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT))
from src.database import connect

print("baseline:", (ROOT / "data" / "raw" / "hotel_bookings.csv").exists())
c = connect()
print("всего заявок:", c.execute("SELECT COUNT(*) FROM bookings").fetchone()[0])
print("размечено:", c.execute(
    "SELECT COUNT(*) FROM bookings WHERE status IN "
    "('canceled','checked_in','no_show')").fetchone()[0])
print("задач:", c.execute("SELECT COUNT(*) FROM tasks").fetchone()[0])
print("версий модели:", c.execute("SELECT COUNT(*) FROM model_versions").fetchone()[0])
print("история прогнозов:", c.execute(
    "SELECT COUNT(*) FROM predictions").fetchone()[0])
c.close()
