"""Смоук-тест всего контура: генерация → HTTP-скоринг → задачи → «время» → дообучение.

Запуск (нужен работающий ML-сервис на порту 8001):
    py scripts/_smoke_loop.py
"""
import sys
import time
from pathlib import Path

import requests

sys.path.append(str(Path(__file__).resolve().parent.parent))

from src.database import connect, init_db
from src.generator import advance_bookings, generate_background, run_demo_scenario
from src.scoring import prediction_history, rescore_booking, score_pending
from src.tasks import close_task, ensure_tasks

API = "http://127.0.0.1:8001"

init_db()
with connect() as conn:
    print("заявок до:", conn.execute("SELECT COUNT(*) FROM bookings").fetchone()[0])

run_demo_scenario(5)
generate_background(3)
conn = connect()
print("заявок после генерации:",
      conn.execute("SELECT COUNT(*) FROM bookings").fetchone()[0])
print("без прогноза:",
      conn.execute("SELECT COUNT(*) FROM bookings WHERE p_cancel IS NULL").fetchone()[0])

scored = score_pending(conn, API)
print("оценено через /predict:", scored)

row = conn.execute("SELECT booking_code, p_cancel, risk_level, model_version, "
                   "recommendation FROM bookings WHERE p_cancel IS NOT NULL "
                   "ORDER BY p_cancel DESC LIMIT 1").fetchone()
print("макс. риск:", dict(row))

res = rescore_booking(conn, API, row["booking_code"])
print("пересчёт карточки:", res["risk_level"], round(res["p_cancel"], 4),
      "| факторов:", len(res["risk_factors"]),
      "| история:", len(prediction_history(conn, row["booking_code"])))

print("задач создано:", ensure_tasks(conn))
task = conn.execute("SELECT id FROM tasks WHERE status='open' LIMIT 1").fetchone()
if task:
    close_task(conn, task["id"], "confirmed")
    print("задача", task["id"], "закрыта")

print("отменено при сдвиге на 30 суток:", advance_bookings(24 * 30))

print("--- дообучение /retrain ---")
resp = requests.post(f"{API}/retrain", timeout=30).json()
print("запуск:", resp)
task_id = resp["task_id"]
status = {}
for _ in range(90):
    time.sleep(2)
    status = requests.get(f"{API}/retrain/{task_id}", timeout=30).json()
    if status.get("status") != "running":
        break
print("итог:", status)

print("--- /model/reload ---")
print(requests.post(f"{API}/model/reload", timeout=60).json())
print("--- /model/info ---")
info = requests.get(f"{API}/model/info", timeout=30).json()
print("версия:", info["meta"].get("version"),
      "| артефакты:", info["meta"].get("artifacts_dir"),
      "| глобальных факторов:", len(info.get("top_factors") or []))
conn.close()
print("SMOKE OK")
