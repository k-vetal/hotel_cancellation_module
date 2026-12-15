"""Интеграционный прогон: поднимает uvicorn (если не поднят) и прогоняет весь контур.

Результаты пишутся в integration.log (запуск — отдельным фоновым процессом).
"""
import subprocess
import sys
import time
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT))
LOG = ROOT / "integration.log"
API = "http://127.0.0.1:8001"


def log(msg: str) -> None:
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(str(msg) + "\n")


def wait_health(timeout: int = 120) -> bool:
    for _ in range(timeout):
        try:
            if requests.get(f"{API}/health", timeout=2).status_code == 200:
                return True
        except requests.RequestException:
            pass
        time.sleep(1)
    return False


def main() -> None:
    LOG.write_text("", encoding="utf-8")
    log("=== интеграционный прогон ===")
    proc = None
    server_up = wait_health(1)
    if not server_up:
        proc = subprocess.Popen(
            [sys.executable, "-m", "uvicorn", "app.main:app", "--port", "8001"],
            cwd=str(ROOT), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        server_up = wait_health(180)
    log(f"ML-сервис доступен: {server_up}")
    if not server_up:
        log("FAIL: сервис не поднялся")
        return

    from src.database import connect, init_db
    from src.generator import advance_bookings, generate_background, run_demo_scenario
    from src.scoring import prediction_history, rescore_booking, score_pending
    from src.tasks import close_task, ensure_tasks

    init_db()
    with connect() as c:
        log(f"заявок до: {c.execute('SELECT COUNT(*) FROM bookings').fetchone()[0]}")

    run_demo_scenario(5)
    generate_background(3)
    conn = connect()
    log(f"заявок после генерации: "
        f"{conn.execute('SELECT COUNT(*) FROM bookings').fetchone()[0]}")
    log(f"без прогноза: {conn.execute('SELECT COUNT(*) FROM bookings WHERE p_cancel IS NULL').fetchone()[0]}")

    scored = score_pending(conn, API)
    log(f"оценено через /predict: {scored}")

    row = conn.execute("SELECT booking_code, p_cancel, risk_level, model_version, "
                       "recommendation, risk_factors FROM bookings "
                       "WHERE p_cancel IS NOT NULL ORDER BY p_cancel DESC LIMIT 1").fetchone()
    log(f"макс. риск: {dict(row)}")

    res = rescore_booking(conn, API, row["booking_code"])
    log(f"пересчёт карточки: {res['risk_level']} p={res['p_cancel']:.4f} "
        f"факторов={len(res['risk_factors'])} "
        f"история={len(prediction_history(conn, row['booking_code']))}")

    log(f"задач создано: {ensure_tasks(conn)}")
    task = conn.execute("SELECT id FROM tasks WHERE status='open' LIMIT 1").fetchone()
    if task:
        close_task(conn, task["id"], "confirmed")
        log(f"задача {task['id']} закрыта")

    log(f"отменено при сдвиге на 30 суток: {advance_bookings(24 * 30)}")
    conn.close()

    log("--- /retrain ---")
    resp = requests.post(f"{API}/retrain", timeout=30).json()
    log(f"запуск: {resp}")
    task_id = resp["task_id"]
    status = {}
    for _ in range(120):
        time.sleep(2)
        status = requests.get(f"{API}/retrain/{task_id}", timeout=30).json()
        if status.get("status") != "running":
            break
    log(f"итог дообучения: {status}")

    log(f"reload: {requests.post(f'{API}/model/reload', timeout=60).json()}")
    info = requests.get(f"{API}/model/info", timeout=30).json()
    log(f"версия: {info['meta'].get('version')} | артефакты: "
        f"{info['meta'].get('artifacts_dir')} | факторов: {len(info.get('top_factors') or [])}")

    if proc is not None:
        proc.terminate()
    log("=== ГОТОВО ===")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:  # noqa: BLE001
        log(f"ОШИБКА: {type(e).__name__}: {e}")
