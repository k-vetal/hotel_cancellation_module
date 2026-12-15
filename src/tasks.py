"""Очередь задач администратора: автогенерация по риску и закрытие с результатом.

CONTEXT.md, п.8: > high_risk — звонок гостю + предоплата; 0.30…0.70 — напоминание
за 7 дней до заезда. Результат задачи: confirmed / canceled / no_answer.
"""
from __future__ import annotations

from src.database import get_setting, now_iso

TASK_BY_RISK = {"Высокий": "call", "Средний": "reminder"}
TASK_TITLES = {
    "call": "Звонок гостю + запросить предоплату",
    "reminder": "Письмо-напоминание за 7 дней до заезда",
    "offer_nonrefund": "Предложить невозвратный тариф",
}
TASK_RESULTS = ("confirmed", "canceled", "no_answer")


def ensure_tasks(conn) -> int:
    """Создаёт недостающие задачи для активных заявок с прогнозом."""
    high = float(get_setting(conn, "high_risk", "0.70") or 0.70)
    med = float(get_setting(conn, "medium_risk", "0.30") or 0.30)
    rows = conn.execute(
        "SELECT id, p_cancel FROM bookings WHERE status IN ('new','confirmed') "
        "AND p_cancel IS NOT NULL").fetchall()
    created = 0
    for r in rows:
        p = float(r["p_cancel"] or 0.0)
        if p > high:
            task_type = "call"
        elif p > med:
            task_type = "reminder"
        else:
            continue
        exists = conn.execute(
            "SELECT 1 FROM tasks WHERE booking_id=? AND status='open' AND task_type=?",
            (r["id"], task_type)).fetchone()
        if exists:
            continue
        conn.execute(
            "INSERT INTO tasks (booking_id, task_type, due_at, status, created_at) "
            "VALUES (?,?,date('now','+1 day'),'open',?)", (r["id"], task_type, now_iso()))
        created += 1
    conn.commit()
    return created


def close_task(conn, task_id: int, result: str) -> bool:
    """Закрывает задачу; «гость отменил/подтвердил» обновляет статус заявки."""
    task = conn.execute("SELECT booking_id FROM tasks WHERE id=?", (task_id,)).fetchone()
    if task is None:
        return False
    conn.execute("UPDATE tasks SET status='done', result=?, done_at=? WHERE id=?",
                 (result, now_iso(), task_id))
    if result == "canceled":
        conn.execute("UPDATE bookings SET status='canceled', outcome_at=?, updated_at=? "
                     "WHERE id=?", (now_iso(), now_iso(), task["booking_id"]))
        # остальные открытые задачи по этой заявке больше не нужны
        conn.execute("UPDATE tasks SET status='done', result='canceled', done_at=? "
                     "WHERE booking_id=? AND status='open' AND id<>?",
                     (now_iso(), task["booking_id"], task_id))
    elif result == "confirmed":
        conn.execute("UPDATE bookings SET status='confirmed', updated_at=? "
                     "WHERE id=? AND status='new'", (now_iso(), task["booking_id"]))
    conn.commit()
    return True
