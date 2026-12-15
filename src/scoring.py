"""Скоринг заявок через REST-модуль (HTTP) + запись рекомендаций и истории.

Панель оператора НЕ импортирует модель напрямую (CONTEXT.md, п.2.1):
она отправляет батч заявок в POST /predict и сохраняет результат в БД.

Модуль отвечает за:
 - преобразование строки таблицы bookings в признаки модели;
 - формирование рекомендации администратору по уровню риска;
 - сохранение прогноза в bookings и историю пересчётов в predictions.
"""
from __future__ import annotations

import json
from typing import Any

import requests

from src.database import get_setting, now_iso

RECOMMENDATIONS = {
    "Высокий": "Звонок гостю + запросить предоплату / предложить невозвратный тариф",
    "Средний": "Письмо-напоминание за 7 дней до заезда",
    "Низкий": "Стандартный процесс бронирования",
}


def _agent_value(value: Any) -> str:
    """Агент в шкале датасета: числовой код приводится к виду «240.0»."""
    if value in (None, "", 0, "0", "0.0"):
        return "0"
    try:
        return str(float(value))
    except (TypeError, ValueError):
        return "0"


def features_from_row(row: Any) -> dict:
    """Строка bookings -> словарь признаков модели (имена как в датасете)."""
    r = dict(row)
    return {
        "hotel": r.get("hotel") or "Resort Hotel",
        "lead_time": int(r.get("lead_time") or 0),
        "stays_in_weekend_nights": int(r.get("stays_in_weekend_nights") or 0),
        "stays_in_week_nights": int(r.get("stays_in_week_nights") or 1),
        "adults": int(r.get("adults") or 1),
        "children": int(r.get("children") or 0),
        "babies": int(r.get("babies") or 0),
        "country": r.get("country") or "PRT",
        "market_segment": r.get("market_segment") or "Direct",
        "distribution_channel": r.get("distribution_channel") or "Direct",
        "deposit_type": r.get("deposit_type") or "No Deposit",
        "adr": float(r.get("adr") or 0.0),
        "reserved_room_type": r.get("reserved_room_type") or "A",
        "total_of_special_requests": int(r.get("special_requests") or 0),
        "is_repeated_guest": int(r.get("is_repeated_guest") or 0),
        "previous_cancellations": int(r.get("previous_cancellations") or 0),
        "booking_changes": int(r.get("booking_changes") or 0),
        "required_car_parking_spaces": int(r.get("parking_spaces") or 0),
        "agent": _agent_value(r.get("agent")),
        "customer_type": r.get("customer_type") or "Transient",
    }


def recommendation_for(risk_level: str) -> str:
    """Рекомендация администратору по уровню риска (замкнутый контур, п.8)."""
    return RECOMMENDATIONS.get(risk_level, RECOMMENDATIONS["Низкий"])


def risk_level_for(conn, probability: float) -> str:
    """Уровень риска по порогам из настроек оператора (settings.high_risk/medium_risk).

    Модуль отдаёт risk_level по порогам по умолчанию (0.70/0.30), а администратор
    может менять их в разделе «Настройки» — панель приводит бейджи, рекомендации
    и задачи к актуальным порогам, чтобы не было рассогласования (CONTEXT.md, п.2.3).
    """
    high = float(get_setting(conn, "high_risk", "0.70") or 0.70)
    medium = float(get_setting(conn, "medium_risk", "0.30") or 0.30)
    if probability > high:
        return "Высокий"
    if probability > medium:
        return "Средний"
    return "Низкий"


def _predict_batch(api_url: str, bookings: list[dict], timeout: int = 30) -> list[dict]:
    """POST /predict; ошибки сети/сервиса превращаем в RuntimeError для панели."""
    payload = [{"booking_id": b["booking_code"], "features": b["features"]} for b in bookings]
    try:
        resp = requests.post(f"{api_url}/predict", json=payload, timeout=timeout)
        resp.raise_for_status()
        return resp.json()
    except requests.RequestException as e:
        raise RuntimeError(f"ML-сервис недоступен: {e}") from e


def _save(conn, row_id: int, prediction: dict, write_history: bool) -> None:
    """Сохраняет прогноз в bookings и (опционально) в историю пересчётов."""
    risk_level = risk_level_for(conn, float(prediction["probability"]))
    conn.execute(
        "UPDATE bookings SET p_cancel=?, risk_level=?, model_version=?, risk_factors=?, "
        "recommendation=?, updated_at=? WHERE id=?",
        (prediction["probability"], risk_level, prediction.get("model_version"),
         json.dumps(prediction.get("top_factors") or [], ensure_ascii=False),
         recommendation_for(risk_level), now_iso(), row_id))
    if write_history:
        conn.execute(
            "INSERT INTO predictions (booking_id, p_cancel, risk_level, model_version, "
            "risk_factors, created_at) VALUES (?,?,?,?,?,?)",
            (row_id, prediction["probability"], risk_level,
             prediction.get("model_version"),
             json.dumps(prediction.get("top_factors") or [], ensure_ascii=False),
             now_iso()))


def score_rows(conn, api_url: str, rows, write_history: bool = True) -> int:
    """Скорит переданные строки заявок батчем; возвращает число обновлённых."""
    rows = list(rows)
    if not rows:
        return 0
    batch = [{"booking_code": r["booking_code"], "features": features_from_row(r)}
             for r in rows]
    predictions = _predict_batch(api_url, batch)
    for row, prediction in zip(rows, predictions):
        _save(conn, row["id"], prediction, write_history)
    conn.commit()
    return len(rows)


def score_pending(conn, api_url: str, limit: int = 200) -> int:
    """Скорит заявки без прогноза (после генерации) — заполняет бейджи риска."""
    rows = conn.execute(
        "SELECT * FROM bookings WHERE p_cancel IS NULL AND status IN ('new','confirmed') "
        "ORDER BY id LIMIT ?", (limit,)).fetchall()
    return score_rows(conn, api_url, rows, write_history=False)


def rescore_booking(conn, api_url: str, booking_code: str) -> dict | None:
    """Пересчёт прогноза одной заявки с записью в историю (карточка заявки)."""
    row = conn.execute("SELECT * FROM bookings WHERE booking_code=?",
                       (booking_code,)).fetchone()
    if row is None:
        return None
    score_rows(conn, api_url, [row], write_history=True)
    updated = conn.execute("SELECT p_cancel, risk_level, model_version, risk_factors, "
                           "recommendation FROM bookings WHERE id=?", (row["id"],)).fetchone()
    result = dict(updated)
    try:
        result["risk_factors"] = json.loads(result["risk_factors"] or "[]")
    except json.JSONDecodeError:
        result["risk_factors"] = []
    return result


def prediction_history(conn, booking_code: str, limit: int = 20) -> list[dict]:
    """История пересчётов риска для карточки заявки."""
    rows = conn.execute(
        "SELECT p.created_at, p.p_cancel, p.risk_level, p.model_version "
        "FROM predictions p JOIN bookings b ON b.id = p.booking_id "
        "WHERE b.booking_code=? ORDER BY p.id DESC LIMIT ?",
        (booking_code, limit)).fetchall()
    return [dict(r) for r in rows]
