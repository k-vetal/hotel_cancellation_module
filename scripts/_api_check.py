"""Проверка ML-сервиса: батч/одиночный прогноз, SHAP, fallback категорий, дообучение."""
import json
import time

import requests

API = "http://127.0.0.1:8001"

print("health:", requests.get(f"{API}/health", timeout=10).json())

row = {
    "hotel": "Resort Hotel", "lead_time": 200, "stays_in_weekend_nights": 1,
    "stays_in_week_nights": 3, "adults": 2, "children": 0, "babies": 0,
    "country": "PRT", "market_segment": "Online TA", "distribution_channel": "TA/TO",
    "deposit_type": "No Deposit", "adr": 120.0, "reserved_room_type": "A",
    "total_of_special_requests": 0, "is_repeated_guest": 0,
    "previous_cancellations": 0, "booking_changes": 0, "parking_spaces": 0,
    "agent": "240.0", "customer_type": "Transient",
}

batch = requests.post(f"{API}/predict", timeout=60,
                      json=[{"booking_id": "b1", "features": row},
                            {"booking_id": "b2", "features": row}]).json()
print("батч: ключей", list(batch[0].keys()), "| факторов", len(batch[0]["top_factors"]))
print("батч: факторы (глобальные):", json.dumps(batch[0]["top_factors"][:3],
                                                 ensure_ascii=False))

weird = dict(row, hotel="City Hotel", agent="9", country="ZZZ", market_segment="???")
single = requests.post(f"{API}/predict", timeout=60,
                       json=[{"booking_id": "w1", "features": weird}]).json()[0]
print("неизвестные категории: p =", single["probability"], "|", single["risk_level"])
print("локальные SHAP:", json.dumps(single["top_factors"], ensure_ascii=False))
print("есть shap_value:", all("shap_value" in f for f in single["top_factors"]))

safe = dict(row, lead_time=1, market_segment="Direct", distribution_channel="Direct",
            deposit_type="No Deposit", total_of_special_requests=3, is_repeated_guest=1,
            previous_cancellations=0, agent="0")
safe_pred = requests.post(f"{API}/predict", timeout=60,
                          json=[{"booking_id": "s1", "features": safe}]).json()[0]
print("«зелёная» заявка: p =", safe_pred["probability"], "|", safe_pred["risk_level"])

task = requests.post(f"{API}/retrain", timeout=30).json()
print("дообучение запущено:", task)
status = {}
for _ in range(120):
    status = requests.get(f"{API}/retrain/{task['task_id']}", timeout=30).json()
    if status.get("status") not in ("running", "started"):
        break
    time.sleep(1)
print("результат дообучения:", json.dumps(status, ensure_ascii=False))
print("health после:", requests.get(f"{API}/health", timeout=10).json())
print("API CHECK OK")
