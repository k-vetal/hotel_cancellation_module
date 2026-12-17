"""Тесты модуля: детерминизм, неизвестные категории, отсутствующие поля.

Требуют наличия обученных артефактов в models/ (обучение: notebooks/train_v1.ipynb / src/train.py).
"""
import pytest
from src.predictor import CancellationPredictor, HIGH_RISK, MED_RISK

BOOKING = {
    "hotel": "City Hotel", "lead_time": 180,
    "stays_in_weekend_nights": 1, "stays_in_week_nights": 4,
    "adults": 2, "children": 0, "babies": 0, "country": "PRT",
    "market_segment": "Online TA", "distribution_channel": "TA/TO",
    "deposit_type": "No Deposit", "adr": 95.0, "reserved_room_type": "A",
    "total_of_special_requests": 0, "is_repeated_guest": 0,
    "previous_cancellations": 2, "booking_changes": 0,
    "required_car_parking_spaces": 0, "agent": "9", "customer_type": "Transient",
}


@pytest.fixture(scope="module")
def predictor():
    return CancellationPredictor()


def test_determinism(predictor):
    r1 = predictor.predict(dict(BOOKING))
    r2 = predictor.predict(dict(BOOKING))
    assert r1[0]["probability"] == r2[0]["probability"]


def test_unknown_category_no_crash(predictor):
    b = dict(BOOKING, deposit_type="UnknownDeposit")
    r = predictor.predict(b)
    assert 0.0 <= r[0]["probability"] <= 1.0


def test_missing_fields_no_crash(predictor):
    b = {"lead_time": 10, "deposit_type": "No Deposit"}
    r = predictor.predict(b)
    assert 0.0 <= r[0]["probability"] <= 1.0


def test_risk_scale_consistency(predictor):
    b = dict(BOOKING, lead_time=330, previous_cancellations=5,
             total_of_special_requests=0)
    r = predictor.predict(b)[0]
    p = r["probability"]
    if p > HIGH_RISK:
        assert r["risk_level"] == "Высокий"
    elif p > MED_RISK:
        assert r["risk_level"] == "Средний"
    else:
        assert r["risk_level"] == "Низкий"
