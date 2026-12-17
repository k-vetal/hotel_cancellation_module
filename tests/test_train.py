"""Тесты воспроизводимого обучения (src/train.py): очистка, признаки, энкодеры, метрики."""
from __future__ import annotations

import hashlib

import joblib
import numpy as np
import pandas as pd
import pytest

from src import train as T


def _raw_row(**overrides) -> dict:
    """Одна сырая строка датасета Kaggle «Hotel Booking Demand» (32 поля)."""
    row = {
        "hotel": "Resort Hotel", "is_canceled": 1, "lead_time": 30,
        "arrival_date_year": 2016, "arrival_date_month": "July",
        "arrival_date_week_number": 27, "arrival_date_day_of_month": 1,
        "stays_in_weekend_nights": 1, "stays_in_week_nights": 2,
        "adults": 2, "children": 0, "babies": 0, "meal": "BB",
        "country": "PRT", "market_segment": "Online TA",
        "distribution_channel": "TA/TO", "is_repeated_guest": 0,
        "previous_cancellations": 0, "previous_bookings_not_canceled": 0,
        "reserved_room_type": "A", "assigned_room_type": "A",
        "booking_changes": 0, "deposit_type": "No Deposit", "agent": 240.0,
        "company": np.nan, "days_in_waiting_list": 0,
        "customer_type": "Transient", "adr": 90.0,
        "required_car_parking_spaces": 0, "total_of_special_requests": 1,
        "reservation_status": "Canceled",
        "reservation_status_date": "2016-07-01",
    }
    row.update(overrides)
    return row


def test_clean_raw_removes_leakage_and_fills_missing():
    raw = pd.DataFrame([
        _raw_row(children=np.nan, country=np.nan, agent=np.nan, is_canceled=1),
        _raw_row(hotel="City Hotel", adults=2, children=1, babies=1,
                 stays_in_weekend_nights=2, stays_in_week_nights=3, is_canceled=0),
    ])
    df = T.clean_raw(raw)
    # утечки и company (>94% пропусков) удалены
    for col in T.LEAKAGE_COLUMNS + T.HIGH_MISSING_COLUMNS:
        assert col not in df.columns
    # пропуски заполнены по контракту модуля
    assert df.loc[0, "children"] == 0
    assert df.loc[0, "country"] == "PRT"
    assert df.loc[0, "agent"] == "0"
    assert df.loc[1, "agent"] == "240.0"
    # инженерные признаки посчитаны
    assert df.loc[0, "total_guests"] == 2
    assert df.loc[1, "total_guests"] == 4
    assert df.loc[0, "total_nights"] == 3
    assert df.loc[1, "total_nights"] == 5


def test_clean_raw_resort_only_filters_hotel():
    raw = pd.DataFrame([_raw_row(), _raw_row(hotel="City Hotel"),
                        _raw_row(hotel="City Hotel")])
    df = T.clean_raw(raw, resort_only=True)
    assert len(df) == 1
    assert set(df["hotel"]) == {"Resort Hotel"}


def test_feature_order_matches_active_artifact():
    artifact = joblib.load(T.MODELS_DIR / "feature_columns.pkl")
    assert T.FEATURE_ORDER == list(artifact)


def test_encoders_fit_on_train_and_fallback_for_unseen():
    train_values = ["PRT", "PRT", "ESP", "ESP"]
    X_tr = pd.DataFrame({col: train_values for col in T.CATEGORICAL_COLUMNS})
    X_te = pd.DataFrame({col: ["PRT", "ZZZ", "ESP", "PRT"]
                        for col in T.CATEGORICAL_COLUMNS})
    Xtr, Xte, encoders = T.fit_encoders(X_tr, X_te)
    country = encoders["country"]
    # энкодер обучен только на train: 'ZZZ' не попал в классы
    assert "ZZZ" not in set(country.classes_.tolist())
    assert set(country.classes_.tolist()) == {"PRT", "ESP"}
    # fallback: незнакомая категория закодирована как classes_[0] ('ESP')
    assert int(Xte.loc[1, "country"]) == int(country.transform([country.classes_[0]])[0])
    assert int(Xte.loc[0, "country"]) == int(country.transform(["PRT"])[0])
    # нечисловые категории закодированы и в train
    assert Xtr["country"].dtype.kind in "iu"


class _StubModel:
    def __init__(self, proba: np.ndarray):
        self._proba = proba

    def predict_proba(self, X) -> np.ndarray:
        return np.column_stack([1.0 - self._proba, self._proba])


def test_evaluate_metrics_are_computed_from_y_test():
    y_test = np.array([0, 0, 1, 1])
    proba = np.array([0.1, 0.8, 0.9, 0.2])
    metrics = T.evaluate(_StubModel(proba), pd.DataFrame({"x": range(4)}), y_test)
    assert metrics["_confusion"] == {"tn": 1, "fp": 1, "fn": 1, "tp": 1}
    assert metrics["_threshold"] == pytest.approx(0.5)
    assert metrics["accuracy"] == pytest.approx(0.5)
    assert metrics["precision"] == pytest.approx(0.5)
    assert metrics["recall"] == pytest.approx(0.5)
    assert metrics["f1"] == pytest.approx(0.5)
    assert metrics["roc_auc"] == pytest.approx(0.75)


def test_train_model_end_to_end_on_synthetic_csv(tmp_path):
    rng = np.random.default_rng(0)
    rows = []
    for i in range(60):
        canceled = int(rng.random() < 0.4)
        rows.append(_raw_row(
            hotel="Resort Hotel" if i % 3 else "City Hotel",
            is_canceled=canceled,
            lead_time=int(rng.integers(0, 300)),
            adr=float(rng.uniform(40, 300)),
            country="PRT" if i % 2 else "GBR",
            reserved_room_type="A" if i % 4 else "D",
        ))
    csv_path = tmp_path / "mini.csv"
    pd.DataFrame(rows).to_csv(csv_path, index=False)

    out_dir = tmp_path / "out"
    res = T.train_model(csv_path, out_dir)
    meta = res["meta"]
    assert meta["dataset"]["rows_raw"] == 60
    assert meta["dataset"]["rows_used"] == 60
    assert meta["dataset"]["md5"] == hashlib.md5(csv_path.read_bytes()).hexdigest()
    assert meta["split"]["n_train"] == 48
    assert meta["split"]["n_test"] == 12
    assert meta["params"] == {
        "n_estimators": 100, "max_depth": 5,
        "scale_pos_weight": meta["params"]["scale_pos_weight"],
    }
    for key in ("accuracy", "precision", "recall", "f1", "roc_auc"):
        assert 0.0 <= meta["metrics"][key] <= 1.0
    names = {"xgb_model.pkl", "label_encoders.pkl", "feature_columns.pkl",
             "model_meta.json"}
    assert names <= {p.name for p in out_dir.iterdir()}
    assert joblib.load(out_dir / "feature_columns.pkl") == T.FEATURE_ORDER
