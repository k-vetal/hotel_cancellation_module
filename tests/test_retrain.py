"""Тесты петли дообучения (src/retrain.py): чтение и очистка baseline-датасета."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src import retrain as R


def _baseline_row(**overrides) -> dict:
    """Сырая строка датасета Kaggle «Hotel Booking Demand» (метка is_canceled)."""
    row = {
        "hotel": "Resort Hotel", "is_canceled": 1, "lead_time": 30,
        "stays_in_weekend_nights": 1, "stays_in_week_nights": 2,
        "adults": 2, "children": np.nan, "babies": 0, "country": np.nan,
        "market_segment": "Online TA", "distribution_channel": "TA/TO",
        "is_repeated_guest": 0, "previous_cancellations": 0,
        "reserved_room_type": "A", "booking_changes": 0,
        "deposit_type": "No Deposit", "agent": np.nan,
        "company": np.nan, "customer_type": "Transient", "adr": 90.0,
        "required_car_parking_spaces": 0, "total_of_special_requests": 1,
        "reservation_status": "Canceled",
        "reservation_status_date": "2016-07-01",
    }
    row.update(overrides)
    return row


def test_load_baseline_maps_is_canceled_and_cleans(tmp_path):
    """CSV Kaggle содержит is_canceled; для дообучения нужна колонка label.

    Заодно baseline проходит ту же очистку, что и при обучении v1.0:
    утечки удалены, пропуски заполнены по контракту модуля.
    """
    csv_path = tmp_path / "hotel_bookings.csv"
    pd.DataFrame([
        _baseline_row(is_canceled=1),
        _baseline_row(is_canceled=0, country="PRT", agent=240.0, children=1),
    ]).to_csv(csv_path, index=False)

    df = R.load_baseline(csv_path)
    assert list(df["label"]) == [1, 0]
    # утечки и company (>94% пропусков) удалены
    for col in ("reservation_status", "reservation_status_date", "company"):
        assert col not in df.columns
    # пропуски заполнены как в src.train
    assert df.loc[0, "children"] == 0
    assert df.loc[0, "country"] == "PRT"
    assert df.loc[0, "agent"] == "0"
    assert df.loc[1, "agent"] == "240.0"
    # инженерные признаки контракта на месте
    assert df.loc[0, "total_guests"] == 2
    assert df.loc[0, "total_nights"] == 3


def test_load_baseline_missing_file_returns_none(tmp_path):
    assert R.load_baseline(tmp_path / "нет_файла.csv") is None


def test_load_baseline_raises_without_target_column(tmp_path):
    csv_path = tmp_path / "broken.csv"
    pd.DataFrame([{"hotel": "Resort Hotel", "adr": 90.0}]).to_csv(csv_path, index=False)
    with pytest.raises(ValueError):
        R.load_baseline(csv_path)


def test_rel_path_is_project_relative_posix():
    """В model_versions.path пишется models/v{n} (POSIX) — БД не зависит от машины."""
    assert R._rel_path(R.ROOT / "models" / "v3") == "models/v3"
    outside = R.ROOT.parent / "elsewhere" / "v3"
    assert R._rel_path(outside) == str(outside)
