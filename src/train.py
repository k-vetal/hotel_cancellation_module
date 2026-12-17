"""Воспроизводимое обучение модели v1.0 на датасете Kaggle «Hotel Booking Demand».

Повторяет исходный ноутбук обучения:
  1. Загрузка CSV (data/raw/hotel_bookings.csv, 119 390 строк x 32 колонки).
  2. Очистка: удаляются утечки reservation_status / reservation_status_date и
     колонка company (>94% пропусков); пропуски children -> 0, country -> 'PRT',
     agent -> '0' (контракт модуля: строки '240.0' / '0', как в label_encoders).
  3. Инженерия признаков: total_guests, total_nights (как в src.predictor).
  4. Стратифицированный сплит train/test; LabelEncoder обучаются ТОЛЬКО на train,
     незнакомые категории теста заменяются на classes_[0] (fallback как в predictor).
  5. XGBoost: n_estimators=100, max_depth=5, scale_pos_weight = n_neg / n_pos,
     eval_metric=logloss, random_state=42.
  6. Метрики считаются из y_test (accuracy, precision, recall, f1, roc_auc) и
     сохраняются в model_meta.json вместе с md5 датасета и версиями библиотек.
  7. Артефакты: xgb_model.pkl, label_encoders.pkl, feature_columns.pkl,
     model_meta.json.

Запуск из корня проекта:
    py -m src.train                            # полный датасет -> models_repro/
    py -m src.train --out models --backup      # заменить активную модель (с бэкапом)
    py -m src.train --resort-only              # только Resort Hotel (40 060 строк)

Ноутбук с тем же конвейером: notebooks/train_v1.ipynb.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import shutil
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
import xgboost
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parent.parent
RAW_CSV = ROOT / "data" / "raw" / "hotel_bookings.csv"
MODELS_DIR = ROOT / "models"
DEFAULT_OUT = ROOT / "models_repro"

# Публичное зеркало датасета Kaggle «Hotel Booking Demand» (TidyTuesday, 2020-02-11)
DATASET_URL = ("https://raw.githubusercontent.com/rfordatascience/tidytuesday/master/"
               "data/2020/2020-02-11/hotels.csv")
DATASET_MD5 = "5bf588c5a949443e021fb7c847d31b27"

TARGET = "is_canceled"
# Утечки: известны только после завершения брони -> в признаки не попадают (CONTEXT.md, п.2.7)
LEAKAGE_COLUMNS = ["reservation_status", "reservation_status_date"]
# Колонки с >94% пропусков — удаляются (CONTEXT.md, п.1)
HIGH_MISSING_COLUMNS = ["company"]

# Контракт признаков: совпадает с models/feature_columns.pkl (проверяется тестом)
FEATURE_ORDER = [
    "hotel", "lead_time", "stays_in_weekend_nights", "stays_in_week_nights",
    "adults", "children", "babies", "country", "market_segment",
    "distribution_channel", "deposit_type", "adr", "reserved_room_type",
    "total_of_special_requests", "is_repeated_guest", "previous_cancellations",
    "booking_changes", "required_car_parking_spaces", "agent", "customer_type",
    "total_guests", "total_nights",
]
CATEGORICAL_COLUMNS = [
    "hotel", "country", "market_segment", "distribution_channel",
    "deposit_type", "reserved_room_type", "agent", "customer_type",
]
MODEL_PARAMS = {"n_estimators": 100, "max_depth": 5}

def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Инженерные признаки total_guests / total_nights (аналогично src.predictor)."""
    df = df.copy()
    df["children"] = df["children"].fillna(0)
    df["total_guests"] = df["adults"] + df["children"] + df["babies"]
    df["total_nights"] = df["stays_in_weekend_nights"] + df["stays_in_week_nights"]
    return df


def clean_raw(df: pd.DataFrame, resort_only: bool = False) -> pd.DataFrame:
    """Очистка сырого датасета: утечки, лишние колонки, пропуски, типы категорий."""
    df = df.copy()
    drop = [c for c in LEAKAGE_COLUMNS + HIGH_MISSING_COLUMNS if c in df.columns]
    df = df.drop(columns=drop)
    if resort_only:
        df = df[df["hotel"] == "Resort Hotel"].copy()
    # Пропуски датасета (CONTEXT.md, п.1): agent 16340, country 488, children 4
    df["children"] = df["children"].fillna(0).astype(int)
    df["country"] = df["country"].fillna("PRT")
    # agent в CSV — float (240.0) с пропусками; контракт модуля: строки '240.0' / '0'
    df["agent"] = df["agent"].map(lambda v: "0" if pd.isna(v) else f"{float(v):.1f}")
    for col in ("hotel", "market_segment", "distribution_channel", "deposit_type",
                "reserved_room_type", "customer_type"):
        df[col] = df[col].astype(str)
    return engineer_features(df)


def build_features(df: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray | None]:
    """X строго в порядке FEATURE_ORDER и вектор цели y (если колонка есть)."""
    missing = [c for c in FEATURE_ORDER if c not in df.columns]
    if missing:
        raise ValueError(f"В датасете нет признаков контракта: {missing}")
    X = df[FEATURE_ORDER].copy()
    y = df[TARGET].astype(int).values if TARGET in df.columns else None
    return X, y


def fit_encoders(X_train: pd.DataFrame, X_test: pd.DataFrame,
                 verbose: bool = False) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """LabelEncoder'ы fit ТОЛЬКО на train; незнакомые категории теста -> classes_[0]."""
    encoders: dict[str, LabelEncoder] = {}
    X_tr, X_te = X_train.copy(), X_test.copy()
    for col in CATEGORICAL_COLUMNS:
        enc = LabelEncoder().fit(X_tr[col].astype(str))
        known = set(enc.classes_.tolist())
        for part in (X_tr, X_te):
            values = part[col].astype(str)
            unknown = sorted(set(values) - known)
            mask_unknown = ~values.isin(known)
            if mask_unknown.any() and verbose:
                print(f"  [{col}] незнакомые категории {unknown} -> '{enc.classes_[0]}'")
            part[col] = enc.transform(values.where(~mask_unknown, enc.classes_[0]))
        encoders[col] = enc
    return X_tr, X_te, encoders


def train_xgb(X_train: pd.DataFrame, y_train, seed: int = 42) -> tuple[XGBClassifier, float]:
    """Обучение XGBoost с параметрами исходной v1.0; возвращает модель и scale_pos_weight."""
    n_pos = int((y_train == 1).sum())
    n_neg = int((y_train == 0).sum())
    spw = max(1.0, n_neg / max(1, n_pos))
    model = XGBClassifier(
        n_estimators=MODEL_PARAMS["n_estimators"],
        max_depth=MODEL_PARAMS["max_depth"],
        scale_pos_weight=spw,
        eval_metric="logloss",
        random_state=seed,
    )
    model.fit(X_train, y_train)
    return model, float(spw)


def evaluate(model: XGBClassifier, X_test: pd.DataFrame, y_test,
             threshold: float = 0.5) -> dict:
    """Метрики на holdout-тесте (считаются из y_test, ничего не зашито константами)."""
    proba = model.predict_proba(X_test)[:, 1]
    pred = (proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, pred, labels=[0, 1]).ravel()
    return {
        "accuracy": float(accuracy_score(y_test, pred)),
        "precision": float(precision_score(y_test, pred, zero_division=0)),
        "recall": float(recall_score(y_test, pred, zero_division=0)),
        "f1": float(f1_score(y_test, pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_test, proba)),
        "_confusion": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "_threshold": float(threshold),
    }


def load_and_prepare(csv_path: Path = RAW_CSV, *, resort_only: bool = False,
                     test_size: float = 0.2, seed: int = 42,
                     verbose: bool = False) -> dict:
    """Полный конвейер подготовки данных вплоть до закодированных матриц train/test."""
    csv_path = Path(csv_path)
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Не найден датасет: {csv_path}\n"
            "Скачайте «Hotel Booking Demand» (Kaggle) в data/raw/hotel_bookings.csv.\n"
            f"Публичное зеркало: {DATASET_URL} (md5 {DATASET_MD5})")
    md5 = hashlib.md5(csv_path.read_bytes()).hexdigest()
    raw = pd.read_csv(csv_path)
    df = clean_raw(raw, resort_only=resort_only)
    X, y = build_features(df)
    if y is None:
        raise ValueError("В датасете отсутствует целевая колонка 'is_canceled'")
    X_tr_raw, X_te_raw, y_tr, y_te = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=seed)
    X_tr, X_te, encoders = fit_encoders(X_tr_raw, X_te_raw, verbose=verbose)
    return {
        "raw": raw, "df": df, "X": X, "y": y,
        "X_tr": X_tr, "X_te": X_te, "y_tr": y_tr, "y_te": y_te,
        "encoders": encoders, "md5": md5, "csv_path": str(csv_path),
        "rows_raw": int(len(raw)), "rows_used": int(len(df)),
    }


def build_meta(prep: dict, *, model: XGBClassifier, resort_only: bool,
               test_size: float, seed: int, spw: float, metrics: dict) -> dict:
    """Метаданные прогона: датасет+md5, сплит, параметры, метрики, версии библиотек."""
    y, y_tr, y_te = prep["y"], prep["y_tr"], prep["y_te"]
    trained_on = f"Hotel Booking Demand (Kaggle), {prep['rows_raw']} rows"
    if resort_only:
        trained_on += " [filter: hotel=Resort Hotel]"
    top = sorted(zip(FEATURE_ORDER, model.feature_importances_),
                 key=lambda p: -p[1])[:5]
    return {
        "version": "v1.0",
        "trained_at": datetime.now().isoformat(timespec="seconds"),
        "trained_on": trained_on,
        "dataset": {
            "file": Path(prep["csv_path"]).name,
            "md5": prep["md5"],
            "rows_raw": prep["rows_raw"],
            "rows_used": prep["rows_used"],
            "cancel_rate": round(float(y.mean()), 6),
        },
        "split": {
            "test_size": test_size,
            "stratify": True,
            "random_state": seed,
            "n_train": int(len(y_tr)),
            "n_test": int(len(y_te)),
            "cancel_rate_train": round(float(y_tr.mean()), 6),
            "cancel_rate_test": round(float(y_te.mean()), 6),
        },
        "params": {
            "n_estimators": MODEL_PARAMS["n_estimators"],
            "max_depth": MODEL_PARAMS["max_depth"],
            "scale_pos_weight": spw,
        },
        "metrics": {k: metrics[k] for k in
                    ("accuracy", "precision", "recall", "f1", "roc_auc")},
        "confusion_matrix": metrics.get("_confusion"),
        "threshold": metrics.get("_threshold", 0.5),
        "top_features": [{"feature": f, "importance": round(float(v), 4)}
                         for f, v in top],
        "libs": {
            "python": platform.python_version(),
            "pandas": pd.__version__,
            "scikit-learn": sklearn.__version__,
            "xgboost": xgboost.__version__,
        },
    }


def save_artifacts(out_dir: Path, model: XGBClassifier, encoders: dict,
                   meta: dict, backup: bool = False) -> Path:
    """Сохранение 4 артефактов как в models/; при записи в models/ — бэкап старых."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    if backup and out.resolve() == MODELS_DIR.resolve():
        existing = [f for f in ("xgb_model.pkl", "label_encoders.pkl",
                                "feature_columns.pkl", "model_meta.json")
                    if (out / f).exists()]
        if existing:
            bdir = out / f"v1.0-backup_{datetime.now():%Y%m%d_%H%M%S}"
            bdir.mkdir(parents=True, exist_ok=True)
            for name in existing:
                shutil.copy2(out / name, bdir / name)
    joblib.dump(model, out / "xgb_model.pkl")
    joblib.dump(encoders, out / "label_encoders.pkl")
    joblib.dump(FEATURE_ORDER, out / "feature_columns.pkl")
    (out / "model_meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return out


def train_model(csv_path: Path = RAW_CSV, out_dir: Path | None = DEFAULT_OUT, *,
                resort_only: bool = False, test_size: float = 0.2, seed: int = 42,
                save: bool = True, backup: bool = False,
                verbose: bool = False) -> dict:
    """Полный прогон: подготовка -> обучение -> метрики -> (опц.) сохранение."""
    prep = load_and_prepare(csv_path, resort_only=resort_only,
                            test_size=test_size, seed=seed, verbose=verbose)
    model, spw = train_xgb(prep["X_tr"], prep["y_tr"], seed=seed)
    metrics = evaluate(model, prep["X_te"], prep["y_te"])
    meta = build_meta(prep, model=model, resort_only=resort_only,
                      test_size=test_size, seed=seed, spw=spw, metrics=metrics)
    if save and out_dir is not None:
        save_artifacts(out_dir, model, prep["encoders"], meta, backup=backup)
    return {"meta": meta, "model": model, "encoders": prep["encoders"],
            "metrics": metrics, "prep": prep}


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Воспроизводимое обучение модели v1.0 (Hotel Booking Demand)")
    parser.add_argument("--csv", type=Path, default=RAW_CSV,
                        help="путь к hotel_bookings.csv")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT,
                        help="каталог артефактов (по умолчанию models_repro/)")
    parser.add_argument("--resort-only", action="store_true",
                        help="обучить только на Resort Hotel (40 060 строк)")
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--backup", action="store_true",
                        help="при записи в models/ сохранить бэкап старых артефактов")
    parser.add_argument("--no-save", action="store_true",
                        help="не сохранять артефакты")
    args = parser.parse_args()

    res = train_model(args.csv, args.out, resort_only=args.resort_only,
                      test_size=args.test_size, seed=args.seed,
                      save=not args.no_save, backup=args.backup, verbose=True)
    meta = res["meta"]
    print(f"\ntrained_on: {meta['trained_on']}  (md5 {meta['dataset']['md5']})")
    print(f"split: train={meta['split']['n_train']} test={meta['split']['n_test']} "
          f"spw={meta['params']['scale_pos_weight']:.4f}")
    print("metrics:")
    for k in ("accuracy", "precision", "recall", "f1", "roc_auc"):
        print(f"  {k:>9}: {meta['metrics'][k]:.4f}")
    print(f"confusion: {meta['confusion_matrix']}")
    print("top-5 features:")
    for item in meta["top_features"]:
        print(f"  {item['feature']:<28} {item['importance']:.4f}")
    if not args.no_save:
        print(f"artifacts saved: {args.out}")


if __name__ == "__main__":
    main()



