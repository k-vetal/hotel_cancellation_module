"""Петля дообучения: накопленные исходы «Ники» + baseline-датасет → новая версия модели.

Этапы (CONTEXT.md, п.2.5):
 1. Выборка размеченных примеров из БД (canceled/no_show -> 1, checked_in -> 0).
 2. Смесь с baseline (data/raw/hotel_bookings.csv, если файл есть) с растущим весом данных отеля.
 3. Обучение XGBoost, валидация, сравнение с активной версией по ROC-AUC.
 4. Публикация models/v{n}/; при улучшении ROC-AUC версия продвигается в models/current.
 5. Запись метрик в model_versions и model_metrics (график качества по неделям).
"""
from __future__ import annotations

import json
import shutil
import threading
import uuid
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

from src.database import connect, iso_week, now_iso
from src.predictor import CancellationPredictor, engineer_features
from src.scoring import features_from_row
from src.train import clean_raw

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"
BASELINE_CSV = ROOT / "data" / "raw" / "hotel_bookings.csv"

# Статусы асинхронных задач дообучения (панель опрашивает их по task_id)
_JOBS: dict[str, dict] = {}



def collect_labeled() -> pd.DataFrame:
    """Размеченные примеры из БД."""
    with connect() as conn:
        rows = conn.execute(
            "SELECT *, CASE WHEN status IN ('canceled','no_show') THEN 1 ELSE 0 END AS label "
            "FROM bookings WHERE status IN ('canceled','checked_in','no_show')"
        ).fetchall()
    df = pd.DataFrame([dict(r) for r in rows])
    if not df.empty:
        df["label"] = df["label"].astype(int)
    return df


def load_baseline(csv_path: Path | None = None) -> pd.DataFrame | None:
    """Baseline-датасет: очистка как в src.train и целевая колонка `label`.

    CSV Kaggle содержит метку `is_canceled` и пропуски children/country/agent,
    поэтому перед смесью с исходами отеля строки проходят тот же `clean_raw`,
    что и при обучении v1.0 (утечки удаляются, пропуски заполняются по контракту).
    """
    path = Path(csv_path) if csv_path is not None else BASELINE_CSV
    if not path.exists():
        return None
    df = pd.read_csv(path)
    if "label" not in df.columns:
        if "is_canceled" not in df.columns:
            raise ValueError("В baseline-датасете нет колонки 'is_canceled' (или 'label')")
        df = clean_raw(df)
        df["label"] = df["is_canceled"].astype(int)
    return df


def prepare_xy(df: pd.DataFrame, feature_order: list[str], encoders: dict,
               from_db: bool = False):
    """Матрица признаков + метки; from_db — строки таблицы bookings (маппинг имён полей)."""
    rows = [engineer_features(features_from_row(r)) if from_db
            else engineer_features(dict(r)) for _, r in df.iterrows()]
    X = pd.DataFrame(rows).reindex(columns=feature_order, fill_value=0)
    for col, enc in encoders.items():
        if col in X.columns:
            values = X[col].astype(str)
            known = set(enc.classes_.tolist())
            X[col] = enc.transform(values.where(values.isin(known), enc.classes_[0]))
    return X, df["label"].values


def _next_version() -> int:
    """Следующий номер версии: максимум существующих models/v{n} + 1."""
    numbers = [int(p.name[1:]) for p in MODELS_DIR.glob("v*")
               if p.is_dir() and p.name[1:].isdigit()]
    return max(numbers, default=0) + 1


def _rel_path(path: Path) -> str:
    """Путь относительно корня проекта (POSIX-вид) — запись в БД не зависит от машины."""
    try:
        return path.relative_to(ROOT).as_posix()
    except ValueError:
        return str(path)


def _active_roc_auc() -> float | None:
    """ROC-AUC активной модели: models/current, иначе корневые артефакты models/."""
    for candidate in (MODELS_DIR / "current" / "model_meta.json",
                      MODELS_DIR / "model_meta.json"):
        if not candidate.exists():
            continue
        try:
            meta = json.loads(candidate.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            continue
        value = meta.get("metrics", {}).get("roc_auc")
        if value is not None:
            return float(value)
    return None


def _save_job_result(task_id: str, result: dict) -> None:
    job = _JOBS.setdefault(task_id, {})
    job.update(result)
    job["finished_at"] = now_iso()


def retrain_status(task_id: str) -> dict | None:
    """Состояние задачи дообучения для панели (прогресс + diff «было → стало»)."""
    return _JOBS.get(task_id)


def start_retrain_async() -> str:
    """Запуск дообучения в фоновом потоке; возвращает task_id."""
    task_id = uuid.uuid4().hex
    _JOBS[task_id] = {"status": "running", "started_at": now_iso()}
    threading.Thread(target=_run_job, args=(task_id,), daemon=True).start()
    return task_id


def _run_job(task_id: str) -> None:
    try:
        _save_job_result(task_id, _retrain_job())
    except Exception as e:  # noqa: BLE001 — статус ошибки должен вернуться в панель
        _save_job_result(task_id, {"status": "error", "error": str(e)})


def _retrain_job() -> dict:
    predictor = CancellationPredictor()
    hotel_df = collect_labeled()
    if hotel_df.empty:
        return {"status": "skipped",
                "reason": "Нет размеченных исходов — петля дообучения пока пуста"}

    # Без baseline-датасета модель должна опираться только на исходы отеля:
    # для устойчивой валидации нужно заметно больше примеров.
    has_baseline = BASELINE_CSV.exists()
    min_rows = 20 if has_baseline else 100
    if len(hotel_df) < min_rows:
        hint = ("" if has_baseline else
                "; baseline data/raw/hotel_bookings.csv не найден — ")
        return {"status": "skipped",
                "reason": f"Мало размеченных исходов ({len(hotel_df)} < {min_rows}){hint}"
                          "накопите больше закрытых заявок и повторите"}

    X_hotel, y_hotel = prepare_xy(hotel_df, predictor.feature_order,
                                  predictor.encoders, from_db=True)

    baseline = load_baseline()

    if baseline is not None and not baseline.empty:
        X_base, y_base = prepare_xy(baseline, predictor.feature_order, predictor.encoders)
        # вес данных отеля растет с накоплением: min(5.0, n_hotel/200)
        w_hotel = float(min(5.0, len(hotel_df) / 200))
        X = pd.concat([X_base, X_hotel], ignore_index=True)
        y = np.concatenate([y_base, y_hotel])
        weights = np.array([1.0] * len(X_base) + [w_hotel] * len(X_hotel))
    else:
        X, y, weights = X_hotel, y_hotel, np.ones(len(X_hotel))

    class_counts = np.bincount(np.asarray(y).astype(int), minlength=2)
    if class_counts.min() < 3:
        return {"status": "skipped",
                "reason": "В выборке слишком мало примеров каждого класса для валидации"}

    X_tr, X_te, y_tr, y_te, w_tr, _ = train_test_split(
        X, y, weights, test_size=0.2, stratify=y, random_state=42)

    n_pos = int((y_tr == 1).sum())
    n_neg = int((y_tr == 0).sum())
    model = XGBClassifier(n_estimators=100, max_depth=5,
                          scale_pos_weight=max(1.0, n_neg / max(1, n_pos)),
                          eval_metric="logloss", random_state=42)
    model.fit(X_tr, y_tr, sample_weight=w_tr)

    proba = model.predict_proba(X_te)[:, 1]
    pred = (proba >= 0.5).astype(int)
    metrics = {
        "accuracy": round(float(accuracy_score(y_te, pred)), 4),
        "precision": round(float(precision_score(y_te, pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_te, pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_te, pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_te, proba)), 4) if len(set(y_te)) > 1 else None,
    }

    # --- публикация версии: каталог создаётся ДО сравнения (аудит-след) ---
    version_num = _next_version()
    vdir = MODELS_DIR / f"v{version_num}"
    vdir.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, vdir / "xgb_model.pkl")
    joblib.dump(predictor.encoders, vdir / "label_encoders.pkl")
    joblib.dump(predictor.feature_order, vdir / "feature_columns.pkl")

    # Сравнение с активной версией по ROC-AUC (автоприятие новой версии)
    previous_auc = _active_roc_auc()
    new_auc = metrics.get("roc_auc")
    promoted = previous_auc is None or (new_auc is not None and new_auc > previous_auc)

    meta = {
        "version": f"v{version_num}",
        "trained_at": datetime.now().isoformat(timespec="seconds"),
        "n_train": int(len(X_tr)),
        "n_new": int(len(hotel_df)),
        "params": {"n_estimators": 100, "max_depth": 5},
        "metrics": metrics,
        "promoted": promoted,
        "previous_roc_auc": previous_auc,
    }
    (vdir / "model_meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    if promoted:  # продвигаем только если ROC-AUC вырос
        current = MODELS_DIR / "current"
        if current.exists():
            shutil.rmtree(current)
        shutil.copytree(vdir, current)

    with connect() as conn:
        if promoted:
            conn.execute("UPDATE model_versions SET is_current=0")
        conn.execute(
            "INSERT INTO model_versions (version, trained_at, n_train, n_new, "
            "metrics_json, is_current, path) VALUES (?,?,?,?,?,?,?)",
            (meta["version"], meta["trained_at"], meta["n_train"], meta["n_new"],
             json.dumps(metrics, ensure_ascii=False), int(promoted), _rel_path(vdir)))
        # точка графика качества по неделям
        conn.execute(
            "INSERT INTO model_metrics (week, version, trained_at, accuracy, precision, "
            "recall, f1, roc_auc, n_examples, is_promoted, created_at) "
            "VALUES (?,?,?,?,?,?,?,?,?,?,?)",
            (iso_week(meta["trained_at"]), meta["version"], meta["trained_at"],
             metrics["accuracy"], metrics["precision"], metrics["recall"],
             metrics["f1"], metrics["roc_auc"], meta["n_train"], int(promoted),
             now_iso()))
        conn.commit()

    return {
        "status": "promoted" if promoted else "rejected",
        "version": meta["version"],
        "metrics": metrics,
        "previous_roc_auc": previous_auc,
        "n_new": meta["n_new"],
        "path": _rel_path(vdir),
    }

