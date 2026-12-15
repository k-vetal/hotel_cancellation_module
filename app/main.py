"""REST-обертка интеллектуального модуля (FastAPI).

Модуль — самостоятельный компонент: панель оператора обращается к нему по HTTP,
имитируя интеграцию с произвольным PMS отеля.
Запуск: uvicorn app.main:app --port 8001
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

sys.path.append(str(Path(__file__).resolve().parent.parent))

from fastapi import FastAPI
from pydantic import BaseModel

from src import retrain
from src.predictor import CancellationPredictor

app = FastAPI(title="CancellationPredictor API")
predictor = CancellationPredictor()  # загружается один раз при старте


class BookingIn(BaseModel):
    booking_id: str
    features: dict[str, Any]


@app.post("/predict")
def predict(items: list[BookingIn]):
    """Прогноз отмены для батча заявок."""
    probs = predictor.predict([i.features for i in items])
    # SHAP-вкладки вычисляем только для одной заявки (локальные факторы)
    local_factors = None
    if len(items) == 1:
        local_factors = predictor.top_factors_local(items[0].features)
    return [
        {"booking_id": i.booking_id,
         **p,
         "top_factors": local_factors if local_factors else predictor.top_factors_global()}
        for i, p in zip(items, probs)
    ]


@app.post("/retrain")
def retrain_endpoint():
    """Запуск дообучения на накопленных размеченных исходах (async)."""
    task_id = retrain.start_retrain_async()
    return {"task_id": task_id, "status": "started"}


@app.get("/retrain/{task_id}")
def retrain_status_endpoint(task_id: str):
    """Статус задачи дообучения: running | promoted | rejected | skipped | error."""
    status = retrain.retrain_status(task_id)
    if status is None:
        return {"task_id": task_id, "status": "unknown"}
    if status.get("status") == "promoted":
        predictor.reload()  # принятая версия сразу становится активной
    return {"task_id": task_id, **status}


@app.post("/model/reload")
def model_reload_endpoint():
    """Перечитать артефакты активной версии (models/current) без перезапуска."""
    predictor.reload()
    return {"status": "ok", "model_version": predictor.meta.get("version"),
            "artifacts_dir": predictor.meta.get("artifacts_dir")}



@app.get("/model/info")
def model_info():
    return {"meta": predictor.meta, "top_factors": predictor.top_factors_global()}


@app.get("/health")
def health():
    return {"status": "ok", "model_version": predictor.meta.get("version", "unknown")}
