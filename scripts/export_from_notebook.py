"""Код для ЯЧЕЙКИ Jupyter-ноутбука (устаревший экспорт артефактов, не запускать как скрипт!).

Актуальный воспроизводимый конвейер обучения — `notebooks/train_v1.ipynb` и
`src/train.py` (`py -m src.train`): там метрики считаются из `y_test`, а не
задаются константами, а порядок признаков берётся из `src.train.FEATURE_ORDER`.

Скрипт оставлен для совместимости со старыми ноутбуками, где уже есть переменные
`model`, `label_encoders`, `X_train`, `X_test`, `y_test`: ячейка ниже считает
метрики из тестовой выборки и сохраняет 4 артефакта в текущий каталог
(затем файлы переносятся в `models/` проекта).
"""
code = r"""
import json
from datetime import datetime
from pathlib import Path

import joblib
from sklearn.metrics import (accuracy_score, f1_score, precision_score,
                             recall_score, roc_auc_score)

out_dir = Path(".")
joblib.dump(model, out_dir / "xgb_model.pkl")
joblib.dump(label_encoders, out_dir / "label_encoders.pkl")
joblib.dump(X_train.columns.tolist(), out_dir / "feature_columns.pkl")  # порядок признаков!

# Метрики — только из тестовой выборки (не константы)
proba = model.predict_proba(X_test)[:, 1]
pred = (proba >= 0.5).astype(int)
metrics = {
    "accuracy": float(accuracy_score(y_test, pred)),
    "precision": float(precision_score(y_test, pred, zero_division=0)),
    "recall": float(recall_score(y_test, pred, zero_division=0)),
    "f1": float(f1_score(y_test, pred, zero_division=0)),
    "roc_auc": float(roc_auc_score(y_test, proba)),
}
metadata = {
    "version": "v1.0",
    "trained_at": datetime.now().isoformat(timespec="seconds"),
    "trained_on": "Hotel Booking Demand (Kaggle), 119390 rows",
    "params": {"n_estimators": 100, "max_depth": 5,
               "scale_pos_weight": float(model.get_params().get("scale_pos_weight", 1.0))},
    "metrics": metrics,
}
(out_dir / "model_meta.json").write_text(
    json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
print("Артефакты сохранены: xgb_model.pkl, label_encoders.pkl, "
      "feature_columns.pkl, model_meta.json")
"""
print(code)
