"""Код для ЯЧЕЙКИ Jupyter-ноутбука (не запускать как скрипт!).

Сохраняет недостающие артефакты: порядок признаков и метаданные модели.
Выполни эту ячейку В КОНЦЕ ноутбука, после обучения модели, затем перенеси
все pkl в папку models/ проекта.
"""
code = r"""
import joblib, json, datetime

joblib.dump(model, "xgb_model.pkl")
joblib.dump(label_encoders, "label_encoders.pkl")
joblib.dump(X_train.columns.tolist(), "feature_columns.pkl")   # критично: порядок признаков!

metadata = {
    "version": "v1.0",
    "trained_at": datetime.datetime.now().isoformat(),
    "trained_on": "Hotel Booking Demand (Kaggle), 119390 rows",
    "params": {"n_estimators": 100, "max_depth": 5, "scale_pos_weight": True},
    "metrics": {"accuracy": 0.8561, "precision": 0.7774,
                "recall": 0.8572, "f1": 0.8154, "roc_auc": 0.9396},
}
with open("model_meta.json", "w", encoding="utf-8") as f:
    json.dump(metadata, f, ensure_ascii=False, indent=2)
print("Артефакты сохранены: xgb_model.pkl, label_encoders.pkl, feature_columns.pkl, model_meta.json")
"""
print(code)
