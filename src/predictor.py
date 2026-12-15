"""Интеллектуальный модуль прогнозирования вероятности отмены бронирования.

Исправленная версия (после практики):
 - порядок признаков фиксируется артефактом feature_columns.pkl (устранен баг
   рассогласования: ранее вектор строился через list(dict.values()));
 - единая шкала риска 0.70 / 0.30 (ранее в коде был порог 0.40);
 - батч-режим predict(list[dict]);
 - устойчивость к отсутствующим полям (reindex c fill_value=0);
 - SHAP-вкладки (локальные топ-факторы per-booking).
"""
from __future__ import annotations

import json
import logging
from pathlib import Path

import joblib
import pandas as pd

logger = logging.getLogger("cancellation_predictor")

HIGH_RISK = 0.70   # > 0.70 — Высокий
MED_RISK = 0.30    # 0.30–0.70 — Средний, < 0.30 — Низкий

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"


def resolve_models_dir() -> Path:
    """Каталог активных артефактов: models/current (после дообучения) либо models/.

    Версионирование — папками models/v{n}/ + models/current (CONTEXT.md, п.2.2).
    """
    current = MODELS_DIR / "current"
    return current if (current / "xgb_model.pkl").exists() else MODELS_DIR


def engineer_features(b: dict) -> dict:
    """Публичная функция инженерии признаков (используется также при дообучении)."""
    b = dict(b)
    b["total_guests"] = (b.get("adults", 0) + b.get("children", 0) + b.get("babies", 0))
    b["total_nights"] = (b.get("stays_in_weekend_nights", 0) + b.get("stays_in_week_nights", 0))
    b["has_previous_cancellations"] = int(b.get("previous_cancellations", 0) > 0)
    b["has_special_requests"] = int(b.get("total_of_special_requests", 0) > 0)
    return b


class CancellationPredictor:
    """Прогнозирует вероятность отмены по «сырым» параметрам брони."""

    def __init__(self,
                 model_path: Path | None = None,
                 encoders_path: Path | None = None,
                 columns_path: Path | None = None):
        self._paths = {
            "model": Path(model_path) if model_path else None,
            "encoders": Path(encoders_path) if encoders_path else None,
            "columns": Path(columns_path) if columns_path else None,
        }
        self.reload()

    def reload(self) -> None:
        """(Пере)загрузка артефактов — используется после принятия новой версии."""
        models_dir = resolve_models_dir()
        model_path = self._paths["model"] or models_dir / "xgb_model.pkl"
        encoders_path = self._paths["encoders"] or models_dir / "label_encoders.pkl"
        columns_path = self._paths["columns"] or models_dir / "feature_columns.pkl"

        self.model = joblib.load(model_path)
        self.encoders: dict = joblib.load(encoders_path)
        # Единый порядок признаков — единственный источник истины
        self.feature_order: list[str] = joblib.load(columns_path)

        meta_path = models_dir / "model_meta.json"
        self.meta: dict = {}
        if meta_path.exists():
            self.meta = json.loads(meta_path.read_text(encoding="utf-8"))
        self.meta.setdefault("version", "v1.0")
        self.meta["artifacts_dir"] = str(models_dir)

        # SHAP-объяснитель пересоздаётся под новую модель (ленивая инициализация)
        self._shap_explainer = None

    @property
    def shap_explainer(self):
        """Ленивое создание SHAP TreeExplainer."""
        if self._shap_explainer is None:
            import shap

            self._shap_explainer = shap.TreeExplainer(self.model)
        return self._shap_explainer

    # ---------- подготовка данных ----------
    def _to_frame(self, bookings: list[dict]) -> pd.DataFrame:
        rows = [engineer_features(b) for b in bookings]
        df = pd.DataFrame(rows).reindex(columns=self.feature_order, fill_value=0)
        for col, enc in self.encoders.items():
            if col not in df.columns:
                continue
            known = set(enc.classes_.tolist())
            df[col] = df[col].astype(str)
            mask_unknown = ~df[col].isin(known)
            if mask_unknown.any():
                unknown_vals = df.loc[mask_unknown, col].unique().tolist()
                logger.warning("Неизвестные категории в '%s': %s — заменены на '%s'",
                               col, unknown_vals, enc.classes_[0])
                df.loc[mask_unknown, col] = enc.classes_[0]
            df[col] = enc.transform(df[col])
        return df

    # ---------- инференс ----------
    def predict(self, bookings: list[dict] | dict) -> list[dict]:
        """Прогноз для одной заявки или батча."""
        if isinstance(bookings, dict):
            bookings = [bookings]
        proba = self.model.predict_proba(self._to_frame(bookings))[:, 1]
        results = []
        for p in proba:
            p = float(p)
            risk = "Высокий" if p > HIGH_RISK else ("Средний" if p > MED_RISK else "Низкий")
            results.append({
                "probability": round(p, 4),
                "risk_level": risk,
                "model_version": self.meta.get("version", "unknown"),
            })
        return results

    def top_factors_global(self, n: int = 5) -> list[dict]:
        """Глобальная важность признаков (для карточки заявки до внедрения SHAP)."""
        try:
            importances = self.model.feature_importances_
        except Exception:
            return []
        pairs = sorted(zip(self.feature_order, importances),
                       key=lambda x: x[1], reverse=True)[:n]
        return [{"feature": f, "importance": round(float(v), 4)} for f, v in pairs]

    def top_factors_local(self, booking: dict, n: int = 5) -> list[dict]:
        """Локальные топ-факторы для одной заявки через SHAP.

        Возвращает список признаков с их вкладом (shap value) в вероятность отмены.
        Положительный вклад — увеличивает вероятность отмены, отрицательный — уменьшает.
        """
        try:
            df = self._to_frame([booking])
            shap_values = self.shap_explainer.shap_values(df)
            if isinstance(shap_values, list):
                shap_values = shap_values[1]
            sv = shap_values[0]
            pairs = sorted(zip(self.feature_order, sv),
                           key=lambda x: abs(x[1]), reverse=True)[:n]
            return [
                {
                    "feature": f,
                    "shap_value": round(float(v), 4),
                    "impact": "увеличивает риск" if v > 0 else "уменьшает риск",
                }
                for f, v in pairs
            ]
        except Exception as e:
            logger.warning("SHAP не удалось вычислить: %s", e)
            return []
