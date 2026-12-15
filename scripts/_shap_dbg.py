import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))
import numpy as np
import shap

from src.predictor import CancellationPredictor

p = CancellationPredictor()
b = dict(hotel="City Hotel", lead_time=120, stays_in_weekend_nights=2,
         stays_in_week_nights=3, adults=2, children=0, babies=0, country="PRT",
         market_segment="Online TA", distribution_channel="TA/TO",
         deposit_type="No Deposit", adr=95.0, reserved_room_type="A",
         total_of_special_requests=0, is_repeated_guest=0,
         previous_cancellations=0, booking_changes=0,
         required_car_parking_spaces=0, agent="240", customer_type="Transient")
df = p._to_frame([b])
print("shap version:", shap.__version__)
exp = shap.TreeExplainer(p.model)
out = exp(df)
print("type:", type(out))
print("has values:", hasattr(out, "values"))
vals = out.values if hasattr(out, "values") else out
print("values type:", type(vals), "shape:", np.asarray(vals).shape)
print("local factors:", p.top_factors_local(b))
