import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))
import joblib

enc = joblib.load(Path("models/label_encoders.pkl"))
for k, v in enc.items():
    classes = list(v.classes_)
    print(k, "->", len(classes), classes[:8], "..." if len(classes) > 8 else "")
print("columns:", joblib.load(Path("models/feature_columns.pkl")))
