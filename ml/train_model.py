"""
Train the AI Health Risk Prediction model.

Since a licensed patient-vitals dataset isn't bundled with this project,
this script generates a large synthetic dataset built from real clinical
reference ranges (WHO / AHA normal ranges for HR, BP, SpO2, temperature,
BMI, sleep, activity). Rows are labelled by a rule-based clinical scoring
function, then a RandomForestClassifier learns to reproduce + generalise
that scoring. This gives the app a real trained sklearn model (with real
feature_importances_ for Explainable AI) instead of hard-coded if/else.

Run:  python ml/train_model.py
Produces: ml/risk_model.joblib
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score
import joblib
import os

np.random.seed(42)
N = 12000

FEATURES = [
    "heart_rate", "bp_systolic", "bp_diastolic", "spo2", "temperature",
    "bmi", "sleep_hours", "steps_count", "water_intake", "age"
]

def generate_row():
    # 55% mostly-normal, 45% skewed abnormal so classes aren't degenerate
    normal = np.random.rand() < 0.55
    age = np.random.randint(18, 80)

    if normal:
        hr = np.random.normal(72, 8)
        sys_bp = np.random.normal(115, 8)
        dia_bp = np.random.normal(75, 6)
        spo2 = np.random.normal(97.5, 1.0)
        temp = np.random.normal(36.8, 0.3)
        bmi = np.random.normal(22.5, 2.2)
        sleep = np.random.normal(7.3, 0.8)
        steps = np.random.normal(8500, 1800)
        water = np.random.normal(2.4, 0.4)
    else:
        hr = np.random.normal(95, 18)
        sys_bp = np.random.normal(142, 20)
        dia_bp = np.random.normal(90, 12)
        spo2 = np.random.normal(93.5, 3.0)
        temp = np.random.normal(37.6, 0.9)
        bmi = np.random.normal(29, 5)
        sleep = np.random.normal(5.2, 1.4)
        steps = np.random.normal(3200, 2200)
        water = np.random.normal(1.3, 0.6)

    return {
        "heart_rate": max(35, hr),
        "bp_systolic": max(80, sys_bp),
        "bp_diastolic": max(50, dia_bp),
        "spo2": min(100, max(70, spo2)),
        "temperature": max(34.5, temp),
        "bmi": max(13, bmi),
        "sleep_hours": max(1, min(12, sleep)),
        "steps_count": max(0, steps),
        "water_intake": max(0.2, water),
        "age": age,
    }

def score_row(r):
    """Rule-based clinical points -> ground-truth label."""
    pts = 0
    if r["heart_rate"] > 100 or r["heart_rate"] < 50: pts += 2
    elif r["heart_rate"] > 90 or r["heart_rate"] < 58: pts += 1

    if r["bp_systolic"] >= 140 or r["bp_diastolic"] >= 90: pts += 2
    elif r["bp_systolic"] >= 130 or r["bp_diastolic"] >= 85: pts += 1

    if r["spo2"] < 92: pts += 3
    elif r["spo2"] < 95: pts += 1

    if r["temperature"] >= 38.0: pts += 2
    elif r["temperature"] >= 37.3: pts += 1

    if r["bmi"] >= 30: pts += 2
    elif r["bmi"] >= 25: pts += 1

    if r["sleep_hours"] < 5: pts += 2
    elif r["sleep_hours"] < 6.5: pts += 1

    if r["steps_count"] < 3000: pts += 1
    if r["water_intake"] < 1.5: pts += 1
    if r["age"] > 60: pts += 1

    if pts <= 1: return "Healthy"
    if pts <= 3: return "Low Risk"
    if pts <= 6: return "Moderate Risk"
    return "High Risk"

rows = [generate_row() for _ in range(N)]
df = pd.DataFrame(rows)
df["risk_level"] = df.apply(score_row, axis=1)

X = df[FEATURES]
y = df["risk_level"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

model = RandomForestClassifier(
    n_estimators=120, max_depth=8, min_samples_leaf=6,
    class_weight="balanced", random_state=42, n_jobs=-1
)
model.fit(X_train, y_train)

pred = model.predict(X_test)
print("Accuracy:", accuracy_score(y_test, pred))
print(classification_report(y_test, pred))

os.makedirs(os.path.dirname(__file__), exist_ok=True)
joblib.dump({"model": model, "features": FEATURES,
             "classes": list(model.classes_)},
            os.path.join(os.path.dirname(__file__), "risk_model.joblib"))
print("Saved -> ml/risk_model.joblib")
