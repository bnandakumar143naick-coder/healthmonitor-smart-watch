import os
import joblib
import numpy as np
import pandas as pd

_MODEL_PATH = os.path.join(os.path.dirname(__file__), "..", "ml", "risk_model.joblib")
_bundle = None


def load_model():
    global _bundle
    if _bundle is None:
        if not os.path.exists(_MODEL_PATH):
            raise FileNotFoundError(
                "Model not found. Run `python ml/train_model.py` once before starting the app."
            )
        _bundle = joblib.load(_MODEL_PATH)
    return _bundle


def predict_risk(patient_data: dict):
    """
    patient_data must contain: heart_rate, bp_systolic, bp_diastolic, spo2,
    temperature, bmi, sleep_hours, steps_count, water_intake, age
    Returns: (predicted_class, probs_array, model_bundle)
    """
    bundle = load_model()
    features = bundle["features"]
    X = pd.DataFrame([[patient_data[f] for f in features]], columns=features)
    model = bundle["model"]
    probs = model.predict_proba(X)[0]
    pred_class = model.predict(X)[0]
    return pred_class, probs, bundle
