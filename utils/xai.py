"""
Explainable AI (XAI) + Root Cause Analysis + Personalized Recommendations.

Combines:
  1. The trained RandomForest's global feature_importances_ (model-level XAI)
  2. Per-patient deviation-from-normal scoring (instance-level explanation),
     which is how each abnormal parameter's *contribution* to this specific
     prediction is computed - a lightweight, dependency-free stand-in for
     SHAP that stays fully interpretable for a hackathon/academic demo.
"""

NORMAL_RANGES = {
    "heart_rate":   {"low": 60,  "high": 100, "unit": "bpm",   "label": "Heart Rate"},
    "bp_systolic":  {"low": 90,  "high": 130, "unit": "mmHg",  "label": "Systolic BP"},
    "bp_diastolic": {"low": 60,  "high": 85,  "unit": "mmHg",  "label": "Diastolic BP"},
    "spo2":         {"low": 95,  "high": 100, "unit": "%",     "label": "SpO\u2082"},
    "temperature":  {"low": 36.1,"high": 37.3,"unit": "\u00b0C","label": "Body Temperature"},
    "bmi":          {"low": 18.5,"high": 24.9,"unit": "",      "label": "BMI"},
    "sleep_hours":  {"low": 6.5, "high": 9,   "unit": "hrs",   "label": "Sleep Duration"},
    "steps_count":  {"low": 5000,"high": 20000,"unit": "steps","label": "Daily Steps"},
    "water_intake": {"low": 1.8, "high": 4,   "unit": "L",     "label": "Water Intake"},
}

ROOT_CAUSE_MAP = {
    "heart_rate":   "Elevated resting heart rate, often linked to stress, poor cardiovascular fitness, dehydration, caffeine/stimulant intake, or an underlying cardiac condition.",
    "bp_systolic":  "High blood pressure, commonly driven by excess sodium intake, chronic stress, insufficient physical activity, or early-stage hypertension.",
    "bp_diastolic": "Elevated diastolic pressure, associated with arterial stiffness, obesity, or uncontrolled hypertension.",
    "spo2":         "Reduced blood oxygen saturation, which can indicate respiratory inefficiency, poor circulation, sleep apnea, or lung/airway issues.",
    "temperature":  "Elevated body temperature suggesting a possible infection, inflammatory response, or early fever.",
    "bmi":          "BMI outside the healthy range, driven by an energy imbalance between calorie intake and physical activity over time.",
    "sleep_hours":  "Insufficient sleep, which impairs recovery, hormone regulation, and cardiovascular health, and compounds other risk factors.",
    "steps_count":  "Low physical activity level, a key contributor to weight gain, poor cardiovascular fitness, and metabolic risk.",
    "water_intake": "Inadequate hydration, which can affect heart rate, kidney function, temperature regulation, and cognitive performance.",
}

RECOMMENDATIONS = {
    "heart_rate":   {"category": "Lifestyle", "text": "Practice slow breathing/meditation for 10 minutes daily and reduce caffeine intake to help lower resting heart rate."},
    "bp_systolic":  {"category": "Diet", "text": "Reduce sodium intake (<2g/day), increase potassium-rich foods (bananas, leafy greens), and monitor BP daily."},
    "bp_diastolic": {"category": "Diet", "text": "Adopt a DASH-style diet, limit processed foods, and maintain a consistent light-exercise routine."},
    "spo2":         {"category": "Medical", "text": "Practice deep-breathing exercises and consult a doctor if SpO\u2082 remains below 95% consistently."},
    "temperature":  {"category": "Medical", "text": "Rest, stay hydrated, and monitor temperature every few hours; consult a doctor if fever persists beyond 24-48 hours."},
    "bmi":          {"category": "Exercise", "text": "Aim for 150 minutes/week of moderate exercise combined with a calorie-balanced diet to gradually normalize BMI."},
    "sleep_hours":  {"category": "Sleep", "text": "Maintain a consistent sleep schedule and aim for 7-9 hours; avoid screens 30 minutes before bed."},
    "steps_count":  {"category": "Exercise", "text": "Incorporate brisk 30-minute walks daily and take short movement breaks every hour."},
    "water_intake": {"category": "Water Intake", "text": "Increase water intake to at least 2.5-3L/day, spread evenly across the day."},
}

RISK_ORDER = ["Healthy", "Low Risk", "Moderate Risk", "High Risk"]


def _deviation_score(feature, value):
    """0 = perfectly normal, grows with distance outside the healthy range."""
    r = NORMAL_RANGES[feature]
    if r["low"] <= value <= r["high"]:
        return 0.0
    span = max(r["high"] - r["low"], 1e-6)
    if value < r["low"]:
        return (r["low"] - value) / span
    return (value - r["high"]) / span


def explain_prediction(patient_data: dict, model_bundle: dict, prediction_probs, predicted_class: str):
    """
    Returns a full XAI + root cause + recommendation payload for one prediction.
    patient_data: dict of the vitals features used for prediction (raw values)
    model_bundle: {"model", "features", "classes"} from joblib
    prediction_probs: predicted_proba array for this sample
    predicted_class: predicted risk label
    """
    model = model_bundle["model"]
    features = model_bundle["features"]
    classes = model_bundle["classes"]

    global_importance = dict(zip(features, model.feature_importances_))

    # instance-level contribution = global importance weighted by how abnormal
    # this specific patient's value is for that feature
    contributions = {}
    abnormal_params = []
    for f in features:
        if f not in NORMAL_RANGES:
            continue
        dev = _deviation_score(f, patient_data[f])
        contributions[f] = round(global_importance.get(f, 0) * (1 + dev), 4)
        if dev > 0:
            r = NORMAL_RANGES[f]
            abnormal_params.append({
                "feature": f,
                "label": r["label"],
                "value": round(patient_data[f], 2),
                "unit": r["unit"],
                "normal_range": f"{r['low']}\u2013{r['high']} {r['unit']}".strip(),
                "direction": "below" if patient_data[f] < r["low"] else "above",
                "severity": round(min(dev, 2.0), 2),
            })

    abnormal_params.sort(key=lambda x: x["severity"], reverse=True)

    # top contributing features overall (for the "feature importance" chart)
    top_features = sorted(contributions.items(), key=lambda x: x[1], reverse=True)[:6]
    feature_importance_list = [
        {"feature": NORMAL_RANGES.get(f, {}).get("label", f), "importance": round(v, 4)}
        for f, v in top_features
    ]

    confidence = float(max(prediction_probs)) * 100

    # root cause = the single most severe abnormal parameter
    if abnormal_params:
        main = abnormal_params[0]
        root_cause = {
            "main_issue": f"{main['label']} is {main['direction']} normal range ({main['value']} {main['unit']}, normal: {main['normal_range']})",
            "explanation": ROOT_CAUSE_MAP.get(main["feature"], "Deviation from healthy physiological range."),
            "contributing_factors": [
                f"{p['label']} {p['direction']} normal ({p['value']} {p['unit']})"
                for p in abnormal_params[1:4]
            ],
            "health_impact": _impact_statement(predicted_class),
        }
    else:
        root_cause = {
            "main_issue": "No abnormal parameters detected",
            "explanation": "All tracked vitals are within healthy reference ranges.",
            "contributing_factors": [],
            "health_impact": "Low health risk currently; maintain current habits.",
        }

    # recommendations from top 4 abnormal params, always include general ones if healthy
    recs = []
    seen_categories = set()
    for p in abnormal_params[:4]:
        rec = RECOMMENDATIONS.get(p["feature"])
        if rec and rec["category"] not in seen_categories:
            recs.append(rec)
            seen_categories.add(rec["category"])
    if not recs:
        recs = [
            {"category": "Lifestyle", "text": "Keep up your current routine - vitals are within healthy ranges."},
            {"category": "Exercise", "text": "Maintain at least 150 minutes of moderate activity weekly."},
        ]
    if predicted_class in ("Moderate Risk", "High Risk"):
        recs.append({"category": "Medical Consultation",
                      "text": "Consult a doctor to review these readings, especially if symptoms persist."})

    health_score = round(max(0, 100 - RISK_ORDER.index(predicted_class) * 25 -
                              sum(p["severity"] for p in abnormal_params[:3]) * 5), 1)

    return {
        "confidence": round(confidence, 1),
        "feature_importance": feature_importance_list,
        "abnormal_params": abnormal_params,
        "root_cause": root_cause,
        "recommendations": recs,
        "health_score": health_score,
    }


def _impact_statement(risk_level):
    return {
        "Healthy": "Minimal health impact. Vitals support normal daily function.",
        "Low Risk": "Mild strain on the body if left unaddressed over time.",
        "Moderate Risk": "Sustained abnormal readings may increase risk of cardiovascular or metabolic issues.",
        "High Risk": "Current readings indicate significant health risk and warrant prompt medical attention.",
    }.get(risk_level, "")
