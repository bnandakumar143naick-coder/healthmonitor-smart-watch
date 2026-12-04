import os
import sqlite3
import json
from datetime import datetime
from functools import wraps

from flask import (Flask, render_template, request, redirect, url_for,
                    session, flash, jsonify, send_file, g)
from werkzeug.security import generate_password_hash, check_password_hash

from utils.predictor import predict_risk
from utils.xai import explain_prediction
from utils.pdf_report import build_health_report_pdf
from utils.alerts import check_emergency, send_email_alert

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(BASE_DIR, "database", "healthmonitor.db")
SCHEMA_PATH = os.path.join(BASE_DIR, "database", "schema.sql")

app = Flask(__name__)
app.secret_key = os.environ.get("SECRET_KEY", "lifetwin-dev-secret-change-me")


@app.template_filter("from_json")
def from_json_filter(value):
    return json.loads(value) if value else {}

# Optional SMTP config via environment variables (Phase 8 email alerts)
SMTP_CONFIG = {
    "host": os.environ.get("SMTP_HOST", "smtp.gmail.com"),
    "port": int(os.environ.get("SMTP_PORT", 587)),
    "username": os.environ.get("SMTP_USERNAME", ""),
    "password": os.environ.get("SMTP_PASSWORD", ""),
    "sender": os.environ.get("SMTP_SENDER", ""),
}


# ---------------------------------------------------------------- DB helpers
def get_db():
    if "db" not in g:
        g.db = sqlite3.connect(DB_PATH)
        g.db.row_factory = sqlite3.Row
        g.db.execute("PRAGMA foreign_keys = ON")
    return g.db


@app.teardown_appcontext
def close_db(exc=None):
    db = g.pop("db", None)
    if db is not None:
        db.close()


def init_db():
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    with open(SCHEMA_PATH) as f:
        conn.executescript(f.read())
    conn.commit()
    conn.close()


# ---------------------------------------------------------------- decorators
def login_required(role=None):
    def decorator(fn):
        @wraps(fn)
        def wrapper(*args, **kwargs):
            if "user_id" not in session:
                flash("Please log in to continue.", "warning")
                return redirect(url_for("login"))
            if role and session.get("role") != role:
                flash("You don't have access to that page.", "danger")
                return redirect(url_for("index"))
            return fn(*args, **kwargs)
        return wrapper
    return decorator


def calc_bmi(weight_kg, height_cm):
    if not weight_kg or not height_cm:
        return None
    h_m = height_cm / 100
    return round(weight_kg / (h_m ** 2), 1)


# ---------------------------------------------------------------- public pages
@app.route("/")
def index():
    return render_template("index.html")


@app.route("/about")
def about():
    return render_template("about.html")


@app.route("/contact", methods=["GET", "POST"])
def contact():
    if request.method == "POST":
        flash("Thanks for reaching out! Our team will get back to you shortly.", "success")
        return redirect(url_for("contact"))
    return render_template("contact.html")


# ---------------------------------------------------------------- auth
@app.route("/register", methods=["GET", "POST"])
def register():
    if request.method == "POST":
        db = get_db()
        name = request.form["name"].strip()
        email = request.form["email"].strip().lower()
        password = request.form["password"]
        role = request.form.get("role", "patient")
        age = request.form.get("age") or None
        gender = request.form.get("gender") or None
        phone = request.form.get("phone") or None
        height = request.form.get("height") or None
        specialization = request.form.get("specialization") or None
        emg_name = request.form.get("emergency_contact_name") or None
        emg_email = request.form.get("emergency_contact_email") or None

        existing = db.execute("SELECT id FROM users WHERE email=?", (email,)).fetchone()
        if existing:
            flash("An account with that email already exists.", "danger")
            return redirect(url_for("register"))

        db.execute(
            """INSERT INTO users (name, email, password_hash, role, age, gender, phone,
               height, specialization, emergency_contact_name, emergency_contact_email)
               VALUES (?,?,?,?,?,?,?,?,?,?,?)""",
            (name, email, generate_password_hash(password), role, age, gender, phone,
             height, specialization, emg_name, emg_email)
        )
        db.commit()
        flash("Account created! Please log in.", "success")
        return redirect(url_for("login"))
    return render_template("register.html")


@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        db = get_db()
        email = request.form["email"].strip().lower()
        password = request.form["password"]
        user = db.execute("SELECT * FROM users WHERE email=?", (email,)).fetchone()
        if user and check_password_hash(user["password_hash"], password):
            session["user_id"] = user["id"]
            session["name"] = user["name"]
            session["role"] = user["role"]
            flash(f"Welcome back, {user['name']}!", "success")
            if user["role"] == "doctor":
                return redirect(url_for("doctor_dashboard"))
            return redirect(url_for("patient_dashboard"))
        flash("Invalid email or password.", "danger")
        return redirect(url_for("login"))
    return render_template("login.html")


@app.route("/logout")
def logout():
    session.clear()
    flash("You've been logged out.", "success")
    return redirect(url_for("index"))


# ---------------------------------------------------------------- patient
@app.route("/patient/dashboard")
@login_required(role="patient")
def patient_dashboard():
    db = get_db()
    uid = session["user_id"]
    user = db.execute("SELECT * FROM users WHERE id=?", (uid,)).fetchone()
    records = db.execute(
        "SELECT * FROM health_records WHERE user_id=? ORDER BY recorded_at DESC LIMIT 30", (uid,)
    ).fetchall()
    latest_pred = db.execute(
        "SELECT * FROM predictions WHERE user_id=? ORDER BY created_at DESC LIMIT 1", (uid,)
    ).fetchone()
    pred_history = db.execute(
        "SELECT * FROM predictions WHERE user_id=? ORDER BY created_at DESC LIMIT 10", (uid,)
    ).fetchall()
    alert_history = db.execute(
        "SELECT * FROM alerts WHERE user_id=? ORDER BY created_at DESC LIMIT 10", (uid,)
    ).fetchall()

    return render_template(
        "patient_dashboard.html", user=user, records=records,
        latest_pred=latest_pred, pred_history=pred_history, alert_history=alert_history
    )


@app.route("/patient/health-data", methods=["GET", "POST"])
@login_required(role="patient")
def health_data_entry():
    db = get_db()
    uid = session["user_id"]
    user = db.execute("SELECT * FROM users WHERE id=?", (uid,)).fetchone()

    if request.method == "POST":
        f = request.form
        weight = float(f["weight"])
        height = user["height"] or float(f.get("height") or 170)
        bmi = calc_bmi(weight, height)

        cur = db.execute(
            """INSERT INTO health_records
               (user_id, heart_rate, bp_systolic, bp_diastolic, spo2, temperature,
                weight, bmi, sleep_hours, steps_count, calories_burned, water_intake)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?)""",
            (uid, float(f["heart_rate"]), float(f["bp_systolic"]), float(f["bp_diastolic"]),
             float(f["spo2"]), float(f["temperature"]), weight, bmi,
             float(f["sleep_hours"]), int(f["steps_count"]), float(f.get("calories_burned") or 0),
             float(f["water_intake"]))
        )
        db.commit()
        record_id = cur.lastrowid

        # update height on profile if provided fresh
        if f.get("height") and not user["height"]:
            db.execute("UPDATE users SET height=? WHERE id=?", (float(f["height"]), uid))
            db.commit()

        return redirect(url_for("ai_prediction", record_id=record_id))

    return render_template("health_data_entry.html", user=user)


@app.route("/patient/prediction/<int:record_id>")
@login_required(role="patient")
def ai_prediction(record_id):
    db = get_db()
    uid = session["user_id"]
    user = db.execute("SELECT * FROM users WHERE id=?", (uid,)).fetchone()
    record = db.execute(
        "SELECT * FROM health_records WHERE id=? AND user_id=?", (record_id, uid)
    ).fetchone()
    if not record:
        flash("Health record not found.", "danger")
        return redirect(url_for("patient_dashboard"))

    age = user["age"] or 30
    patient_data = {
        "heart_rate": record["heart_rate"], "bp_systolic": record["bp_systolic"],
        "bp_diastolic": record["bp_diastolic"], "spo2": record["spo2"],
        "temperature": record["temperature"], "bmi": record["bmi"] or 22,
        "sleep_hours": record["sleep_hours"], "steps_count": record["steps_count"],
        "water_intake": record["water_intake"], "age": age,
    }

    pred_class, probs, bundle = predict_risk(patient_data)
    explanation = explain_prediction(patient_data, bundle, probs, pred_class)

    db.execute(
        """INSERT INTO predictions (user_id, health_record_id, risk_level, confidence,
           health_score, feature_importance, abnormal_params, root_cause, recommendations)
           VALUES (?,?,?,?,?,?,?,?,?)""",
        (uid, record_id, pred_class, explanation["confidence"], explanation["health_score"],
         json.dumps(explanation["feature_importance"]), json.dumps(explanation["abnormal_params"]),
         json.dumps(explanation["root_cause"]), json.dumps(explanation["recommendations"]))
    )
    db.commit()
    pred_id = db.execute("SELECT last_insert_rowid() AS id").fetchone()["id"]

    # Phase 8: Emergency alerts
    triggered = check_emergency(patient_data, pred_class)
    for alert in triggered:
        db.execute(
            "INSERT INTO alerts (user_id, prediction_id, message, severity) VALUES (?,?,?,?)",
            (uid, pred_id, alert["message"], alert["severity"])
        )
        db.commit()
        if user["emergency_contact_email"]:
            send_email_alert(SMTP_CONFIG, user["emergency_contact_email"], user["name"], alert["message"])
        doctor = db.execute(
            """SELECT u.email FROM users u JOIN doctor_patient dp ON dp.doctor_id = u.id
               WHERE dp.patient_id=? LIMIT 1""", (uid,)
        ).fetchone()
        if doctor:
            send_email_alert(SMTP_CONFIG, doctor["email"], user["name"], alert["message"])

    return render_template(
        "ai_prediction.html", user=user, record=record,
        risk_level=pred_class, explanation=explanation, alerts=triggered
    )


@app.route("/patient/report/<int:record_id>")
@login_required(role="patient")
def health_report(record_id):
    db = get_db()
    uid = session["user_id"]
    record = db.execute(
        "SELECT * FROM health_records WHERE id=? AND user_id=?", (record_id, uid)
    ).fetchone()
    prediction = db.execute(
        "SELECT * FROM predictions WHERE health_record_id=? ORDER BY created_at DESC LIMIT 1", (record_id,)
    ).fetchone()
    if not record or not prediction:
        flash("No report available for this record yet.", "danger")
        return redirect(url_for("patient_dashboard"))

    alert_history = db.execute(
        "SELECT * FROM alerts WHERE user_id=? ORDER BY created_at DESC LIMIT 10", (uid,)
    ).fetchall()

    return render_template(
        "health_report.html", record=record, prediction=prediction,
        alert_history=alert_history
    )


@app.route("/patient/report/<int:record_id>/download")
@login_required(role="patient")
def download_report(record_id):
    db = get_db()
    uid = session["user_id"]
    user = db.execute("SELECT * FROM users WHERE id=?", (uid,)).fetchone()
    record = db.execute(
        "SELECT * FROM health_records WHERE id=? AND user_id=?", (record_id, uid)
    ).fetchone()
    prediction_row = db.execute(
        "SELECT * FROM predictions WHERE health_record_id=? ORDER BY created_at DESC LIMIT 1", (record_id,)
    ).fetchone()
    if not record or not prediction_row:
        flash("No report available.", "danger")
        return redirect(url_for("patient_dashboard"))

    alert_history = db.execute(
        "SELECT * FROM alerts WHERE user_id=? ORDER BY created_at DESC LIMIT 10", (uid,)
    ).fetchall()

    prediction = {
        "risk_level": prediction_row["risk_level"],
        "confidence": prediction_row["confidence"],
        "health_score": prediction_row["health_score"],
        "feature_importance": json.loads(prediction_row["feature_importance"]),
        "root_cause": json.loads(prediction_row["root_cause"]),
        "recommendations": json.loads(prediction_row["recommendations"]),
        "alert_history": [dict(a) for a in alert_history],
    }
    pdf_bytes = build_health_report_pdf(dict(user), dict(record), prediction)
    return send_file(
        __import__("io").BytesIO(pdf_bytes), mimetype="application/pdf",
        as_attachment=True, download_name=f"health_report_{record_id}.pdf"
    )


@app.route("/patient/profile", methods=["GET", "POST"])
@login_required(role="patient")
def patient_profile():
    db = get_db()
    uid = session["user_id"]
    if request.method == "POST":
        f = request.form
        db.execute(
            """UPDATE users SET name=?, age=?, gender=?, phone=?, height=?,
               emergency_contact_name=?, emergency_contact_email=? WHERE id=?""",
            (f["name"], f.get("age") or None, f.get("gender") or None, f.get("phone") or None,
             f.get("height") or None, f.get("emergency_contact_name") or None,
             f.get("emergency_contact_email") or None, uid)
        )
        db.commit()
        session["name"] = f["name"]
        flash("Profile updated successfully.", "success")
        return redirect(url_for("patient_profile"))
    user = db.execute("SELECT * FROM users WHERE id=?", (uid,)).fetchone()
    return render_template("profile.html", user=user)


# ---------------------------------------------------------------- doctor
@app.route("/doctor/dashboard")
@login_required(role="doctor")
def doctor_dashboard():
    db = get_db()
    doctor_id = session["user_id"]
    doctor = db.execute("SELECT * FROM users WHERE id=?", (doctor_id,)).fetchone()

    assigned = db.execute(
        """SELECT u.* FROM users u JOIN doctor_patient dp ON dp.patient_id = u.id
           WHERE dp.doctor_id=?""", (doctor_id,)
    ).fetchall()
    if not assigned:
        assigned = db.execute("SELECT * FROM users WHERE role='patient'").fetchall()

    patients = []
    for p in assigned:
        latest_pred = db.execute(
            "SELECT * FROM predictions WHERE user_id=? ORDER BY created_at DESC LIMIT 1", (p["id"],)
        ).fetchone()
        latest_alert = db.execute(
            "SELECT * FROM alerts WHERE user_id=? ORDER BY created_at DESC LIMIT 1", (p["id"],)
        ).fetchone()
        patients.append({"user": p, "prediction": latest_pred, "alert": latest_alert})

    recent_alerts = db.execute(
        """SELECT a.*, u.name AS patient_name FROM alerts a JOIN users u ON u.id = a.user_id
           ORDER BY a.created_at DESC LIMIT 15"""
    ).fetchall()

    return render_template("doctor_dashboard.html", doctor=doctor, patients=patients, recent_alerts=recent_alerts)


@app.route("/doctor/patient/<int:patient_id>")
@login_required(role="doctor")
def doctor_view_patient(patient_id):
    db = get_db()
    patient = db.execute("SELECT * FROM users WHERE id=? AND role='patient'", (patient_id,)).fetchone()
    if not patient:
        flash("Patient not found.", "danger")
        return redirect(url_for("doctor_dashboard"))
    records = db.execute(
        "SELECT * FROM health_records WHERE user_id=? ORDER BY recorded_at DESC LIMIT 30", (patient_id,)
    ).fetchall()
    predictions = db.execute(
        "SELECT * FROM predictions WHERE user_id=? ORDER BY created_at DESC LIMIT 10", (patient_id,)
    ).fetchall()
    alerts = db.execute(
        "SELECT * FROM alerts WHERE user_id=? ORDER BY created_at DESC LIMIT 15", (patient_id,)
    ).fetchall()
    return render_template("doctor_patient_view.html", patient=patient, records=records,
                            predictions=predictions, alerts=alerts)



# ---------------------------------------------------------------- API (for wearable sync)
@app.route("/api/wearable/sync", methods=["POST"])
def wearable_sync():
    """
    Receive wearable records from an authenticated patient session.

    The Android Health Connect bridge will use this endpoint later.
    This route stores wearable records separately from manual health_records.
    """
    if "user_id" not in session:
        return jsonify({"error": "Please log in as a patient."}), 401

    if session.get("role") != "patient":
        return jsonify({"error": "Patient access required."}), 403

    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return jsonify({"error": "Request body must be a JSON object."}), 400

    records = payload.get("records")
    if not isinstance(records, list) or not records:
        return jsonify({"error": "'records' must be a non-empty list."}), 400

    if len(records) > 500:
        return jsonify({"error": "A maximum of 500 records can be sent per request."}), 400

    allowed_types = {
        "heart_rate",
        "steps",
        "calories",
        "distance",
        "sleep",
        "exercise",
    }

    # Validate the entire payload before writing anything to the database.
    validated_records = []
    for index, record in enumerate(records):
        if not isinstance(record, dict):
            return jsonify({
                "error": f"Record at index {index} must be a JSON object."
            }), 400

        record_type = record.get("record_type")
        if record_type not in allowed_types:
            return jsonify({
                "error": f"Unsupported record_type at index {index}."
            }), 400

        external_id = record.get("external_record_id")
        if not isinstance(external_id, str) or not external_id.strip():
            return jsonify({
                "error": f"Record at index {index} needs an external_record_id."
            }), 400

        value = record.get("value")
        if value is not None:
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                return jsonify({
                    "error": f"Record value at index {index} must be numeric or null."
                }), 400
            if not __import__("math").isfinite(value):
                return jsonify({
                    "error": f"Record value at index {index} must be finite."
                }), 400

        string_fields = {
            "unit": record.get("unit"),
            "device_name": record.get("device_name", "NF 1"),
            "start_time": record.get("start_time"),
            "end_time": record.get("end_time"),
        }
        for field_name, field_value in string_fields.items():
            if field_value is not None and not isinstance(field_value, str):
                return jsonify({
                    "error": f"{field_name} at index {index} must be a string or null."
                }), 400

        validated_records.append({
            "record_type": record_type,
            "external_record_id": external_id.strip(),
            "value": value,
            "unit": string_fields["unit"],
            "device_name": string_fields["device_name"],
            "start_time": string_fields["start_time"],
            "end_time": string_fields["end_time"],
        })

    db = get_db()
    saved = 0
    duplicates = 0

    try:
        for record in validated_records:
            cursor = db.execute(
                """
                INSERT OR IGNORE INTO wearable_records
                    (user_id, source, device_name, record_type, value, unit,
                     start_time, end_time, external_record_id)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    session["user_id"],
                    "health_connect",
                    record["device_name"],
                    record["record_type"],
                    record["value"],
                    record["unit"],
                    record["start_time"],
                    record["end_time"],
                    record["external_record_id"],
                ),
            )
            if cursor.rowcount == 1:
                saved += 1
            else:
                duplicates += 1

        db.commit()
    except sqlite3.Error:
        db.rollback()
        app.logger.exception("Wearable sync database error")
        return jsonify({"error": "Unable to save wearable records."}), 500

    return jsonify({
        "message": "Wearable sync completed.",
        "saved": saved,
        "duplicates": duplicates,
    }), 200


# ---------------------------------------------------------------- API (for charts)
@app.route("/api/chart-data/<int:user_id>")
def chart_data(user_id):
    if "user_id" not in session:
        return jsonify({"error": "unauthorized"}), 401
    db = get_db()
    records = db.execute(
        "SELECT * FROM health_records WHERE user_id=? ORDER BY recorded_at ASC LIMIT 30", (user_id,)
    ).fetchall()
    data = {
        "labels": [r["recorded_at"] for r in records],
        "heart_rate": [r["heart_rate"] for r in records],
        "spo2": [r["spo2"] for r in records],
        "bp_systolic": [r["bp_systolic"] for r in records],
        "bp_diastolic": [r["bp_diastolic"] for r in records],
        "sleep_hours": [r["sleep_hours"] for r in records],
        "steps_count": [r["steps_count"] for r in records],
        "bmi": [r["bmi"] for r in records],
        "weight": [r["weight"] for r in records],
    }
    return jsonify(data)


if __name__ == "__main__":
    if not os.path.exists(DB_PATH):
        init_db()
        print("Database initialized.")
    app.run(debug=True, host="0.0.0.0", port=5000)
