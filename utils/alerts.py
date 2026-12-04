"""
Phase 8: Emergency Alert System
Detects abnormal/critical vitals and (optionally) emails the doctor +
emergency contact. If SMTP isn't configured, alerts are still generated
and stored, and the email is logged to console instead of sent -
so the feature works out-of-the-box in a demo/hackathon environment.
"""
import smtplib
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart

CRITICAL_RULES = [
    ("heart_rate", lambda v: v > 130 or v < 45, "Critically abnormal heart rate"),
    ("spo2", lambda v: v < 90, "Dangerously low blood oxygen (SpO\u2082)"),
    ("bp_systolic", lambda v: v >= 160, "Hypertensive crisis range systolic BP"),
    ("bp_diastolic", lambda v: v >= 100, "Hypertensive crisis range diastolic BP"),
    ("temperature", lambda v: v >= 39.5, "High fever detected"),
]


def check_emergency(record: dict, risk_level: str):
    """Returns list of alert dicts (may be empty)."""
    triggered = []
    for field, cond, label in CRITICAL_RULES:
        if field in record and record[field] is not None and cond(record[field]):
            triggered.append({
                "message": f"{label}: {field.replace('_',' ').title()} = {record[field]}",
                "severity": "Critical",
            })
    if risk_level == "High Risk" and not triggered:
        triggered.append({
            "message": "AI model flagged overall health status as High Risk based on combined vitals.",
            "severity": "High",
        })
    return triggered


def send_email_alert(smtp_config, to_email, patient_name, alert_message):
    """
    smtp_config: dict with keys host, port, username, password, sender
    Returns True if actually sent, False if only logged (no config / failure).
    """
    if not smtp_config or not smtp_config.get("username"):
        print(f"[ALERT-LOG] Would email {to_email}: {patient_name} - {alert_message}")
        return False
    try:
        msg = MIMEMultipart()
        msg["From"] = smtp_config["sender"]
        msg["To"] = to_email
        msg["Subject"] = f"Health Alert: {patient_name}"
        body = (f"An emergency health alert was generated for {patient_name}.\n\n"
                f"Details: {alert_message}\n\nPlease review the patient's dashboard.")
        msg.attach(MIMEText(body, "plain"))
        with smtplib.SMTP(smtp_config["host"], smtp_config["port"]) as server:
            server.starttls()
            server.login(smtp_config["username"], smtp_config["password"])
            server.send_message(msg)
        return True
    except Exception as e:
        print(f"[ALERT-EMAIL-FAILED] {e}")
        return False
