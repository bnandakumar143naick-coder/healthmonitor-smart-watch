"""
Generates the downloadable PDF Health Report (Phase 11).
Uses reportlab (pure-python, no external binary dependency).
"""
from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.lib.units import mm
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, HRFlowable
)
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_LEFT, TA_CENTER
import io
from datetime import datetime

TEAL = colors.HexColor("#0EA5A4")
NAVY = colors.HexColor("#0B1F2A")
LIGHT = colors.HexColor("#F4F7F6")
RISK_COLORS = {
    "Healthy": colors.HexColor("#10B981"),
    "Low Risk": colors.HexColor("#65C88F"),
    "Moderate Risk": colors.HexColor("#F5A524"),
    "High Risk": colors.HexColor("#F97362"),
}


def build_health_report_pdf(patient, record, prediction) -> bytes:
    """
    patient: dict (name, email, age, gender, height)
    record: dict of the health_records row
    prediction: dict from xai.explain_prediction + risk_level
    Returns raw PDF bytes.
    """
    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4,
                             topMargin=18 * mm, bottomMargin=16 * mm,
                             leftMargin=16 * mm, rightMargin=16 * mm)
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(name="H1c", fontSize=20, textColor=NAVY,
                               fontName="Helvetica-Bold", spaceAfter=4))
    styles.add(ParagraphStyle(name="Sub", fontSize=10, textColor=colors.grey,
                               fontName="Helvetica"))
    styles.add(ParagraphStyle(name="Sec", fontSize=13, textColor=TEAL,
                               fontName="Helvetica-Bold", spaceBefore=14, spaceAfter=6))
    styles.add(ParagraphStyle(name="Body", fontSize=9.5, leading=14, textColor=NAVY))

    story = []
    story.append(Paragraph("AI-Based Remote Healthcare Monitoring", styles["H1c"]))
    story.append(Paragraph("Comprehensive Health Report", styles["Sub"]))
    story.append(Spacer(1, 4))
    story.append(HRFlowable(width="100%", color=TEAL, thickness=1.2))
    story.append(Spacer(1, 10))

    # Patient details
    story.append(Paragraph("Patient Details", styles["Sec"]))
    pdata = [
        ["Name", patient.get("name", "-"), "Age / Gender", f"{patient.get('age','-')} / {patient.get('gender','-')}"],
        ["Email", patient.get("email", "-"), "Report Date", datetime.now().strftime("%d %b %Y, %I:%M %p")],
    ]
    t = Table(pdata, colWidths=[28 * mm, 62 * mm, 28 * mm, 52 * mm])
    t.setStyle(TableStyle([
        ("FONTSIZE", (0, 0), (-1, -1), 9),
        ("TEXTCOLOR", (0, 0), (0, -1), colors.grey),
        ("TEXTCOLOR", (2, 0), (2, -1), colors.grey),
        ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
        ("FONTNAME", (2, 0), (2, -1), "Helvetica-Bold"),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
    ]))
    story.append(t)

    # Health Parameters
    story.append(Paragraph("Health Parameters", styles["Sec"]))
    rows = [["Parameter", "Value", "Parameter", "Value"]]
    pairs = [
        ("Heart Rate", f"{record.get('heart_rate','-')} bpm", "SpO\u2082", f"{record.get('spo2','-')} %"),
        ("Blood Pressure", f"{record.get('bp_systolic','-')}/{record.get('bp_diastolic','-')} mmHg", "Temperature", f"{record.get('temperature','-')} \u00b0C"),
        ("BMI", f"{record.get('bmi','-')}", "Weight", f"{record.get('weight','-')} kg"),
        ("Sleep", f"{record.get('sleep_hours','-')} hrs", "Steps", f"{record.get('steps_count','-')}"),
        ("Calories Burned", f"{record.get('calories_burned','-')} kcal", "Water Intake", f"{record.get('water_intake','-')} L"),
    ]
    for a, b, c, d in pairs:
        rows.append([a, b, c, d])
    t2 = Table(rows, colWidths=[38 * mm, 42 * mm, 38 * mm, 42 * mm])
    t2.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), NAVY),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTSIZE", (0, 0), (-1, -1), 9),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#DDE5E4")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, LIGHT]),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
    ]))
    story.append(t2)

    # AI Prediction
    story.append(Paragraph("AI Health Prediction", styles["Sec"]))
    risk = prediction.get("risk_level", "-")
    risk_color = RISK_COLORS.get(risk, NAVY)
    rt = Table([[risk, f"Confidence: {prediction.get('confidence','-')}%",
                 f"Health Score: {prediction.get('health_score','-')}/100"]],
               colWidths=[50 * mm, 60 * mm, 50 * mm])
    rt.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (0, 0), risk_color),
        ("TEXTCOLOR", (0, 0), (0, 0), colors.white),
        ("FONTNAME", (0, 0), (0, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 10),
        ("ALIGN", (0, 0), (-1, -1), "CENTER"),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("BOX", (0, 0), (-1, -1), 0.5, colors.HexColor("#DDE5E4")),
        ("TOPPADDING", (0, 0), (-1, -1), 8),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
    ]))
    story.append(rt)

    # Explainable AI
    story.append(Paragraph("Explainable AI Analysis", styles["Sec"]))
    fi = prediction.get("feature_importance", [])
    if fi:
        fi_rows = [["Contributing Factor", "Relative Importance"]] + [
            [f["feature"], f"{f['importance']*100:.1f}%"] for f in fi
        ]
        t3 = Table(fi_rows, colWidths=[90 * mm, 90 * mm])
        t3.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), TEAL),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTSIZE", (0, 0), (-1, -1), 9),
            ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#DDE5E4")),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, LIGHT]),
        ]))
        story.append(t3)
    story.append(Spacer(1, 8))

    # Root cause
    rc = prediction.get("root_cause", {})
    story.append(Paragraph("Root Cause Analysis", styles["Sec"]))
    story.append(Paragraph(f"<b>Main Issue:</b> {rc.get('main_issue','-')}", styles["Body"]))
    story.append(Paragraph(f"<b>Explanation:</b> {rc.get('explanation','-')}", styles["Body"]))
    if rc.get("contributing_factors"):
        story.append(Paragraph(
            "<b>Contributing Factors:</b> " + "; ".join(rc["contributing_factors"]), styles["Body"]))
    story.append(Paragraph(f"<b>Health Impact:</b> {rc.get('health_impact','-')}", styles["Body"]))

    # Recommendations
    story.append(Paragraph("Personalized Recommendations", styles["Sec"]))
    for rec in prediction.get("recommendations", []):
        story.append(Paragraph(f"\u2022 <b>{rec['category']}:</b> {rec['text']}", styles["Body"]))

    # Alerts
    alerts = prediction.get("alert_history", [])
    story.append(Paragraph("Emergency Alert History", styles["Sec"]))
    if alerts:
        a_rows = [["Date", "Message", "Severity"]] + [
            [a["created_at"], a["message"], a["severity"]] for a in alerts
        ]
        t4 = Table(a_rows, colWidths=[36 * mm, 110 * mm, 34 * mm])
        t4.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), NAVY),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTSIZE", (0, 0), (-1, -1), 8.5),
            ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#DDE5E4")),
        ]))
        story.append(t4)
    else:
        story.append(Paragraph("No emergency alerts recorded.", styles["Body"]))

    story.append(Spacer(1, 14))
    story.append(HRFlowable(width="100%", color=colors.HexColor("#DDE5E4"), thickness=0.8))
    story.append(Paragraph(
        "Generated by LifeTwin AI Remote Healthcare Monitoring System. "
        "This report is AI-generated and does not replace professional medical advice.",
        styles["Sub"]))

    doc.build(story)
    return buf.getvalue()
