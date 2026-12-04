# LifeTwin AI — Remote Healthcare Monitoring System

AI-based remote healthcare monitoring platform built with **Flask + SQLite +
scikit-learn**. Covers all 11 planned phases: requirement-driven UI/UX,
backend + database, vitals collection, an ML risk-prediction model,
Explainable AI, root-cause analysis, personalized recommendations, an
emergency alert system, an interactive dashboard, data visualization, and
downloadable PDF health reports.

## Folder structure

```
healthmonitor/
├── app.py                     # Flask app: routes, auth, DB, prediction pipeline
├── requirements.txt
├── .env.example                # SMTP config template for email alerts
├── database/
│   └── schema.sql              # SQLite schema (users, records, predictions, alerts)
├── ml/
│   ├── train_model.py          # Trains the RandomForest risk model
│   └── risk_model.joblib       # (generated after running train_model.py)
├── utils/
│   ├── predictor.py            # Loads model + runs predictions
│   ├── xai.py                  # Explainable AI + root cause + recommendations
│   ├── pdf_report.py           # PDF health report generator (reportlab)
│   └── alerts.py               # Emergency detection + email notification
├── templates/                  # All pages (Home, About, Login, Dashboards, etc.)
└── static/
    ├── css/style.css           # Design system
    └── js/                     # (Chart.js loaded via CDN in templates)
```

## Setup

```bash
cd healthmonitor
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

pip install -r requirements.txt

# 1. Train the AI risk-prediction model (creates ml/risk_model.joblib)
python ml/train_model.py

# 2. Run the app (auto-creates the SQLite database on first run)
python app.py
```

Open **http://localhost:5000**

## Optional: real email alerts

By default, emergency alerts are generated and stored in the database, and
logged to the console instead of emailed. To send real emails, set these
environment variables before running (see `.env.example`):

```bash
export SMTP_USERNAME=youraddress@gmail.com
export SMTP_PASSWORD=your-app-password
export SMTP_SENDER=youraddress@gmail.com
```

## How the AI works

1. **Prediction (Phase 6):** a `RandomForestClassifier` is trained on a large
   synthetic dataset built from real clinical reference ranges (WHO/AHA
   normal ranges for HR, BP, SpO₂, temperature, BMI, sleep, activity), with
   ground-truth labels from a rule-based clinical scoring function. This
   gives a genuinely trained model with real `feature_importances_`, not a
   hard-coded if/else chain.
2. **Explainable AI (Phase 7):** the model's global feature importances are
   combined with how far *this specific patient's* readings deviate from
   healthy ranges, producing a per-patient contribution breakdown, a
   confidence score, and a list of abnormal parameters.
3. **Root Cause Analysis:** the most severe abnormal parameter is mapped to
   a plain-language physiological explanation, plus contributing factors and
   overall health impact.
4. **Recommendations:** generated from the abnormal parameters — diet,
   exercise, sleep, hydration, and medical-consultation guidance.
5. **Emergency Alerts (Phase 8):** hard clinical thresholds (e.g. SpO₂ < 90%,
   systolic BP ≥ 160) trigger an immediate alert, stored in the database and
   emailed to the doctor + emergency contact if SMTP is configured.

## Roles

- **Patient** — register, log in, log vitals, view AI predictions/XAI/root
  cause, track history, download PDF reports, edit profile.
- **Doctor** — secure login, view all patients (or assigned patients via the
  `doctor_patient` table), monitor predictions, receive alerts.
- **Administrator** — schema includes an `admin` role for future expansion
  (user/doctor management, system reports) — not yet wired to routes.

## Notes

- This is an academic / hackathon demo. The ML model is trained on synthetic
  data, not real patient records, and the app is **not** a certified medical
  device — predictions should never replace professional medical advice.
- To assign specific patients to a doctor, insert rows into `doctor_patient`
  (or add an admin UI for it later). Without any assignment, doctors see all
  registered patients by default so the dashboard is demoable immediately.
