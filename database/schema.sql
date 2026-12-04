-- ============================================================
-- AI-Based Remote Healthcare Monitoring System - Database Schema
-- ============================================================

CREATE TABLE IF NOT EXISTS users (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL,
    email TEXT UNIQUE NOT NULL,
    password_hash TEXT NOT NULL,
    role TEXT NOT NULL CHECK(role IN ('patient','doctor','admin')),
    age INTEGER,
    gender TEXT,
    phone TEXT,
    height REAL,                 -- cm
    emergency_contact_name TEXT,
    emergency_contact_email TEXT,
    specialization TEXT,         -- doctors only
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS health_records (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id INTEGER NOT NULL,
    heart_rate REAL,
    bp_systolic REAL,
    bp_diastolic REAL,
    spo2 REAL,
    temperature REAL,            -- Celsius
    weight REAL,                 -- kg
    bmi REAL,
    sleep_hours REAL,
    steps_count INTEGER,
    calories_burned REAL,
    water_intake REAL,           -- litres
    recorded_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (user_id) REFERENCES users(id)
);

CREATE TABLE IF NOT EXISTS predictions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id INTEGER NOT NULL,
    health_record_id INTEGER NOT NULL,
    risk_level TEXT,              -- Healthy / Low Risk / Moderate Risk / High Risk
    confidence REAL,
    health_score REAL,
    feature_importance TEXT,      -- JSON
    abnormal_params TEXT,         -- JSON
    root_cause TEXT,              -- JSON
    recommendations TEXT,         -- JSON
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (user_id) REFERENCES users(id),
    FOREIGN KEY (health_record_id) REFERENCES health_records(id)
);

CREATE TABLE IF NOT EXISTS alerts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id INTEGER NOT NULL,
    prediction_id INTEGER,
    message TEXT NOT NULL,
    severity TEXT,                 -- Moderate / High / Critical
    doctor_notified INTEGER DEFAULT 0,
    contact_notified INTEGER DEFAULT 0,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (user_id) REFERENCES users(id)
);

CREATE TABLE IF NOT EXISTS doctor_patient (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    doctor_id INTEGER NOT NULL,
    patient_id INTEGER NOT NULL,
    assigned_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (doctor_id) REFERENCES users(id),
    FOREIGN KEY (patient_id) REFERENCES users(id)
);
