
import sqlite3
from pathlib import Path

# Resolve the existing database beside this script.
DB_PATH = Path(__file__).resolve().parent / "healthmonitor.db"

def add_wearable_support():
    connection = sqlite3.connect(DB_PATH)

    try:
        connection.execute("PRAGMA foreign_keys = ON")

        connection.execute("""
            CREATE TABLE IF NOT EXISTS wearable_records (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                source TEXT NOT NULL DEFAULT 'health_connect',
                device_name TEXT,
                record_type TEXT NOT NULL,
                value REAL,
                unit TEXT,
                start_time TEXT,
                end_time TEXT,
                external_record_id TEXT,
                synced_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (user_id) REFERENCES users(id),
                UNIQUE (user_id, source, external_record_id)
            )
        """)

        connection.commit()
        print("Wearable database support is ready.")

    finally:
        connection.close()


if __name__ == "__main__":
    add_wearable_support()
