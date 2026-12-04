"""SQLite audit and human-review persistence for the educational capstone."""
import json
import os
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

DB_PATH = Path(os.getenv("NEUROSYMBOLIC_AUDIT_DB", str(Path(__file__).resolve().parent / "data" / "audit.db")))

def connect():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(DB_PATH)
    db.row_factory = sqlite3.Row
    return db

def init_db():
    with connect() as db:
        db.execute("CREATE TABLE IF NOT EXISTS audit_records (id INTEGER PRIMARY KEY AUTOINCREMENT, created_at TEXT NOT NULL, case_id TEXT NOT NULL, decision TEXT NOT NULL, policy_version TEXT NOT NULL, payload_json TEXT NOT NULL)")
        db.execute("CREATE TABLE IF NOT EXISTS review_queue (id INTEGER PRIMARY KEY AUTOINCREMENT, audit_id INTEGER NOT NULL UNIQUE, case_id TEXT NOT NULL, status TEXT NOT NULL DEFAULT 'PENDING', created_at TEXT NOT NULL, reviewer TEXT, reviewed_at TEXT, comment TEXT NOT NULL DEFAULT '')")

def save_evaluation(payload):
    with connect() as db:
        cur = db.execute("INSERT INTO audit_records(created_at,case_id,decision,policy_version,payload_json) VALUES(?,?,?,?,?)", (datetime.now(timezone.utc).isoformat(), payload["case_id"], payload["decision"], payload["policy_version"], json.dumps(payload, sort_keys=True)))
        return cur.lastrowid

def list_audits(limit=50):
    with connect() as db:
        rows = db.execute("SELECT id,created_at,case_id,decision,policy_version FROM audit_records ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
        return [dict(row) for row in rows]

def get_audit(audit_id):
    with connect() as db:
        row = db.execute("SELECT * FROM audit_records WHERE id=?", (audit_id,)).fetchone()
        if row is None:
            return None
        item = dict(row)
        item["payload"] = json.loads(item.pop("payload_json"))
        return item

def create_review(audit_id, case_id):
    with connect() as db:
        db.execute("INSERT OR IGNORE INTO review_queue(audit_id,case_id,status,created_at) VALUES(?,?,?,?)", (audit_id, case_id, "PENDING", datetime.now(timezone.utc).isoformat()))

def list_reviews(status="PENDING"):
    with connect() as db:
        sql = "SELECT * FROM review_queue"
        params = ()
        if status != "ALL":
            sql += " WHERE status=?"
            params = (status,)
        rows = db.execute(sql + " ORDER BY id DESC", params).fetchall()
        return [dict(row) for row in rows]

def update_review(review_id, status, reviewer, comment):
    with connect() as db:
        cur = db.execute("UPDATE review_queue SET status=?,reviewer=?,reviewed_at=?,comment=? WHERE id=? AND status='PENDING'", (status, reviewer, datetime.now(timezone.utc).isoformat(), comment, review_id))
        if cur.rowcount != 1:
            return None
        return dict(db.execute("SELECT * FROM review_queue WHERE id=?", (review_id,)).fetchone())
