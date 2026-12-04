"""Persistent human adjudication records for RAG benchmark cases."""
import json
from datetime import datetime, timezone
from .audit_store import connect

def init_db():
    with connect() as db:
        db.execute("""CREATE TABLE IF NOT EXISTS benchmark_reviews (
            case_id TEXT PRIMARY KEY, status TEXT NOT NULL, reviewer TEXT NOT NULL,
            reviewed_at TEXT NOT NULL, rationale TEXT NOT NULL, source_ids_json TEXT NOT NULL
        )""")

def list_reviews(status="ALL"):
    with connect() as db:
        query = "SELECT * FROM benchmark_reviews"
        args = ()
        if status != "ALL":
            query += " WHERE status=?"
            args = (status,)
        rows = db.execute(query + " ORDER BY case_id", args).fetchall()
        return [{"case_id": r["case_id"], "status": r["status"], "reviewer": r["reviewer"],
            "reviewed_at": r["reviewed_at"], "rationale": r["rationale"],
            "relevant_source_ids": json.loads(r["source_ids_json"])} for r in rows]

def save_review(case_id, status, reviewer, rationale, source_ids):
    with connect() as db:
        cur = db.execute("INSERT OR IGNORE INTO benchmark_reviews VALUES(?,?,?,?,?,?)",
            (case_id, status, reviewer, datetime.now(timezone.utc).isoformat(),
             rationale, json.dumps(sorted(set(source_ids)))))
        if cur.rowcount != 1:
            return None
    return next(item for item in list_reviews() if item["case_id"] == case_id)
