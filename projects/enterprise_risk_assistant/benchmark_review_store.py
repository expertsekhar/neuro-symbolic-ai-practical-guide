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
        db.execute("""CREATE TABLE IF NOT EXISTS benchmark_review_votes (
            id INTEGER PRIMARY KEY AUTOINCREMENT, case_id TEXT NOT NULL,
            status TEXT NOT NULL, reviewer TEXT NOT NULL, reviewed_at TEXT NOT NULL,
            rationale TEXT NOT NULL, source_ids_json TEXT NOT NULL,
            UNIQUE(case_id, reviewer)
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

def submit_vote(case_id, status, reviewer, rationale, source_ids):
    with connect() as db:
        db.execute("""CREATE TABLE IF NOT EXISTS benchmark_review_votes (
            id INTEGER PRIMARY KEY AUTOINCREMENT, case_id TEXT NOT NULL,
            status TEXT NOT NULL, reviewer TEXT NOT NULL, reviewed_at TEXT NOT NULL,
            rationale TEXT NOT NULL, source_ids_json TEXT NOT NULL,
            UNIQUE(case_id, reviewer))""")
        cur = db.execute("INSERT OR IGNORE INTO benchmark_review_votes (case_id,status,reviewer,reviewed_at,rationale,source_ids_json) VALUES(?,?,?,?,?,?)",
            (case_id, status, reviewer.strip(), datetime.now(timezone.utc).isoformat(), rationale.strip(), json.dumps(sorted(set(source_ids)))))
        if cur.rowcount != 1:
            return None
    return next(v for v in list_votes(case_id) if v["reviewer"] == reviewer.strip())

def list_votes(case_id=None):
    with connect() as db:
        query = "SELECT * FROM benchmark_review_votes"
        args = ()
        if case_id is not None:
            query += " WHERE case_id=?"
            args = (case_id,)
        rows = db.execute(query + " ORDER BY case_id, reviewer", args).fetchall()
        return [{"case_id": r["case_id"], "status": r["status"], "reviewer": r["reviewer"],
            "reviewed_at": r["reviewed_at"], "rationale": r["rationale"],
            "relevant_source_ids": json.loads(r["source_ids_json"])} for r in rows]

def agreement_report(known_case_ids):
    grouped = {}
    for vote in list_votes():
        if vote["case_id"] in known_case_ids:
            grouped.setdefault(vote["case_id"], []).append(vote)
    pairs = [votes[:2] for votes in grouped.values() if len(votes) >= 2]
    exact = sum(v[0]["status"] == v[1]["status"] and set(v[0]["relevant_source_ids"]) == set(v[1]["relevant_source_ids"]) for v in pairs)
    agree = sum(v[0]["status"] == v[1]["status"] for v in pairs)
    n = len(pairs)
    kappa = None
    if n:
        p1 = sum(v[0]["status"] == "APPROVED" for v in pairs) / n
        p2 = sum(v[1]["status"] == "APPROVED" for v in pairs) / n
        expected = p1*p2 + (1-p1)*(1-p2)
        observed = agree/n
        kappa = round((observed-expected)/(1-expected), 4) if expected < 1 else (1.0 if observed == 1 else 0.0)
    disagreements = [{"case_id": case_id, "votes": votes[:2]} for case_id, votes in sorted(grouped.items()) if len(votes) >= 2 and (votes[0]["status"] != votes[1]["status"] or set(votes[0]["relevant_source_ids"]) != set(votes[1]["relevant_source_ids"]))]
    return {"status": "MEASURED" if n else "INSUFFICIENT_DOUBLE_REVIEWS", "reviewers": sorted({v["reviewer"] for vs in grouped.values() for v in vs}), "cases_with_two_or_more_votes": n, "exact_label_agreement": round(exact/n,4) if n else None, "status_agreement": round(agree/n,4) if n else None, "cohens_kappa_status": kappa, "unresolved_disagreements": disagreements, "unresolved_disagreement_count": len(disagreements)}
