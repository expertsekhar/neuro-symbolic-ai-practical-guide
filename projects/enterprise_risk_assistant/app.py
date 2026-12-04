"""Educational end-to-end neuro-symbolic decision-support API.

All data and scoring logic are synthetic teaching examples. Not for production decisions.
"""
from typing import Any
import re
import networkx as nx
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

app = FastAPI(
    title="Enterprise Neuro-Symbolic Assistant",
    version="1.0.0",
    description="Educational example combining a numeric signal, evidence retrieval, graph context and symbolic rules.",
)
# Open CORS for local static learning interface only; deployment must restrict origins.
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_credentials=False, allow_methods=["GET", "POST"], allow_headers=["Content-Type"])

EVIDENCE = {
    "POL-001": {"title": "Human review policy", "text": "High severity incidents require immediate human review before operational release.", "tags": ["severity", "human", "review", "release"]},
    "POL-002": {"title": "Identity verification policy", "text": "Identity must be verified before a case can proceed without manual review.", "tags": ["identity", "verification", "manual", "review"]},
    "OPS-003": {"title": "Inspection procedure", "text": "A reported safety alert requires inspection and documented closure before release authorisation.", "tags": ["safety", "alert", "inspection", "release"]},
    "GOV-004": {"title": "Audit trail standard", "text": "Decisions should retain evidence references, rule outcomes and the model signal used.", "tags": ["audit", "evidence", "trace", "model"]},
}

def build_knowledge_graph() -> nx.DiGraph:
    graph = nx.DiGraph()
    graph.add_edge("safety_alert", "inspection_required", relation="triggers")
    graph.add_edge("inspection_required", "human_review", relation="requires")
    graph.add_edge("human_review", "release_hold", relation="enforces")
    graph.add_edge("identity_unverified", "human_review", relation="requires")
    return graph

KNOWLEDGE_GRAPH = build_knowledge_graph()

class CaseInput(BaseModel):
    case_id: str = Field(default="demo-case-001", min_length=1, max_length=80)
    event_frequency: float = Field(ge=0.0, le=1.0, description="Synthetic normalized input feature")
    severity: float = Field(ge=0.0, le=1.0, description="Synthetic normalized severity feature")
    identity_verified: bool = True
    safety_alert: bool = False
    query: str = Field(default="human review policy", max_length=300)

def predict_signal(event_frequency: float, severity: float) -> float:
    """Deterministic teaching score; intentionally not a trained ML model."""
    raw = 0.65 * event_frequency + 0.35 * severity
    return round(min(1.0, max(0.0, raw)), 4)

def retrieve_evidence(query: str, limit: int = 3) -> list[dict[str, Any]]:
    terms = set(re.findall(r"[a-z0-9]+", query.lower()))
    ranked = []
    for evidence_id, document in EVIDENCE.items():
        corpus = set(re.findall(r"[a-z0-9]+", (document["title"] + " " + document["text"] + " " + " ".join(document["tags"])).lower()))
        overlap = len(terms & corpus)
        if overlap:
            ranked.append((overlap, evidence_id, document))
    ranked.sort(key=lambda row: (-row[0], row[1]))
    return [{"id": evidence_id, "title": doc["title"], "text": doc["text"], "match_score": score} for score, evidence_id, doc in ranked[:limit]]

def graph_trace(identity_verified: bool, safety_alert: bool) -> dict[str, Any]:
    source = "safety_alert" if safety_alert else ("identity_unverified" if not identity_verified else None)
    if source is None:
        return {"constraint_triggered": False, "path": [], "steps": []}
    path = nx.shortest_path(KNOWLEDGE_GRAPH, source, "release_hold")
    steps = [{"from": a, "relation": KNOWLEDGE_GRAPH[a][b]["relation"], "to": b} for a, b in zip(path, path[1:])]
    return {"constraint_triggered": True, "path": path, "steps": steps}

def evaluate_case(case: CaseInput) -> dict[str, Any]:
    signal = predict_signal(case.event_frequency, case.severity)
    evidence = retrieve_evidence(case.query)
    graph = graph_trace(case.identity_verified, case.safety_alert)
    rules = [
        {"rule": "safety_alert_requires_review", "fired": case.safety_alert, "reason": "Safety alert requires inspection and human review."},
        {"rule": "identity_must_be_verified", "fired": not case.identity_verified, "reason": "Identity verification is incomplete."},
        {"rule": "signal_review_threshold", "fired": signal >= 0.70, "reason": "Synthetic signal reached the configured review threshold."},
        {"rule": "evidence_available", "fired": len(evidence) > 0, "reason": "Relevant evidence passages were retrieved."},
    ]
    mandatory_review = case.safety_alert or not case.identity_verified or signal >= 0.70
    decision = "HUMAN_REVIEW" if mandatory_review else "MONITOR"
    return {
        "case_id": case.case_id,
        "decision": decision,
        "human_review_required": mandatory_review,
        "model_signal": {"value": signal, "method": "deterministic weighted teaching score", "not_a_trained_model": True},
        "symbolic_rules": rules,
        "knowledge_graph": graph,
        "evidence": evidence,
        "evidence_warning": None if evidence else "No matching evidence found; do not treat absence of evidence as proof.",
        "explanation": "A symbolic safety, identity or signal-threshold rule requires human review." if mandatory_review else "No mandatory review rule fired; continue monitoring under human-defined procedures.",
        "disclaimer": "Synthetic educational demonstration only. Not validated for operational, safety, credit or compliance decisions.",
    }

@app.get("/")
def root():
    return {"service": app.title, "version": app.version, "docs": "/docs", "health": "/health"}

@app.get("/health")
def health():
    return {"status": "ok", "evidence_documents": len(EVIDENCE), "knowledge_graph_nodes": KNOWLEDGE_GRAPH.number_of_nodes()}

@app.get("/evidence")
def list_evidence():
    return [{"id": key, "title": value["title"]} for key, value in EVIDENCE.items()]

@app.get("/evidence/{evidence_id}")
def get_evidence(evidence_id: str):
    if evidence_id not in EVIDENCE:
        raise HTTPException(status_code=404, detail="Evidence identifier not found")
    return {"id": evidence_id, **EVIDENCE[evidence_id]}

@app.post("/evaluate")
def evaluate(case: CaseInput):
    return evaluate_case(case)
