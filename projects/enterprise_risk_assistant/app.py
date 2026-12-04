"""Reproducible educational neuro-symbolic API using synthetic training data."""
from pathlib import Path
import json
from typing import Any
import networkx as nx
import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
EVIDENCE = json.loads((DATA / "evidence.json").read_text(encoding="utf-8"))
GRAPH_DATA = json.loads((DATA / "knowledge_graph.json").read_text(encoding="utf-8"))

app = FastAPI(title="Enterprise Neuro-Symbolic Assistant", version="2.0.0",
              description="Synthetic teaching example: trained classifier, TF-IDF retrieval, graph constraints and symbolic rules.")
# Permissive CORS is for local learning only. Restrict origins before deployment.
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_credentials=False,
                   allow_methods=["GET", "POST"], allow_headers=["Content-Type"])

def build_knowledge_graph() -> nx.DiGraph:
    graph = nx.DiGraph()
    graph.add_nodes_from(GRAPH_DATA["nodes"])
    for edge in GRAPH_DATA["edges"]:
        graph.add_edge(edge["source"], edge["target"], relation=edge["relation"])
    return graph

KNOWLEDGE_GRAPH = build_knowledge_graph()

def train_demo_model() -> LogisticRegression:
    """Train a reproducible baseline on synthetic data; not a real-world risk model."""
    rng = np.random.default_rng(42)
    X = rng.uniform(0, 1, size=(1200, 2))
    noisy_signal = 0.65 * X[:, 0] + 0.35 * X[:, 1] + rng.normal(0, 0.07, size=1200)
    y = (noisy_signal >= 0.68).astype(int)
    model = LogisticRegression(random_state=42, max_iter=500)
    model.fit(X, y)
    return model

MODEL = train_demo_model()
DOCUMENT_TEXTS = [d["title"] + ". " + d["text"] + " " + " ".join(d.get("tags", [])) for d in EVIDENCE]
VECTORIZER = TfidfVectorizer(ngram_range=(1, 2), stop_words="english")
DOCUMENT_MATRIX = VECTORIZER.fit_transform(DOCUMENT_TEXTS)

class CaseInput(BaseModel):
    case_id: str = Field(default="demo-case-001", min_length=1, max_length=80)
    event_frequency: float = Field(ge=0.0, le=1.0)
    severity: float = Field(ge=0.0, le=1.0)
    identity_verified: bool = True
    safety_alert: bool = False
    query: str = Field(default="human review policy", max_length=300)

def predict_signal(event_frequency: float, severity: float) -> float:
    features = np.array([[event_frequency, severity]], dtype=float)
    return round(float(MODEL.predict_proba(features)[0, 1]), 4)

def retrieve_evidence(query: str, limit: int = 3) -> list[dict[str, Any]]:
    if not query.strip() or limit <= 0:
        return []
    query_vector = VECTORIZER.transform([query])
    scores = (DOCUMENT_MATRIX @ query_vector.T).toarray().ravel()
    ranked = sorted(enumerate(scores), key=lambda item: (-float(item[1]), EVIDENCE[item[0]]["id"]))
    return [{"id": EVIDENCE[i]["id"], "title": EVIDENCE[i]["title"],
             "text": EVIDENCE[i]["text"], "match_score": round(float(score), 4)}
            for i, score in ranked[:limit] if score > 0]

def graph_trace(identity_verified: bool, safety_alert: bool) -> dict[str, Any]:
    source = "safety_alert" if safety_alert else ("identity_unverified" if not identity_verified else None)
    if source is None:
        return {"constraint_triggered": False, "path": [], "steps": []}
    try:
        path = nx.shortest_path(KNOWLEDGE_GRAPH, source, "release_hold")
    except (nx.NetworkXNoPath, nx.NodeNotFound):
        return {"constraint_triggered": False, "path": [], "steps": []}
    steps = [{"from": a, "relation": KNOWLEDGE_GRAPH[a][b]["relation"], "to": b}
             for a, b in zip(path, path[1:])]
    return {"constraint_triggered": True, "path": path, "steps": steps}

def evaluate_case(case: CaseInput) -> dict[str, Any]:
    signal = predict_signal(case.event_frequency, case.severity)
    evidence = retrieve_evidence(case.query)
    graph = graph_trace(case.identity_verified, case.safety_alert)
    rules = [
        {"rule": "safety_alert_requires_review", "fired": case.safety_alert,
         "reason": "Safety alert requires inspection and human review."},
        {"rule": "identity_must_be_verified", "fired": not case.identity_verified,
         "reason": "Identity verification is incomplete."},
        {"rule": "model_probability_threshold", "fired": signal >= 0.70,
         "reason": "Trained synthetic classifier probability reached the configured review threshold."},
        {"rule": "evidence_available", "fired": bool(evidence),
         "reason": "Relevant evidence passages were retrieved."},
    ]
    review = case.safety_alert or not case.identity_verified or signal >= 0.70
    return {
        "case_id": case.case_id, "decision": "HUMAN_REVIEW" if review else "MONITOR",
        "human_review_required": review,
        "model_signal": {"value": signal, "method": "scikit-learn LogisticRegression",
                         "training_data": "synthetic, generated with fixed random seed",
                         "not_validated_for_real_world_use": True},
        "symbolic_rules": rules, "knowledge_graph": graph, "evidence": evidence,
        "evidence_warning": None if evidence else "No matching evidence found; absence of a match is not proof.",
        "explanation": "A safety, identity or model-threshold rule requires human review." if review
                       else "No mandatory review rule fired; continue monitoring under human-defined procedures.",
        "disclaimer": "Synthetic educational demonstration only. Not validated for operational, safety, credit or compliance decisions."
    }

@app.get("/")
def root():
    return {"service": app.title, "version": app.version, "docs": "/docs", "health": "/health"}

@app.get("/health")
def health():
    return {"status": "ok", "model": "trained synthetic LogisticRegression",
            "evidence_documents": len(EVIDENCE), "knowledge_graph_nodes": KNOWLEDGE_GRAPH.number_of_nodes()}

@app.get("/evidence")
def list_evidence():
    return [{"id": d["id"], "title": d["title"]} for d in EVIDENCE]

@app.get("/evidence/{evidence_id}")
def get_evidence(evidence_id: str):
    for document in EVIDENCE:
        if document["id"] == evidence_id:
            return document
    raise HTTPException(status_code=404, detail="Evidence identifier not found")

@app.get("/graph")
def get_graph():
    return GRAPH_DATA

@app.post("/evaluate")
def evaluate(case: CaseInput):
    return evaluate_case(case)
