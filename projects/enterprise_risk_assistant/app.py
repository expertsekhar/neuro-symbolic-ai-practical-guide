"""Reproducible educational neuro-symbolic API using synthetic training data."""
from pathlib import Path
import os
import json
from typing import Any
import networkx as nx
import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from .audit_store import init_db, save_evaluation, list_audits, get_audit, create_review, list_reviews, update_review
from . import benchmark_review_store
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
EVIDENCE = json.loads((DATA / "evidence.json").read_text(encoding="utf-8"))
GRAPH_DATA = json.loads((DATA / "knowledge_graph.json").read_text(encoding="utf-8"))
POLICY = json.loads((DATA / "policy.json").read_text(encoding="utf-8"))
init_db()
benchmark_review_store.init_db()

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
CHAR_VECTORIZER = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=1)
CHAR_DOCUMENT_MATRIX = CHAR_VECTORIZER.fit_transform(DOCUMENT_TEXTS)
GRAPH_ALIASES = {
    "safety_alert": ["safety", "alert", "incident"],
    "inspection_required": ["inspection", "inspect", "closure"],
    "human_review": ["human", "manual", "review"],
    "release_hold": ["release", "authorisation", "authorization", "hold"],
    "identity_unverified": ["identity", "unverified", "verification"]
}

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

def retrieve_hybrid_evidence(query: str, limit: int = 3) -> list[dict[str, Any]]:
    """Fuse word/character TF-IDF ranks with knowledge-graph concept expansion."""
    if not query.strip() or limit <= 0:
        return []
    query_vector = VECTORIZER.transform([query])
    word_scores = (DOCUMENT_MATRIX @ query_vector.T).toarray().ravel()
    char_vector = CHAR_VECTORIZER.transform([query])
    char_scores = (CHAR_DOCUMENT_MATRIX @ char_vector.T).toarray().ravel()
    tokens = set(query.lower().replace("_", " ").split())
    matched_nodes = [node for node, aliases in GRAPH_ALIASES.items() if tokens.intersection(aliases)]
    expanded_nodes = set(matched_nodes)
    for node in matched_nodes:
        expanded_nodes.update(KNOWLEDGE_GRAPH.successors(node))
        expanded_nodes.update(KNOWLEDGE_GRAPH.predecessors(node))
    graph_terms = set()
    for node in expanded_nodes:
        graph_terms.update(GRAPH_ALIASES.get(node, []))
    graph_scores = []
    for document in EVIDENCE:
        doc_terms = set((document["title"] + " " + document["text"] + " " + " ".join(document.get("tags", []))).lower().replace("_", " ").split())
        graph_scores.append(len(doc_terms.intersection(graph_terms)) / max(1, len(graph_terms)))
    def rank_positions(scores):
        ordered = sorted(range(len(scores)), key=lambda i: (-float(scores[i]), EVIDENCE[i]["id"]))
        return {index: rank + 1 for rank, index in enumerate(ordered) if scores[index] > 0}
    word_ranks, char_ranks, graph_ranks = rank_positions(word_scores), rank_positions(char_scores), rank_positions(graph_scores)
    fused = []
    for index, document in enumerate(EVIDENCE):
        rrf = sum(1.0 / (60 + ranks[index]) for ranks in (word_ranks, char_ranks, graph_ranks) if index in ranks)
        if rrf <= 0 or (word_scores[index] <= 0 and graph_scores[index] <= 0):
            continue
        fused.append({"id": document["id"], "title": document["title"], "text": document["text"],
                      "match_score": round(float(rrf), 6), "retrieval_signals": {
                          "word_tfidf": round(float(word_scores[index]), 4),
                          "character_tfidf": round(float(char_scores[index]), 4),
                          "knowledge_graph_overlap": round(float(graph_scores[index]), 4)}})
    return sorted(fused, key=lambda item: (-item["match_score"], item["id"]))[:limit]

def retrieve_semantic_evidence(query: str, limit: int = 3, provider=None) -> list[dict[str, Any]]:
    """Rank the full evidence corpus with a pluggable sentence-embedding provider."""
    if not query.strip() or limit <= 0:
        return []
    if provider is None:
        from .embeddings import SentenceTransformerProvider
        model_name = os.getenv("NEUROSYMBOLIC_EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
        provider = SentenceTransformerProvider(model_name)
    from .embeddings import semantic_scores
    scores = semantic_scores(query, DOCUMENT_TEXTS, provider)
    ranked = sorted(enumerate(scores), key=lambda item: (-item[1], EVIDENCE[item[0]]["id"]))
    return [{"id": EVIDENCE[i]["id"], "title": EVIDENCE[i]["title"], "text": EVIDENCE[i]["text"],
             "semantic_score": round(float(score), 6)} for i, score in ranked[:limit]]

def retrieve_semantic_hybrid(query: str, limit: int = 3, provider=None) -> list[dict[str, Any]]:
    """Fuse semantic embedding ranks with lexical/graph hybrid ranks using RRF."""
    lexical = retrieve_hybrid_evidence(query, limit=len(EVIDENCE))
    semantic = retrieve_semantic_evidence(query, limit=len(EVIDENCE), provider=provider)
    rank_maps = []
    for results in (lexical, semantic):
        rank_maps.append({item["id"]: rank + 1 for rank, item in enumerate(results)})
    semantic_by_id = {item["id"]: item for item in semantic}
    fused = []
    for document in EVIDENCE:
        source_id = document["id"]
        score = sum(1.0 / (60 + ranks[source_id]) for ranks in rank_maps if source_id in ranks)
        if score <= 0:
            continue
        fused.append({"id": source_id, "title": document["title"], "text": document["text"],
                      "match_score": round(score, 6),
                      "retrieval_signals": {
                          "lexical_graph_rank": rank_maps[0].get(source_id),
                          "semantic_rank": rank_maps[1].get(source_id),
                          "semantic_similarity": semantic_by_id.get(source_id, {}).get("semantic_score")}})
    return sorted(fused, key=lambda item: (-item["match_score"], item["id"]))[:limit]


class RagQuery(BaseModel):
    query: str = Field(min_length=3, max_length=300)
    top_k: int = Field(default=3, ge=1, le=5)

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
    threshold = float(POLICY["rules"]["model_probability_threshold"])
    review = (POLICY["rules"]["safety_alert_requires_review"] and case.safety_alert) or (POLICY["rules"]["unverified_identity_requires_review"] and not case.identity_verified) or (POLICY["rules"]["enable_model_threshold"] and signal >= threshold)
    return {
        "case_id": case.case_id, "decision": "HUMAN_REVIEW" if review else "MONITOR",
        "policy_version": POLICY["version"],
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

def grounded_rag_answer(query: str, top_k: int = 3) -> dict[str, Any]:
    """Extractive RAG baseline: retrieve source passages and abstain when none match."""
    matches = retrieve_hybrid_evidence(query, limit=top_k)
    if not matches:
        return {"query": query, "answer": "I cannot answer from the available knowledge base because no matching evidence was retrieved.",
                "abstained": True, "citations": [], "retrieval_method": "Hybrid word/character TF-IDF + knowledge-graph expansion + reciprocal-rank fusion",
                "grounding_notice": "No external or model-generated facts were added."}
    citations = [{"source_id": item["id"], "title": item["title"], "match_score": item["match_score"]} for item in matches]
    answer = "Based only on the retrieved knowledge-base passages: " + " ".join(item["text"] for item in matches)
    return {"query": query, "answer": answer, "abstained": False, "citations": citations,
            "retrieval_method": "TF-IDF lexical retrieval",
            "grounding_notice": "Extractive demonstration: answer text is copied from retrieved source passages. Hybrid rank scores are not calibrated confidence or true semantic similarity."}

def explainability_checks(result: dict[str, Any]) -> dict[str, Any]:
    """Check structural consistency of a trace; this does not prove a decision is correct."""
    rules = result.get("symbolic_rules", [])
    fired = [rule for rule in rules if rule.get("fired") and rule.get("rule") != "evidence_available"]
    graph = result.get("knowledge_graph", {})
    path = graph.get("path", [])
    evidence = result.get("evidence", [])
    checks = {
        "policy_version_present": bool(result.get("policy_version")),
        "decision_matches_review_flag": (result.get("decision") == "HUMAN_REVIEW") == bool(result.get("human_review_required")),
        "fired_rules_have_reasons": all(bool(rule.get("reason")) for rule in fired),
        "graph_path_ends_at_release_hold": (not graph.get("constraint_triggered")) or (bool(path) and path[-1] == "release_hold"),
        "evidence_records_have_source_ids": all(bool(item.get("id")) for item in evidence),
        "model_signal_is_bounded": isinstance(result.get("model_signal", {}).get("value"), (int, float)) and 0 <= result["model_signal"]["value"] <= 1
    }
    return {"checks": checks, "passed": sum(checks.values()), "total": len(checks),
            "structural_consistency_rate": round(sum(checks.values()) / len(checks), 4),
            "fired_rule_count": len(fired), "evidence_count": len(evidence),
            "notice": "Structural trace checks only; passing does not establish factual correctness, fairness, causality or model validity."}


def explainability_suite() -> dict[str, Any]:
    cases = [
        CaseInput(case_id="explain-low-risk", event_frequency=0.01, severity=0.01, identity_verified=True, safety_alert=False, query="human review policy"),
        CaseInput(case_id="explain-safety-alert", event_frequency=0.05, severity=0.05, identity_verified=True, safety_alert=True, query="safety alert inspection"),
        CaseInput(case_id="explain-unverified", event_frequency=0.01, severity=0.01, identity_verified=False, safety_alert=False, query="identity verification")
    ]
    results = []
    for case in cases:
        trace = evaluate_case(case)
        results.append({"case_id": case.case_id, "decision": trace["decision"], "explainability": explainability_checks(trace)})
    checks = [item["explainability"] for item in results]
    total = sum(item["total"] for item in checks)
    passed = sum(item["passed"] for item in checks)
    return {"cases": results, "passed_checks": passed, "total_checks": total,
            "suite_consistency_rate": round(passed / total, 4) if total else None,
            "notice": "Synthetic regression suite; not a human-rated explanation-quality benchmark."}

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
    result = evaluate_case(case)
    audit_id = save_evaluation(result)
    result["audit_id"] = audit_id
    if result["human_review_required"]:
        create_review(audit_id, result["case_id"])
    return result

def monitoring_metrics(limit: int = 200) -> dict[str, Any]:
    """Summarise a bounded recent window; descriptive, not a drift guarantee."""
    records = list_audits(limit)
    decisions = {"HUMAN_REVIEW": 0, "MONITOR": 0}
    scores = []
    for record in records:
        decisions[record["decision"]] = decisions.get(record["decision"], 0) + 1
        detail = get_audit(record["id"])
        if detail:
            value = detail["payload"].get("model_signal", {}).get("value")
            if isinstance(value, (int, float)): scores.append(float(value))
    reviews = list_reviews("ALL")
    review_counts = {"PENDING": 0, "APPROVED": 0, "REJECTED": 0}
    for review in reviews:
        review_counts[review["status"]] = review_counts.get(review["status"], 0) + 1
    return {"window": "latest_" + str(limit) + "_audits", "evaluations": len(records),
            "decision_counts": decisions, "review_counts": review_counts,
            "mean_model_signal": round(sum(scores) / len(scores), 4) if scores else None,
            "scored_evaluations": len(scores),
            "notice": "Descriptive metrics over a bounded recent audit window; not a validated drift detector."}

@app.get("/metrics")
def get_metrics(limit: int = 200):
    if limit < 1 or limit > 200:
        raise HTTPException(status_code=400, detail="limit must be between 1 and 200")
    return monitoring_metrics(limit)

@app.post("/rag/semantic")
def semantic_rag_query(request: RagQuery):
    try:
        matches = retrieve_semantic_hybrid(request.query, request.top_k)
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    if not matches:
        return {"query": request.query, "abstained": True, "answer": "No evidence was retrieved.", "citations": []}
    return {"query": request.query, "abstained": False,
            "answer": "Based only on retrieved passages: " + " ".join(item["text"] for item in matches),
            "citations": [{"source_id": item["id"], "title": item["title"], "match_score": item["match_score"],
                           "semantic_similarity": item["retrieval_signals"]["semantic_similarity"]} for item in matches],
            "retrieval_method": "Sentence embeddings + lexical/graph RRF",
            "notice": "Extractive answer; semantic similarities are not calibrated confidence."}

@app.post("/rag")
def rag_query(request: RagQuery):
    return grounded_rag_answer(request.query, request.top_k)

@app.get("/rag/evaluate")
def evaluate_rag_retrieval(top_k: int = 3):
    """Run the small local benchmark against the current hybrid retriever."""
    if top_k < 1 or top_k > 10:
        raise HTTPException(status_code=400, detail="top_k must be between 1 and 10")
    from .evaluation import evaluate_retrieval
    return evaluate_retrieval(retrieve_hybrid_evidence, top_k=top_k)



class BenchmarkAdjudication(BaseModel):
    status: str = Field(pattern="^(APPROVED|REJECTED)$")
    reviewer: str = Field(min_length=2, max_length=80)
    rationale: str = Field(min_length=10, max_length=1000)
    relevant_source_ids: list[str] = Field(default_factory=list, max_length=20)


@app.get("/rag/benchmark/review")
def get_benchmark_review():
    from .evaluation import load_benchmark
    reviews = {item["case_id"]: item for item in benchmark_review_store.list_reviews()}
    evidence = {item["id"]: item for item in EVIDENCE}
    result = []
    for case in load_benchmark():
        record = reviews.get(case["case_id"], {})
        source_ids = record.get("relevant_source_ids", case.get("relevant_source_ids", []))
        result.append({**case, "review_status": record.get("status", "PENDING"),
            "reviewer": record.get("reviewer"), "reviewed_at": record.get("reviewed_at"),
            "rationale": record.get("rationale", ""), "reviewed_source_ids": source_ids,
            "source_passages": [{"id": source["id"], "title": source["title"], "text": source["text"]}
                for source in EVIDENCE]})
    counts = {status: sum(1 for item in result if item["review_status"] == status) for status in ("PENDING", "APPROVED", "REJECTED")}
    return {"cases": result, "counts": counts, "approved_export_available": counts["PENDING"] == 0 and counts["REJECTED"] == 0}


@app.post("/rag/benchmark/review/{case_id}")
def adjudicate_benchmark_case(case_id: str, update: BenchmarkAdjudication):
    from .evaluation import load_benchmark
    known = {case["case_id"] for case in load_benchmark()}
    if case_id not in known:
        raise HTTPException(status_code=404, detail="Benchmark case not found")
    source_ids = {item["id"] for item in EVIDENCE}
    if not set(update.relevant_source_ids).issubset(source_ids):
        raise HTTPException(status_code=400, detail="One or more source IDs are not in the evidence corpus")
    record = benchmark_review_store.save_review(case_id, update.status, update.reviewer.strip(),
        update.rationale.strip(), update.relevant_source_ids)
    if record is None:
        raise HTTPException(status_code=409, detail="This benchmark case has already been adjudicated")
    return record




class BenchmarkVote(BaseModel):
    status: str = Field(pattern="^(APPROVED|REJECTED)$")
    reviewer: str = Field(min_length=2, max_length=80)
    rationale: str = Field(min_length=10, max_length=1000)
    relevant_source_ids: list[str] = Field(default_factory=list, max_length=20)


@app.post("/rag/benchmark/votes/{case_id}")
def submit_benchmark_vote(case_id: str, vote: BenchmarkVote):
    from .evaluation import load_benchmark
    known = {case["case_id"] for case in load_benchmark()}
    if case_id not in known:
        raise HTTPException(status_code=404, detail="Benchmark case not found")
    source_ids = {item["id"] for item in EVIDENCE}
    if not set(vote.relevant_source_ids).issubset(source_ids):
        raise HTTPException(status_code=400, detail="One or more source IDs are not in the evidence corpus")
    saved = benchmark_review_store.submit_vote(case_id, vote.status, vote.reviewer, vote.rationale, vote.relevant_source_ids)
    if saved is None:
        raise HTTPException(status_code=409, detail="This reviewer has already voted on this case")
    return saved


@app.get("/rag/benchmark/votes")
def get_benchmark_votes():
    from .evaluation import load_benchmark
    known = {case["case_id"] for case in load_benchmark()}
    votes = [vote for vote in benchmark_review_store.list_votes() if vote["case_id"] in known]
    return {"votes": votes, "agreement": benchmark_review_store.agreement_report(known)}

@app.get("/rag/benchmark/quality")
def benchmark_quality_report():
    from .evaluation import load_benchmark
    benchmark = load_benchmark()
    reviews = {item["case_id"]: item for item in benchmark_review_store.list_reviews()}
    statuses = {status: sum(1 for case in benchmark
        if reviews.get(case["case_id"], {}).get("status", "PENDING") == status)
        for status in ("PENDING", "APPROVED", "REJECTED")}
    reviewed = [reviews[case["case_id"]] for case in benchmark if case["case_id"] in reviews]
    reviewed_ids = {case["case_id"] for case in benchmark if case["case_id"] in reviews}
    label_changes = []
    for case in benchmark:
        record = reviews.get(case["case_id"])
        if record and set(record["relevant_source_ids"]) != set(case.get("relevant_source_ids", [])):
            label_changes.append({"case_id": case["case_id"], "proposed_source_ids": case.get("relevant_source_ids", []),
                "reviewed_source_ids": record["relevant_source_ids"], "status": record["status"]})
    reviewer_ids = sorted({item["reviewer"] for item in reviewed})
    return {
        "benchmark_cases": len(benchmark),
        "label_quality": {
            "approved": statuses["APPROVED"], "pending": statuses["PENDING"], "rejected": statuses["REJECTED"],
            "approval_coverage": round(statuses["APPROVED"] / len(benchmark), 4) if benchmark else 0,
            "label_changes_from_proposal": len(label_changes), "changes": label_changes,
        },
        "reviewer_agreement": benchmark_review_store.agreement_report({case["case_id"] for case in benchmark}),
        "unresolved_disagreements": {
            "count": benchmark_review_store.agreement_report({case["case_id"] for case in benchmark})["unresolved_disagreement_count"],
            "cases": benchmark_review_store.agreement_report({case["case_id"] for case in benchmark})["unresolved_disagreements"],
            "note": "Disagreement means two independent votes differ on status or relevant source IDs.",
        },
        "completion": {"reviewed": len(reviewed_ids), "total": len(benchmark), "pending": statuses["PENDING"]},
        "notice": "Synthetic teaching benchmark. Label approval is not proof of external validity; reviewer agreement cannot be inferred without independent ratings.",
    }

@app.get("/rag/benchmark/approved")
def export_approved_benchmark():
    from .evaluation import load_benchmark
    approved = {item["case_id"]: item for item in benchmark_review_store.list_reviews("APPROVED")}
    benchmark = load_benchmark()
    if len(approved) != len(benchmark):
        raise HTTPException(status_code=409, detail="Export requires every benchmark case to be approved and none rejected")
    exported = []
    for case in benchmark:
        review = approved[case["case_id"]]
        exported.append({**case, "relevant_source_ids": review["relevant_source_ids"],
            "adjudicated_by": review["reviewer"], "adjudicated_at": review["reviewed_at"],
            "adjudication_rationale": review["rationale"]})
    return {"schema_version": "1.0", "adjudication_status": "HUMAN_REVIEWED", "case_count": len(exported), "cases": exported}

@app.get("/rag/compare")
def compare_rag_retrievers(top_k: int = 3):
    """Compare lexical/graph retrieval with optional sentence-embedding hybrid retrieval."""
    if top_k < 1 or top_k > 10:
        raise HTTPException(status_code=400, detail="top_k must be between 1 and 10")
    from .evaluation import compare_retrievers
    baseline = evaluate_rag_retrieval(top_k)["cases"]
    try:
        report = compare_retrievers(
            retrieve_hybrid_evidence,
            retrieve_semantic_hybrid,
            top_k=top_k,
        )
        return {"semantic_available": True, **report}
    except RuntimeError as exc:
        return {
            "semantic_available": False,
            "baseline": evaluate_rag_retrieval(top_k),
            "candidate": None,
            "candidate_minus_baseline": None,
            "semantic_unavailable_reason": str(exc),
            "notice": "Install requirements-semantic.txt and allow the model weights to load to run the semantic comparison.",
        }

@app.get("/explainability")
def get_explainability():
    return explainability_suite()

@app.get("/policy")
def get_policy():
    return POLICY

@app.get("/audit")
def audit_history(limit: int = 50):
    if limit < 1 or limit > 200:
        raise HTTPException(status_code=400, detail="limit must be between 1 and 200")
    return list_audits(limit)

@app.get("/audit/{audit_id}")
def audit_detail(audit_id: int):
    record = get_audit(audit_id)
    if record is None:
        raise HTTPException(status_code=404, detail="Audit record not found")
    return record

class ReviewUpdate(BaseModel):
    status: str = Field(pattern="^(APPROVED|REJECTED)$")
    reviewer: str = Field(min_length=1, max_length=80)
    comment: str = Field(default="", max_length=500)

@app.get("/reviews")
def review_queue(status: str = "PENDING"):
    if status not in {"PENDING", "APPROVED", "REJECTED", "ALL"}:
        raise HTTPException(status_code=400, detail="Unsupported review status")
    return list_reviews(status)

@app.post("/reviews/{review_id}")
def decide_review(review_id: int, update: ReviewUpdate):
    record = update_review(review_id, update.status, update.reviewer, update.comment)
    if record is None:
        raise HTTPException(status_code=404, detail="Pending review not found")
    return record
