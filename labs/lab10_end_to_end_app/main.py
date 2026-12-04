"""A tiny end-to-end neuro-symbolic decision pipeline."""
from labs.lab06_retrieval_grounding.main import retrieve
from labs.lab08_explainability_trace.main import assess

def decide(query: str, signal: float):
    evidence = retrieve(query, limit=3)
    result = assess(signal)
    return {
        "decision": result["decision"],
        "explanation": result["explanation"],
        "trace": result["trace"],
        "evidence": [{"id": item["id"], "text": item["text"]} for item in evidence],
        "evidence_sufficient": bool(evidence),
        "human_review_required": result["decision"] == "review",
    }

if __name__ == "__main__":
    print(decide("high severity incident human review", 0.82))
