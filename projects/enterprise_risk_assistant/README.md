# Capstone — Enterprise Neuro-Symbolic Assistant

A self-contained educational reference application combining:
- A deterministic numeric signal (clearly labelled as a teaching score, not a trained model)
- Lexical retrieval over a small, inspectable evidence set
- A NetworkX knowledge graph with multi-hop paths
- Explicit symbolic review rules
- A structured explanation and audit-style trace
- FastAPI endpoints for health, evidence lookup and case evaluation

## Run locally

Python 3.10+ is recommended.

```bash
pip install -r requirements.txt
uvicorn projects.enterprise_risk_assistant.app:app --reload
```

Open http://127.0.0.1:8000/docs for interactive API documentation.

## API walkthrough

### Health
```bash
curl http://127.0.0.1:8000/health
```

### List evidence
```bash
curl http://127.0.0.1:8000/evidence
```

### Evaluate a synthetic case
```bash
curl -X POST http://127.0.0.1:8000/evaluate \
  -H "Content-Type: application/json" \
  -d '{"case_id":"demo-42","event_frequency":0.82,"severity":0.9,"identity_verified":true,"safety_alert":true,"query":"safety alert inspection human review"}'
```

The response contains the numeric signal and its method, fired/not-fired symbolic rules, graph path, retrieved evidence identifiers, explanation and disclaimer.

## Design boundaries

- The score is a deterministic weighted formula, not a trained neural network.
- Retrieval is lexical keyword overlap, not semantic vector search.
- The graph is a small hand-authored demonstration, not a complete ontology.
- Evidence is synthetic and included for reproducibility.
- Human review is deliberately conservative for safety alerts and unverified identity.
- The API does not make real risk, safety, credit or compliance decisions.

## Suggested extensions

1. Replace the teaching score with a calibrated model and document its training/evaluation data.
2. Add a vector retrieval adapter while preserving source IDs and access controls.
3. Version graph facts and policies; add provenance and effective dates.
4. Add authentication, authorisation, rate limiting and structured audit storage.
5. Add human-review workflow and feedback capture.
6. Run fairness, robustness, security and policy regression tests before any deployment.
