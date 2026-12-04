# Capstone — Enterprise Neuro-Symbolic Assistant

A runnable educational reference application combining a deterministic numeric signal, inspectable evidence retrieval, a small knowledge graph, explicit symbolic rules and an audit-style trace.

## Run the API

Python 3.10+ is recommended.

```bash
pip install -r requirements.txt
uvicorn projects.enterprise_risk_assistant.app:app --reload
```

Open http://127.0.0.1:8000/docs for the interactive API documentation.

## Open the interactive interface

Open [the standalone capstone interface](../../docs/capstone.html) from the GitHub Pages site or locally in a browser. It works in standalone mode without a running API. To use the Python backend, start the API and enter `http://127.0.0.1:8000` in the interface.

## API walkthrough

```bash
curl http://127.0.0.1:8000/health
curl http://127.0.0.1:8000/evidence
curl -X POST http://127.0.0.1:8000/evaluate \
  -H "Content-Type: application/json" \
  -d '{"case_id":"demo-42","event_frequency":0.82,"severity":0.9,"identity_verified":true,"safety_alert":true,"query":"safety alert inspection human review"}'
```

## Design boundaries

- The score is a deterministic weighted formula, not a trained neural network.
- Retrieval is lexical keyword overlap, not semantic vector search.
- The graph is a small hand-authored demonstration, not a complete ontology.
- Evidence is synthetic and included for reproducibility.
- Human review is deliberately conservative for safety alerts and unverified identity.
- This project is not validated for operational, safety, credit or compliance decisions.

## Suggested extensions

1. Replace the teaching score with a calibrated model and document its training/evaluation data.
2. Add vector retrieval while preserving source IDs and access controls.
3. Version graph facts and policies with provenance and effective dates.
4. Add authentication, authorisation, rate limiting and structured audit storage.
5. Add human-review workflow and feedback capture.
6. Run fairness, robustness, security and policy regression tests before deployment.
