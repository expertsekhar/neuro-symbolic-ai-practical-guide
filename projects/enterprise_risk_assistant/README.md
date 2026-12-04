# Capstone — Enterprise Neuro-Symbolic Assistant

Version 2.0 adds a reproducible scikit-learn classifier trained on synthetic data, TF-IDF evidence retrieval and a knowledge graph loaded from versioned JSON files. Explicit policy rules still govern mandatory human review.

## Run locally

```bash
pip install -r requirements.txt
uvicorn projects.enterprise_risk_assistant.app:app --reload
```

Open http://127.0.0.1:8000/docs. The browser companion is available at [Interactive Capstone](../../docs/capstone.html). Start the API and use `http://127.0.0.1:8000` in its API connection field.

## API

- `GET /health` — service and component status
- `GET /evidence` — evidence identifiers
- `GET /evidence/{id}` — inspect one source document
- `GET /graph` — versioned graph data
- `POST /evaluate` — combined neural, retrieval and symbolic evaluation

Example:

```bash
curl -X POST http://127.0.0.1:8000/evaluate \
  -H "Content-Type: application/json" \
  -d '{"case_id":"demo-42","event_frequency":0.82,"severity":0.9,"identity_verified":true,"safety_alert":true,"query":"safety alert inspection human review"}'
```

## Architecture and limitations

- **Neural/statistical component:** LogisticRegression trained at startup on reproducibly generated synthetic data (seed 42). This is a genuine fitted classifier, but not trained or validated on real enterprise cases.
- **Evidence retrieval:** TF-IDF vectorisation with unigrams and bigrams. It is a lightweight lexical baseline, not a transformer embedding model.
- **Knowledge graph:** NetworkX graph loaded from `data/knowledge_graph.json`; evidence documents are stored in `data/evidence.json`.
- **Symbolic policy:** Safety alerts, unverified identity and high model probability can require human review.
- **Audit trace:** API response includes model method, fired rules, graph path, retrieved source IDs and explanation.

All data are synthetic. This project is for education only, not a production safety, credit, compliance or operational decision system. CORS is permissive for local demonstration and must be restricted before deployment.
