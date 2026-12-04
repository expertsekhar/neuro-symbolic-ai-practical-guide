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

 
## Audit, policy and human review

Every API evaluation is persisted to SQLite with its complete JSON decision trace. The default database is data/audit.db; set NEUROSYMBOLIC_AUDIT_DB to select another local path. Cases requiring human review create a PENDING queue item. Reviewers can record APPROVED or REJECTED with a reviewer identifier and comment; each item can be decided only once.

The active demonstration policy is data/policy.json and its version appears in each evaluation. New endpoints: GET /policy, GET /audit, GET /audit/{id}, GET /reviews, and POST /reviews/{id}. This educational sample does not provide authentication, role-based authorisation, tamper-evident storage, retention controls, or production approval controls. Do not expose these endpoints publicly or use this application for real decisions.


## Audit, policy and human review

Each API evaluation is persisted to SQLite with its full JSON trace. The default database is data/audit.db; set NEUROSYMBOLIC_AUDIT_DB to select another local path. Cases requiring review create a PENDING queue item. Reviewers can record APPROVED or REJECTED with an identifier and comment; each item can be decided only once.

The active policy is data/policy.json and its version appears in every evaluation. New endpoints: GET /policy, GET /audit, GET /audit/{id}, GET /reviews, and POST /reviews/{id}. This educational sample has no authentication, role-based authorisation, tamper-evident storage, retention controls or production approval controls. Do not expose it publicly or use it for real decisions.
