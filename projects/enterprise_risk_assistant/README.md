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
- **Evidence retrieval:** Hybrid retrieval fuses word-level TF-IDF, character n-gram TF-IDF, knowledge-graph concept expansion and reciprocal-rank fusion. It remains a lexical/graph baseline, not a transformer embedding model or vector database.
- **Knowledge graph:** NetworkX graph loaded from `data/knowledge_graph.json`; evidence documents are stored in `data/evidence.json`.
- **Symbolic policy:** Safety alerts, unverified identity and high model probability can require human review.
- **Audit trace:** API response includes model method, fired rules, graph path, retrieved source IDs and explanation.

All data are synthetic. This project is for education only, not a production safety, credit, compliance or operational decision system. CORS is permissive for local demonstration and must be restricted before deployment.

 
## Governance and monitoring

Each API evaluation is persisted to SQLite with its complete JSON trace. Set `NEUROSYMBOLIC_AUDIT_DB` to choose a local database path. Cases requiring review create a PENDING queue item; each item can be decided once using APPROVED or REJECTED.

- `GET /policy` — active versioned demonstration policy
- `GET /audit?limit=50` and `GET /audit/{id}` — persisted evaluation records
- `GET /reviews?status=PENDING` and `POST /reviews/{id}` — human-review queue
- `GET /metrics?limit=200` — bounded recent decision counts, review counts and mean model signal
- `GET /explainability` — structural trace checks over three synthetic regression cases
- `POST /rag` — hybrid lexical/graph retrieval with source citations and abstention
- `POST /rag/semantic` — optional sentence-embedding retrieval fused with lexical/graph ranks

Monitoring metrics are descriptive summaries, not a validated drift detector or model-performance assessment. Explainability checks validate trace structure and internal consistency only; they do not prove factual correctness, fairness, causality or model validity. The sample has no authentication, role-based authorisation, tamper-evident storage, retention controls or production approval controls. Do not expose it publicly or use it for real decisions.

## Grounded RAG demonstration

Send `{"query":"safety alert inspection","top_k":3}` to `POST /rag`. The endpoint retrieves passages from `data/evidence.json`, returns an extractive answer and source IDs, and abstains when no passage matches. It uses word and character TF-IDF indexes, expands matched concepts through the NetworkX knowledge graph, and fuses ranked lists using reciprocal-rank fusion. It does not use an LLM, transformer embeddings or a vector database. Each result exposes component retrieval signals; the fused score is not calibrated confidence. Match scores are lexical relevance signals, not calibrated confidence. This deliberately small implementation makes grounding and abstention behaviour inspectable before adding a generative model.

## Optional semantic embeddings

The default installation remains lightweight. To enable a real local sentence-embedding model:

```bash
pip install -r requirements-semantic.txt
uvicorn projects.enterprise_risk_assistant.app:app --reload
```

`POST /rag/semantic` lazily loads `sentence-transformers/all-MiniLM-L6-v2` by default. Set `NEUROSYMBOLIC_EMBEDDING_MODEL` to another compatible local model name. The first run may download model weights. The provider is pluggable through the `EmbeddingProvider` protocol, and tests use a deterministic fake provider without downloading models. Semantic similarities are not calibrated confidence; answers remain extractive and source-cited.


## Retrieval evaluation benchmark

Run the deterministic local benchmark with `GET /rag/evaluate?top_k=3`. The benchmark in `data/rag_benchmark.json` covers four answerable queries with expected evidence IDs and one deliberately unanswerable query. The report includes Recall@K, Precision@K, mean reciprocal rank (MRR), citation coverage and abstention accuracy, with per-case retrieved IDs. These metrics are computed against a small synthetic dataset and should be used to demonstrate evaluation methodology—not as evidence of production quality, model confidence or generalisation. No external API or embedding-model download is required.


## Comparing lexical and semantic retrieval

Use `GET /rag/compare?top_k=3` to run the same benchmark against the lexical/knowledge-graph baseline and the optional sentence-embedding + lexical/graph retriever. The response includes both metric sets and candidate-minus-baseline deltas. Without the optional dependencies/model, the endpoint still returns baseline metrics and an explicit semantic-unavailable reason. Install `requirements-semantic.txt` and make model weights available to enable the comparison. This is a small synthetic benchmark, not a statistically validated comparison.


### Benchmark query coverage

The benchmark now includes direct lookups, paraphrases, harder indirect wording, ambiguous queries with multiple relevant sources, and unanswerable requests across unrelated topics. Reports group pass rates and abstention counts by query type so weaknesses are visible instead of being hidden in one aggregate score. The corpus and labels remain small, synthetic teaching fixtures; expand and independently review the dataset before drawing conclusions about a real deployment.


### RAG error analysis

Each benchmark result now includes a diagnostic label: `RETRIEVAL_MISS` (no expected evidence in top-K), `RANKING_ISSUE` (relevant evidence appears below rank one), `FALSE_POSITIVE_NO_ABSTENTION` (retrieval returned evidence for an unanswerable query), `CORRECT_ABSTENTION`, or `GROUNDED_RETRIEVAL`. The capstone error-analysis panel summarizes these categories and lists failed queries with expected and retrieved source IDs. These labels are deterministic diagnostics for this small benchmark, not a substitute for expert review of retrieval quality.


## Human adjudication of the RAG benchmark

The benchmark now has a companion register at `data/rag_benchmark_review.json`. It records each case, its proposed evidence IDs, a reviewer field, review timestamp, rationale and explicit PENDING status. This is an adjudication workflow—not a claim that the labels have already been human-validated. A qualified reviewer should inspect each query against `data/evidence.json`, confirm or correct the expected evidence IDs, document rationale, and approve the case before using the benchmark as validated ground truth. The evaluation response reports pending/approved/rejected counts and labels individual cases with their adjudication status. Until review is completed, all metrics remain exploratory results on proposed synthetic labels.


### Interactive human adjudication

In API mode, section 14 loads all 17 proposed cases and source passages. A reviewer can correct relevant source IDs, enter an identifier and rationale, and approve or reject each case. Decisions persist in SQLite and each case can be adjudicated once. The approved export endpoint returns a HUMAN_REVIEWED dataset only when every case has been approved; otherwise it returns HTTP 409. Endpoints: GET /rag/benchmark/review, POST /rag/benchmark/review/{case_id}, and GET /rag/benchmark/approved. This demonstration has no authentication or reviewer identity verification; do not use it as a production approval system. The benchmark remains pending until real reviewers complete the process.


### Benchmark quality report

Section 15 and `GET /rag/benchmark/quality` separate label adjudication quality from retrieval metrics. The report shows approval coverage, pending/rejected counts, changes from proposed labels, completion, and rejected cases requiring follow-up. Reviewer agreement is deliberately reported as NOT MEASURABLE: the current workflow stores one final review per case and therefore cannot calculate inter-rater reliability. Do not interpret rejected labels as proven reviewer disagreements. Independent double-review and a multi-rater adjudication model are required before reporting agreement statistics such as Cohen's kappa or Krippendorff's alpha.

### Independent double-review and agreement

Section 16 supports independent votes. Submit one vote per reviewer and case using POST /rag/benchmark/votes/{case_id}; duplicate votes by the same reviewer are rejected. GET /rag/benchmark/votes returns votes and agreement analysis. With two votes per case, the report calculates exact agreement on status plus evidence IDs, status-only agreement, and binary Cohen's kappa for APPROVED/REJECTED. Cases differing in either status or source IDs are listed as unresolved disagreements. Kappa is omitted when no comparable cases exist and should be interpreted cautiously on small or imbalanced samples. Independent votes do not automatically replace the separate final-adjudication/export workflow. Authentication and verified reviewer identities are not implemented.
