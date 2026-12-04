from projects.enterprise_risk_assistant.app import app, CaseInput, evaluate_case, predict_signal, retrieve_evidence, graph_trace, KNOWLEDGE_GRAPH

def test_routes_registered():
    paths = {route.path for route in app.routes}
    assert {"/health", "/evidence", "/evidence/{evidence_id}", "/evaluate", "/graph"}.issubset(paths)

def test_trained_model_is_reproducible_and_bounded():
    score = predict_signal(0.9, 0.9)
    assert 0 <= score <= 1
    assert score == predict_signal(0.9, 0.9)
    assert score > predict_signal(0.1, 0.1)

def test_tfidf_retrieval_returns_source_ids():
    results = retrieve_evidence("safety alert inspection")
    assert results and results[0]["id"] == "OPS-003"
    assert results[0]["match_score"] > 0

def test_retrieval_handles_empty_or_unknown_query():
    assert retrieve_evidence("") == []
    assert retrieve_evidence("quasar banana telescope") == []

def test_graph_loaded_from_versioned_data():
    assert KNOWLEDGE_GRAPH.has_edge("safety_alert", "inspection_required")
    assert graph_trace(True, True)["path"][-1] == "release_hold"

def test_safety_policy_overrides_low_model_score():
    case = CaseInput(event_frequency=0.05, severity=0.05, identity_verified=True, safety_alert=True, query="safety inspection")
    result = evaluate_case(case)
    assert result["decision"] == "HUMAN_REVIEW"
    assert result["human_review_required"]

def test_model_threshold_can_trigger_review():
    case = CaseInput(event_frequency=0.99, severity=0.99, identity_verified=True, safety_alert=False)
    assert evaluate_case(case)["decision"] == "HUMAN_REVIEW"

def test_low_signal_verified_case_is_monitor():
    case = CaseInput(event_frequency=0.01, severity=0.01, identity_verified=True, safety_alert=False)
    assert evaluate_case(case)["decision"] == "MONITOR"

def test_unverified_identity_requires_review():
    case = CaseInput(event_frequency=0.01, severity=0.01, identity_verified=False, safety_alert=False)
    assert evaluate_case(case)["decision"] == "HUMAN_REVIEW"

def test_input_validation_rejects_out_of_range():
    try:
        CaseInput(event_frequency=1.5, severity=0.2)
    except Exception:
        return
    raise AssertionError("Out-of-range input should be rejected")

def test_audit_and_review_storage(tmp_path, monkeypatch):
    from projects.enterprise_risk_assistant import audit_store
    monkeypatch.setattr(audit_store, "DB_PATH", tmp_path / "audit.sqlite3")
    audit_store.init_db()
    payload = {"case_id": "audit-demo", "decision": "HUMAN_REVIEW", "policy_version": "1.0.0"}
    audit_id = audit_store.save_evaluation(payload)
    audit_store.create_review(audit_id, "audit-demo")
    assert audit_store.get_audit(audit_id)["payload"]["case_id"] == "audit-demo"
    review = audit_store.list_reviews()[0]
    assert review["status"] == "PENDING"
    assert audit_store.update_review(review["id"], "APPROVED", "Reviewer", "Checked")["status"] == "APPROVED"
    assert audit_store.update_review(review["id"], "REJECTED", "Other", "") is None

def test_policy_and_governance_routes_registered():
    paths = {route.path for route in app.routes}
    assert {"/policy", "/audit", "/audit/{audit_id}", "/reviews", "/reviews/{review_id}"}.issubset(paths)

def test_policy_version_is_in_evaluation():
    from projects.enterprise_risk_assistant.app import POLICY
    result = evaluate_case(CaseInput(event_frequency=0.01, severity=0.01))
    assert result["policy_version"] == POLICY["version"]

def test_audit_and_review_storage(tmp_path, monkeypatch):
    from projects.enterprise_risk_assistant import audit_store
    monkeypatch.setattr(audit_store, "DB_PATH", tmp_path / "audit.sqlite3")
    audit_store.init_db()
    payload = {"case_id": "audit-demo", "decision": "HUMAN_REVIEW", "policy_version": "1.0.0"}
    audit_id = audit_store.save_evaluation(payload)
    audit_store.create_review(audit_id, "audit-demo")
    assert audit_store.get_audit(audit_id)["payload"]["case_id"] == "audit-demo"
    review = audit_store.list_reviews()[0]
    assert review["status"] == "PENDING"
    assert audit_store.update_review(review["id"], "APPROVED", "Reviewer", "Checked")["status"] == "APPROVED"
    assert audit_store.update_review(review["id"], "REJECTED", "Other", "") is None

def test_policy_and_governance_routes_registered():
    paths = {route.path for route in app.routes}
    assert {"/policy", "/audit", "/audit/{audit_id}", "/reviews", "/reviews/{review_id}"}.issubset(paths)

def test_policy_version_is_in_evaluation():
    from projects.enterprise_risk_assistant.app import POLICY
    result = evaluate_case(CaseInput(event_frequency=0.01, severity=0.01))
    assert result["policy_version"] == POLICY["version"]

def test_monitoring_metrics_empty_and_populated(tmp_path, monkeypatch):
    from projects.enterprise_risk_assistant import audit_store
    from projects.enterprise_risk_assistant.app import monitoring_metrics
    monkeypatch.setattr(audit_store, "DB_PATH", tmp_path / "metrics.sqlite3")
    audit_store.init_db()
    empty = monitoring_metrics()
    assert empty["evaluations"] == 0
    assert empty["mean_model_signal"] is None
    payload = {"case_id": "metrics-case", "decision": "MONITOR", "policy_version": "1.0.0", "model_signal": {"value": 0.42}}
    audit_id = audit_store.save_evaluation(payload)
    audit_store.create_review(audit_id, "metrics-case")
    result = monitoring_metrics()
    assert result["evaluations"] == 1
    assert result["decision_counts"]["MONITOR"] == 1
    assert result["mean_model_signal"] == 0.42
    assert result["review_counts"]["PENDING"] == 1


def test_explainability_checks_detect_consistent_trace():
    from projects.enterprise_risk_assistant.app import explainability_checks
    trace = evaluate_case(CaseInput(event_frequency=0.01, severity=0.01, identity_verified=True, safety_alert=False, query="human review policy"))
    report = explainability_checks(trace)
    assert report["passed"] == report["total"]
    assert report["structural_consistency_rate"] == 1.0

def test_explainability_suite_covers_safety_and_identity_cases():
    from projects.enterprise_risk_assistant.app import explainability_suite
    report = explainability_suite()
    assert len(report["cases"]) == 3
    assert report["total_checks"] > 0
    assert report["suite_consistency_rate"] == 1.0

def test_explainability_flags_missing_policy_version():
    from projects.enterprise_risk_assistant.app import explainability_checks
    trace = evaluate_case(CaseInput(event_frequency=0.01, severity=0.01))
    trace["policy_version"] = ""
    report = explainability_checks(trace)
    assert report["checks"]["policy_version_present"] is False
    assert report["passed"] < report["total"]


def test_grounded_rag_returns_source_citations():
    from projects.enterprise_risk_assistant.app import grounded_rag_answer
    result = grounded_rag_answer("safety alert inspection", top_k=2)
    assert result["abstained"] is False
    assert result["citations"]
    assert result["citations"][0]["source_id"] == "OPS-003"
    assert "inspection" in result["answer"].lower()

def test_grounded_rag_abstains_without_matching_evidence():
    from projects.enterprise_risk_assistant.app import grounded_rag_answer
    result = grounded_rag_answer("quasar banana telescope")
    assert result["abstained"] is True
    assert result["citations"] == []

def test_rag_query_input_validation():
    from projects.enterprise_risk_assistant.app import RagQuery
    try:
        RagQuery(query="x", top_k=99)
    except Exception:
        return
    raise AssertionError("Invalid RAG query should be rejected")


def test_hybrid_retrieval_combines_lexical_and_graph_signals():
    from projects.enterprise_risk_assistant.app import retrieve_hybrid_evidence
    results = retrieve_hybrid_evidence("safety alert inspection")
    assert results and results[0]["id"] == "OPS-003"
    signals = results[0]["retrieval_signals"]
    assert {"word_tfidf", "character_tfidf", "knowledge_graph_overlap"}.issubset(signals)

def test_hybrid_retrieval_expands_related_graph_concepts():
    from projects.enterprise_risk_assistant.app import retrieve_hybrid_evidence
    results = retrieve_hybrid_evidence("safety")
    ids = {item["id"] for item in results}
    assert "OPS-003" in ids
    assert all("retrieval_signals" in item for item in results)

def test_hybrid_retrieval_abstains_for_unrelated_terms():
    from projects.enterprise_risk_assistant.app import retrieve_hybrid_evidence
    assert retrieve_hybrid_evidence("quasar banana telescope") == []



def test_hybrid_retrieval_does_not_accept_character_only_noise():
    from projects.enterprise_risk_assistant.app import retrieve_hybrid_evidence
    assert retrieve_hybrid_evidence("quasar banana telescope") == []

def test_semantic_scores_with_pluggable_embedding_provider():
    from projects.enterprise_risk_assistant.embeddings import semantic_scores
    class FakeProvider:
        def encode(self, texts):
            vectors = {"query": [1.0, 0.0], "relevant": [0.9, 0.1], "other": [0.0, 1.0]}
            return __import__("numpy").array([vectors[text] for text in texts])
    scores = semantic_scores("query", ["relevant", "other"], FakeProvider())
    assert scores[0] > scores[1]
    assert scores[0] > 0.9

def test_semantic_scores_empty_inputs():
    from projects.enterprise_risk_assistant.embeddings import semantic_scores
    class NeverCalled:
        def encode(self, texts):
            raise AssertionError("Should not encode empty input")
    assert semantic_scores("", ["doc"], NeverCalled()) == []
    assert semantic_scores("query", [], NeverCalled()) == []

def test_semantic_route_registered():
    assert "/rag/semantic" in {route.path for route in app.routes}

def test_rag_evaluation_metrics_and_abstention():
    from projects.enterprise_risk_assistant.evaluation import evaluate_retrieval
    from projects.enterprise_risk_assistant.app import retrieve_hybrid_evidence
    report = evaluate_retrieval(retrieve_hybrid_evidence, top_k=3)
    metrics = report["metrics"]
    assert report["benchmark_cases"] == 17
    assert metrics["recall_at_k"] is not None
    assert metrics["precision_at_k"] is not None
    assert metrics["mean_reciprocal_rank"] is not None
    assert metrics["citation_coverage"] is not None
    assert metrics["abstention_accuracy"] >= 0.75
    assert report["cases"][-1]["abstained"] is True

def test_rag_evaluation_rejects_invalid_k():
    from projects.enterprise_risk_assistant.evaluation import evaluate_retrieval
    try:
        evaluate_retrieval(lambda query, limit: [], top_k=0, benchmark=[{"case_id":"x","query":"x","relevant_source_ids":[]}])
    except ValueError:
        return
    raise AssertionError("Invalid top_k should be rejected")

def test_rag_evaluation_route_registered():
    assert "/rag/evaluate" in {route.path for route in app.routes}


def test_retriever_comparison_reports_metric_deltas():
    from projects.enterprise_risk_assistant.evaluation import compare_retrievers
    relevant = lambda query, limit: [{"id": "A"}]
    empty = lambda query, limit: []
    cases = [{"case_id": "known", "query": "known", "relevant_source_ids": ["A"]}]
    report = compare_retrievers(relevant, empty, top_k=1, benchmark=cases)
    assert report["candidate_minus_baseline"]["recall_at_k"] == -1.0
    assert report["baseline"]["metrics"]["recall_at_k"] == 1.0
    assert report["candidate"]["metrics"]["recall_at_k"] == 0.0

def test_rag_comparison_route_registered():
    assert "/rag/compare" in {route.path for route in app.routes}


def test_expanded_benchmark_covers_query_difficulty_and_types():
    from projects.enterprise_risk_assistant.evaluation import load_benchmark, evaluate_retrieval
    cases = load_benchmark()
    kinds = {case["query_type"] for case in cases}
    assert len(cases) >= 15
    assert {"direct", "paraphrase", "difficult", "ambiguous", "abstain"} <= kinds
    report = evaluate_retrieval(lambda query, limit: [], top_k=3, benchmark=cases)
    assert report["query_type_summary"]["paraphrase"]["cases"] >= 3
    assert report["query_type_summary"]["abstain"]["expected_abstentions"] >= 2
    assert all("query_type" in case for case in report["cases"])

def test_benchmark_rejects_duplicate_case_ids():
    from projects.enterprise_risk_assistant.evaluation import evaluate_retrieval
    cases = [
        {"case_id": "duplicate", "query": "first", "relevant_source_ids": []},
        {"case_id": "duplicate", "query": "second", "relevant_source_ids": []},
    ]
    try:
        evaluate_retrieval(lambda query, limit: [], benchmark=cases)
    except ValueError as exc:
        assert "duplicate" in str(exc)
        return
    raise AssertionError("Duplicate benchmark IDs should be rejected")


def test_error_analysis_classifies_retrieval_ranking_and_abstention():
    from projects.enterprise_risk_assistant.evaluation import evaluate_retrieval
    cases = [
        {"case_id": "miss", "query": "miss", "query_type": "difficult", "relevant_source_ids": ["A"]},
        {"case_id": "rank", "query": "rank", "query_type": "paraphrase", "relevant_source_ids": ["A"]},
        {"case_id": "false-positive", "query": "noise", "query_type": "abstain", "relevant_source_ids": []},
        {"case_id": "abstain", "query": "quiet", "query_type": "abstain", "relevant_source_ids": []},
    ]
    def retrieve(query, limit):
        return {"miss": [{"id": "B"}], "rank": [{"id": "B"}, {"id": "A"}],
                "noise": [{"id": "C"}], "quiet": []}[query]
    report = evaluate_retrieval(retrieve, top_k=3, benchmark=cases)
    assert [case["diagnosis"] for case in report["cases"]] == [
        "RETRIEVAL_MISS", "RANKING_ISSUE", "FALSE_POSITIVE_NO_ABSTENTION", "CORRECT_ABSTENTION"
    ]
    assert report["diagnosis_counts"]["RETRIEVAL_MISS"] == 1
    assert report["diagnosis_counts"]["RANKING_ISSUE"] == 1


def test_benchmark_review_manifest_is_explicitly_pending():
    from projects.enterprise_risk_assistant.evaluation import load_benchmark, load_review_manifest
    benchmark = load_benchmark()
    manifest = load_review_manifest()
    assert manifest["status"] == "PENDING_HUMAN_REVIEW"
    assert {item["case_id"] for item in manifest["cases"]} == {item["case_id"] for item in benchmark}
    assert all(item["status"] == "PENDING" and item["reviewer"] is None for item in manifest["cases"])

def test_evaluation_reports_adjudication_status():
    from projects.enterprise_risk_assistant.evaluation import evaluate_retrieval, load_benchmark
    first_case = load_benchmark()[0]
    report = evaluate_retrieval(lambda query, limit: [], benchmark=[first_case])
    assert report["adjudication"]["pending_cases"] == 1
    assert report["cases"][0]["adjudication_status"] == "PENDING"


def test_benchmark_adjudication_persists_and_prevents_duplicate(tmp_path, monkeypatch):
    from projects.enterprise_risk_assistant import audit_store, benchmark_review_store
    monkeypatch.setattr(audit_store, "DB_PATH", tmp_path / "review.sqlite3")
    benchmark_review_store.init_db()
    saved = benchmark_review_store.save_review("case-1", "APPROVED", "reviewer-a", "Evidence supports the label.", ["OPS-003"])
    assert saved["status"] == "APPROVED"
    assert saved["relevant_source_ids"] == ["OPS-003"]
    assert benchmark_review_store.save_review("case-1", "REJECTED", "reviewer-b", "Changed", []) is None

def test_benchmark_adjudication_routes_registered():
    paths = {route.path for route in app.routes}
    assert {"/rag/benchmark/review", "/rag/benchmark/review/{case_id}", "/rag/benchmark/approved"} <= paths


def test_benchmark_review_api_includes_full_evidence_corpus():
    from projects.enterprise_risk_assistant.app import get_benchmark_review, EVIDENCE
    report = get_benchmark_review()
    assert len(report["cases"]) == 17
    assert len(report["cases"][0]["source_passages"]) == len(EVIDENCE)

def test_evaluation_reflects_persisted_adjudication(tmp_path, monkeypatch):
    from projects.enterprise_risk_assistant import audit_store, benchmark_review_store
    from projects.enterprise_risk_assistant.evaluation import evaluate_retrieval, load_benchmark
    monkeypatch.setattr(audit_store, "DB_PATH", tmp_path / "dynamic-review.sqlite3")
    benchmark_review_store.init_db()
    case = load_benchmark()[0]
    benchmark_review_store.save_review(case["case_id"], "APPROVED", "reviewer", "Confirmed against corpus.", case["relevant_source_ids"])
    report = evaluate_retrieval(lambda query, limit: [], benchmark=[case])
    assert report["cases"][0]["adjudication_status"] == "APPROVED"
    assert report["adjudication"]["reviewed_cases"] == 1

def test_independent_benchmark_votes_and_agreement(tmp_path, monkeypatch):
    from projects.enterprise_risk_assistant import audit_store, benchmark_review_store
    monkeypatch.setattr(audit_store, "DB_PATH", tmp_path / "votes.sqlite3")
    benchmark_review_store.init_db()
    first = benchmark_review_store.submit_vote("case-a", "APPROVED", "reviewer-one", "Evidence confirms this label.", ["OPS-003"])
    assert first["reviewer"] == "reviewer-one"
    assert benchmark_review_store.submit_vote("case-a", "APPROVED", "reviewer-one", "Duplicate vote.", ["OPS-003"]) is None
    second = benchmark_review_store.submit_vote("case-a", "REJECTED", "reviewer-two", "Evidence does not support this label.", ["POL-001"])
    assert second["status"] == "REJECTED"
    report = benchmark_review_store.agreement_report({"case-a"})
    assert report["status"] == "MEASURED"
    assert report["cases_with_two_or_more_votes"] == 1
    assert report["exact_label_agreement"] == 0.0
    assert report["status_agreement"] == 0.0
    assert report["unresolved_disagreement_count"] == 1

def test_independent_vote_routes_registered():
    paths = {route.path for route in app.routes}
    assert {"/rag/benchmark/votes/{case_id}", "/rag/benchmark/votes"} <= paths
