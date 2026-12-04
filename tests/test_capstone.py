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
