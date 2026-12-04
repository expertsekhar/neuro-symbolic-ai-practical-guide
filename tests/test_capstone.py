from projects.enterprise_risk_assistant.app import app, CaseInput, evaluate_case, predict_signal, retrieve_evidence, graph_trace

def test_health_and_api_routes_are_registered():
    paths = {route.path for route in app.routes}
    assert {"/health", "/evidence", "/evidence/{evidence_id}", "/evaluate"}.issubset(paths)

def test_evidence_catalog_has_source_ids():
    results = retrieve_evidence("safety alert inspection")
    assert results
    assert results[0]["id"] == "OPS-003"

def test_predict_signal_is_bounded_and_deterministic():
    assert predict_signal(1, 1) == 1
    assert predict_signal(0, 0) == 0
    assert predict_signal(0.5, 0.5) == predict_signal(0.5, 0.5)

def test_graph_trace_for_safety_alert():
    trace = graph_trace(True, True)
    assert trace["constraint_triggered"] is True
    assert trace["path"][-1] == "release_hold"
    assert len(trace["steps"]) == 3

def test_symbolic_policy_overrides_low_signal():
    case = CaseInput(event_frequency=0.1, severity=0.1, identity_verified=True, safety_alert=True, query="safety")
    result = evaluate_case(case)
    assert result["decision"] == "HUMAN_REVIEW"
    assert result["human_review_required"] is True

def test_high_signal_requires_review():
    case = CaseInput(event_frequency=0.95, severity=0.9, identity_verified=True, safety_alert=False)
    assert evaluate_case(case)["decision"] == "HUMAN_REVIEW"

def test_low_signal_with_verified_identity_monitors():
    case = CaseInput(event_frequency=0.1, severity=0.1, identity_verified=True, safety_alert=False)
    assert evaluate_case(case)["decision"] == "MONITOR"

def test_unverified_identity_requires_review():
    case = CaseInput(event_frequency=0.1, severity=0.1, identity_verified=False, safety_alert=False)
    assert evaluate_case(case)["decision"] == "HUMAN_REVIEW"

def test_input_validation_rejects_out_of_range():
    try:
        CaseInput(event_frequency=1.5, severity=0.2)
    except Exception:
        return
    raise AssertionError("Out-of-range input should be rejected")
