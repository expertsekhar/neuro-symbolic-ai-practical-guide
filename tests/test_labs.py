import pytest
from labs.lab04_fuzzy_logic.main import fuzzy_and, fuzzy_or
from labs.lab05_structured_validation.main import validate_assessment
from labs.lab06_retrieval_grounding.main import retrieve
from labs.lab07_planning_constraints.main import plan
from labs.lab08_explainability_trace.main import assess
from labs.lab09_evaluation_robustness.main import evaluate
from labs.lab10_end_to_end_app.main import decide

def test_fuzzy_operators():
    assert fuzzy_and(0.5, 0.4) == pytest.approx(0.2)
    assert fuzzy_or(0.5, 0.4) == pytest.approx(0.7)

def test_fuzzy_rejects_out_of_range():
    with pytest.raises(ValueError):
        fuzzy_and(1.2, 0.2)

def test_high_confidence_requires_evidence():
    with pytest.raises(ValueError):
        validate_assessment({"category":"test","confidence":0.9,"evidence_ids":[]})

def test_retrieval_returns_source_id():
    results = retrieve("high severity human review")
    assert results and results[0]["id"] == "policy-02"

def test_planner_respects_precedence():
    plans = plan()
    assert plans == [["inspect", "approve", "release"]]

def test_explanation_contains_rule_trace():
    result = assess(0.8)
    assert result["decision"] == "review"
    assert result["trace"][-1]["passed"] is True
    assert "human review" in result["explanation"]

def test_evaluation_metrics():
    result = evaluate([1, 0, 1, 1], [1, 0, 0, 1])
    assert result["tp"] == 2 and result["tn"] == 1 and result["fn"] == 1
    assert result["accuracy"] == pytest.approx(0.75)
    assert result["precision"] == pytest.approx(1.0)

def test_evaluation_rejects_mismatched_lengths():
    with pytest.raises(ValueError):
        evaluate([1], [1, 0])

def test_end_to_end_returns_evidence_and_trace():
    result = decide("high severity incident human review", 0.82)
    assert result["decision"] == "review"
    assert result["evidence"] and result["human_review_required"]

from labs.lab11_graph_reasoning.main import build_graph, explain_path

def test_graph_reasoning_returns_explainable_path():
    result = explain_path(build_graph(), "sensor_alert", "release_authorisation")
    assert result["connected"] is True
    assert len(result["steps"]) == 3
    assert result["steps"][0]["relation"] == "triggers"

def test_graph_reasoning_handles_missing_path():
    result = explain_path(build_graph(), "unknown_node", "release_authorisation")
    assert result == {"connected": False, "path": [], "steps": []}
