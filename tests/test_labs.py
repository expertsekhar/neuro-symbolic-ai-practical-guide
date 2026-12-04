import pytest
from labs.lab04_fuzzy_logic.main import fuzzy_and, fuzzy_or
from labs.lab05_structured_validation.main import validate_assessment
from labs.lab06_retrieval_grounding.main import retrieve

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
