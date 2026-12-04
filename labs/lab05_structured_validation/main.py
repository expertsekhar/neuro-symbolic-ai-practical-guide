from pydantic import BaseModel, Field, ValidationError

class Assessment(BaseModel):
    category: str = Field(min_length=1, max_length=40)
    confidence: float = Field(ge=0.0, le=1.0)
    evidence_ids: list[str]

def validate_assessment(payload: dict) -> Assessment:
    result = Assessment.model_validate(payload)
    if result.confidence >= 0.8 and not result.evidence_ids:
        raise ValueError("High-confidence assessments require at least one evidence ID")
    return result

if __name__ == "__main__":
    sample = {"category": "equipment_risk", "confidence": 0.72, "evidence_ids": ["doc-12"]}
    print(validate_assessment(sample).model_dump())
