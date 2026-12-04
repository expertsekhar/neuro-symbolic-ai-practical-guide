from fastapi import FastAPI
from pydantic import BaseModel, Field

app = FastAPI(title="Neuro-Symbolic Risk Assistant", version="0.1.0")

class CaseInput(BaseModel):
    model_score: float = Field(ge=0.0, le=1.0)
    identity_verified: bool
    policy_flag: bool = False

@app.get("/")
def root():
    return {"message": "Educational neuro-symbolic decision-support example"}

@app.post("/evaluate")
def evaluate(case: CaseInput):
    if case.policy_flag:
        decision, reason = "REVIEW", "Explicit policy flag requires human review"
    elif not case.identity_verified:
        decision, reason = "REVIEW", "Identity is not verified"
    elif case.model_score >= 0.80:
        decision, reason = "REVIEW", "Model score crossed the configured review threshold"
    else:
        decision, reason = "LOW_RISK_SIGNAL", "No explicit review rule fired"
    return {
        "decision": decision,
        "reason": reason,
        "trace": {
            "model_score": case.model_score,
            "identity_verified": case.identity_verified,
            "policy_flag": case.policy_flag
        },
        "human_review_required": decision == "REVIEW"
    }
