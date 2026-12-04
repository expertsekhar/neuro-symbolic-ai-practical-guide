def decide(model_score: float, identity_verified: bool, sanctions_match: bool):
    if not 0.0 <= model_score <= 1.0:
        raise ValueError("model_score must be between 0 and 1")
    if sanctions_match:
        return {"decision": "BLOCK", "reason": "Explicit sanctions rule"}
    if not identity_verified:
        return {"decision": "REVIEW", "reason": "Identity verification required"}
    if model_score >= 0.80:
        return {"decision": "REVIEW", "reason": "High model score triggers review threshold"}
    return {"decision": "ALLOW", "reason": "No blocking rule; score below threshold"}

if __name__ == "__main__":
    print(decide(0.34, True, False))
    print(decide(0.91, True, False))
    print(decide(0.12, True, True))
