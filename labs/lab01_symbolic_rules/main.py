from src.neurosymbolic.rules import Rule, forward_chain

facts = {
    ("customer_17", "has", "verified_identity"),
    ("customer_17", "risk_band", "medium"),
}
rules = [
    Rule(
        name="verified_medium_risk_to_manual_review",
        conditions=(
            ("customer_17", "has", "verified_identity"),
            ("customer_17", "risk_band", "medium"),
        ),
        conclusion=("customer_17", "eligible_for", "manual_review"),
        explanation="Verified identity plus medium risk routes the case to review.",
    )
]

inferred, trace = forward_chain(facts, rules)
print("Known and inferred facts:")
for fact in sorted(inferred):
    print(" -", fact)
print("\nExplanation trace:")
for step in trace:
    print(f" - {step['rule']}: {step['explanation']}")
