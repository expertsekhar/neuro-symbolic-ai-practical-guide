"""Rule-based decision trace with explicit reasons."""
def assess(signal: float, threshold: float = 0.7):
    if not 0.0 <= signal <= 1.0:
        raise ValueError("signal must be between 0 and 1")
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("threshold must be between 0 and 1")
    triggered = signal >= threshold
    return {
        "decision": "review" if triggered else "monitor",
        "trace": [
            {"check": "signal_in_range", "passed": True, "value": signal},
            {"check": "threshold_rule", "passed": triggered,
             "expression": f"{signal:.3f} >= {threshold:.3f}"},
        ],
        "explanation": (
            "The signal met or exceeded the configured threshold; route for human review."
            if triggered else
            "The signal remained below the configured threshold; continue monitoring."
        ),
    }

if __name__ == "__main__":
    print(assess(0.82))
