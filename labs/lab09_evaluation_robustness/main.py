"""Tiny binary-classification evaluation utilities."""
def confusion_counts(actual, predicted):
    if len(actual) != len(predicted):
        raise ValueError("actual and predicted must have equal length")
    if any(x not in (0, 1) for x in list(actual) + list(predicted)):
        raise ValueError("labels must be binary (0 or 1)")
    return {
        "tp": sum(a == 1 and p == 1 for a, p in zip(actual, predicted)),
        "tn": sum(a == 0 and p == 0 for a, p in zip(actual, predicted)),
        "fp": sum(a == 0 and p == 1 for a, p in zip(actual, predicted)),
        "fn": sum(a == 1 and p == 0 for a, p in zip(actual, predicted)),
    }

def evaluate(actual, predicted):
    c = confusion_counts(actual, predicted)
    total = sum(c.values())
    accuracy = (c["tp"] + c["tn"]) / total if total else 0.0
    precision = c["tp"] / (c["tp"] + c["fp"]) if c["tp"] + c["fp"] else 0.0
    recall = c["tp"] / (c["tp"] + c["fn"]) if c["tp"] + c["fn"] else 0.0
    return {**c, "accuracy": accuracy, "precision": precision, "recall": recall}

if __name__ == "__main__":
    print(evaluate([1, 0, 1, 1], [1, 0, 0, 1]))
