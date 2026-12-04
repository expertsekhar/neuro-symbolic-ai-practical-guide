def fuzzy_and(a: float, b: float) -> float:
    _check(a, b)
    return a * b

def fuzzy_or(a: float, b: float) -> float:
    _check(a, b)
    return a + b - (a * b)

def _check(*values: float) -> None:
    if any(not 0.0 <= value <= 1.0 for value in values):
        raise ValueError("Fuzzy truth values must be between 0 and 1")

if __name__ == "__main__":
    a, b = 0.7, 0.6
    print({"inputs": (a, b), "fuzzy_and": fuzzy_and(a, b), "fuzzy_or": fuzzy_or(a, b)})
