"""Small constraint-based planner using exhaustive search over a tiny schedule."""
from itertools import permutations

TASKS = ("inspect", "approve", "release")

def valid_plan(order):
    positions = {task: order.index(task) for task in TASKS}
    return positions["inspect"] < positions["approve"] < positions["release"]

def plan():
    """Return all plans satisfying precedence constraints."""
    return [list(order) for order in permutations(TASKS) if valid_plan(order)]

if __name__ == "__main__":
    print("Valid plans:", plan())
