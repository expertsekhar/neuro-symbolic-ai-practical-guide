from dataclasses import dataclass
from typing import Dict, Iterable, List, Set, Tuple

Fact = Tuple[str, str, str]

@dataclass(frozen=True)
class Rule:
    name: str
    conditions: Tuple[Fact, ...]
    conclusion: Fact
    explanation: str = ""

def forward_chain(initial_facts: Iterable[Fact], rules: Iterable[Rule]):
    facts: Set[Fact] = set(initial_facts)
    trace: List[Dict[str, object]] = []
    changed = True
    while changed:
        changed = False
        for rule in rules:
            if all(condition in facts for condition in rule.conditions):
                if rule.conclusion not in facts:
                    facts.add(rule.conclusion)
                    changed = True
                    trace.append({
                        "rule": rule.name,
                        "conditions": list(rule.conditions),
                        "conclusion": rule.conclusion,
                        "explanation": rule.explanation,
                    })
    return facts, trace
