"""Small, deterministic retrieval benchmark for the synthetic capstone corpus."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Callable, Any

ROOT = Path(__file__).resolve().parent
DEFAULT_BENCHMARK = ROOT / "data" / "rag_benchmark.json"


def load_benchmark(path: Path = DEFAULT_BENCHMARK) -> list[dict[str, Any]]:
    """Load benchmark cases; each case lists relevant source IDs or expects abstention."""
    return json.loads(path.read_text(encoding="utf-8"))


def evaluate_retrieval(
    retriever: Callable[..., list[dict[str, Any]]],
    top_k: int = 3,
    benchmark: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Compute ranking and abstention metrics; scores are descriptive, not confidence."""
    if not 1 <= top_k <= 10:
        raise ValueError("top_k must be between 1 and 10")
    cases = benchmark if benchmark is not None else load_benchmark()
    if not cases:
        raise ValueError("benchmark must contain at least one case")

    seen_case_ids: set[str] = set()
    type_stats: dict[str, dict[str, int]] = {}
    reciprocal_ranks: list[float] = []
    recalls: list[float] = []
    precisions: list[float] = []
    expected_total = 0
    retrieved_expected = 0
    abstention_correct = 0
    per_case = []

    for case in cases:
        case_id = case["case_id"]
        if case_id in seen_case_ids:
            raise ValueError(f"duplicate benchmark case_id: {case_id}")
        seen_case_ids.add(case_id)
        query_type = case.get("query_type", "unspecified")
        stats = type_stats.setdefault(query_type, {"cases": 0, "passed": 0, "abstentions": 0, "expected_abstentions": 0})
        stats["cases"] += 1
        expected = set(case.get("relevant_source_ids", []))
        results = retriever(case["query"], limit=top_k)
        ranked_ids = [item["id"] for item in results[:top_k]]
        hits = [source_id for source_id in ranked_ids if source_id in expected]
        expected_total += len(expected)
        retrieved_expected += len(set(hits))
        if expected:
            first_rank = next((rank for rank, source_id in enumerate(ranked_ids, 1)
                               if source_id in expected), None)
            reciprocal_ranks.append(1.0 / first_rank if first_rank else 0.0)
            recalls.append(len(set(hits)) / len(expected))
            precisions.append(len(set(hits)) / top_k)
            abstention_correct += int(bool(ranked_ids))
        else:
            abstention_correct += int(not ranked_ids)
        passed_case = bool(set(ranked_ids).intersection(expected)) if expected else not ranked_ids
        stats["passed"] += int(passed_case)
        stats["abstentions"] += int(not ranked_ids)
        stats["expected_abstentions"] += int(not expected)
        relevant_rank = next((rank for rank, source_id in enumerate(ranked_ids, 1) if source_id in expected), None)
        passed_case = bool(hits) if expected else not ranked_ids
        if expected and not hits:
            diagnosis = "RETRIEVAL_MISS"
        elif expected and relevant_rank and relevant_rank > 1:
            diagnosis = "RANKING_ISSUE"
        elif not expected and ranked_ids:
            diagnosis = "FALSE_POSITIVE_NO_ABSTENTION"
        elif not expected:
            diagnosis = "CORRECT_ABSTENTION"
        else:
            diagnosis = "GROUNDED_RETRIEVAL"
        stats["passed"] += int(passed_case)
        stats["abstentions"] += int(not ranked_ids)
        stats["expected_abstentions"] += int(not expected)
        per_case.append({
            "case_id": case_id,
            "query": case["query"],
            "query_type": query_type,
            "retrieved_source_ids": ranked_ids,
            "expected_source_ids": sorted(expected),
            "abstained": not bool(ranked_ids),
            "expected_abstention": not bool(expected),
            "passed": passed_case,
            "diagnosis": diagnosis,
            "first_relevant_rank": relevant_rank,
        })

    relevant_cases = len(reciprocal_ranks)
    return {
        "benchmark_cases": len(cases),
        "top_k": top_k,
        "metrics": {
            "recall_at_k": round(sum(recalls) / relevant_cases, 4) if relevant_cases else None,
            "precision_at_k": round(sum(precisions) / relevant_cases, 4) if relevant_cases else None,
            "mean_reciprocal_rank": round(sum(reciprocal_ranks) / relevant_cases, 4) if relevant_cases else None,
            "citation_coverage": round(retrieved_expected / expected_total, 4) if expected_total else None,
            "abstention_accuracy": round(abstention_correct / len(cases), 4),
        },
        "query_type_summary": {name: {**values, "pass_rate": round(values["passed"] / values["cases"], 4), "abstentions": values["abstentions"], "expected_abstentions": values["expected_abstentions"]} for name, values in sorted(type_stats.items())},\n        "query_type_summary": {name: {**values, "pass_rate": round(values["passed"] / values["cases"], 4)} for name, values in sorted(type_stats.items())},
        "query_type_summary": {name: {**values, "pass_rate": round(values["passed"] / values["cases"], 4)} for name, values in sorted(type_stats.items())},
        "diagnosis_counts": {label: sum(1 for case in per_case if case["diagnosis"] == label) for label in ("RETRIEVAL_MISS", "RANKING_ISSUE", "FALSE_POSITIVE_NO_ABSTENTION", "CORRECT_ABSTENTION", "GROUNDED_RETRIEVAL")},
        "cases": per_case,
        "notice": (
            "Small synthetic teaching benchmark only. Metrics describe this fixed dataset; "
            "they are not evidence of production retrieval quality or calibrated confidence."
        ),
    }



def compare_retrievers(
    baseline: Callable[..., list[dict[str, Any]]],
    candidate: Callable[..., list[dict[str, Any]]],
    top_k: int = 3,
    benchmark: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Compare two retrievers on the same fixed cases and report metric deltas."""
    baseline_report = evaluate_retrieval(baseline, top_k=top_k, benchmark=benchmark)
    candidate_report = evaluate_retrieval(candidate, top_k=top_k, benchmark=benchmark)
    metric_names = baseline_report["metrics"].keys()
    deltas = {}
    for name in metric_names:
        left = baseline_report["metrics"][name]
        right = candidate_report["metrics"][name]
        deltas[name] = round(right - left, 4) if left is not None and right is not None else None
    return {
        "baseline": baseline_report,
        "candidate": candidate_report,
        "candidate_minus_baseline": deltas,
        "notice": "Side-by-side results use the same small synthetic benchmark; differences are descriptive, not statistically validated.",
    }
