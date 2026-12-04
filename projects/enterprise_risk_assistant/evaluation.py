"""Deterministic retrieval benchmark and human-adjudication workflow."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Callable, Any

ROOT = Path(__file__).resolve().parent
DEFAULT_BENCHMARK = ROOT / "data" / "rag_benchmark.json"
DEFAULT_REVIEW = ROOT / "data" / "rag_benchmark_review.json"


def load_benchmark(path: Path = DEFAULT_BENCHMARK) -> list[dict[str, Any]]:
    """Load the fixed benchmark cases."""
    return json.loads(path.read_text(encoding="utf-8"))


def load_review_manifest(path: Path = DEFAULT_REVIEW) -> dict[str, Any]:
    """Load reviewer workflow state; pending labels are not represented as validated."""
    return json.loads(path.read_text(encoding="utf-8"))


def evaluate_retrieval(
    retriever: Callable[..., list[dict[str, Any]]],
    top_k: int = 3,
    benchmark: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Compute ranking, coverage and abstention metrics on the supplied cases."""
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
    per_case: list[dict[str, Any]] = []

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
            first_rank = next((rank for rank, source_id in enumerate(ranked_ids, 1) if source_id in expected), None)
            reciprocal_ranks.append(1.0 / first_rank if first_rank else 0.0)
            recalls.append(len(set(hits)) / len(expected))
            precisions.append(len(set(hits)) / top_k)
            abstention_correct += int(bool(ranked_ids))
        else:
            first_rank = None
            abstention_correct += int(not ranked_ids)

        if expected and not hits:
            diagnosis = "RETRIEVAL_MISS"
        elif expected and first_rank and first_rank > 1:
            diagnosis = "RANKING_ISSUE"
        elif not expected and ranked_ids:
            diagnosis = "FALSE_POSITIVE_NO_ABSTENTION"
        elif not expected:
            diagnosis = "CORRECT_ABSTENTION"
        else:
            diagnosis = "GROUNDED_RETRIEVAL"

        passed = bool(hits) if expected else not ranked_ids
        stats["passed"] += int(passed)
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
            "passed": passed,
            "diagnosis": diagnosis,
            "first_relevant_rank": first_rank,
        })

    relevant_cases = len(reciprocal_ranks)
    review = load_review_manifest()
    review_by_id = {item["case_id"]: item for item in review["cases"]}
    try:
        from . import benchmark_review_store
        review_by_id.update({item["case_id"]: item for item in benchmark_review_store.list_reviews()})
    except (ImportError, RuntimeError):
        pass
    for item in per_case:
        item["adjudication_status"] = review_by_id.get(item["case_id"], {}).get("status", "UNTRACKED")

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
        "query_type_summary": {
            name: {**values, "pass_rate": round(values["passed"] / values["cases"], 4)}
            for name, values in sorted(type_stats.items())
        },
        "diagnosis_counts": {
            label: sum(1 for case in per_case if case["diagnosis"] == label)
            for label in ("RETRIEVAL_MISS", "RANKING_ISSUE", "FALSE_POSITIVE_NO_ABSTENTION", "CORRECT_ABSTENTION", "GROUNDED_RETRIEVAL")
        },
        "adjudication": {
            "status": "HUMAN_REVIEWED" if all(review_by_id.get(case["case_id"], {}).get("status") == "APPROVED" for case in cases) else "PENDING_HUMAN_REVIEW",
            "reviewed_cases": sum(1 for case in cases if review_by_id.get(case["case_id"], {}).get("status") == "APPROVED"),
            "pending_cases": sum(1 for case in cases if review_by_id.get(case["case_id"], {}).get("status", "PENDING") == "PENDING"),
            "rejected_cases": sum(1 for case in cases if review_by_id.get(case["case_id"], {}).get("status") == "REJECTED"),
        },
        "cases": per_case,
        "notice": "Small synthetic teaching benchmark. Labels remain pending human adjudication until reviewers approve them; metrics are not evidence of production quality or calibrated confidence.",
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
    deltas = {}
    for name, left in baseline_report["metrics"].items():
        right = candidate_report["metrics"][name]
        deltas[name] = round(right - left, 4) if left is not None and right is not None else None
    return {
        "baseline": baseline_report,
        "candidate": candidate_report,
        "candidate_minus_baseline": deltas,
        "notice": "Side-by-side results use the same small synthetic benchmark; differences are descriptive, not statistically validated.",
    }
