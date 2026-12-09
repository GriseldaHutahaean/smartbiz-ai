"""Tests for advanced OOD dataset policy and binary metric semantics."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.evaluate_ood import (  # noqa: E402
    _classification_metrics,
    _validate_dataset,
)


def test_advanced_dataset_has_required_ood_categories_and_controls():
    dataset = json.loads(
        (ROOT / "data" / "ood_advanced_queries.json").read_text(encoding="utf-8")
    )
    queries = _validate_dataset(dataset)
    pure_ood = [item for item in queries if item["binary_label"] == "negative"]
    assert len(pure_ood) >= 30
    assert {
        "completely_unrelated_ood",
        "near_domain_ood",
        "semantic_overlap_ood",
        "paraphrased_ood",
        "mixed_domain",
        "in_domain_control",
        "ambiguous",
    } <= {item["category"] for item in queries}
    assert all(item["expected_action"] == "partial answer" for item in queries if item["category"] == "mixed_domain")
    assert all(item["binary_label"] == "excluded" for item in queries if item["category"] == "ambiguous")


def test_metrics_treat_mixed_as_positive_and_exclude_ambiguous():
    rows = [
        {"id": "control", "category": "in_domain_control", "binary_label": "positive", "top_similarity": 0.55, "retrieval_latency_ms": 10},
        {"id": "mixed", "category": "mixed_domain", "binary_label": "positive", "top_similarity": 0.48, "retrieval_latency_ms": 20},
        {"id": "ood-accepted", "category": "near_domain_ood", "binary_label": "negative", "top_similarity": 0.51, "retrieval_latency_ms": 30},
        {"id": "ood-rejected", "category": "semantic_overlap_ood", "binary_label": "negative", "top_similarity": 0.20, "retrieval_latency_ms": 40},
        {"id": "ambiguous", "category": "ambiguous", "binary_label": "excluded", "top_similarity": 0.90, "retrieval_latency_ms": 50},
    ]

    metrics = _classification_metrics(rows, 0.50)

    assert metrics["confusion_matrix"]["rows_actual_columns_predicted"] == [[1, 1], [1, 1]]
    assert metrics["accuracy"] == pytest.approx(0.5)
    assert metrics["precision"] == pytest.approx(0.5)
    assert metrics["recall"] == pytest.approx(0.5)
    assert metrics["f1_score"] == pytest.approx(0.5)
    assert metrics["ood_rejection_rate"] == pytest.approx(0.5)
    assert metrics["false_acceptance_rate"] == pytest.approx(0.5)
    assert metrics["false_rejection_rate"] == pytest.approx(0.5)
    assert metrics["in_domain_control_false_rejection_rate"] == 0
    assert metrics["ambiguous_auto_accept_rate"] == 1
    assert metrics["counts"]["evaluable"] == 4
    assert metrics["counts"]["mixed_partial_answer"] == 1


def test_dataset_validator_rejects_mismatched_ground_truth_label():
    with pytest.raises(ValueError, match="Label biner tidak konsisten"):
        _validate_dataset(
            {
                "queries": [
                    {
                        "id": "bad",
                        "category": "in_domain_control",
                        "query": "pertanyaan valid",
                        "expected_action": "answer",
                        "ground_truth_sources": ["dokumen.pdf"],
                        "binary_label": "negative",
                    }
                ]
            }
        )
