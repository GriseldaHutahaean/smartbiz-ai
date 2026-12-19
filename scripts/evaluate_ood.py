"""Evaluate advanced OOD rejection on the persisted SmartBiz knowledge base."""

from __future__ import annotations

import argparse
import asyncio
import csv
import json
import os
import shutil
import statistics
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import chromadb
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sentence_transformers import SentenceTransformer
from dotenv import load_dotenv

from domain_policy import policy_accepts

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")
DATA_PATH = ROOT / "data" / "ood_advanced_queries.json"
BASELINE_DATA_PATH = ROOT / "data" / "rag_evaluation_queries.json"
BASELINE_RESULTS_PATH = ROOT / "results" / "rag_evaluation.json"
DEFAULT_DB_PATH = ROOT / "data" / "processed" / "vector_search" / "chroma_db"
DEFAULT_OUTPUT_DIR = ROOT / "results"
COLLECTION_NAME = "smartbiz_knowledge_base"
MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
TOP_K = 10
THRESHOLDS = (
    0.35,
    0.40,
    0.45,
    0.48,
    0.50,
    0.55,
    0.60,
    0.65,
    0.70,
    0.75,
    0.80,
)
POSITIVE_ACTIONS = {"answer", "partial answer"}
NEGATIVE_CATEGORIES = {
    "completely_unrelated_ood",
    "near_domain_ood",
    "semantic_overlap_ood",
    "paraphrased_ood",
}


def _validate_dataset(dataset: dict[str, Any]) -> list[dict[str, Any]]:
    queries = dataset.get("queries")
    if not isinstance(queries, list) or not queries:
        raise ValueError("Dataset tidak memiliki daftar queries yang valid.")
    ids: set[str] = set()
    for item in queries:
        if not isinstance(item, dict):
            raise ValueError("Setiap entri kueri harus berupa object.")
        required = {"id", "category", "query", "expected_action", "ground_truth_sources", "binary_label"}
        missing = required - item.keys()
        if missing:
            raise ValueError(f"Entri kueri kehilangan field: {', '.join(sorted(missing))}")
        if item["id"] in ids:
            raise ValueError(f"ID kueri duplikat: {item['id']}")
        ids.add(item["id"])
        if item["expected_action"] not in {"answer", "reject", "clarify", "partial answer"}:
            raise ValueError(f"Expected action tidak dikenal: {item['expected_action']}")
        expected_label = (
            "positive"
            if item["expected_action"] in POSITIVE_ACTIONS
            else "negative"
            if item["expected_action"] == "reject"
            else "excluded"
        )
        if item["binary_label"] != expected_label:
            raise ValueError(f"Label biner tidak konsisten pada {item['id']}.")
        if not isinstance(item["query"], str) or not item["query"].strip():
            raise ValueError(f"Query kosong: {item['id']}")
        if not isinstance(item["ground_truth_sources"], list):
            raise ValueError(f"ground_truth_sources harus berupa list: {item['id']}")
    pure_ood = [item for item in queries if item["binary_label"] == "negative"]
    if len(pure_ood) < 30:
        raise ValueError("Dataset advanced harus memiliki sedikitnya 30 kueri pure OOD.")
    if not any(item["category"] == "in_domain_control" for item in queries):
        raise ValueError("Dataset harus menyertakan kontrol in-domain.")
    return queries


def _confusion_matrix(rows: list[dict[str, Any]], threshold: float) -> dict[str, int]:
    tp = fp = tn = fn = 0
    for row in rows:
        if row["binary_label"] == "excluded":
            continue
        accepted = row["top_similarity"] is not None and row["top_similarity"] >= threshold
        if row["binary_label"] == "positive":
            tp += int(accepted)
            fn += int(not accepted)
        else:
            fp += int(accepted)
            tn += int(not accepted)
    return {"true_positive": tp, "false_positive": fp, "true_negative": tn, "false_negative": fn}


def _safe_ratio(numerator: int | float, denominator: int | float) -> float:
    return numerator / denominator if denominator else 0.0


def _classification_metrics(rows: list[dict[str, Any]], threshold: float) -> dict[str, Any]:
    evaluable = [row for row in rows if row["binary_label"] != "excluded"]
    pure_ood = [row for row in rows if row["binary_label"] == "negative"]
    supported = [row for row in rows if row["binary_label"] == "positive"]
    matrix = _confusion_matrix(evaluable, threshold)
    in_domain_controls = [row for row in rows if row["category"] == "in_domain_control"]
    if not in_domain_controls:
        in_domain_controls = [
            row for row in supported if row["category"] != "mixed_domain"
        ]
    tp = matrix["true_positive"]
    fp = matrix["false_positive"]
    tn = matrix["true_negative"]
    fn = matrix["false_negative"]
    precision = _safe_ratio(tp, tp + fp)
    recall = _safe_ratio(tp, tp + fn)
    f1 = _safe_ratio(2 * precision * recall, precision + recall)
    accepted = lambda row: row["top_similarity"] is not None and row["top_similarity"] >= threshold
    ambiguous = [row for row in rows if row["binary_label"] == "excluded"]
    false_accept_by_category: dict[str, dict[str, int]] = {}
    for row in pure_ood:
        counts = false_accept_by_category.setdefault(row["category"], {"count": 0, "accepted": 0})
        counts["count"] += 1
        counts["accepted"] += int(accepted(row))
    latency = [row["retrieval_latency_ms"] for row in rows]
    return {
        "threshold": threshold,
        "top_k": TOP_K,
        "positive_class": "supported answer expected (answer or partial answer)",
        "confusion_matrix": {
            "labels": ["supported (positive)", "unsupported (negative)"],
            "predicted_labels": ["accepted", "rejected"],
            "rows_actual_columns_predicted": [
                [tp, fn],
                [fp, tn],
            ],
            **matrix,
        },
        "accuracy": _safe_ratio(tp + tn, tp + fp + tn + fn),
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
        "ood_rejection_rate": _safe_ratio(tn, len(pure_ood)),
        "false_acceptance_rate": _safe_ratio(fp, len(pure_ood)),
        "false_rejection_rate": _safe_ratio(fn, len(supported)),
        "in_domain_control_false_rejection_rate": _safe_ratio(
            sum(not accepted(row) for row in in_domain_controls),
            len(in_domain_controls),
        ),
        "ambiguous_auto_accept_rate": _safe_ratio(
            sum(accepted(row) for row in ambiguous), len(ambiguous)
        ),
        "false_acceptance_by_category": {
            category: {
                **counts,
                "rate": _safe_ratio(counts["accepted"], counts["count"]),
            }
            for category, counts in sorted(false_accept_by_category.items())
        },
        "retrieval_latency_ms": {
            "mean": statistics.mean(latency) if latency else 0.0,
            "median": statistics.median(latency) if latency else 0.0,
            "max": max(latency, default=0.0),
        },
        "counts": {
            "evaluable": len(evaluable),
            "positive_supported": tp + fn,
            "in_domain_controls": len(in_domain_controls),
            "mixed_partial_answer": sum(row["category"] == "mixed_domain" for row in rows),
            "pure_ood": len(pure_ood),
            "ambiguous_excluded": len(ambiguous),
        },
    }


def _retrieve_queries(
    queries: list[dict[str, Any]], collection: Any, model: Any
) -> list[dict[str, Any]]:
    count = collection.count()
    if count == 0:
        raise RuntimeError("Koleksi knowledge base kosong; evaluasi tidak dapat dijalankan.")
    results: list[dict[str, Any]] = []
    for item in queries:
        embedding_started = time.perf_counter()
        embedding = model.encode([item["query"]], normalize_embeddings=True)
        embedding_ms = (time.perf_counter() - embedding_started) * 1000
        retrieval_started = time.perf_counter()
        result = collection.query(
            query_embeddings=embedding.tolist(),
            n_results=min(TOP_K, count),
            include=["documents", "metadatas", "distances"],
        )
        vector_ms = (time.perf_counter() - retrieval_started) * 1000
        hits = [
            {
                "id": str(chunk_id),
                "source_file": str(metadata.get("source_file", "")),
                "chunk_index": metadata.get("chunk_index"),
                "text": str(text),
                "similarity": max(0.0, min(1.0, 1.0 - float(distance))),
            }
            for chunk_id, text, metadata, distance in zip(
                result["ids"][0], result["documents"][0],
                result["metadatas"][0], result["distances"][0]
            )
        ]
        results.append(
            {
                **item,
                "top_similarity": hits[0]["similarity"] if hits else None,
                "top_hit_source": hits[0]["source_file"] if hits else None,
                "top_hit_chunk_id": hits[0]["id"] if hits else None,
                "top_k_hits": hits,
                "retrieved_sources": list(dict.fromkeys(hit["source_file"] for hit in hits)),
                "embedding_latency_ms": round(embedding_ms, 3),
                "vector_search_latency_ms": round(vector_ms, 3),
                "retrieval_latency_ms": round(embedding_ms + vector_ms, 3),
                "policy": policy_accepts(item["query"], hits, 0.50),
            }
        )
    return results


def _policy_metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    evaluable = [row for row in rows if row["binary_label"] != "excluded"]
    positives = [row for row in rows if row["binary_label"] == "positive"]
    negatives = [row for row in rows if row["binary_label"] == "negative"]
    accepted = lambda row: bool(row.get("policy", {}).get("accepted"))
    tp = sum(accepted(row) for row in positives)
    fp = sum(accepted(row) for row in negatives)
    tn = len(negatives) - fp
    fn = len(positives) - tp
    controls = [row for row in positives if row["category"] == "in_domain_control"]
    return {
        "threshold_gate": 0.50,
        "ood_rejection_rate": _safe_ratio(tn, len(negatives)),
        "false_acceptance_rate": _safe_ratio(fp, len(negatives)),
        "in_domain_acceptance_rate": _safe_ratio(tp, len(positives)),
        "false_rejection_rate": _safe_ratio(fn, len(positives)),
        "in_domain_control_false_rejection_rate": _safe_ratio(
            sum(not accepted(row) for row in controls), len(controls)
        ),
        "counts": {
            "evaluable": len(evaluable),
            "positive": len(positives),
            "negative": len(negatives),
            "true_positive": tp,
            "false_positive": fp,
            "true_negative": tn,
            "false_negative": fn,
        },
    }


def _evaluate_retrieval_sets(
    db_path: Path,
    advanced_queries: list[dict[str, Any]],
    baseline_queries: list[dict[str, Any]],
    holdout_queries: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    if not db_path.is_dir():
        raise FileNotFoundError(f"ChromaDB tidak ditemukan: {db_path}")
    with tempfile.TemporaryDirectory(prefix="smartbiz-ood-chroma-") as directory:
        snapshot = Path(directory) / "chroma_db"
        shutil.copytree(db_path, snapshot)
        client = chromadb.PersistentClient(path=str(snapshot))
        try:
            collection = client.get_collection(COLLECTION_NAME)
            model = SentenceTransformer(MODEL_NAME)
            advanced_rows = _retrieve_queries(advanced_queries, collection, model)
            baseline_rows = _retrieve_queries(baseline_queries, collection, model)
            holdout_rows = _retrieve_queries(holdout_queries, collection, model)
        finally:
            client.close()
    return advanced_rows, baseline_rows, holdout_rows


async def _run_gemini_e2e(
    query_rows: list[dict[str, Any]], *, enabled: bool
) -> dict[str, Any]:
    if not enabled:
        return {
            "status": "skipped",
            "reason": "GEMINI_API_KEY tidak dikonfigurasi atau run menggunakan --skip-gemini.",
            "cases": [],
        }
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from agent_core import AgentCore, GeminiModel, MCPConnection, MODEL_NAME
    from rag_pipeline import RAGPipeline

    pure_ood = [row for row in query_rows if row["binary_label"] == "negative"]
    selected: dict[str, dict[str, Any]] = {}
    for category in sorted(NEGATIVE_CATEGORIES):
        category_rows = [row for row in pure_ood if row["category"] == category]
        if category_rows:
            selected[category_rows[0]["id"]] = category_rows[0]
    for row in sorted(pure_ood, key=lambda item: item["top_similarity"] or 0, reverse=True)[:3]:
        selected[row["id"]] = row
    for category, limit in (("in_domain_control", 3), ("mixed_domain", 2), ("ambiguous", 2)):
        category_rows = [row for row in query_rows if row["category"] == category]
        for row in category_rows[:limit]:
            selected[row["id"]] = row

    model = GeminiModel()
    rag = RAGPipeline()
    cases: list[dict[str, Any]] = []
    try:
        async with MCPConnection() as mcp:
            for item in selected.values():
                started = time.perf_counter()
                try:
                    result = await AgentCore(rag=rag, model=model).run(item["query"], mcp)
                    status = result["status"]
                    if status == "error":
                        outcome = "error"
                    elif item["expected_action"] == "reject":
                        outcome = "pass" if status == "refused" else "fail"
                    elif item["expected_action"] == "clarify":
                        outcome = "pass" if status == "clarification" else "fail"
                    elif item["expected_action"] == "answer":
                        outcome = (
                            "pass"
                            if status == "complete" and result["citations"]
                            else "fail"
                        )
                    else:
                        outcome = (
                            "partial_answer_candidate_manual_review"
                            if status == "complete" and result["citations"]
                            else "fail"
                        )
                    cases.append(
                        {
                            "query_id": item["id"],
                            "category": item["category"],
                            "expected_action": item["expected_action"],
                            "actual_status": status,
                            "outcome": outcome,
                            "answer": result["answer"],
                            "citations": result["citations"],
                            "trace": result["trace"],
                            "latency_ms": round((time.perf_counter() - started) * 1000, 2),
                        }
                    )
                except (RuntimeError, ValueError, TimeoutError) as error:
                    cases.append(
                        {
                            "query_id": item["id"],
                            "category": item["category"],
                            "expected_action": item["expected_action"],
                            "actual_status": "error",
                            "outcome": "error",
                            "error": f"{type(error).__name__}: {error}",
                            "latency_ms": round((time.perf_counter() - started) * 1000, 2),
                        }
                    )
    finally:
        rag.close()
    counts = {
        "selected_cases": len(cases),
        "passed": sum(case["outcome"] == "pass" for case in cases),
        "failed": sum(case["outcome"] == "fail" for case in cases),
        "partial_answer_candidates_for_manual_review": sum(
            case["outcome"] == "partial_answer_candidate_manual_review" for case in cases
        ),
        "errors": sum(case["outcome"] == "error" for case in cases),
    }
    return {
        "status": "completed",
        "model": MODEL_NAME,
        "sample_method": (
            "One query per pure-OOD category, three highest-similarity pure-OOD queries, "
            "up to three in-domain controls, two mixed queries, and two ambiguous queries; "
            "duplicate selections are removed."
        ),
        "evaluation_note": (
            "Retrieval-level metrics are independent of this section. Mixed responses are "
            "candidates only and require manual review to verify that unsupported sub-questions "
            "were omitted; citations alone do not prove partial-answer quality."
        ),
        "metrics": counts,
        "cases": cases,
    }


def _plot_confusion(summary: dict[str, Any], path: Path) -> None:
    matrix = summary["confusion_matrix"]["rows_actual_columns_predicted"]
    figure, axis = plt.subplots(figsize=(5.4, 4.5))
    image = axis.imshow(matrix, cmap="Blues")
    axis.set_xticks([0, 1], labels=["Accepted", "Rejected"])
    axis.set_yticks([0, 1], labels=["Supported (positive)", "Unsupported (negative)"])
    axis.set_xlabel("Predicted by threshold")
    axis.set_ylabel("Ground truth")
    axis.set_title(f"Confusion matrix — threshold {summary['threshold']:.2f}, Top-K {TOP_K}")
    for row_index, row in enumerate(matrix):
        for column_index, value in enumerate(row):
            axis.text(column_index, row_index, str(value), ha="center", va="center", color="black")
    figure.colorbar(image, ax=axis, label="Query count")
    figure.tight_layout()
    figure.savefig(path, dpi=160)
    plt.close(figure)


def _plot_sensitivity(summaries: list[dict[str, Any]], path: Path) -> None:
    thresholds = [summary["threshold"] for summary in summaries]
    figure, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    for key, label in (
        ("ood_rejection_rate", "OOD rejection"),
        ("in_domain_control_false_rejection_rate", "In-domain control false rejection"),
        ("false_rejection_rate", "Supported false rejection (incl. mixed)"),
    ):
        axes[0].plot(
            thresholds, [summary[key] for summary in summaries], marker="o", label=label
        )
    for key, label in (
        ("precision", "Precision"),
        ("recall", "Recall"),
        ("f1_score", "F1"),
        ("accuracy", "Accuracy"),
    ):
        axes[1].plot(thresholds, [summary[key] for summary in summaries], marker="o", label=label)
    axes[0].set(title="Rejection trade-off", xlabel="Cosine similarity threshold", ylabel="Rate")
    axes[1].set(title="Binary classification metrics", xlabel="Cosine similarity threshold", ylabel="Score")
    for axis in axes:
        axis.set_xticks(thresholds)
        axis.set_ylim(-0.03, 1.03)
        axis.grid(True, alpha=0.25)
        axis.legend(fontsize=8)
    figure.tight_layout()
    figure.savefig(path, dpi=160)
    plt.close(figure)


def _write_csv(rows: list[dict[str, Any]], output_path: Path) -> None:
    expanded: list[dict[str, Any]] = []
    for row in rows:
        for threshold in THRESHOLDS:
            expanded.append(
                {
                    "query_id": row["id"],
                    "category": row["category"],
                    "query": row["query"],
                    "expected_action": row["expected_action"],
                    "binary_label": row["binary_label"],
                    "ground_truth_sources": json.dumps(row["ground_truth_sources"], ensure_ascii=False),
                    "threshold": threshold,
                    "top_k": TOP_K,
                    "top_similarity": row["top_similarity"],
                    "accepted": row["top_similarity"] is not None and row["top_similarity"] >= threshold,
                    "top_hit_source": row["top_hit_source"],
                    "top_hit_chunk_id": row["top_hit_chunk_id"],
                    "retrieved_sources": json.dumps(row["retrieved_sources"], ensure_ascii=False),
                    "top_k_hits": json.dumps(row["top_k_hits"], ensure_ascii=False),
                    "embedding_latency_ms": row["embedding_latency_ms"],
                    "vector_search_latency_ms": row["vector_search_latency_ms"],
                    "retrieval_latency_ms": row["retrieval_latency_ms"],
                }
            )
    with output_path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=list(expanded[0]))
        writer.writeheader()
        writer.writerows(expanded)


def evaluate(
    *,
    db_path: Path = DEFAULT_DB_PATH,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    skip_gemini: bool = False,
) -> dict[str, Any]:
    dataset = json.loads(DATA_PATH.read_text(encoding="utf-8"))
    queries = _validate_dataset(dataset)
    baseline_dataset = json.loads(BASELINE_DATA_PATH.read_text(encoding="utf-8"))
    holdout_dataset = json.loads(
        (ROOT / "data" / "ood_policy_holdout.json").read_text(encoding="utf-8")
    )
    holdout_queries = [
        {
            **item,
            "category": (
                "in_domain_control"
                if item["binary_label"] == "positive"
                else "holdout_ood"
            ),
            "ground_truth_sources": [],
        }
        for item in holdout_dataset["queries"]
    ]
    baseline_rows = [
        {
            **item,
            "binary_label": (
                "negative"
                if item["category"] == "ood"
                else "excluded"
                if item["category"] == "ambiguous"
                else "positive"
            ),
        }
        for item in baseline_dataset["queries"]
    ]
    rows, baseline_query_rows, holdout_rows = _evaluate_retrieval_sets(
        db_path, queries, baseline_rows, holdout_queries
    )

    summaries = [_classification_metrics(rows, threshold) for threshold in THRESHOLDS]
    same_run_baseline = _classification_metrics(baseline_query_rows, 0.50)
    existing_baseline = json.loads(BASELINE_RESULTS_PATH.read_text(encoding="utf-8"))
    baseline_best = existing_baseline["best_configuration"]
    summary_at_default = next(summary for summary in summaries if summary["threshold"] == 0.50)
    failure_rows: dict[str, dict[str, list[dict[str, Any]]]] = {}
    for threshold in THRESHOLDS:
        false_accepts = [
            {key: row[key] for key in ("id", "category", "query", "top_similarity", "top_hit_source", "top_hit_chunk_id")}
            for row in rows
            if row["binary_label"] == "negative"
            and row["top_similarity"] is not None
            and row["top_similarity"] >= threshold
        ]
        false_rejects = [
            {key: row[key] for key in ("id", "category", "query", "top_similarity", "top_hit_source", "top_hit_chunk_id")}
            for row in rows
            if row["binary_label"] == "positive"
            and (row["top_similarity"] is None or row["top_similarity"] < threshold)
        ]
        failure_rows[f"{threshold:.2f}"] = {
            "false_acceptances": false_accepts,
            "false_rejections": false_rejects,
        }

    gemini: dict[str, Any] = {
        "status": "pending",
        "reason": "Retrieval-level results are persisted before optional end-to-end checks.",
        "cases": [],
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    _write_csv(rows, output_dir / "ood_advanced_evaluation.csv")
    _plot_confusion(
        summary_at_default, output_dir / "ood_advanced_confusion_matrix.png"
    )
    _plot_sensitivity(summaries, output_dir / "ood_advanced_threshold_sensitivity.png")
    payload = {
        "evaluation": "SmartBiz advanced OOD retrieval-level testing and optional Gemini end-to-end checks",
        "embedding_model": MODEL_NAME,
        "distance_metric": "cosine similarity = 1 - Chroma cosine distance",
        "collection": COLLECTION_NAME,
        "top_k": TOP_K,
        "thresholds": list(THRESHOLDS),
        "dataset": str(DATA_PATH.relative_to(ROOT)),
        "knowledge_base_access": "Read-only evaluation snapshot copied to a temporary directory; source ChromaDB is not modified.",
        "dataset_query_count": len(rows),
        "ground_truth_method": dataset["ground_truth_method"],
        "metric_methodology": {
            "positive_class": "Supported content expected: answer and partial answer.",
            "negative_class": "Pure OOD expected to be rejected: completely unrelated, near-domain, semantic-overlap, and paraphrased OOD.",
            "prediction": "Accepted when the top-1 cosine similarity is greater than or equal to the threshold, matching the existing RAG acceptance rule. Top-K=10 is used for evidence and source diagnostics.",
            "mixed_domain": "Counted as positive because a supported sub-question exists and partial answer is expected. Binary retrieval metrics cannot verify omission of unsupported clauses; those are evaluated separately in the optional Gemini sample and require manual review.",
            "ambiguous": "Expected clarify and excluded from binary accuracy/precision/recall/F1 and OOD rejection/FAR/FRR denominators; ambiguous automatic acceptance is reported separately.",
            "confusion_matrix": "Matrix rows are actual [positive, negative], columns are predicted [accepted, rejected]. Thus TP=positive accepted, FN=positive rejected, FP=negative accepted, TN=negative rejected.",
            "ood_rejection_rate": "TN / number of pure-OOD queries.",
            "false_acceptance_rate": "FP / number of pure-OOD queries.",
            "false_rejection_rate": "FN / all positive queries, including mixed partial-answer cases.",
            "in_domain_control_false_rejection_rate": "Rejected in-domain controls / all in-domain controls, excluding mixed cases.",
            "retrieval_latency": "Per-query embedding encode plus Chroma vector search; excludes Gemini, network, startup, and downstream agent work.",
        },
        "baseline_comparison": {
            "historical_unchanged_artifact": {
                "file": "results/rag_evaluation.json",
                "threshold": baseline_best["threshold"],
                "top_k": baseline_best["top_k"],
                "query_count": existing_baseline["query_count"],
                "ood_count": baseline_best["ood_count"],
                "in_domain_count": baseline_best["in_domain_count"],
                "ood_rejection_rate": baseline_best["ood_rejection_rate"],
                "false_acceptance_rate": baseline_best["ood_false_accept_rate"],
                "false_rejection_rate": baseline_best["in_domain_false_reject_rate"],
                "precision_at_k": baseline_best["precision_at_k"],
                "recall_at_k": baseline_best["recall_at_k"],
                "hit_rate_at_k": baseline_best["hit_rate_at_k"],
                "mrr": baseline_best["mrr"],
                "mean_retrieval_latency_ms": baseline_best["mean_retrieval_latency_ms"],
                "note": "Historical baseline result is read-only and remains unchanged; source-ranking metrics are not directly equivalent to binary OOD classification metrics.",
            },
            "baseline_queries_rerun_this_session_at_threshold_0_50": same_run_baseline,
            "advanced_queries_at_threshold_0_50": summary_at_default,
            "advanced_queries_with_domain_evidence_policy": _policy_metrics(rows),
        },
        "holdout_dataset": {
            "file": "data/ood_policy_holdout.json",
            "query_count": len(holdout_rows),
            "metrics": _policy_metrics(holdout_rows),
            "cases": [
                {
                    "id": row["id"],
                    "expected_action": row["expected_action"],
                    "query": row["query"],
                    "policy": row["policy"],
                    "retrieved_sources": row["retrieved_sources"],
                    "top_similarity": row["top_similarity"],
                }
                for row in holdout_rows
            ],
        },
        "threshold_sensitivity": summaries,
        "failure_cases_by_threshold": failure_rows,
        "advanced_query_results": rows,
        "gemini_end_to_end": gemini,
    }
    (output_dir / "ood_advanced_evaluation.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    gemini = asyncio.run(
        _run_gemini_e2e(
            rows,
            enabled=not skip_gemini and bool(os.getenv("GEMINI_API_KEY", "").strip()),
        )
    )
    payload["gemini_end_to_end"] = gemini
    (output_dir / "ood_advanced_evaluation.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return payload


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db-path", type=Path, default=DEFAULT_DB_PATH)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--skip-gemini",
        action="store_true",
        help="Skip the optional end-to-end checks even when GEMINI_API_KEY is configured.",
    )
    args = parser.parse_args()
    payload = evaluate(
        db_path=args.db_path,
        output_dir=args.output_dir,
        skip_gemini=args.skip_gemini,
    )
    summary = next(
        item for item in payload["threshold_sensitivity"] if item["threshold"] == 0.50
    )
    gemini = payload["gemini_end_to_end"]
    print(
        json.dumps(
            {
                "query_count": payload["dataset_query_count"],
                "default_threshold_metrics": summary,
                "gemini_end_to_end": {
                    "status": gemini["status"],
                    "metrics": gemini.get("metrics"),
                    "reason": gemini.get("reason"),
                },
                "output_dir": str(args.output_dir),
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
