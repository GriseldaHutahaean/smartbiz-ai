"""Reproducible retrieval evaluation and threshold/Top-K experiment for SmartBiz."""

from __future__ import annotations

import argparse
import csv
import json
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


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rag_pipeline import RERANK_CANDIDATE_MULTIPLIER, rerank_candidates  # noqa: E402


GROUND_TRUTH_PATH = ROOT / "data" / "rag_evaluation_queries.json"
DEFAULT_OUTPUT_DIR = ROOT / "results"
DEFAULT_DB_PATH = ROOT / "data" / "processed" / "vector_search" / "chroma_db"
COLLECTION_NAME = "smartbiz_knowledge_base"
MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
TOP_K_VALUES = (1, 3, 5, 10)
THRESHOLDS = (0.25, 0.35, 0.45, 0.48, 0.50, 0.55, 0.65, 0.70, 0.75, 0.80)


def _unique_sources(hits: list[dict[str, Any]]) -> list[str]:
    sources: list[str] = []
    for hit in hits:
        source = str(hit["source_file"])
        if source not in sources:
            sources.append(source)
    return sources


def _rank_metrics(
    hits: list[dict[str, Any]], expected_sources: list[str], top_k: int
) -> tuple[float, float, float, float, int | None]:
    ranked_sources = _unique_sources(hits[:top_k])
    relevant = set(expected_sources)
    if not relevant:
        return 0.0, 0.0, 0.0, 0.0, None
    matched = [source for source in ranked_sources if source in relevant]
    precision = len(matched) / len(ranked_sources) if ranked_sources else 0.0
    recall = len(matched) / len(relevant)
    rank = next(
        (index for index, source in enumerate(ranked_sources, start=1) if source in relevant),
        None,
    )
    reciprocal_rank = 1.0 / rank if rank else 0.0
    return precision, recall, float(bool(rank)), reciprocal_rank, rank


def evaluate(
    *,
    db_path: Path,
    thresholds: tuple[float, ...] = THRESHOLDS,
    top_ks: tuple[int, ...] = TOP_K_VALUES,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    dataset = json.loads(GROUND_TRUTH_PATH.read_text(encoding="utf-8"))
    queries = dataset["queries"]
    if len(queries) < 25:
        raise ValueError("Dataset evaluasi harus mencakup sedikitnya 25 kueri.")
    client = chromadb.PersistentClient(path=str(db_path))
    collection = client.get_collection(COLLECTION_NAME)
    model = SentenceTransformer(MODEL_NAME)
    details: list[dict[str, Any]] = []
    for item in queries:
        embedding_started = time.perf_counter()
        vector = model.encode([item["query"]], normalize_embeddings=True)
        embedding_ms = (time.perf_counter() - embedding_started) * 1000
        retrieval_started = time.perf_counter()
        result = collection.query(
            query_embeddings=vector.tolist(),
            n_results=min(
                max(top_ks) * RERANK_CANDIDATE_MULTIPLIER,
                collection.count(),
            ),
            include=["documents", "metadatas", "distances"],
        )
        retrieval_ms = (time.perf_counter() - retrieval_started) * 1000
        candidates = [
            {
                "id": chunk_id,
                "text": str(document),
                "source_file": str(metadata.get("source_file", "")),
                "similarity": max(0.0, min(1.0, 1.0 - float(distance))),
                "chunk_index": metadata.get("chunk_index"),
            }
            for chunk_id, document, metadata, distance in zip(
                result["ids"][0],
                result["documents"][0],
                result["metadatas"][0],
                result["distances"][0],
            )
        ]
        max_similarity = max(
            (hit["similarity"] for hit in candidates),
            default=None,
        )
        reranked = rerank_candidates(item["query"], candidates)

        for top_k in top_ks:
            hits = reranked[:top_k]
            expected = item["ground_truth_sources"]
            top_hit = hits[0] if hits else None
            for threshold in thresholds:
                accepted = max_similarity is not None and max_similarity >= threshold
                accepted_hits = [hit for hit in hits if hit["similarity"] >= threshold]
                precision, recall, hit_rate, mrr, first_rank = _rank_metrics(
                    accepted_hits, expected, top_k
                )
                ood = item["category"] == "ood"
                in_domain = bool(expected) and item["category"] != "ambiguous"
                false_accept = int(ood and accepted)
                false_reject = int(in_domain and not accepted)
                details.append(
                    {
                        "query_id": item["id"],
                        "category": item["category"],
                        "query": item["query"],
                        "expected_action": item["expected_action"],
                        "ground_truth_sources": expected,
                        "threshold": threshold,
                        "top_k": top_k,
                        "top_similarity": max_similarity,
                        "accepted": accepted,
                        "retrieved_sources": _unique_sources(accepted_hits),
                        "retrieved_chunk_ids": [hit["id"] for hit in accepted_hits],
                        "precision_at_k": precision,
                        "recall_at_k": recall,
                        "hit_rate_at_k": hit_rate,
                        "mrr": mrr,
                        "first_relevant_rank": first_rank,
                        "embedding_latency_ms": round(embedding_ms, 3),
                        "retrieval_latency_ms": round(retrieval_ms, 3),
                        "end_to_end_retrieval_latency_ms": round(
                            embedding_ms + retrieval_ms, 3
                        ),
                        "false_accept": false_accept,
                        "false_reject": false_reject,
                        "ood": ood,
                        "in_domain": in_domain,
                    }
                )

    summaries: list[dict[str, Any]] = []
    for threshold in thresholds:
        for top_k in top_ks:
            subset = [
                row
                for row in details
                if row["threshold"] == threshold and row["top_k"] == top_k
            ]
            in_domain = [row for row in subset if row["in_domain"]]
            ood = [row for row in subset if row["ood"]]
            ambiguous = [row for row in subset if row["category"] == "ambiguous"]
            hit_rate = statistics.mean(row["hit_rate_at_k"] for row in in_domain)
            mean_mrr = statistics.mean(row["mrr"] for row in in_domain)
            ood_rejection = (
                sum(not row["accepted"] for row in ood) / len(ood) if ood else 0.0
            )
            false_accept_rate = (
                sum(row["false_accept"] for row in ood) / len(ood) if ood else 0.0
            )
            false_reject_rate = (
                sum(row["false_reject"] for row in in_domain) / len(in_domain)
                if in_domain
                else 0.0
            )
            summaries.append(
                {
                    "threshold": threshold,
                    "top_k": top_k,
                    "precision_at_k": statistics.mean(
                        row["precision_at_k"] for row in in_domain
                    ),
                    "recall_at_k": statistics.mean(
                        row["recall_at_k"] for row in in_domain
                    ),
                    "hit_rate_at_k": hit_rate,
                    "mrr": mean_mrr,
                    "ood_rejection_rate": ood_rejection,
                    "ood_false_accept_rate": false_accept_rate,
                    "in_domain_false_reject_rate": false_reject_rate,
                    "ambiguous_auto_accept_rate": (
                        sum(row["accepted"] for row in ambiguous) / len(ambiguous)
                        if ambiguous
                        else 0.0
                    ),
                    "mean_retrieval_latency_ms": statistics.mean(
                        row["end_to_end_retrieval_latency_ms"] for row in subset
                    ),
                    "operating_score": (
                        0.4 * hit_rate + 0.3 * mean_mrr + 0.3 * ood_rejection
                    ),
                    "query_count": len(subset),
                    "in_domain_count": len(in_domain),
                    "ood_count": len(ood),
                    "ambiguous_count": len(ambiguous),
                }
            )
    summaries.sort(
        key=lambda row: (row["operating_score"], row["threshold"], row["top_k"]),
        reverse=True,
    )
    client.close()
    return details, summaries


def _write_outputs(
    details: list[dict[str, Any]],
    summaries: list[dict[str, Any]],
    output_dir: Path,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    result_payload = {
        "evaluation": "SmartBiz M3 RAG source-level retrieval evaluation",
        "embedding_model": MODEL_NAME,
        "distance_metric": "cosine similarity = 1 - Chroma cosine distance",
        "ground_truth_method": json.loads(
            GROUND_TRUTH_PATH.read_text(encoding="utf-8")
        )["ground_truth_method"],
        "metrics_definition": {
            "precision_at_k": "Relevant unique source documents / retrieved unique source documents after threshold, capped by Top-K chunk results.",
            "recall_at_k": "Relevant unique source documents retrieved / ground-truth relevant unique source documents.",
            "hit_rate_at_k": "1 when at least one ground-truth source is retrieved; otherwise 0.",
            "mrr": "Reciprocal rank of the first relevant unique source document.",
            "ood_rejection_rate": "OOD queries rejected because top cosine similarity is below the threshold.",
            "false_accept": "OOD query accepted at or above the threshold.",
            "false_reject": "In-domain query rejected below the threshold.",
        },
        "thresholds": list(THRESHOLDS),
        "top_k_values": list(TOP_K_VALUES),
        "query_count": len({row["query_id"] for row in details}),
        "best_configuration": summaries[0] if summaries else None,
        "sweep_summary": summaries,
        "query_results": details,
    }
    (output_dir / "rag_evaluation.json").write_text(
        json.dumps(result_payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    with (output_dir / "rag_evaluation.csv").open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=list(details[0]))
        writer.writeheader()
        writer.writerows(
            {
                **row,
                "ground_truth_sources": json.dumps(row["ground_truth_sources"], ensure_ascii=False),
                "retrieved_sources": json.dumps(row["retrieved_sources"], ensure_ascii=False),
                "retrieved_chunk_ids": json.dumps(row["retrieved_chunk_ids"], ensure_ascii=False),
            }
            for row in details
        )
    _plot_sweep(summaries, output_dir / "rag_threshold_topk.png")


def _plot_sweep(summaries: list[dict[str, Any]], output_path: Path) -> None:
    thresholds = sorted({row["threshold"] for row in summaries})
    top_ks = sorted({row["top_k"] for row in summaries})
    figure, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for top_k in top_ks:
        rows = [row for row in summaries if row["top_k"] == top_k]
        rows.sort(key=lambda row: row["threshold"])
        axes[0].plot(
            [row["threshold"] for row in rows],
            [row["operating_score"] for row in rows],
            marker="o",
            label=f"Top-K={top_k}",
        )
        axes[1].plot(
            [row["threshold"] for row in rows],
            [row["ood_rejection_rate"] for row in rows],
            marker="o",
            label=f"Top-K={top_k}",
        )
    axes[0].set(title="Combined operating score", xlabel="Cosine similarity threshold", ylabel="Score")
    axes[1].set(title="OOD rejection rate", xlabel="Cosine similarity threshold", ylabel="Rate")
    for axis in axes:
        axis.set_xticks(thresholds)
        axis.set_ylim(0, 1.05)
        axis.grid(True, alpha=0.25)
        axis.legend()
    figure.tight_layout()
    figure.savefig(output_path, dpi=160)
    plt.close(figure)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db-path", type=Path, default=DEFAULT_DB_PATH)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--snapshot",
        action="store_true",
        help="Evaluate a temporary copy of the Chroma directory to avoid changing its SQLite files.",
    )
    args = parser.parse_args()
    if args.snapshot:
        with tempfile.TemporaryDirectory(prefix="smartbiz-chroma-") as directory:
            snapshot = Path(directory) / "chroma_db"
            shutil.copytree(args.db_path, snapshot)
            details, summaries = evaluate(db_path=snapshot)
    else:
        details, summaries = evaluate(db_path=args.db_path)
    _write_outputs(details, summaries, args.output_dir)
    print(json.dumps({"best_configuration": summaries[0], "result_rows": len(details)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
