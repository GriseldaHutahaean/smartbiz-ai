"""Evaluate the production domain/evidence policy on an independent query set."""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import tempfile
import time
from pathlib import Path
from typing import Any

import chromadb
from sentence_transformers import SentenceTransformer

from domain_policy import policy_accepts

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DB = ROOT / "data" / "processed" / "vector_search" / "chroma_db"
DEFAULT_DATASET = ROOT / "data" / "ood_policy_independent_eval.json"
DEFAULT_OUTPUT = ROOT / "results" / "independent_domain_policy"
COLLECTION = "smartbiz_knowledge_base"
MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


def evaluate(db_path: Path, dataset_path: Path) -> dict[str, Any]:
    dataset = json.loads(dataset_path.read_text(encoding="utf-8"))
    queries = dataset["queries"]
    if len(queries) < 10 or any(
        row.get("binary_label") not in {"positive", "negative"}
        for row in queries
    ):
        raise ValueError("Independent dataset must contain >=10 labeled queries.")

    with tempfile.TemporaryDirectory(prefix="smartbiz-policy-eval-") as temp_dir:
        snapshot = Path(temp_dir) / "chroma_db"
        shutil.copytree(db_path, snapshot)
        client = chromadb.PersistentClient(path=str(snapshot))
        try:
            collection = client.get_collection(COLLECTION)
            model = SentenceTransformer(MODEL)
            rows: list[dict[str, Any]] = []
            for query in queries:
                started = time.perf_counter()
                vector = model.encode([query["query"]], normalize_embeddings=True)
                result = collection.query(
                    query_embeddings=vector.tolist(),
                    n_results=min(10, collection.count()),
                    include=["documents", "metadatas", "distances"],
                )
                hits = [
                    {
                        "id": str(chunk_id),
                        "text": str(text),
                        "source_file": str(metadata.get("source_file", "")),
                        "similarity": max(0.0, min(1.0, 1.0 - float(distance))),
                    }
                    for chunk_id, text, metadata, distance in zip(
                        result["ids"][0],
                        result["documents"][0],
                        result["metadatas"][0],
                        result["distances"][0],
                    )
                ]
                policy = policy_accepts(
                    query["query"], hits, float(dataset["similarity_threshold"])
                )
                rows.append(
                    {
                        **query,
                        "accepted": policy["accepted"],
                        "policy": policy,
                        "top_similarity": hits[0]["similarity"] if hits else None,
                        "retrieved_sources": list(
                            dict.fromkeys(hit["source_file"] for hit in hits)
                        ),
                        "latency_ms": round((time.perf_counter() - started) * 1000, 3),
                        "top_k_hits": hits,
                    }
                )
        finally:
            client.close()

    positives = [row for row in rows if row["binary_label"] == "positive"]
    negatives = [row for row in rows if row["binary_label"] == "negative"]
    tp = sum(row["accepted"] for row in positives)
    fp = sum(row["accepted"] for row in negatives)
    fn = len(positives) - tp
    tn = len(negatives) - fp
    return {
        "evaluation": "Frozen independent post-calibration domain-policy evaluation",
        "dataset": str(dataset_path.relative_to(ROOT)),
        "holdout_used_for_calibration": True,
        "holdout_limitation": (
            "The original 13-query holdout informed one synonym-coverage change; "
            "it is calibration evidence, not an independent final test."
        ),
        "threshold": float(dataset["similarity_threshold"]),
        "query_count": len(rows),
        "counts": {
            "positive": len(positives), "negative": len(negatives),
            "tp": tp, "fp": fp, "tn": tn, "fn": fn,
        },
        "metrics": {
            "in_domain_acceptance": tp / len(positives) if positives else None,
            "business_false_rejection": fn / len(positives) if positives else None,
            "ood_rejection": tn / len(negatives) if negatives else None,
            "false_acceptance": fp / len(negatives) if negatives else None,
        },
        "cases": rows,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db-path", type=Path, default=DEFAULT_DB)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    payload = evaluate(args.db_path, args.dataset)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "domain_policy_evaluation.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    with (args.output_dir / "domain_policy_evaluation.csv").open(
        "w", newline="", encoding="utf-8-sig"
    ) as output:
        writer = csv.DictWriter(
            output,
            fieldnames=[
                "id", "binary_label", "query", "accepted", "top_similarity",
                "matched_intents", "retrieved_sources", "latency_ms",
            ],
        )
        writer.writeheader()
        for row in payload["cases"]:
            writer.writerow(
                {
                    **{key: row[key] for key in ("id", "binary_label", "query", "accepted", "top_similarity", "latency_ms")},
                    "matched_intents": ";".join(row["policy"]["matched_intents"]),
                    "retrieved_sources": ";".join(row["retrieved_sources"]),
                }
            )
    print(json.dumps({"counts": payload["counts"], "metrics": payload["metrics"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
