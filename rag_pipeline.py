"""Retrieval access to the existing SmartBiz Chroma knowledge base."""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any

import chromadb
from chromadb.errors import NotFoundError


PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_CHROMA_PATH = PROJECT_ROOT / "data" / "processed" / "vector_search" / "chroma_db"
DEFAULT_EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
DEFAULT_COLLECTION = "smartbiz_knowledge_base"
DEFAULT_TOP_K = 10
RERANK_CANDIDATE_MULTIPLIER = 10
_EMBEDDING_MODEL_CACHE: dict[str, Any] = {}
RERANK_TITLE_WEIGHT = 0.3
RERANK_TEXT_WEIGHT = 1.0
RERANK_STOP_WORDS = {
    "agar", "atau", "bagaimana", "bagi", "berdasarkan", "cara", "dalam",
    "dan", "dari", "dengan", "di", "hingga", "ini", "itu", "jika", "ke",
    "kecil", "langkah", "oleh", "pada", "prosedur", "proses", "saat",
    "sebagai", "sektor", "serta", "supaya", "untuk", "usaha", "yang",
}


def _lexical_terms(text: str) -> set[str]:
    return {
        term
        for term in re.findall(r"[a-z0-9]+", text.casefold())
        if len(term) > 2 and term not in RERANK_STOP_WORDS
    }


def rerank_candidates(
    query: str,
    candidates: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Reorder dense candidates by query-term coverage and source-title match."""
    query_terms = _lexical_terms(query)
    if not query_terms:
        return list(candidates)

    grouped: dict[str, list[dict[str, Any]]] = {}
    source_scores: dict[str, tuple[float, float, float]] = {}
    for candidate in candidates:
        source = str(candidate.get("source_file", ""))
        grouped.setdefault(source, []).append(candidate)
        document_terms = _lexical_terms(str(candidate.get("text", "")))
        title_terms = _lexical_terms(source)
        text_coverage = len(query_terms & document_terms) / len(query_terms)
        title_coverage = len(query_terms & title_terms) / len(query_terms)
        similarity = float(candidate.get("similarity", 0.0))
        current = source_scores.get(source, (0.0, 0.0, title_coverage))
        source_scores[source] = (
            max(current[0], similarity),
            max(current[1], text_coverage),
            max(current[2], title_coverage),
        )

    ranked_sources = sorted(
        grouped,
        key=lambda source: (
            source_scores[source][0]
            + RERANK_TEXT_WEIGHT * source_scores[source][1]
            + RERANK_TITLE_WEIGHT * source_scores[source][2],
            source_scores[source][0],
        ),
        reverse=True,
    )
    for source_candidates in grouped.values():
        source_candidates.sort(
            key=lambda item: float(item.get("similarity", 0.0)),
            reverse=True,
        )

    reranked: list[dict[str, Any]] = []
    for rank in range(max((len(items) for items in grouped.values()), default=0)):
        for source in ranked_sources:
            if rank < len(grouped[source]):
                reranked.append(grouped[source][rank])
    return reranked


class RAGPipeline:
    """Query the persisted collection using the same model that created its vectors."""

    def __init__(
        self,
        *,
        chroma_path: str | Path | None = None,
        collection_name: str | None = None,
        embedding_model: str | None = None,
        model: Any | None = None,
        collection: Any | None = None,
    ) -> None:
        self.chroma_path = Path(
            chroma_path or os.getenv("SMARTBIZ_CHROMA_PATH", str(DEFAULT_CHROMA_PATH))
        )
        self.collection_name = collection_name or os.getenv(
            "SMARTBIZ_CHROMA_COLLECTION", DEFAULT_COLLECTION
        )
        self.embedding_model_name = embedding_model or os.getenv(
            "SMARTBIZ_EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL
        )
        self._model = model
        self._collection = collection
        self._client: Any | None = None

    def _get_model(self) -> Any:
        if self._model is None:
            cached = _EMBEDDING_MODEL_CACHE.get(self.embedding_model_name)
            if cached is not None:
                self._model = cached
                return self._model

            # Diimpor saat pertama kali dibutuhkan agar agent/MCP dapat dimuat dan diuji
            # tanpa memuat PyTorch (mempercepat start-up dan memudahkan unit test).
            from sentence_transformers import SentenceTransformer

            try:
                model = SentenceTransformer(
                    self.embedding_model_name,
                    local_files_only=True,
                )
            except (OSError, ValueError, RuntimeError):
                model = SentenceTransformer(self.embedding_model_name)

            _EMBEDDING_MODEL_CACHE[self.embedding_model_name] = model
            self._model = model
        return self._model

    def _get_collection(self) -> Any:
        if self._collection is None:
            if not self.chroma_path.is_dir():
                raise FileNotFoundError(f"ChromaDB tidak ditemukan: {self.chroma_path}")
            self._client = chromadb.PersistentClient(path=str(self.chroma_path))
            try:
                self._collection = self._client.get_collection(self.collection_name)
            except NotFoundError as error:
                raise RuntimeError(
                    f"Koleksi ChromaDB '{self.collection_name}' tidak tersedia."
                ) from error
        return self._collection

    def close(self) -> None:
        """Release the persistent Chroma client when a session/evaluation ends."""
        if self._client is not None:
            self._client.close()
            self._client = None
            self._collection = None

    def retrieve(
        self,
        query: str,
        *,
        top_k: int = DEFAULT_TOP_K,
        similarity_threshold: float = 0.5,
    ) -> dict[str, Any]:
        """Return accepted evidence and scored candidates without inventing metadata."""
        if not isinstance(query, str) or not query.strip():
            raise ValueError("Query harus berupa teks yang tidak kosong.")
        if len(query) > 2000:
            raise ValueError("Query maksimal 2000 karakter.")
        if type(top_k) is not int or not 1 <= top_k <= 20:
            raise ValueError("top_k harus bilangan bulat antara 1 dan 20.")
        if (
            isinstance(similarity_threshold, bool)
            or not isinstance(similarity_threshold, (int, float))
            or not 0 <= similarity_threshold <= 1
        ):
            raise ValueError("similarity_threshold harus berada pada rentang 0 sampai 1.")

        collection = self._get_collection()
        if collection.count() == 0:
            return {"status": "empty", "candidates": [], "evidence": []}

        vector = self._get_model().encode([query.strip()], normalize_embeddings=True)
        result = collection.query(
            query_embeddings=vector.tolist(),
            n_results=min(
                top_k * RERANK_CANDIDATE_MULTIPLIER,
                collection.count(),
            ),
            include=["documents", "metadatas", "distances"],
        )
        candidates: list[dict[str, Any]] = []
        for chunk_id, text, metadata, distance in zip(
            result["ids"][0],
            result["documents"][0],
            result["metadatas"][0],
            result["distances"][0],
        ):
            similarity = max(0.0, min(1.0, 1.0 - float(distance)))
            source = str(metadata.get("source_file", "Dokumen tidak diketahui"))
            candidates.append(
                {
                    "id": str(chunk_id),
                    "text": str(text),
                    "source_file": source,
                    "chunk_index": metadata.get("chunk_index"),
                    "similarity": similarity,
                    "section": _find_section(str(text)),
                    "accepted": similarity >= similarity_threshold,
                }
            )

        top_similarity = max(
            (candidate["similarity"] for candidate in candidates),
            default=None,
        )
        candidates = rerank_candidates(query.strip(), candidates)[:top_k]
        evidence = [candidate for candidate in candidates if candidate["accepted"]]
        return {
            "status": "accepted" if evidence else "rejected",
            "similarity_threshold": float(similarity_threshold),
            "top_similarity": top_similarity,
            "candidates": candidates,
            "evidence": evidence,
        }


def _find_section(text: str) -> str | None:
    """Use a section heading only when it is present in the retrieved chunk."""
    for line in text.splitlines():
        candidate = line.strip()
        if not candidate or len(candidate) > 120:
            continue
        if re.match(r"^(?:BAB\s+[IVXLCDM\d]+|(?:\d+\.){1,3}\s+\S)", candidate, re.I):
            return candidate
    return None
