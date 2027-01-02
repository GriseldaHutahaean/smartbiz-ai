"""Domain and evidence-sufficiency checks for SmartBiz knowledge retrieval."""

from __future__ import annotations

import re
from typing import Any


_INTENTS = {
    # A document overview is a valid request to search the knowledge base,
    # but must still be grounded in at least one supported business topic.
    "document_overview": {
        "dokumen bisnis", "informasi utama", "informasi dalam dokumen",
        "dokumen yang tersedia", "dokumen bisnis yang tersedia",
        "ringkasan dokumen", "sumber dokumen",
        "document overview", "business documents",
    },
    "accounting": {
        "pencatatan", "mencatat", "membukukan", "pembukuan", "transaksi",
        "keuangan", "pemasukan", "pengeluaran", "jurnal", "buku besar",
        "bookkeeping", "business records", "record a sale", "cash sales", "ledger",
    },
    "inventory": {
        "stok", "persediaan", "inventaris", "stock opname", "kartu stok",
        "pengendalian barang",
        "inventory", "stock control",
    },
    "procurement": {
        "pengadaan", "vendor", "pemasok", "penyedia", "seleksi", "evaluasi vendor",
        "procurement", "supplier",
    },
    "costing": {
        "hpp", "harga pokok", "biaya produksi", "ongkos produksi",
        "ongkos pembuatan", "biaya pembuatan", "harga jual",
        "harga produk", "menentukan harga", "margin", "biaya bahan",
        "biaya per unit",
        "production cost", "cost of goods", "selling price",
    },
    "storage": {
        "bahan baku", "bahan produksi", "penyimpanan", "menyimpan",
        "menyimpannya", "menerima", "penerimaan barang", "penerimaan bahan",
        "raw materials", "storage", "receiving goods",
    },
}

_OUT_OF_SCOPE = {
    "regulatory": {
        "pajak", "ppn", "pkp", "spt", "pajak penghasilan", "bpom", "halal",
        "izin edar", "izin usaha", "oss", "nib", "djki", "merek dagang",
        "bea masuk", "impor", "bpjs", "waralaba", "sertifikasi",
    },
    "financial_products": {
        "saham", "kripto", "bitcoin", "blockchain", "pinjaman", "bunga bank",
        "investasi",
    },
    "other_domains": {
        "pemain", "sepak bola", "transfer klub", "pembangkit", "energi listrik",
        "tiket konser", "ramalan cuaca", "cuaca", "vaksin", "rumah sakit",
        "kereta", "maraton", "fotosintesis", "gerhana", "catur",
    },
    "marketing": {"pemasaran digital", "iklan berbayar", "marketing digital"},
}

_CLAUSE_BOUNDARY = re.compile(
    r",\s*(?:lalu|sekaligus|kemudian)\b"
    r"|\b(?:lalu|sekaligus|kemudian)\b"
    r"|\bdan\s+(?=(?:sebutkan|apakah|berapa|bagaimana|apa|siapa|jelaskan)\b)",
    re.IGNORECASE,
)


def _contains_any(text: str, terms: set[str]) -> bool:
    return any(
        re.search(rf"(?<!\w){re.escape(term)}(?!\w)", text, re.IGNORECASE)
        for term in terms
    )


def _supported_intents(text: str) -> set[str]:
    normalized = text.casefold()
    if any(_contains_any(normalized, terms) for terms in _OUT_OF_SCOPE.values()):
        return set()
    return _text_intents(normalized)


def _text_intents(text: str) -> set[str]:
    return {
        intent
        for intent, terms in _INTENTS.items()
        if _contains_any(text, terms)
    }


def query_intents(query: str) -> set[str]:
    """Return supported intents only from clauses not aimed at other domains."""
    intents: set[str] = set()
    for clause in _CLAUSE_BOUNDARY.split(query.casefold()):
        intents.update(_supported_intents(clause))
    return intents


def assess_evidence_sufficiency(
    query: str, evidence: list[dict[str, Any]]
) -> dict[str, Any]:
    """Require a SmartBiz-supported query intent to be present in retrieved text."""
    intents = query_intents(query)
    matched: set[str] = set()
    overview_request = "document_overview" in intents
    business_intents = set(_INTENTS) - {"document_overview"}
    for item in evidence:
        text = item.get("text")
        if not isinstance(text, str) or not text.strip():
            continue
        evidence_intents = _text_intents(text.casefold())
        if overview_request:
            matched.update(business_intents & evidence_intents)
        else:
            matched.update(intents & evidence_intents)
    # Overview questions need at least one supported business topic; specific
    # multi-intent questions require evidence for every requested intent.
    required_intents = intents - {"document_overview"}
    sufficient = (
        bool(matched)
        if overview_request and not required_intents
        else bool(required_intents) and required_intents.issubset(matched)
    )
    return {
        "sufficient": sufficient,
        "query_intents": sorted(intents),
        "matched_intents": sorted(matched),
        "reason": (
            "retrieved evidence substantiates every supported query intent"
            if sufficient
            else (
                "retrieved evidence does not substantiate every supported query intent"
                if matched
                else "no supported query intent is substantiated by retrieved evidence"
            )
        ),
    }


def policy_accepts(
    query: str,
    candidates: list[dict[str, Any]],
    similarity_threshold: float,
) -> dict[str, Any]:
    """Combine the existing similarity gate with domain/evidence validation."""
    eligible = [
        item
        for item in candidates
        if isinstance(item.get("similarity"), (int, float))
        and item["similarity"] >= similarity_threshold
    ]
    assessment = assess_evidence_sufficiency(query, eligible)
    return {
        **assessment,
        "accepted": bool(eligible) and assessment["sufficient"],
        "eligible_candidate_count": len(eligible),
    }
