from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from domain_policy import assess_evidence_sufficiency, policy_accepts  # noqa: E402


def test_semantic_overlap_without_answerable_intent_is_insufficient():
    cases = (
        (
            "Bagaimana memilih saham perusahaan perdagangan dan menentukan harga jual saham?",
            "Pedoman pencatatan transaksi perdagangan dan harga jual produk usaha.",
        ),
        (
            "Bagaimana mencatat transaksi aset kripto pada blockchain?",
            "Pencatatan transaksi penjualan barang dagangan pada buku keuangan.",
        ),
        (
            "Bagaimana menghitung harga jual tiket konser dari biaya produksi acara?",
            "Perhitungan HPP dan harga jual produk kuliner berdasarkan biaya produksi.",
        ),
        (
            "Bagaimana menghitung iuran BPJS Ketenagakerjaan untuk usaha mikro?",
            "Pedoman pencatatan keuangan dan transaksi usaha mikro.",
        ),
    )
    for query, text in cases:
        result = assess_evidence_sufficiency(query, [{"text": text}])
        assert result["sufficient"] is False


def test_relevant_smartbiz_evidence_is_sufficient_for_paraphrased_intents():
    cases = (
        ("How do I store raw materials?", "Prosedur penyimpanan bahan baku."),
        ("How do I record a sale?", "Prosedur pencatatan transaksi keuangan."),
        ("Bagaimana supplier selection?", "Panduan seleksi pemasok."),
        (
            "Apa yang sebaiknya direkap saat membukukan arus kas usaha?",
            "Catat pemasukan dan pengeluaran usaha untuk menyusun laporan keuangan.",
        ),
        (
            "Bagaimana melakukan pemeriksaan fisik persediaan secara berkala?",
            "Pemeriksaan stok dilakukan dengan mencocokkan catatan persediaan dan fisik.",
        ),
        (
            "Tahapan menilai calon penyedia sebelum barang dibeli.",
            "Seleksi dan evaluasi vendor dilakukan berdasarkan kriteria pengadaan.",
        ),
    )
    for query, text in cases:
        result = assess_evidence_sufficiency(query, [{"text": text}])
        assert result["sufficient"] is True


def test_multi_intent_query_requires_evidence_for_every_intent():
    query = "Bagaimana pencatatan transaksi penjualan dan pengelolaan stok barang?"
    accounting = {
        "text": "Bukti transaksi penjualan dicatat pada buku keuangan usaha.",
    }
    inventory = {
        "text": "Petugas mencocokkan stok fisik dengan kartu persediaan.",
    }

    partial = assess_evidence_sufficiency(query, [accounting])
    complete = assess_evidence_sufficiency(query, [accounting, inventory])

    assert partial["sufficient"] is False
    assert partial["query_intents"] == ["accounting", "inventory"]
    assert partial["matched_intents"] == ["accounting"]
    assert complete["sufficient"] is True
    assert complete["matched_intents"] == ["accounting", "inventory"]


def test_mixed_supported_and_unsupported_clauses_keep_supported_intent_only():
    result = assess_evidence_sufficiency(
        "Bagaimana mencatat transaksi penjualan usaha kecil, lalu berapa tarif pajak terbaru?",
        [{"text": "Pencatatan transaksi penjualan untuk usaha kecil."}],
    )

    assert result["query_intents"] == ["accounting"]
    assert result["matched_intents"] == ["accounting"]
    assert result["sufficient"] is True


def test_similarity_is_not_sufficient_without_domain_evidence():
    result = policy_accepts(
        "Apa syarat dan bunga pinjaman modal kerja dari bank?",
        [{"similarity": 0.95, "text": "Pencatatan transaksi keuangan usaha kecil."}],
        0.50,
    )

    assert result["accepted"] is False
    assert result["eligible_candidate_count"] == 1


def test_supported_evidence_still_requires_similarity_gate():
    result = policy_accepts(
        "Bagaimana mengendalikan inventaris supaya barang tidak hilang?",
        [{"similarity": 0.49, "text": "Pengendalian stok dan persediaan barang."}],
        0.50,
    )

    assert result["accepted"] is False
    assert result["matched_intents"] == []


def test_document_overview_requires_and_accepts_supported_business_evidence():
    query = (
        "Jelaskan informasi utama yang terdapat dalam dokumen bisnis yang "
        "tersedia pada sistem. Sertakan sumber dokumen yang digunakan."
    )
    result = assess_evidence_sufficiency(
        query,
        [{"text": "Panduan pencatatan transaksi, pemasukan, dan pengeluaran usaha."}],
    )

    assert result["query_intents"] == ["document_overview"]
    assert result["matched_intents"] == ["accounting"]
    assert result["sufficient"] is True


def test_document_overview_does_not_accept_unrelated_evidence():
    query = "Jelaskan informasi utama dalam dokumen bisnis yang tersedia."
    result = assess_evidence_sufficiency(
        query,
        [{"text": "Prakiraan cuaca dan jadwal pertandingan sepak bola."}],
    )

    assert result["sufficient"] is False
