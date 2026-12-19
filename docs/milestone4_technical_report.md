# Laporan teknis Milestone 3–4 — SmartBiz AI Kelompok G09

## Ringkasan implementasi

M3 mempertahankan koleksi Chroma `smartbiz_knowledge_base`, 1.049 potongan PDF dan embedding `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`. M4 menambahkan Gemini melalui SDK resmi `google-genai`, FastMCP server read-only atas data bisnis SmartBiz, agent loop terbatas, chat UI Streamlit, evaluasi otomatis, serta dokumentasi arsitektur. Model dikonfigurasi dengan `SMARTBIZ_GEMINI_MODEL`; pada revisi ini model default adalah `gemini-3.5-flash-lite` karena panggilan API aktual ke `gemini-2.5-flash` mengembalikan 404 untuk akun yang diuji. Hasil dan batasan rerun tercatat pada `T04_REVISION_REPORT.md`.

Jalankan `uv sync`, salin `.env.example` menjadi `.env`, isi `GEMINI_API_KEY`, lalu `uv run streamlit run app.py`. MCP server dipanggil sebagai subprocess stdio oleh agent. Jangan masukkan key ke Git atau hasil evaluasi.

## Data, retrieval dan ground truth

Knowledge base berisi **1.049 chunk**. Koleksi memakai cosine distance dan model multilingual yang sama saat ingestion dan query. Evaluasi memakai 25 kueri dalam lima kategori; ground truth tiap kueri berupa sumber PDF relevan yang ditentukan berdasarkan judul dokumen dan sasaran pertanyaan. Kategori ambiguous dan OOD tidak memiliki dokumen relevan dan dinilai lewat expected action (klarifikasi/penolakan).

Metrik source-level: P@K memakai proporsi sumber unik relevan di antara sumber unik yang ditemukan; R@K memakai proporsi sumber ground-truth yang ditemukan; Hit Rate bernilai 1 jika ada sumber relevan; MRR memakai rank kemunculan pertama sumber relevan. Ini bukan anotasi relevansi setiap chunk. Ambiguous diuji sebagai tingkat kandidat yang melewati threshold (bukan pengganti evaluasi klarifikasi model). OOD rejection adalah proporsi pertanyaan OOD yang similarity teratasnya di bawah threshold. False acceptance berarti OOD melewati threshold; false rejection berarti pertanyaan in-domain tidak melewati threshold.

Threshold diuji pada 0.25, 0.35, 0.45, 0.48, 0.50, 0.55, 0.65 dan Top-K 1, 3, 5, 10. Operating score = 0.4 × Hit Rate + 0.3 × MRR + 0.3 × OOD rejection rate. Skor ini adalah kompromi evaluasi internal, bukan metrik universal. Pada run aktual, threshold 0.50 dan Top-K 10 menghasilkan Precision@K 0.281, Hit Rate 1.00, Recall 1.00, MRR 0.644, OOD rejection 1.00, false acceptance OOD 0/5, dan false rejection in-domain 0/15. Mean latency embedding+Chroma adalah 41.4 ms pada mesin evaluasi ini. Operating score-nya 0.893.

| Threshold | Top-K | Precision@K | Recall@K | Hit Rate@K | MRR | OOD reject | OOD false accept | In-domain false reject | Latency (ms) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.50 | 10 | 0.281 | 1.000 | 1.000 | 0.644 | 1.000 | 0.000 | 0.000 | 41.37 |
| 0.50 | 5 | 0.333 | 0.867 | 0.933 | 0.633 | 1.000 | 0.000 | 0.000 | 41.28 |
| 0.55 | 10 | 0.264 | 0.933 | 0.933 | 0.611 | 1.000 | 0.000 | 0.000 | 41.37 |
| 0.35 | 10 | 0.265 | 1.000 | 1.000 | 0.644 | 0.400 | 0.600 | 0.000 | 41.37 |
| 0.65 | 10 | 0.287 | 0.500 | 0.533 | 0.433 | 1.000 | 0.000 | 0.267 | 41.37 |

Analisis error: pada threshold 0.35, tiga OOD query (Piala Dunia, harga Bitcoin, dan ramalan cuaca) diterima (similarity 0.354, 0.361, 0.447), menghasilkan false acceptance 3/5 atau 60%. Threshold 0.50 menolak kelima OOD; skor OOD tertinggi adalah 0.4465 (cuaca), margin hanya 0.0535, jadi OOD rejection pada sampel kecil belum menjamin generalisasi. Di sisi lain, kueri ambigu "Apa langkah selanjutnya untuk stok?", "Berapa harganya?", dan "Bagaimana status transaksi itu?" melampaui 0.50; ini bukan pertanyaan yang cukup spesifik meski similarity tinggi. Guard klarifikasi frasa ambigu ditambahkan sebelum retrieval, dan prompt router juga diminta memilih clarify. Pada threshold 0.65, 4/15 kueri in-domain berada di bawah threshold (26.7% false rejection), sementara hanya 8/15 kueri mendapat dokumen relevan yang lolos (Hit Rate 0.533, Recall 0.500); karena itu menaikkan threshold bukan perbaikan tanpa biaya.

Dengan threshold 0.45 dan Top-K 5, Hit Rate 0.933, Recall 0.867, MRR 0.633, OOD rejection 1.00 dan latency rata-rata 38.9 ms. Top-K 10 memperbaiki recall/hit rate tanpa perubahan OOD pada benchmark ini, dengan biaya sekitar 0.3 ms retrieval tambahan (embedding mendominasi). Hasil ini tetap terbatas pada lima contoh OOD dan ground truth source-level.

> **Hasil eksperimen:** lihat `results/rag_evaluation.json` (best configuration dan sweep), `results/rag_evaluation.csv` (per query), dan `results/rag_threshold_topk.png`. Angka tidak ditulis sebelum eksperimen dijalankan.

Untuk menjalankan tanpa memperbarui SQLite knowledge base yang ditrack Git:

```powershell
uv run python scripts/evaluate_rag.py --snapshot
```

Embedding time dan vector-search time dicatat terpisah; retrieval latency end-to-end yang dilaporkan menjumlahkan keduanya. Pengukuran tidak mencakup Gemini atau jaringan.

## MCP dan business data

`mcp_server.py` memuat tabel JSON yang tersedia ke SQLite in-memory dan membuka hanya empat operasi baca/hitung. Seluruh pencarian memakai parameter SQL; `PRAGMA query_only=ON` mencegah write. Nama produk dibatasi karakter dan kecocokannya exact; diskon dibatasi sampai 80%; tanggal ISO dibatasi rentang; timeout query dan client ditetapkan. Data status transaksi tidak tersedia pada skema sehingga tool status transaksi tidak diklaim.

## Agent, grounding dan keselamatan

`agent_core.py` meminta Gemini memilih satu aksi per iterasi (retrieval, MCP, klarifikasi, refusal, answer). Observation aktual kembali ke planner, iterasi dan jumlah tool dibatasi, call identik dicegah, dan error tool tersedia untuk self-correction. Trace mencatat ringkasan aksi publik, bukan chain-of-thought.

Jawaban memerlukan ID evidence yang terdaftar. Sitasi dirender dari metadata hasil Chroma, tidak dihasilkan model. Halaman tidak tersimpan pada metadata M3, maka chunk ID menjadi anchor yang tersedia; section opsional diperoleh dari teks chunk. MCP sources berasal dari tool/result. Draft tanpa evidence, ID tak dikenal, atau angka yang tidak ditopang ditolak. Dokumen dan tool results diperlakukan sebagai data tidak tepercaya; pola prompt injection eksplisit pada input diblokir.

## Testing dan hasil aktual

Jalankan:

```powershell
uv run python scripts/evaluate_agent.py
uv run pytest -q
```

Agent evaluator menggunakan planner scripted hanya sebagai test double untuk menguji cabang yang dapat direproduksi; ia tidak memalsukan hasil tool: retrieval membaca Chroma aktual dan tool dipanggil melewati proses MCP aktual. Tidak ada panggilan Gemini dalam test harness.

**Hasil historis sebelum revisi:** benchmark menghasilkan 700 baris konfigurasi/query (25 query × 7 threshold × 4 Top-K). Evaluasi agent menyelesaikan 11/11 skenario dengan PASS, task-completion 100%, tool-call success 9/11 (81.8%), citation accuracy 2/2 (100%), OOD rejection 1/1 (100%), dan self-correction 1/1 (100%). Dua pemanggilan tool yang gagal adalah kasus invalid input dan fault-injection yang memang diharapkan; skenario koreksi pulih dengan tool alternatif. Rata-rata latency suite agent lokal 1,176 ms dan cold-start maksimum 12.43 detik; angka ini tidak mencakup Gemini. `python -m pytest -q` menghasilkan 48 passed. Streamlit merespons HTTP 200 pada smoke test. **Jangan gunakan angka historis ini sebagai hasil revisi**; metrik pascarevisi tersedia di `T04_REVISION_REPORT.md` beserta suite live Gemini dan hasil regresinya.

Evaluator agent memakai planner scripted hanya sebagai test double untuk menguji cabang yang dapat direproduksi; ia tidak memalsukan hasil tool: retrieval membaca Chroma aktual dan tool dipanggil melewati proses MCP aktual. Tidak ada panggilan Gemini dalam test harness.

## Batasan dan konfigurasi manual

- `GEMINI_API_KEY` harus disediakan pemilik akun. Ketersediaan model dan request live diverifikasi pada revisi, tetapi sebagian skenario berakhir error transport/timeout; jumlah PASS/FAIL/BLOCKED dan batas evaluasi ada di `T04_REVISION_REPORT.md`.
- Ground truth sumber dokumen dibuat manual untuk benchmark awal; chunk-level relevance dan adjudikasi multi-rater diperlukan sebelum klaim kualitas akademik yang lebih kuat.
- Metadata Chroma tidak berisi halaman. Untuk sitasi halaman diperlukan ingestion ulang yang mempertahankan pemetaan halaman, tetapi database M3 saat ini tidak diubah.
- Deteksi OOD berbasis cosine threshold rentan false acceptance bila topik tak terkait kebetulan dekat dalam embedding space; periksa per-query false acceptance dan false rejection pada CSV, jangan mengandalkan skor agregat saja.
- Tool MCP lokal stdio tidak memiliki autentikasi multi-user. Jangan expose server ke jaringan tanpa desain identity, authorization dan isolasi tenant.
- UI adalah Streamlit baru yang additive karena snapshot repository tidak memiliki frontend aplikasi sebelumnya; fitur UCS dan dashboard baseline tetap tidak diubah.

## Pemetaan rubrik

Checklist per komponen dan status verifikasinya ada pada `docs/rubric_compliance.md`. Implementasi kode tidak dengan sendirinya berarti skor 100; hasil aktual dan batasan manual harus ikut dinilai.
