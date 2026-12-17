# SmartBiz AI by Kelompok 9

## Sistem Pendukung Keputusan Cerdas untuk Optimasi Keuangan dan Persediaan Usaha

[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![uv](https://img.shields.io/badge/managed%20with-uv-6C5CE7)](https://docs.astral.sh/uv/)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Status](https://img.shields.io/badge/status-in%20development-yellow)](#roadmap)

SmartBiz AI adalah sistem berbasis Artificial Intelligence yang membantu pemilik usaha menganalisis kondisi keuangan, memperoleh rekomendasi harga jual produk, serta memantau dan memprediksi kebutuhan persediaan. Sistem ini dirancang sebagai proyek AI mahasiswa selama satu semester dan masih dikembangkan secara bertahap.

## Daftar Isi

- [Deskripsi Project](#deskripsi-project)
- [Tujuan Project](#tujuan-project)
- [Problem Statement](#problem-statement)
- [AI Approach / Intelligent System](#ai-approach--intelligent-system)
- [PEAS](#peas)
- [Fitur Utama](#fitur-utama)
- [System Workflow](#system-workflow)
- [System Architecture](#system-architecture)
- [Roadmap](#roadmap)
- [Struktur Project](#struktur-project)
- [Instalasi](#instalasi)
- [How to Run](#how-to-run)
- [Contoh Use Case](#contoh-use-case)
- [Future Development](#future-development)
- [Team](#team)
- [License](#license)

## Deskripsi Project

Pemilik usaha sering memiliki banyak data produk, bahan baku, biaya produksi, penjualan, pemasukan, pengeluaran, stok, dan transaksi, tetapi tidak selalu mudah mengubah data tersebut menjadi keputusan yang tepat. Kondisi ini dapat menyulitkan pemilik usaha ketika mengevaluasi laba, menentukan harga jual, atau memutuskan kapan harus melakukan restock.

SmartBiz AI mengolah data keuangan dan persediaan untuk menampilkan kondisi usaha secara lebih terstruktur. Sistem memberikan analisis seperti omzet, pemasukan dan pengeluaran, laba/rugi, margin keuntungan, performa produk, serta insight kondisi keuangan. Selain itu, sistem menyediakan rekomendasi harga jual, prediksi kebutuhan persediaan berdasarkan pola penjualan historis jika data tersedia, dan peringatan ketika stok berada dalam kondisi kritis.

Project ini bukan sistem akuntansi murni dan bukan hanya dashboard CRUD. Unsur kecerdasannya terletak pada analisis data, prediksi permintaan persediaan, serta rekomendasi keputusan yang mendukung pemilik usaha

## Tujuan Project

- Membantu pemilik usaha memahami kondisi keuangan berdasarkan data transaksi.
- Memberikan rekomendasi harga jual dengan mempertimbangkan biaya dan target margin.
- Memantau jumlah stok dan kondisi persediaan secara terstruktur.
- Memprediksi kebutuhan stok berdasarkan pola penjualan historis jika data tersedia.
- Memberikan peringatan dan rekomendasi restock ketika persediaan mendekati kondisi kritis.
- Mendukung pengambilan keputusan usaha berbasis data dan bukan hanya intuisi.

## Problem Statement

Permasalahan yang ingin dibantu oleh SmartBiz AI meliputi:

- Pemilik usaha kesulitan memahami kondisi keuangan dari banyak data transaksi.
- Penentuan harga jual dapat tidak konsisten karena belum mempertimbangkan seluruh biaya dan target margin.
- Risiko kehabisan stok dapat mengganggu penjualan.
- Kelebihan stok dapat meningkatkan biaya penyimpanan dan risiko bahan atau produk tidak terpakai.
- Keputusan restock sering dilakukan tanpa mempertimbangkan pola penjualan dan sisa stok secara memadai.

## AI Approach / Intelligent System

SmartBiz AI memisahkan perhitungan berbasis aturan dari analisis dan prediksi yang memerlukan model AI. Metode AI spesifik dapat ditentukan setelah data dipahami dan dievaluasi; README ini tidak menganggap metode tertentu sebagai fitur final.

### Financial Analysis

Data pemasukan, pengeluaran, biaya produksi, harga jual, dan transaksi diolah untuk menghitung omzet, laba/rugi, margin keuntungan, dan performa produk. Perhitungan metrik dasar ini menggunakan formula dan rule-based logic. Insight kondisi keuangan dapat dikembangkan dengan analisis berbasis data.

### Price Recommendation

Sistem menghitung dasar rekomendasi dari biaya bahan baku, biaya produksi, HPP, dan target margin. Data penjualan historis dapat digunakan sebagai konteks tambahan. Hasilnya adalah **rekomendasi harga jual**, bukan penetapan harga secara mutlak oleh AI. Perhitungan awal dapat menggunakan rule-based logic, sedangkan model AI atau analisis historis dapat ditambahkan dan dievaluasi sesuai ketersediaan data.

### Inventory Monitoring

Sistem mencatat jumlah stok saat ini, batas minimum stok, dan histori perubahan stok. Status stok, termasuk kondisi rendah atau kritis, ditentukan menggunakan rule-based logic berdasarkan batas yang ditetapkan.

### Inventory Demand Prediction

Jika data penjualan historis tersedia, model AI atau metode prediksi yang sesuai dapat mempelajari pola permintaan untuk memperkirakan kebutuhan persediaan. Sebagai ilustrasi, stok 20 unit dengan rata-rata penjualan 5 unit per hari dapat menghasilkan perkiraan stok habis sekitar 4 hari lagi. Hasil prediksi bergantung pada kualitas, jumlah, dan pola data yang tersedia.

### Restock Recommendation

Sistem dapat memicu peringatan ketika stok berada di bawah batas minimum atau diperkirakan habis dalam waktu dekat. Rekomendasi restock dapat menggabungkan rule-based logic dengan hasil prediksi permintaan. Rekomendasi ini menjadi dukungan keputusan dan tetap perlu ditinjau oleh pemilik usaha.

## PEAS

| Komponen | Spesifikasi SmartBiz AI |
| --- | --- |
| **Performance Measure** | Ketepatan perhitungan metrik keuangan, relevansi rekomendasi harga dan restock, kualitas prediksi permintaan, ketepatan peringatan stok, waktu respons, dan kemudahan penggunaan. |
| **Environment** | Data operasional usaha, produk, bahan baku, biaya produksi, transaksi, penjualan, pemasukan, pengeluaran, dan persediaan. |
| **Actuators** | Menampilkan analisis keuangan, memberikan rekomendasi harga jual, menampilkan status stok, menghasilkan prediksi kebutuhan, serta mengirimkan peringatan dan rekomendasi restock. |
| **Sensors** | Input data produk dan bahan baku, biaya, harga jual, jumlah penjualan, transaksi, pemasukan, pengeluaran, stok saat ini, batas minimum stok, dan histori perubahan stok. |

## Fitur Utama

- **Financial Dashboard:** ringkasan omzet, pemasukan, pengeluaran, laba/rugi, margin, dan insight keuangan.
- **Product & Raw Material Data:** pengelolaan data produk, bahan baku, biaya produksi, dan harga jual.
- **Profit/Loss Analysis:** analisis laba/rugi dan performa produk berdasarkan data yang dimasukkan.
- **Price Recommendation:** rekomendasi harga jual berdasarkan HPP, biaya, target margin, dan bila tersedia data penjualan historis.
- **Inventory Monitoring:** pemantauan stok saat ini, batas minimum, dan histori perubahan stok.
- **Stock Alert:** peringatan ketika stok rendah atau berada dalam kondisi kritis.
- **Demand/Stock Prediction:** prediksi kebutuhan persediaan berdasarkan pola penjualan historis jika data mencukupi.
- **Restock Recommendation:** rekomendasi tindakan restock dengan mempertimbangkan kondisi stok dan hasil prediksi.

## System Workflow

```mermaid
flowchart TD
    A[Input Data Usaha] --> B[Data Processing]
    B --> C[AI Analysis]
    C --> D[Prediction & Recommendation]
    D --> E[Dashboard / Alert]
    E --> F[User Decision]
```

## System Architecture

Arsitektur sistem dirancang menggunakan komponen umum agar implementasinya dapat disesuaikan dengan hasil pengembangan dan evaluasi project.

```mermaid
flowchart LR
    U[User Interface] --> B[Backend]
    B --> DB[(Database)]
    B --> A[AI / Prediction Module]
    DB --> A
    A --> B
    B --> U
```

- **User Interface:** tempat pemilik usaha memasukkan data dan melihat analisis, prediksi, rekomendasi, serta alert.
- **Backend:** menangani validasi input, proses bisnis, perhitungan metrik, dan komunikasi antarkomponen.
- **Database:** menyimpan data produk, bahan baku, transaksi, keuangan, persediaan, dan histori.
- **AI/Prediction Module:** menjalankan analisis data, metode prediksi yang sesuai, dan logika rekomendasi yang membutuhkan hasil analisis.

## Roadmap

| Milestone | Fokus | Output |
| --- | --- | --- |
| **M1** | Problem Definition & Project Planning | Rumusan masalah, tujuan, ruang lingkup, PEAS, dan rancangan awal sistem. |
| **M2** | Data Collection & Data Understanding | Sumber atau skema data, pemahaman atribut, definisi metrik, dan analisis awal kualitas data. |
| **M3** | Data Processing & AI Model Development | Pra-pemrosesan data, baseline rule-based, eksplorasi model AI atau metode prediksi, serta evaluasi awal. |
| **M4** | System Integration & Dashboard | Integrasi modul analisis, prediksi, rekomendasi, penyimpanan data, dan dashboard atau antarmuka. |
| **M5** | Testing, Evaluation & Final Presentation | Pengujian sistem, evaluasi hasil, analisis keterbatasan, dokumentasi, dan presentasi final. |

## Struktur Project

Struktur berikut menggambarkan struktur Python/AI project. Baseline UCS yang sudah tersedia berada pada folder `scripts/`; folder implementasi AI lainnya dapat ditambahkan sesuai kebutuhan milestone.

```text
smartbiz-ai/
├── README.md
├── LICENSE
├── pyproject.toml
├── uv.lock
├── src/
│   └── smartbiz_ai/
│       ├── __init__.py
│       ├── analysis/
│       ├── recommendation/
│       ├── inventory/
│       └── prediction/
├── data/
│   ├── raw/
│   └── processed/
├── notebooks/
├── tests/
├── docs/
└── scripts/
    └── ucs_production.py
```

## Instalasi

### Prasyarat

- Python **3.11 atau lebih baru**.
- [Astral `uv`](https://docs.astral.sh/uv/getting-started/installation/) tersedia pada `PATH`.
- Git untuk mengambil dan mengelola repository.

### Menyiapkan environment

Jalankan perintah berikut dari root repository:

```bash
uv venv
uv sync
```

Aktivasi environment secara opsional:

```bash
# Windows PowerShell
.venv\Scripts\Activate.ps1

# Linux/macOS
source .venv/bin/activate
```

Dependency project didefinisikan pada `pyproject.toml` dan dikunci pada `uv.lock`.

## How to Run

Baseline UCS untuk keputusan produksi tersedia pada `scripts/ucs_production.py`. Modul ini hanya menangani alur persediaan berikut:

```text
Data penjualan
→ kebutuhan/permintaan produk
→ kondisi stok
→ graph keputusan produksi
→ UCS dengan f(n) = g(n)
→ rekomendasi produksi berbiaya minimum
```

Jalankan contoh baseline dari root repository:

```bash
uv run python scripts/ucs_production.py
```

Contoh tersebut menggunakan produk Brownies, stok awal 5 unit, kebutuhan 20 unit, dan pilihan batch produksi 5, 10, atau 15 unit. State/node adalah kondisi stok, action/edge adalah keputusan produksi, dan cost adalah biaya produksi nyata. UCS mencari total biaya minimum sampai stok memenuhi kebutuhan.

### Menjalankan UCS dengan Dataset

Dataset tersedia pada `data/smartbiz_json/` sebagai 13 file JSON per tabel. File gabungan `smartbiz_all.json` tidak disalin agar data tidak tersimpan dua kali. Jalankan rekomendasi untuk semua produk atau pilih satu produk:

```bash
uv run --no-project python scripts/ucs_dataset.py
uv run --no-project python scripts/ucs_dataset.py --product-id P001
```

Runner menghitung stok saat ini sebagai jumlah `quantity_change` pada `inventory_history`, memakai `initial_stock` produk sebagai target, lalu mencari kombinasi batch berbiaya minimum dari `production_options`. Tabel `sales.json` tetap disertakan sebagai data historis, tetapi belum digunakan untuk meramal permintaan. Karena ledger stok dan penjualan berbeda untuk P005, P018, dan P027, rekomendasi saat ini mengikuti saldo ledger.

### Baseline Fitur SmartBiz

Fungsi baseline berbasis aturan tersedia pada `scripts/smartbiz_features.py` dan membaca tabel `products.json`, `sales.json`, `expenses.json`, `inventory_history.json`, serta `production_options.json`. Contoh pemanggilan dari root repository:

```python
import sys
from pathlib import Path

sys.path.insert(0, str(Path("scripts").resolve()))
from smartbiz_features import (
    analyze_finances,
    forecast_stock,
    get_inventory_status,
    get_low_stock_alerts,
    load_dataset,
    recommend_prices,
    recommend_restock,
)

data = load_dataset()
finances = analyze_finances(data)
prices = recommend_prices(data)
stocks = get_inventory_status(data)
forecasts = forecast_stock(data)
alerts = get_low_stock_alerts(data)
restocks = recommend_restock(data)
```

Analisis keuangan menghitung omzet, HPP ditambah biaya produksi, laba kotor, pengeluaran, laba bersih, dan margin bersih. Rekomendasi harga memakai target margin pada total biaya per unit. Forecasting adalah baseline rata-rata penjualan harian selama rentang tanggal pada dataset, bukan model machine learning. Alert muncul saat stok sama dengan atau di bawah `stock_threshold`; rekomendasi restock memakai UCS untuk mengejar `initial_stock` dengan total biaya batch minimum.

Tes perilaku baseline dapat dijalankan dengan:

```bash
python -m pytest -q scripts/test_baseline_search.py
```

Modul ini merupakan salah satu bagian SmartBiz AI untuk mendukung keputusan persediaan dan produksi. Modul ini bukan supplier selection, route optimization, maupun sistem logistik. Perhitungan HPP, keuntungan, dan margin tetap merupakan perhitungan bisnis terpisah dari algoritma UCS.

Untuk memeriksa bahwa environment Python project dapat digunakan, jalankan:

```bash
uv run python --version
```

## Milestone 3 RAG dan Milestone 4 Agent

Implementasi ini mempertahankan koleksi Chroma M3 `smartbiz_knowledge_base` (1.049 chunk), metrik cosine, serta embedding `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`. Source PDF tetap di `data/raw/`; data operasional MCP dibaca dari `data/smartbiz_json/`.

### Konfigurasi dan menjalankan agent

1. Salin `.env.example` menjadi `.env`, lalu isi `GEMINI_API_KEY` dari konfigurasi Google AI Studio Anda. Jangan commit `.env`.
2. Siapkan dependency: `uv sync`.
3. Jalankan antarmuka web Gradio: `python app.py` (setelah aktivasi `.venv`) atau `uv run python app.py`, lalu buka `http://127.0.0.1:7860`.
4. Atau jalankan CLI: `uv run python agent_core.py`. Agent memulai `mcp_server.py` sebagai proses MCP stdio; jangan menjalankan server dengan transport berbeda untuk alur ini.

Agent memakai model Gemini yang diatur melalui `SMARTBIZ_GEMINI_MODEL` (default `gemini-3.5-flash-lite`) untuk memilih retrieval, tool MCP, klarifikasi, penolakan, atau jawaban. Nama model dapat diubah pada `.env` sesuai akses akun. Uji API aktual di lingkungan revisi mengembalikan 404 untuk `gemini-2.5-flash` ("no longer available to new users") dan berhasil dengan model default; lihat `T04_REVISION_REPORT.md`. Tool MCP hanya membaca data SmartBiz aktual. Jika API key tidak tersedia, agent menampilkan error konfigurasi dan tidak mengganti jawaban dengan mock.

`RAG_SIMILARITY_THRESHOLD` dan `RAG_TOP_K` dapat dioverride melalui environment. Evaluasi lokal memilih nilai awal 0.50 dan Top-K 10 pada skor gabungan yang dijelaskan di laporan; 3/5 kueri ambigu tetap melewati threshold tersebut, sehingga guard klarifikasi juga diterapkan sebelum retrieval. Gunakan hasil `results/rag_evaluation.json` untuk melihat trade-off aktual. `RAGPipeline` menyertakan sitasi berdasarkan metadata hasil retrieval; koleksi saat ini tidak memuat nomor halaman, sehingga UI menampilkan sumber dan chunk ID serta section hanya jika ditemukan di chunk.

### Evaluasi dan pengujian

```powershell
uv run python scripts/evaluate_rag.py --snapshot
uv run python scripts/evaluate_agent.py
uv run pytest -q
uv run python scripts/generate_report_pdf.py
```

Evaluator RAG memakai 25 kueri ground-truth pada `data/rag_evaluation_queries.json`, kategori direct/synonym/ambiguous/multi-step/OOD, dan menyapu tujuh threshold serta empat nilai Top-K. `--snapshot` mengevaluasi salinan sementara Chroma agar file SQLite knowledge base yang dilacak Git tidak berubah. Hasil aktual ditulis ke:

- `results/rag_evaluation.csv` dan `.json`
- `results/rag_threshold_topk.png`
- `results/agent_evaluation.csv` dan `.json` (termasuk transkrip execution trace)
- `docs/GrupG09-Tugas04.pdf` (dibangun dari laporan teknis setelah benchmark)

Evaluator agent memakai planner deterministik **hanya sebagai test double**, tanpa panggilan Gemini; retrieval Chroma dan semua MCP sukses tetap melalui knowledge base dan proses MCP stdio aktual. Detail metode, konfigurasi, metrik, batasan, arsitektur, dan checklist rubrik tersedia di `docs/milestone4_technical_report.md`, `docs/agent_architecture.md`, dan `docs/rubric_compliance.md`.

### Uji persyaratan Milestone 4 dan transkrip Gemini

Setiap test pada `tests/test_milestone4_requirements.py` dipetakan ke deliverable atau komponen rubrik modul (ReAct 30%, MCP 40%, Grounded Generation 30%, transkrip uji). Server MCP yang diuji adalah server FastMCP asli lewat protokol stdio; hanya model bahasa dan RAG yang diganti test double agar tes tidak memakai kuota API.

```powershell
# 1. Uji persyaratan modul (server MCP asli, tanpa kuota Gemini)
uv run pytest tests/test_milestone4_requirements.py -v

# 2. Transkrip uji coba dengan Gemini 2.5 Flash ASLI (butuh GEMINI_API_KEY di .env)
uv run python scripts/run_transcript.py

# 3. Bangun ulang PDF laporan (otomatis melampirkan docs/transkrip_uji_coba.md bila ada)
uv run python scripts/generate_report_pdf.py
```

`scripts/run_transcript.py` menulis `docs/transkrip_uji_coba.md` (jejak Thought, Action, Observation per langkah) dan `results/transcript_gemini.json`. Skrip menolak berjalan tanpa `GEMINI_API_KEY` sehingga transkrip tidak pernah berasal dari model tiruan.

## Contoh Use Case

Misalnya sebuah usaha bakery memasukkan data berikut:

- bahan baku tepung, telur, gula, dan bahan lain;
- biaya produksi setiap produk;
- harga jual produk;
- jumlah penjualan dan transaksi;
- pemasukan dan pengeluaran;
- stok produk atau bahan baku serta batas minimum stok.

SmartBiz AI kemudian dapat:

1. menghitung omzet, laba/rugi, dan margin produk;
2. memberikan rekomendasi harga jual berdasarkan HPP, biaya produksi, dan target margin;
3. menampilkan stok saat ini dan histori perubahan stok;
4. memperkirakan waktu stok habis jika data penjualan historis mencukupi; dan
5. menampilkan alert serta rekomendasi restock ketika stok rendah atau diperkirakan segera habis.

## Future Development

Pengembangan berikut masih dapat dipertimbangkan setelah kebutuhan, data, dan hasil evaluasi project lebih jelas:

- membandingkan beberapa metode prediksi yang sesuai dengan karakteristik data;
- meningkatkan evaluasi akurasi prediksi dan relevansi rekomendasi;
- menambahkan analisis sensitivitas terhadap biaya dan target margin;
- memperbaiki visualisasi tren keuangan dan persediaan; dan
- mengembangkan integrasi antarmuka serta notifikasi sesuai kebutuhan pengguna.

Daftar tersebut merupakan kemungkinan pengembangan, bukan klaim bahwa fitur sudah tersedia atau menjadi fitur final.

## Team

| Nama | NIM | Role |
| --- | --- | --- |
| Margareth Bungaran Sitompul | 12S24006 | Role |
| Griselda Tabitha Nathania Hutahaean | 12S24026 | Role |
| Josef Christian Marpaung | 12S24036 | Role |

## License

Project ini menggunakan **MIT License**. Ketentuan lengkap tersedia pada file [LICENSE](LICENSE).

## Acknowledgment

Project ini disusun untuk memenuhi rangkaian proyek terpadu mata kuliah **10S3001 - Kecerdasan Buatan**, Program Sarjana Sistem Informasi, Institut Teknologi Del, Semester Gasal 2026/2027, dengan dosen pengampu **Samuel Indra Gunawan Situmeang**.
