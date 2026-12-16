# SmartBiz AI: arsitektur dan workflow agent

## Arsitektur

```mermaid
flowchart LR
    U[Pengguna] --> UI[Streamlit chat UI / CLI]
    UI --> CORE[agent_core.py]
    CORE --> GEM[Gemini model from SMARTBIZ_GEMINI_MODEL<br/>GEMINI_API_KEY]
    CORE --> RAG[rag_pipeline.py]
    RAG --> EMB[paraphrase-multilingual-MiniLM-L12-v2]
    RAG --> CH[(ChromaDB M3<br/>1.049 chunks)]
    CORE -->|MCP stdio protocol| MCP[mcp_server.py / FastMCP]
    MCP --> DB[(SQLite in-memory read-only<br/>loaded from SmartBiz JSON)]
    DB --> P[data/smartbiz_json/products.json]
    DB --> I[data/smartbiz_json/inventory_history.json]
    DB --> S[data/smartbiz_json/sales.json]
    CORE --> TRACE[Evidence + audit trace]
    TRACE --> UI
```

SQLite dibangun dari salinan data JSON saat proses server dimulai; file sumber tidak ditulis. Query tool memakai parameter SQL, allowlist tool, validasi input, query-only mode, progress timeout, dan batas jumlah pemanggilan/iterasi di agent.

## Alur ReAct tanpa private chain-of-thought

```mermaid
sequenceDiagram
    actor User
    participant UI as Streamlit / CLI
    participant Agent as agent_core.py
    participant LLM as Configured Gemini model
    participant RAG as Chroma RAG
    participant MCP as MCP stdio server
    User->>UI: Pertanyaan bisnis
    UI->>Agent: query + MCP connection
    Agent->>LLM: pilih satu aksi; tools dan evidence dianggap data tak tepercaya
    LLM-->>Agent: aksi terstruktur + decision summary publik
    alt retrieval diperlukan
        Agent->>RAG: embedding + query Top-K
        RAG-->>Agent: cosine score, chunk, metadata aktual
    else tool bisnis diperlukan
        Agent->>MCP: tools/call melalui MCP
        MCP-->>Agent: structured result dari data SmartBiz
    else ambigu / OOD / tidak aman
        Agent-->>UI: klarifikasi / penolakan aman
    end
    Agent->>LLM: observation + aksi berikutnya (maksimum terbatas)
    LLM-->>Agent: aksi berikutnya atau keputusan menjawab
    Agent->>LLM: draft berbasis evidence yang dikumpulkan
    LLM-->>Agent: jawaban + ID evidence yang dipakai
    Agent->>Agent: validasi ID, klaim angka, batas eksekusi
    Agent-->>UI: jawaban, sitasi server-side, sumber MCP, audit trace
```

## Kontrak evidence

- Sitasi RAG dibuat oleh aplikasi dari hasil query Chroma: source file, chunk ID, dan section hanya jika terdeteksi pada teks chunk. Metadata sekarang tidak memiliki nomor halaman.
- Sumber MCP dibuat dari tool yang benar-benar dipanggil serta field source dari respons tool.
- Draft yang memilih ID evidence yang tidak dikenal, tanpa evidence, atau dengan klaim numerik yang tidak didukung evidence RAG/MCP akan ditolak. Nilai pada pertanyaan pengguna bukan evidence; kategori angka (harga, stok, persentase) harus cocok dengan field sumber MCP.
- Dokumen dan hasil tool ditandai sebagai data tidak tepercaya pada instruksi model. Instruksi prompt injection langsung yang terdeteksi ditolak.
- Trace menyimpan decision summary publik, aksi, observasi, status, latensi dan retry; private chain-of-thought tidak diminta atau ditampilkan.

## Tool MCP yang tersedia

| Tool | Data sumber | Aksi |
|---|---|---|
| `get_product_stock` | `products.json`, `inventory_history.json` | Baca saldo ledger dan ambang stok |
| `get_product_price` | `products.json` | Baca harga, HPP, dan biaya produksi |
| `calculate_product_discount` | `products.json` | Hitung diskon maksimal 80%; tidak mengubah harga sumber |
| `summarize_sales` | `sales.json` | Ringkas jumlah transaksi, unit, dan omzet aktual; rentang opsional |

Model tidak diberi tool status transaksi karena dataset yang ada tidak mempunyai kolom status transaksi.
