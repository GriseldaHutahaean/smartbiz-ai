# Checklist kepatuhan rubrik Milestone 4

Status di bawah mencerminkan implementasi dan hasil test lokal/live; lihat `T04_REVISION_REPORT.md` dan artefak `results/revision_after/` untuk angka aktual. Gemini live telah dicoba dengan kredensial environment dan model yang tersedia; sejumlah skenario masih terblokir oleh kegagalan API.

## MCP Server — bobot rubrik 40%

- [x] FastMCP terhubung via MCP stdio dari agent, bukan pemanggilan fungsi Python secara langsung.
- [x] Tool domain usaha menggunakan dataset produk, ledger persediaan, dan penjualan yang ada.
- [x] Argumen divalidasi (tipe/schema serta validasi domain), string disanitasi, dan query memakai parameter SQL.
- [x] Data SQLite bersifat in-memory/query-only; tidak mengubah file dataset.
- [x] Structured responses, batas panjang/rentang tanggal, timeout query dan timeout client.
- [x] Pemanggilan tool dibatasi, tool tak dikenal diblokir, kesalahan disajikan eksplisit.
- [ ] Validasi pada layanan/deployment multi-user nyata belum dilakukan; server lokal stdio belum menambahkan autentikasi pengguna.

## ReAct Agent Loop — bobot rubrik 30%

- [x] Router Gemini terstruktur memilih RAG, MCP tool, keduanya, klarifikasi, penolakan, atau jawaban.
- [x] Multi-step execution, observation tool, self-correction setelah error, retry/tool-call bounded, dan maximum iteration.
- [x] Pemanggilan duplikat diblokir agar tidak loop.
- [x] Batas maximum iteration diuji terpisah dari pencegahan duplikasi.
- [x] UI dan CLI menyajikan decision summary, tool call, observation, status, retry dan latency tanpa private chain-of-thought.
- [x] Evaluasi test menjalankan planner deterministik hanya sebagai test double, tetapi MCP/RAG tetap layanan dan data aktual.
- [x] Gemini live decision diuji pada skenario historis; hanya kasus dengan status PASS yang dihitung berhasil.
- [ ] Sebagian skenario Gemini live terblokir oleh error/timeout API sehingga kualitas end-to-end belum terverifikasi untuk seluruh rangkaian.

## Grounded Generation & Hallucination Mitigation — bobot rubrik 30%

- [x] Sitasi RAG disusun server-side dari source/chunk metadata retrieval; section hanya jika ada pada teks chunk.
- [x] Sumber MCP disusun dari nama tool dan source data aktual.
- [x] Tidak menjawab tanpa evidence; menolak ID sitasi tak dikenal dan angka yang tidak didukung.
- [x] Klarifikasi dan penolakan OOD tersedia; prompt injection langsung ditolak dan isi dokumen/tool diperlakukan sebagai data.
- [x] Ambiguitas eksplisit diuji sebelum retrieval karena 3/5 kueri ambigu memiliki cosine >= 0.45 pada benchmark aktual.
- [x] Pengujian lokal mencakup RAG/MCP/combo, OOD, ambiguitas, input invalid, kegagalan tool, self-correction, sitasi invalid, dan duplikasi.
- [ ] Kebijakan validasi angka bersifat konservatif dan bukan pemeriksa entailment semantik penuh; evaluasi human review masih diperlukan.

## M3 RAG evaluation

- [x] 25 ground-truth query: 5 kategori direct, synonym, ambiguous, multi-step, OOD.
- [x] Threshold dan Top-K disapu; cosine, P@K, R@K, Hit Rate@K, MRR, latensi, false accept/reject, dan OOD rejection dicatat.
- [x] CSV, JSON, grafik, data query dan penjelasan metrik dihasilkan oleh skrip.
- [ ] Ground truth adalah label sumber dokumen, bukan anotasi relevansi chunk-level oleh beberapa annotator.
- [ ] Metrik latency adalah waktu embedding lokal dan query Chroma; belum mencakup Gemini atau jaringan.
