# Laporan Revisi T04 — SmartBiz AI

Tanggal evaluasi: 17 Desember 2026. Branch kerja: `milestone-4-revision`. Laporan ini memakai artefak benchmark dan pengujian aktual; tidak ada nilai atau hasil sintetis.

## Ringkasan

Nilai awal yang dilaporkan adalah **74/100**. Revisi memperbaiki penolakan OOD berbasis domain/evidence: advanced benchmark berubah dari 16/30 OOD ditolak dengan similarity threshold lama menjadi 30/30 ditolak oleh domain policy. Trade-off masih besar: policy menerima 19/21 query positif advanced dan hanya 8/10 pada evaluasi independen baru. Karena business false rejection melampaui batas tugas, bagian OOD belum selesai.

| Indikator | Baseline | Hasil terbaru | Target | Status |
|---|---:|---:|---:|---|
| Advanced pure-OOD rejection (30 query) | 53,3% (16/30) dengan threshold saja | **100% (30/30)** dengan domain policy | 90–100% | PASS pada set ini |
| Advanced false acceptance | 14/30 | **0/30** | Maks. 3/30 | PASS pada set ini |
| Advanced in-domain acceptance | Belum memenuhi target | **90,5% (19/21)** | Min. 95% | FAIL |
| Advanced business false rejection | Belum memenuhi target | **9,5% (2/21)** | Maks. 5% | FAIL |
| Independent post-calibration in-domain acceptance | — | **80% (8/10)** | Min. 95% | FAIL |
| Independent OOD rejection / false acceptance | — | **100% (10/10) / 0/10** | Min. 90% / maks. 3/30 | OOD lulus; ukuran set terbatas |
| Precision@1 | 40% | **100%**, Recall@1 86,7% | Min. 90% | PASS pada benchmark RAG 25 query |

## Feedback dosen, akar masalah, dan perbaikan

| Feedback / masalah | Akar masalah yang teramati | Perbaikan | Bukti dan status |
|---|---|---|---|
| OOD yang mirip topik bisnis diterima oleh similarity saja | Similarity tinggi bukan bukti bahwa query meminta fungsi SmartBiz; baseline menerima 14/30 pure OOD. | `domain_policy.py` memeriksa intent domain dan kecukupan evidence setelah similarity gate. Policy dipanggil agent dan evaluator. | Test policy 5/5; advanced policy menolak 30/30 OOD. False rejection positif masih tinggi. |
| Sinonim bisnis menyebabkan penolakan | Lexicon awal belum mengenali ungkapan umum biaya pembuatan, bahan produksi, menerima/menyimpan. | Menambah sinonim generik pada kelompok costing dan storage; tidak menambah rule berdasarkan ID atau kalimat query. | Holdout awal menunjukkan 3/5 positif diterima; setelah perubahan 5/5. Holdout ini kemudian dipakai untuk kalibrasi sehingga tidak menjadi bukti independen. |
| Duplicate RAG mencegah agent memakai ulang sumber saat Gemini mengulang retrieval | Query retrieval identik diblokir dengan benar, tetapi draft akhir sebelumnya dapat hanya memilih MCP evidence dan melewatkan citation RAG yang sudah ada. | Saat RAG diwajibkan, agent menggunakan kembali ranked RAG evidence yang telah lolos policy bila drafter tidak memilihnya; jika evidence tidak ada, safe refusal tetap berlaku. | Regression lokal nyata MCP+Chroma lulus; live Gemini menghasilkan harga dan citation, tetapi tidak menjawab prosedur secara memadai (lihat evaluasi live). |
| Gemini retry dan timeout melebihi batas yang diminta | SDK Google GenAI default memiliki beberapa retry lebih banyak dari batas task. | Timeout wrapper disamakan menjadi 30 detik dan SDK dibatasi 2 attempts total (maksimal 1 retry). | Live run selesai; beberapa request masih timeout/blocked. |
| Hasil holdout lama sudah ikut mengarahkan revisi | Holdout 13 query dijalankan sebelum dan sesudah perubahan sinonim, dan false rejection-nya dipakai untuk menentukan perubahan. | Dibuat set independen baru 20 query dan dievaluasi satu kali tanpa tuning dari hasilnya. | Hasil independen dilaporkan di bawah; set tersebut belum boleh dipakai untuk iterasi policy berikutnya. |

### OOD advanced dan holdout

Hasil berikut memakai `policy_accepts` yang sama dengan gate evidence/domain agent, pada threshold similarity 0,50. Benchmark advanced tetap **56 query**: 21 positif (termasuk 6 mixed-domain), 30 pure OOD, dan 5 ambiguous. Ambiguous dikeluarkan dari confusion-matrix utama.

| Set | Positif diterima | OOD ditolak | False acceptance | False rejection | Catatan |
|---|---:|---:|---:|---:|---|
| Advanced 56 query, sesudah revisi policy | 19/21 = 90,5% | 30/30 = 100% | 0/30 | 2/21 = 9,5% | Target in-domain dan business FR belum tercapai. |
| Holdout asli 13 query, run pertama | 3/5 = 60% | 8/8 = 100% | 0/8 | 2/5 = 40% | Dipakai untuk menemukan kekurangan sinonim; **bukan holdout independen final**. |
| Holdout asli 13 query, sesudah perubahan | 5/5 = 100% | 8/8 = 100% | 0/8 | 0/5 | Angka setelah tuning; tidak boleh dipakai mengklaim generalisasi. |
| Set independen baru 20 query | 8/10 = 80% | 10/10 = 100% | 0/10 | 2/10 = 20% | Post-calibration; tanpa tuning pada hasil. In-domain masih gagal. |

Hasil threshold-only advanced tidak berubah: pada 0,50, OOD rejection 53,3%, false acceptance 14/30, dan positif diterima 20/21. Angka tersebut dipisahkan dari hasil domain policy agar tidak mencampur mekanisme prediksi.

Bukti: [advanced benchmark, termasuk holdout dan detail per query](../results/t04_completion_cycle2/ood_advanced_evaluation.json), [CSV advanced](../results/t04_completion_cycle2/ood_advanced_evaluation.csv), [dataset holdout](../data/ood_policy_holdout.json), [dataset independen](../data/ood_policy_independent_eval.json), [hasil independen JSON](../results/t04_completion_cycle2/independent_policy/domain_policy_evaluation.json), [CSV independen](../results/t04_completion_cycle2/independent_policy/domain_policy_evaluation.csv).

### Precision@1

Baseline benchmark RAG 25 query mencatat Precision@1 **40%**. Sweep aktual terbaru pada threshold 0,50 dan K=1 menghasilkan Precision@1 **100%**, Recall@1 **86,7%**, Hit@1 100%, dan MRR 1,0. Ini hasil set evaluasi RAG tersebut, bukan holdout OOD.

Bukti: [RAG evaluation JSON](../results/t04_completion_cycle2/rag/rag_evaluation.json), [CSV](../results/t04_completion_cycle2/rag/rag_evaluation.csv), [plot threshold/Top-K](../results/t04_completion_cycle2/rag/rag_threshold_topk.png).

## Grounded generation dan RAG + MCP

Harga produk P001/Kopi Susu Gula Aren yang didapat dari MCP/SQLite pada live run adalah **Rp15.000**, bersumber dari `data/smartbiz_json/products.json`. Retrieval RAG menghasilkan citation PDF SIAPIK dengan chunk ID aktual. Perubahan agent dapat menambahkan citation RAG yang sudah lolos validasi ketika drafter memilih hanya evidence MCP; tidak membuat citation baru dan tidak menurunkan numeric grounding validator.

**Penting:** artefak runner live terakhir menandai `react-rag-mcp-combination` PASS karena status complete, harga, dan citation tersedia. Peninjauan isi jawaban menunjukkan Gemini menyatakan bahwa bukti “tidak cukup” untuk menjelaskan prosedur penjualan secara spesifik. Karena kebutuhan prosedur belum dipenuhi, hasil substantif skenario tersebut **FAIL**. Kriteria runner diperketat sesudah run agar penolakan/prosedur tidak lengkap tidak dihitung lulus; suite live tidak dijalankan ulang setelah perubahan kriteria untuk menghindari pengulangan API. Citation yang terpilih juga berasal dari chunk SIAPIK yang bersifat umum; retrieval dengan query lebih spesifik “langkah mencatat transaksi penjualan SIAPIK input transaksi kas” menemukan chunk petunjuk input transaksi yang lebih relevan, tetapi agent live belum terbukti menggunakannya.

Local regression baru menggunakan MCP dan ChromaDB nyata, memverifikasi harga dari tool, citation PDF aktual, bukti pencatatan, dan duplicate retrieval guard. Kasus lulus; safe refusal tetap aktif bila bukti/citation tidak tersedia. Grounded output lengkap untuk skenario live tetap belum terverifikasi.

Bukti: [live ReAct JSON](../results/t04_completion_cycle2/live_cycle2/m4_react_test_results.json), [live grounding JSON](../results/t04_completion_cycle2/live_cycle2/m4_grounding_test_results.json), [transcript](../results/t04_completion_cycle2/live_cycle2/m4_live_transcripts.txt), dan regression [test_agent_pipeline.py](../tests/test_agent_pipeline.py).

## Gemini live testing

Model aktual: `gemini-3.5-flash-lite`. Model ini adalah default konfigurasi yang digunakan selama run. Gemini 2.5 Flash sebelumnya dilaporkan menghasilkan error 404; pemakaian model alternatif tetap perlu dikonfirmasi kepada dosen agar sesuai ketentuan tugas.

Run live terakhir: suite ReAct **5/5 PASS menurut runner**, tetapi satu hasil RAG+MCP diklasifikasi FAIL setelah review substansi di atas. Suite grounding **10 PASS, 1 FAIL, 3 BLOCKED**; 3 BLOCKED mengalami timeout/gangguan request. Dengan koreksi review atas skenario gabungan, agregat substantif adalah **14 PASS, 2 FAIL, 3 BLOCKED** dari 19 case. Enam case yang sebelumnya blocked tidak semuanya menjadi pass: sebagian pulih, satu direct control gagal, dan beberapa tetap timeout/blocked. Tidak ada klaim bahwa semua 13 skenario historis berhasil.

Konfigurasi live membatasi timeout request 30 detik dan SDK menjadi maksimal 2 attempts total. Artefak: [ReAct results](../results/t04_completion_cycle2/live_cycle2/m4_react_test_results.json), [grounding results](../results/t04_completion_cycle2/live_cycle2/m4_grounding_test_results.json), [transcript](../results/t04_completion_cycle2/live_cycle2/m4_live_transcripts.txt). Run live pertama setelah batas retry/timeout namun sebelum perbaikan citation tersimpan di [live/](../results/t04_completion_cycle2/live/).

## Regression dan interoperability

| Pengujian | Hasil aktual | Catatan |
|---|---:|---|
| Domain policy, numeric grounding, reranking/citation, duplicate guard, OOD dan MCP focused group | **42 passed** | Sebelum perubahan citation fallback final. |
| Fokus final setelah perubahan terakhir: domain policy, Chroma+MCP regression, MCP interoperability, OOD dan numeric/reranking terkait | **28 passed, 14 deselected** | Timeout 240 detik; termasuk test combination aktual. |
| Local integration | **11/11 PASS** | MCP stdio dan Chroma lokal; scripted planner test-only. Citation accuracy 2/2, OOD rejection 1/1, self-correction 1/1. JSON dan CSV aktual tersedia. |
| MCP interoperability | **45/45 PASS** | Meliputi enam tools bisnis dan kontrak/error cases. |
| Full pytest | **82 passed dalam 91,70 detik** | Dijalankan tepat satu kali. Snapshot full suite mendahului perubahan citation fallback dan final strict-live assertion; full suite tidak diulang sesuai batas task. Targeted test sesudah perubahan terakhir lulus. |

Hasil: [local integration JSON](../results/t04_completion_cycle2/agent_evaluation.json), [CSV](../results/t04_completion_cycle2/agent_evaluation.csv), [full pytest JUnit XML](../results/t04_completion_cycle2/full_pytest.xml), [MCP interoperability JSON](../results/mcp_interoperability_tests.json).

## Backend contract untuk integrasi T05

Belum ada REST service atau UI baru. Gradio dapat memanggil `AgentCore` langsung di server backend; buat/kelola satu lifecycle MCP per sesi atau request sesuai model deployment:

```python
from agent_core import AgentCore, MCPConnection

async def ask_smartbiz(query: str) -> dict:
    agent = AgentCore()
    async with MCPConnection() as mcp:
        return await agent.run(query, mcp)
```

Input adalah string query (maksimum 2.000 karakter). Return berupa object JSON dengan kontrak utama:

```json
{
  "status": "complete | refused | clarification | error | stopped",
  "answer": "jawaban akhir atau pesan aman",
  "citations": [{"source_file": "dokumen.pdf", "chunk_id": "...", "section": null, "snippet": "..."}],
  "sources": [{"tool": "get_product_price", "source": "data/smartbiz_json/products.json"}],
  "trace": [{"iteration": 1, "decision_summary": "...", "action": "call_tool | retrieve | answer", "status": "ok", "observation": {}}],
  "metrics": {"iterations": 2, "tool_calls": 1, "tool_failures": 0, "retry_count": 0, "latency_ms": 100.0}
}
```

`trace` menyediakan ringkasan keputusan ReAct, MCP calls/observations, status, dan error publik; `citations` memuat dokumen RAG aktual, sedangkan `sources` mencatat MCP tools. Untuk UI, tampilkan status bukan `complete` sebagai penolakan/clarification/error, bukan jawaban sukses. Error internal Gemini dibungkus pesan aman; trace membatasi panjang detail error.

Model dan storage dikonfigurasi melalui environment, termasuk `GEMINI_API_KEY`, `SMARTBIZ_GEMINI_MODEL`, path/collection Chroma, `RAG_TOP_K`, dan `RAG_SIMILARITY_THRESHOLD`. Jangan mengirim key ke Gradio/browser. Contoh variabel ada di [`.env.example`](../.env.example); local integration dapat dijalankan dengan `uv run python -m scripts.evaluate_agent --output-dir results/local-integration`.

## Pemetaan rubrik T04 (estimasi)

| Komponen | Bobot | Estimasi | Bukti dan alasan |
|---|---:|---:|---|
| Arsitektur ReAct Agent Loop | 30% | **23/30** | Bounded loop, duplicate guard, reuse evidence, retries aman; local self-correction lulus, tetapi live RAG+MCP belum menjawab subpertanyaan prosedur dengan baik dan grounding live sebagian blocked. |
| Interoperabilitas MCP Tool Calling | 40% | **37/40** | 45/45 interoperabilitas, keenam business tools, 11 skenario integration dan MCP live multi-step berjalan; dikurangi karena live API tidak sepenuhnya stabil. |
| Grounded Generation dan mitigasi halusinasi | 30% | **17/30** | Citation dan numeric validators ada dan unit tests lulus, P@1 baik; namun in-domain acceptance independen 80%, bisnis false rejection 20%, satu live grounding FAIL, tiga BLOCKED, dan combined query belum terpenuhi. |
| **Total estimasi** | **100%** | **77/100** | Estimasi sekitar +3 dari baseline 74; rentang wajar 72–82, bukan nilai resmi dosen. |

## Keterbatasan dan keputusan kesiapan

- Target advanced positive acceptance 95% dan business false rejection maksimal 5% **belum tercapai**. Evaluasi independen baru memperlihatkan 80% acceptance/20% false rejection.
- Holdout 13 query tercemar kalibrasi. Hasil 5/5 positif tidak boleh digunakan sebagai bukti final; gunakan set independen berikutnya setelah pembekuan policy.
- Live combined run mengutip PDF aktual tetapi menjawab bahwa detail prosedur belum cukup; perlu perbaikan query expansion/retrieval quality dan live verification berikutnya.
- Gemini live memiliki 3 blocked dan 1 grounding failure pada run terakhir. Konfirmasi dosen diperlukan untuk model alternatif setelah laporan error 404 model 2.5 Flash.
- Full suite 82 passed berlaku untuk snapshot sebelum patch citation fallback; full suite tidak dijalankan ulang. Fokus akhir 28 passed setelah patch.
- Perubahan `chroma.sqlite3` tampak sebagai artefak database biner dan belum di-review secara semantik. Jangan masukkan ke commit berikutnya tanpa pemeriksaan/justifikasi. Database tidak dihapus atau dipulihkan.

**Kesimpulan: CONDITIONALLY READY untuk mulai integrasi fondasi backend T05.** Interface `AgentCore.run()` dan format output dapat dipakai Gradio, tetapi kualitas domain acceptance serta jawaban prosedural gabungan perlu ditandai sebagai known issue dan tidak boleh dipresentasikan sebagai feedback revisi yang sepenuhnya selesai.

