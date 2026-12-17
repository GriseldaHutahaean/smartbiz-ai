# SmartBiz AI — kontribusi Griselda, Milestone 5

## Pembaruan startup — 18 Desember 2026

Status terbaru: **RUNNING**, `http://127.0.0.1:7860`, HTTP 200 terverifikasi di browser.
Server dibiarkan aktif melalui task `SmartBiz Gradio`. Batas tiga siklus debugging dipenuhi.

- Memperbaiki typo import `McpErromdr` menjadi `McpError`.
- Mengubah nilai awal State menjadi `None`; callback load membuat workspace unik.
  Ini menghindari callable diteruskan sebagai state sebelum initializer Gradio selesai.
- Mencegah import ganda `app` saat entry point berjalan sebagai `__main__`, yang
  sebelumnya membangun ulang Blocks dalam callback dan menyebabkan Button kehilangan `_id`.
- Syntax 9 file dan import Gradio/FastMCP/Gemini/ChromaDB/SQLite lulus.
- Regresi UI/konteks: 14 PASS; setelah perbaikan akhir, entry point + sesi: 6 PASS
  (angka suite overlap, tidak dijumlahkan sebagai jumlah tes unik).
- Browser: welcome tampil, prompt suggestion mengisi composer, New Chat dan Clear
  berhasil, panel sources/status/ReAct tersedia, dan tidak ada indikator Error.
- Tidak menjalankan ulang live Gemini/RAG atau audit responsive lengkap pada tahap
  startup ini. Batasan backend di laporan historis berikut tetap berlaku.

Tes baru: [test_startup.py](../tests/test_startup.py), ditambah tes callback load
dua SessionState di [test_session_manager.py](../tests/test_session_manager.py).
Branch tetap `milestone-5`; pekerjaan T05 tidak dihapus atau diganti framework.

## Catatan verifikasi tahap sebelumnya

Tanggal: 18 Desember 2026. Branch: `milestone-5`. Tidak ada commit, push, reset,
atau branch baru. Scope: UI/UX 30% + kontribusi internal konteks/sesi 5%.

## Ringkasan

Implementasi **Minimalist Enterprise Workspace** menggunakan Gradio Blocks dan
Chatbot existing, bukan penggantian framework. Latar off-white, aksen emerald,
border tipis, tipografi Inter/Manrope dengan fallback lokal, dan ambient gradient
terbatas pada welcome screen. Referensi screenshot tidak tersedia dalam lampiran
yang dapat dibaca; desain mengikuti spesifikasi tekstual, bukan klaim kesesuaian
visual terhadap screenshot.

**Status acceptance: belum seluruhnya terpenuhi.** Kode UI dan konteks telah
diimplementasikan dan pemeriksaan terfokus lulus. Visual browser, live multi-turn,
dan integrasi RAG belum terbukti lulus pada environment ini.

## File implementasi

| File | Perubahan |
| --- | --- |
| [app.py](../app.py) | Layout Gradio, welcome/conversation view, sidebar, suggestions, accordion transparansi, callback wiring, sanitasi exception, penerusan history |
| [assets/styles.css](../assets/styles.css) | Design system, mobile breakpoint, focus, touch targets, reduced motion, tabel overflow |
| [session_manager.py](../session_manager.py) | UUID sesi/percakapan, history terpisah, new/clear/switch/search, bounded storage |
| [workspace_ui.py](../workspace_ui.py) | Adapter callback stateful, pemulihan panel, streaming dan recovery |
| [conversation_context.py](../conversation_context.py) | Validasi role dan pembatasan konteks |
| [agent_core.py](../agent_core.py) | Parameter history opsional pada run/stream_run; konteks referensi terpisah dari evidence |
| [tests/test_session_manager.py](../tests/test_session_manager.py) | Isolation, switching, bounds, tiga turn callback, kegagalan stream |
| [tests/test_conversation_context.py](../tests/test_conversation_context.py) | Batas konteks, forwarding tiga turn, fakta lama bukan evidence |
| [tests/test_gradio_app.py](../tests/test_gradio_app.py) | Ekspektasi error diperketat agar detail exception tidak bocor |
| [scripts/check_multiturn_live.py](../scripts/check_multiturn_live.py) | Pemeriksaan live eksplisit; bukan bagian pytest otomatis |

VS Code task lokal `SmartBiz Gradio` juga dibuat. Dependensi dipasang ke `.venv`,
bukan Python global. Versi terverifikasi: Python 3.11.16, Gradio 5.50.0.

## Fitur dan interaksi

- Welcome heading dan supporting text sesuai spesifikasi; chat kosong disembunyikan.
- Sidebar accordion, New Chat, Clear Conversation, pencarian judul, dropdown history aktif.
- Suggestions stok, penjualan, dan diskon mengisi composer; pengguna tetap memilih Send.
- Composer multiline; kontrol dinonaktifkan saat eksekusi dan diaktifkan setelah selesai.
- Streaming progress existing dipertahankan; jawaban baru ditampilkan sesudah validasi.
- Sources, citation inspection, status MCP, ringkasan keputusan publik ReAct, dan audit JSON.
- Exception mentah dan field credential telemetry tidak ditampilkan di UI.
- Refusal/error tetap berlabel, tidak disamarkan sebagai jawaban sukses.
- Tidak ada tombol Stop dekoratif: cancellation belum disediakan/terverifikasi.
- Tidak ada upload, microphone, model selector, statistik atau status palsu.

## Konteks dan sesi

`AgentCore.run(query, mcp)` tetap valid. `conversation_history` adalah keyword
opsional, diteruskan pula oleh jalur streaming. Window dibatasi **8 pesan / 6.000
karakter total / 1.500 karakter per pesan**. Hanya role user dan assistant diterima.
Planner menerima konteks sebagai data tidak tepercaya untuk referensi produk,
periode, dan tujuan; history tidak dimasukkan ke observations atau evidence.
Harga/stok harus diperoleh ulang dari MCP dan prosedur dari RAG. Penyusun jawaban
dan validator numeric/citation tetap menggunakan evidence giliran berjalan.

State dibuat dengan callable `gr.State`, berisi UUID sesi dan percakapan. Maksimal
20 percakapan dan 40 pesan per percakapan; percakapan tertua dibuang saat batas
tercapai. Tidak ada global mutable conversation history, localStorage, atau database
history. Ini **memori sesi browser/server**, bukan persistence setelah refresh,
restart, atau lintas perangkat. New Chat memulai konteks kosong; Clear mengosongkan
percakapan aktif; switching memulihkan pesan dan panel hasil terakhir.

Mutasi UI diserialkan dengan satu concurrency group untuk mencegah pergantian
percakapan saat stream berjalan. Konsekuensinya, permintaan pengguna berbeda juga
dapat antre; optimasi throughput bukan bagian klaim saat ini.

## Bukti pengujian

| Pemeriksaan | Hasil | Bukti / batas |
| --- | --- | --- |
| Sesi, konteks, Gradio, MCP nyata, domain policy | PASS: 19 | [JUnit final](../results/m5_griselda_final.xml), 23,032 detik, 0 failure/error |
| Numeric grounding | PASS: 16 | [JUnit numeric](../results/m5_griselda_numeric.xml), 4,860 detik, 0 failure/error |
| Pemeriksaan awal callback/UI | PASS: 9 | [JUnit focused](../results/m5_griselda_focused.xml); overlap dengan final, jangan dijumlahkan |
| Pemeriksaan awal backend/MCP | PASS: 10 | [JUnit integration](../results/m5_griselda_integration.xml); overlap dengan final |
| Isolasi dua objek sesi | PASS | UUID berbeda; sesi B tidak dapat memilih conversation ID milik A; clear tidak memutasi snapshot lama |
| Tiga turn callback/backend | PASS scripted | History berukuran 0, 2, 4 diteruskan; observations awal tetap kosong. Ini membuktikan plumbing, bukan kecerdasan live Gemini |
| Fakta assistant lama | PASS | Angka 999999 dari history tidak dapat menghasilkan jawaban complete tanpa evidence |
| MCP-only, trace, status, streaming | PASS | Scripted model + MCP stdio nyata, termasuk stok dan penolakan draft tak grounded |
| Empty input, exception, timeout, stream failure | PASS | Pengujian lokal terfokus; detail exception tidak bocor |
| OOD/domain evidence rules | PASS | Lima tes domain policy existing; bukan pengulangan seluruh evaluasi OOD T04 |
| RAG-only nyata | BLOCKED / command timeout | Timeout 60 detik saat import sentence_transformers/transformers pada worker retrieval |
| RAG+MCP nyata | NOT RUN hingga selesai | Proses pengujian dihentikan pytest-timeout pada tes RAG pertama |
| Gabungan injection/citation regression | BLOCKED / command timeout | Tes klarifikasi sempat lewat; bagian RAG timeout 45 detik. Tidak ada klaim suite ini lulus |
| Live Gemini | BLOCKED | Satu turn harga menghasilkan status error, 0 citations, 0 tools; turn 2–3 tidak dilanjutkan. Penyebab API spesifik belum terdiagnosis |
| Browser desktop/tablet/mobile, screenshots | BLOCKED | Browser tidak mendapat server; peluncuran terminal terakhir ditolak pada prompt izin |
| Dua sesi browser nyata | NOT RUN | Tidak disamakan dengan tes unit isolation |
| Full pytest | NOT RUN | Sengaja hanya subset sesuai batas pengerjaan |
| Editor diagnostics / git diff --check | PASS | Tidak ditemukan error pada file Python yang diperiksa / whitespace patch |

Ada kegagalan awal startup akibat parameter Chatbot `buttons` yang tidak didukung
Gradio 5.50.0. Sudah diperbaiki menjadi `show_copy_button`; build Blocks lulus
dalam suite final. Status **FAIL historis, resolved**, bukan failure aktif pada
35 tes yang lulus. Dua command timeout tidak menghasilkan JUnit lengkap, sehingga
tidak disajikan sebagai laporan XML sukses. Metadata Chroma yang berubah akibat
inisialisasi tes dipulihkan dari HEAD; data bisnis tidak sengaja diubah.

## Responsive dan accessibility

Implementasi statis: layout fleksibel, breakpoint 760px, sidebar/transparansi
collapsible, focus outline, tombol minimum 44px, safe font fallback, label kontrol,
status tekstual, reduced-motion, pembatasan overflow tabel. Belum ada pengukuran
browser pada 1440/1024/768/390px, audit keyboard/screen reader, atau sertifikasi
WCAG AA. **Tidak ada screenshot final dan tidak ada klaim visual testing selesai.**

## Rubrik T05 dan estimasi

| Komponen resmi | Bukti kontribusi | Estimasi sementara |
| --- | --- | --- |
| Human-AI & UX 30% | Layout, controls, disclosure, state; visual browser belum diuji | 60/100, konservatif |
| Fitur cerdas & transparansi 40% | Kontribusi internal 5% berupa context/session; panel lama dipertahankan | Bagian session mendekati 80 secara scripted; bukan nilai seluruh komponen 40% |
| Stabilitas end-to-end 30% | MCP dan guard terfokus PASS; RAG/live/browser belum selesai | 60/100, sementara |

**Tidak layak memberi nilai 100.** Deskriptor 80 juga belum terbukti menyeluruh;
60 adalah estimasi keseluruhan konservatif, bukan penilaian resmi. Deskriptor
40/20/0 tidak menggambarkan komponen yang sudah berfungsi dan diuji, tetapi
penguji tetap menentukan nilai berdasarkan demonstrasi akhir. Jangan mengekstrapolasi
estimasi ini menjadi nilai pekerjaan Josef/Margareth atau skor final tim.

## Known issues dan tindak lanjut

1. Live Gemini belum lulus; semantic product-reference resolution masih perlu
   dibuktikan dengan tiga turn nyata. Tidak ada klaim false rejection telah selesai.
2. Cold initialization dependency embedding timeout; RAG+MCP belum terverifikasi ulang.
3. Visual/mobile/keyboard dan browser session isolation perlu diuji saat server dapat dibuka.
4. Conversation history hanya session memory; tidak ada persistence atau Stop generation.
5. Gradio 5 menghasilkan deprecation warnings untuk API yang berubah di Gradio 6;
   constraint proyek tetap `<6` dan framework tidak di-upgrade.
6. Ruang sidebar masih menyisakan kolom saat accordion ditutup di desktop; pada
   mobile berubah menjadi section di atas percakapan, bukan drawer overlay.

## Menjalankan dan mereproduksi

Dari root proyek, gunakan environment proyek dan GEMINI_API_KEY yang valid:

```powershell
.\.venv\Scripts\Activate.ps1
python app.py
```

Buka `http://127.0.0.1:7860`. Alternatif: task VS Code `SmartBiz Gradio`.
Tidak ada credential yang disalin ke laporan atau state konfigurasi.

Untuk tes terfokus, pasang pytest-timeout di environment yang sama bila belum ada:

```powershell
python -m pip install pytest-timeout
python -m pytest tests/test_session_manager.py tests/test_conversation_context.py tests/test_gradio_app.py tests/test_domain_policy.py -k "not real_chroma and not real_backends" --timeout=45 -q
python -m pytest tests/test_agent_pipeline.py -k numeric --timeout=30 -q
python scripts/check_multiturn_live.py
```

Perintah terakhir memakai API nyata, berhenti jika turn gagal, dan tidak dijalankan
otomatis oleh pytest. Jangan menganggap output scripted sebagai live success.

Rekomendasi commit message:

`feat(ui): add minimalist Gradio workspace and isolated bounded conversation context`

Tidak membuat PDF atau video. Laporan Markdown dan JUnit ini dapat digunakan
Margareth dengan mempertahankan label PASS/BLOCKED/NOT RUN di atas.
