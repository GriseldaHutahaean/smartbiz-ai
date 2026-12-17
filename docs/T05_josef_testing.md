# T05 – Bukti Pengujian Urutan 01 (Josef)

Branch: `milestone-5`, commit dasar T04 `e2b71f6`. Lingkungan: Windows, `uv`, Gradio 5.50.0, model `gemini-3.5-flash-lite`.

## A. Pengujian otomatis

| Pengujian | Hasil aktual |
|---|---|
| `uv run pytest tests/test_gradio_app.py` | 6 passed |
| `uv run python -m pytest -q` (seluruh suite: 82 tes T04 + 6 tes Gradio) | 88 passed dalam 77,48 detik |

Log lengkap: `results/m5_josef_pytest.txt`.

Cakupan 6 tes Gradio: `build_demo` membuat `gr.Blocks`; input kosong; kesalahan konfigurasi (API key); timeout dan exception; integrasi `AgentCore` dengan server MCP asli (planner berskrip, hanya jalur MCP, tidak memanggil RAG); reset sesi.

## B. Pengujian manual di browser (`python app.py`, http://127.0.0.1:7860)

| No | Skenario | Input | Hasil aktual | Lulus/Gagal | Bukti |
|---|---|---|---|---|---|
| 1 | Input kosong | (kosong, klik Kirim) | Tidak crash; status `invalid_input`, latensi 0 ms, tool calls 0 | Lulus | Screenshot |
| 2 | MCP-only | `Berapa stok Kopi Susu Gula Aren saat ini?` | Status `complete`; jawaban "stok ... adalah 14"; latensi 3194 ms; 1 tool call (`get_product_stock`); trace tampil | Lulus | Screenshot |
| 3a | RAG-only (pertanyaan awal) | `Bagaimana prosedur pencatatan transaksi keuangan usaha kecil?` | Status `error`, latensi 15866 ms; diulang: `error`, 20523 ms. Pada uji langsung ke `AgentCore`: sekali `error`, sekali `refused` (validasi bukti). Panggilan sederhana ke Gemini pada saat yang sama berhasil. Aplikasi tidak crash. | Gagal (known issue T04: Gemini timeout / validasi bukti) | Screenshot |
| 3b | RAG-only (pertanyaan lain) | prosedur pengadaan BUMDes | Status `complete`; sitasi `SOP-11_Pengadaan-Barang-dan-atau-Jasa-BUMDes.pdf` beserta kutipan dan trace | Lulus | (lampirkan screenshot) |
| 4 | RAG + MCP | `Berapa harga Kopi Susu Gula Aren dan bagaimana prosedur pencatatan transaksi penjualannya berdasarkan pedoman SIAPIK?` | Status `complete`; harga Rp15.000 (`get_product_price`); sitasi `E-Book_Pedoman_SIAPIK.pdf`; jawaban prosedur belum lengkap | Lulus sebagian (known issue T04) | (lampirkan screenshot) |
| 5 | Di luar domain | `Siapa pemenang Piala Dunia 2022?` | Status `refused` (`[REFUSED]`) | Lulus | (lampirkan screenshot) |
| 6 | Gangguan API / error | (lihat 3a) | `[ERROR] Agent tidak dapat menyelesaikan permintaan...`; trace berisi "Permintaan ke Gemini gagal atau melewati batas waktu."; aplikasi tetap berjalan | Lulus (error tertangani) | Screenshot |

## C. Keterbatasan yang diketahui

- Kualitas jawaban live mengikuti known issue di `docs/T04_REVISION_REPORT.md` (false rejection bisnis, jawaban prosedur pada skenario RAG+MCP, sebagian uji Gemini FAIL/BLOCKED).
- Setiap pertanyaan membuat `AgentCore` dan koneksi MCP baru, sehingga ada waktu mulai berulang (pertanyaan stok sekitar 3 detik).
- `uv.lock` menurunkan beberapa paket akibat batasan Gradio 5 (`pydantic` 2.14.4 menjadi 2.12.3, `pandas` 3.1.2 menjadi 2.3.3, `starlette` 1.10.0 menjadi 0.52.1, `pillow` 12.3.0 menjadi 11.3.0). Anggota tim perlu menjalankan `uv sync` setelah pull; seluruh suite 88 tes tetap lulus.
- Riwayat percakapan belum diteruskan ke backend (multi-turn: Griselda). Streaming, sitasi interaktif, accordion ReAct final, dan status MCP final: Margareth.
