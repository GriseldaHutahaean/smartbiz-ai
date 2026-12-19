# T05 – Bukti Pengujian Urutan 02 (Margareth)

Branch: `milestone-5`. Lingkungan: Windows, `.venv`, Gradio 5.50.0.

## Cakupan fitur

- Streaming progress ReAct dan jawaban tervalidasi melalui generator.
- Sumber RAG interaktif dengan selector, chunk ID, snippet, dan verifikasi file lokal.
- Accordion ringkasan ReAct berisi keputusan, tool call, observation, dan data JSON audit.
- Status MCP berdasarkan event/trace aktual, termasuk koneksi, tool call, gagal, retry, dan sumber.
- Guard grounding: draft tanpa evidence tidak boleh muncul pada frame streaming.

## Pengujian otomatis

| Pengujian | Hasil aktual |
|---|---|
| `.venv\Scripts\python.exe -m pytest tests/test_gradio_app.py -q` | 9 passed dalam 119,83 detik |
| `.venv\Scripts\python.exe -m pytest tests/test_agent_pipeline.py::test_mcp_server_exposes_real_tools_and_rejects_invalid_arguments -q` | 1 passed dalam 10,04 detik |

Log lengkap 9 tes Gradio: `results/m5_margareth_pytest.txt`.

Tes Gradio mencakup:

- MCP-only dengan status aktual.
- RAG-only dengan sitasi interaktif dan verifikasi file.
- RAG+MCP dengan sumber dan trace gabungan.
- Penolakan draft yang tidak memiliki evidence.
- Formatter dan reset seluruh output transparansi.

## Batasan yang harus dilaporkan

- Full suite 91 tes menghasilkan 76 passed dan 15 failed pada proses MCP stdio Windows (`PermissionError: [WinError 5] Access is denied`). Tes MCP terfokus dan seluruh 9 tes Gradio lulus bila dijalankan terpisah.
- Pengujian live Gemini belum dapat dinyatakan selesai karena `GEMINI_API_KEY` tidak tersedia pada lingkungan saat pemeriksaan.
- Video demo dan PDF final tetap menunggu hasil akhir Griselda serta tautan video, sesuai urutan T05.
