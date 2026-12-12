
"""Pengujian langsung Gemini API, MCP, dan ReAct SmartBiz AI."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from pathlib import Path

# Menentukan direktori utama proyek SmartBiz AI.
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Memastikan modul proyek dapat ditemukan Python.
sys.path.insert(0, str(PROJECT_ROOT))

# Memuat konfigurasi dari file .env.
from dotenv import load_dotenv

load_dotenv(PROJECT_ROOT / ".env")

# Mengimpor komponen agent yang sudah dibuat.
from agent_core import (
    AgentConfigurationError,
    AgentCore,
    GeminiModel,
    connected_mcp,
)

# Menampilkan hasil dalam format JSON yang mudah dibaca.
def show_json(data):
    print(json.dumps(data, indent=2, ensure_ascii=False))


# ==========================================
# TEST 1: LIVE GEMINI API
# ==========================================

async def test_gemini():
    print("\n===== LIVE GEMINI API TEST =====")

    # Memeriksa keberadaan API Key.
    if not os.getenv("GEMINI_API_KEY"):
        raise AgentConfigurationError(
            "GEMINI_API_KEY belum ditemukan pada file .env."
        )

    # Menggunakan adapter Gemini yang sama dengan agent_core.py.
    model = GeminiModel()

    # Mengirim permintaan langsung ke Gemini.
    response = await model._json_response(
        'Kembalikan JSON dengan format '
        '{"status":"success","message":"Gemini API aktif"}.'
    )

    # Menampilkan hasil pengujian.
    print("\n[BERHASIL] Gemini API memberikan respons.")
    show_json(response)


# ==========================================
# TEST 2: LIVE MCP SERVER
# ==========================================

async def test_mcp(tool_name=None, arguments=None):
    print("\n===== LIVE MCP TEST =====")

    # Membuka koneksi ke FastMCP Server.
    async with connected_mcp() as mcp:

        # Meminta daftar tool yang tersedia.
        tools = await mcp.list_tools()

        print("\n[BERHASIL] MCP Client terhubung.")
        print(f"Jumlah tool tersedia: {len(tools)}")

        # Menampilkan nama dan skema setiap tool.
        for tool in tools:
            print("\nNama tool:", tool["name"])
            print("Deskripsi:", tool["description"])
            print("Input schema:")
            show_json(tool["input_schema"])

        # Menjalankan tool jika nama dan argumennya diberikan.
        if tool_name:
            if not isinstance(arguments, dict):
                raise ValueError("Argumen tool harus berupa JSON object.")

            available_names = {tool["name"] for tool in tools}

            # Memastikan tool terdaftar pada server.
            if tool_name not in available_names:
                raise ValueError(
                    f"Tool '{tool_name}' tidak ditemukan."
                )

            # Memanggil tool melalui protokol MCP.
            result = await mcp.call_tool(
                tool_name,
                arguments
            )

            print("\n[HASIL EKSEKUSI MCP]")
            show_json(result)


# ==========================================
# TEST 3: LIVE REACT AGENT
# ==========================================

async def test_react(query):
    print("\n===== LIVE REACT AGENT TEST =====")
    print("Pertanyaan:", query)

    # Membuat instance agent utama.
    core = AgentCore()

    # Membuka koneksi MCP untuk agent.
    async with connected_mcp() as mcp:

        # Menjalankan keseluruhan proses ReAct.
        result = await core.run(query, mcp)

        # Menampilkan jawaban akhir.
        print("\n===== FINAL ANSWER =====")
        print(result["answer"])

        # Menampilkan status eksekusi.
        print("\n===== EXECUTION STATUS =====")
        print("Status:", result["status"])

        # Menampilkan trace Thought-Action-Observation.
        print("\n===== REACT EXECUTION TRACE =====")
        show_json(result["trace"])

        # Menampilkan sitasi dokumen.
        print("\n===== RAG CITATIONS =====")
        show_json(result["citations"])

        # Menampilkan sumber data MCP.
        print("\n===== MCP SOURCES =====")
        show_json(result["sources"])

        # Menampilkan metrik eksekusi.
        print("\n===== EXECUTION METRICS =====")
        show_json(result["metrics"])


# ==========================================
# MAIN PROGRAM
# ==========================================

async def main():
    parser = argparse.ArgumentParser(
        description="Live testing SmartBiz AI."
    )

    # Memilih jenis pengujian.
    parser.add_argument(
        "mode",
        choices=["gemini", "mcp", "react"],
        help="Jenis pengujian yang akan dijalankan."
    )

    # Parameter untuk pengujian MCP.
    parser.add_argument(
        "--tool",
        type=str,
        help="Nama tool MCP yang akan dipanggil."
    )

    parser.add_argument(
        "--args",
        type=str,
        default="{}",
        help="Argumen tool dalam format JSON."
    )

    # Parameter untuk pengujian ReAct.
    parser.add_argument(
        "--query",
        type=str,
        default="Jelaskan prosedur pencatatan transaksi keuangan UMK berdasarkan pedoman yang tersedia.",
        help="Pertanyaan untuk ReAct Agent."
    )

    args = parser.parse_args()

    # Menjalankan pengujian sesuai pilihan.
    if args.mode == "gemini":
        await test_gemini()

    elif args.mode == "mcp":
        arguments = json.loads(args.args)
        await test_mcp(args.tool, arguments)

    elif args.mode == "react":
        await test_react(args.query)


if __name__ == "__main__":
    try:
        asyncio.run(main())

    except (RuntimeError, ValueError, AgentConfigurationError) as error:
        print("\n[TEST FAILED]")
        print(str(error))

    except KeyboardInterrupt:
        print("\nPengujian dihentikan pengguna.")
