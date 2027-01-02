
"""Pengujian langsung Gemini API, MCP, dan ReAct SmartBiz AI."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

# Menentukan direktori utama proyek SmartBiz AI.
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Memastikan modul proyek dapat ditemukan Python.
sys.path.insert(0, str(PROJECT_ROOT))

# Memuat konfigurasi dari file .env.
from dotenv import load_dotenv

load_dotenv(PROJECT_ROOT / ".env")

# Mengimpor komponen agent yang sudah dibuat.
import agent_core as agent_module
from agent_core import (
    AgentConfigurationError,
    AgentCore,
    GeminiModel,
    connected_mcp,
)
from rag_pipeline import RAGPipeline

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


def _expected_subset_error(expected: Any, actual: Any, path: str = "$") -> str | None:
    if isinstance(expected, dict):
        if not isinstance(actual, dict):
            return f"{path}: expected object, got {type(actual).__name__}"
        for key, expected_value in expected.items():
            if key not in actual:
                return f"{path}.{key}: field is missing"
            mismatch = _expected_subset_error(
                expected_value,
                actual[key],
                f"{path}.{key}",
            )
            if mismatch:
                return mismatch
        return None

    if expected != actual:
        return f"{path}: expected {expected!r}, got {actual!r}"
    return None


def _aggregate_sales(
    rows: list[dict[str, Any]],
    start: date | None = None,
    end: date | None = None,
) -> dict[str, int]:
    selected = [
        row
        for row in rows
        if (start is None or date.fromisoformat(row["date"]) >= start)
        and (end is None or date.fromisoformat(row["date"]) <= end)
    ]
    return {
        "sale_count": len(selected),
        "units_sold": sum(int(row["quantity_sold"]) for row in selected),
        "revenue_idr": sum(
            int(row["quantity_sold"]) * int(row["selling_price"])
            for row in selected
        ),
    }


async def run_mcp_interoperability_suite(
    report_path: Path | None = None,
) -> dict[str, Any]:
    """Run six-tool contract tests over MCP stdio and persist actual results."""

    products = json.loads(
        (PROJECT_ROOT / "data" / "smartbiz_json" / "products.json").read_text(
            encoding="utf-8"
        )
    )
    inventory = json.loads(
        (
            PROJECT_ROOT
            / "data"
            / "smartbiz_json"
            / "inventory_history.json"
        ).read_text(encoding="utf-8")
    )
    sales = json.loads(
        (PROJECT_ROOT / "data" / "smartbiz_json" / "sales.json").read_text(
            encoding="utf-8"
        )
    )

    product_by_id = {row["product_id"]: row for row in products}
    p001 = product_by_id["P001"]
    p001_inventory = sum(
        int(row["quantity_change"])
        for row in inventory
        if row["product_id"] == "P001"
    )
    first_sale = min(sales, key=lambda row: int(row["sale_id"]))
    sale_dates = [date.fromisoformat(row["date"]) for row in sales]
    range_start = min(sale_dates)
    range_end = range_start + timedelta(days=366)
    sales_366 = _aggregate_sales(sales, range_start, range_end)

    expected_required = {
        "get_product_stock": ["product"],
        "get_product_price": ["product"],
        "calculate_product_discount": ["discount_percent", "product"],
        "summarize_sales": [],
        "list_products": [],
        "get_sale_transaction": ["sale_id"],
    }
    expected_input_types = {
        "get_product_stock": {"product": "string"},
        "get_product_price": {"product": "string"},
        "calculate_product_discount": {
            "discount_percent": "number",
            "product": "string",
        },
        "summarize_sales": {
            "from_date": ["null", "string"],
            "to_date": ["null", "string"],
        },
        "list_products": {},
        "get_sale_transaction": {"sale_id": "integer"},
    }

    cases: list[dict[str, Any]] = [
        {
            "id": "mcp-tool-list-and-strict-schemas",
            "kind": "tool_list",
            "purpose": "Verify all six MCP tools and strict JSON input schemas.",
            "expected": {
                "tool_names": sorted(expected_required),
                "all_additional_properties_false": True,
                "required_fields": expected_required,
                "input_types": expected_input_types,
            },
        }
    ]

    def add_case(
        case_id: str,
        tool: str,
        arguments: dict[str, Any],
        expected: dict[str, Any],
    ) -> None:
        cases.append({
            "id": case_id,
            "tool": tool,
            "arguments": arguments,
            "purpose": case_id.replace("-", " "),
            "expected": expected,
        })

    add_case(
        "stock-valid-id",
        "get_product_stock",
        {"product": "P001"},
        {
            "status": "ok",
            "product_id": "P001",
            "current_stock": p001_inventory,
            "stock_threshold": int(p001["stock_threshold"]),
            "low_stock": p001_inventory <= int(p001["stock_threshold"]),
        },
    )
    add_case(
        "stock-valid-name",
        "get_product_stock",
        {"product": p001["product_name"]},
        {"status": "ok", "product_id": "P001", "current_stock": p001_inventory},
    )
    add_case(
        "stock-invalid-json-type",
        "get_product_stock",
        {"product": True},
        {"status": "error", "error": {"code": "invalid_argument"}},
    )
    add_case(
        "stock-sql-injection-character",
        "get_product_stock",
        {"product": "P001; DROP TABLE products;"},
        {"status": "error", "error": {"code": "invalid_argument"}},
    )
    add_case(
        "stock-empty-product",
        "get_product_stock",
        {"product": ""},
        {"status": "error", "error": {"code": "invalid_argument"}},
    )
    add_case(
        "stock-product-length-100-boundary",
        "get_product_stock",
        {"product": "A" * 100},
        {"status": "error", "error": {"code": "not_found"}},
    )
    add_case(
        "stock-product-length-101-invalid",
        "get_product_stock",
        {"product": "A" * 101},
        {"status": "error", "error": {"code": "invalid_argument"}},
    )
    add_case(
        "stock-product-not-found",
        "get_product_stock",
        {"product": "NOT-A-PRODUCT"},
        {"status": "error", "error": {"code": "not_found"}},
    )
    add_case(
        "stock-required-field",
        "get_product_stock",
        {},
        {"status": "error", "error": {"code": "invalid_argument"}},
    )
    add_case(
        "stock-extra-field",
        "get_product_stock",
        {"product": "P001", "unexpected": "value"},
        {"status": "error", "error": {"code": "invalid_argument"}},
    )

    add_case(
        "price-valid-product",
        "get_product_price",
        {"product": "P001"},
        {
            "status": "ok",
            "product_id": "P001",
            "selling_price_idr": int(p001["selling_price"]),
            "hpp_idr": int(p001["hpp"]),
            "production_cost_idr": int(p001["production_cost"]),
        },
    )
    add_case(
        "price-invalid-argument-type",
        "get_product_price",
        {"product": 1},
        {"status": "error", "error": {"code": "invalid_argument"}},
    )
    add_case(
        "price-product-not-found",
        "get_product_price",
        {"product": "NOT-A-PRODUCT"},
        {"status": "error", "error": {"code": "not_found"}},
    )
    add_case(
        "price-required-field",
        "get_product_price",
        {},
        {"status": "error", "error": {"code": "invalid_argument"}},
    )
    add_case(
        "price-extra-field",
        "get_product_price",
        {"product": "P001", "unexpected": "value"},
        {"status": "error", "error": {"code": "invalid_argument"}},
    )

    for discount in (0, 10, 80):
        discounted_price = round(
            int(p001["selling_price"]) * (1 - discount / 100)
        )
        add_case(
            f"discount-valid-{discount}-percent",
            "calculate_product_discount",
            {"product": "P001", "discount_percent": discount},
            {
                "status": "ok",
                "original_price_idr": int(p001["selling_price"]),
                "discount_percent": float(discount),
                "discounted_price_idr": discounted_price,
            },
        )
    for case_id, discount in (
        ("discount-negative-invalid", -0.01),
        ("discount-over-80-invalid", 80.01),
        ("discount-boolean-invalid", True),
        ("discount-string-invalid", "10"),
    ):
        add_case(
            case_id,
            "calculate_product_discount",
            {"product": "P001", "discount_percent": discount},
            {"status": "error", "error": {"code": "invalid_argument"}},
        )
    add_case(
        "discount-required-field",
        "calculate_product_discount",
        {"product": "P001"},
        {"status": "error", "error": {"code": "invalid_argument"}},
    )
    add_case(
        "discount-product-not-found",
        "calculate_product_discount",
        {"product": "NOT-A-PRODUCT", "discount_percent": 10},
        {"status": "error", "error": {"code": "not_found"}},
    )
    add_case(
        "discount-extra-field",
        "calculate_product_discount",
        {
            "product": "P001",
            "discount_percent": 10,
            "unexpected": "value",
        },
        {"status": "error", "error": {"code": "invalid_argument"}},
    )

    add_case(
        "sales-summary-all-dataset",
        "summarize_sales",
        {},
        {
            "status": "ok",
            "from_date": None,
            "to_date": None,
            **_aggregate_sales(sales),
        },
    )
    add_case(
        "sales-date-range-366-day-boundary",
        "summarize_sales",
        {
            "from_date": range_start.isoformat(),
            "to_date": range_end.isoformat(),
        },
        {
            "status": "ok",
            "from_date": range_start.isoformat(),
            "to_date": range_end.isoformat(),
            **sales_366,
        },
    )
    for case_id, arguments in (
        (
            "sales-week-date-format-invalid",
            {"from_date": "2026-W01-1"},
        ),
        (
            "sales-impossible-calendar-date-invalid",
            {"from_date": "2026-02-30"},
        ),
        (
            "sales-date-wrong-type",
            {"from_date": True},
        ),
        (
            "sales-over-366-day-range-invalid",
            {
                "from_date": range_start.isoformat(),
                "to_date": (range_start + timedelta(days=367)).isoformat(),
            },
        ),
        (
            "sales-reversed-date-range-invalid",
            {
                "from_date": "2026-06-30",
                "to_date": "2026-01-01",
            },
        ),
        (
            "sales-extra-field-invalid",
            {"unexpected": "value"},
        ),
    ):
        add_case(
            case_id,
            "summarize_sales",
            arguments,
            {"status": "error", "error": {"code": "invalid_argument"}},
        )

    expected_products = [
        {
            "product_id": row["product_id"],
            "product_name": row["product_name"],
        }
        for row in sorted(products, key=lambda item: item["product_id"])
    ]
    add_case(
        "products-list-all-dataset",
        "list_products",
        {},
        {
            "status": "ok",
            "count": len(products),
            "products": expected_products,
        },
    )
    add_case(
        "products-list-extra-field",
        "list_products",
        {"unexpected": "value"},
        {"status": "error", "error": {"code": "invalid_argument"}},
    )

    transaction_id = int(first_sale["sale_id"])
    transaction_product = product_by_id[first_sale["product_id"]]
    add_case(
        "transaction-valid-first-sale",
        "get_sale_transaction",
        {"sale_id": transaction_id},
        {
            "status": "ok",
            "recorded": True,
            "sale_id": transaction_id,
            "sale_date": first_sale["date"],
            "product_id": first_sale["product_id"],
            "product_name": transaction_product["product_name"],
            "quantity_sold": int(first_sale["quantity_sold"]),
            "selling_price_idr": int(first_sale["selling_price"]),
            "total_idr": (
                int(first_sale["quantity_sold"])
                * int(first_sale["selling_price"])
            ),
        },
    )
    for case_id, arguments, expected in (
        (
            "transaction-id-minimum-invalid",
            {"sale_id": 0},
            {"status": "error", "error": {"code": "invalid_argument"}},
        ),
        (
            "transaction-id-maximum-boundary-not-found",
            {"sale_id": 1_000_000_000},
            {"status": "error", "error": {"code": "not_found"}},
        ),
        (
            "transaction-id-over-maximum-invalid",
            {"sale_id": 1_000_000_001},
            {"status": "error", "error": {"code": "invalid_argument"}},
        ),
        (
            "transaction-id-boolean-invalid",
            {"sale_id": True},
            {"status": "error", "error": {"code": "invalid_argument"}},
        ),
        (
            "transaction-id-float-invalid",
            {"sale_id": 1.0},
            {"status": "error", "error": {"code": "invalid_argument"}},
        ),
        (
            "transaction-id-string-invalid",
            {"sale_id": "1"},
            {"status": "error", "error": {"code": "invalid_argument"}},
        ),
        (
            "transaction-required-field",
            {},
            {"status": "error", "error": {"code": "invalid_argument"}},
        ),
        (
            "transaction-extra-field",
            {"sale_id": transaction_id, "unexpected": "value"},
            {"status": "error", "error": {"code": "invalid_argument"}},
        ),
    ):
        add_case(
            case_id,
            "get_sale_transaction",
            arguments,
            expected,
        )

    records: list[dict[str, Any]] = []
    async with connected_mcp() as mcp:
        available_tools = await mcp.list_tools()
        tool_map = {tool["name"]: tool for tool in available_tools}
        for case in cases:
            case_started = time.perf_counter()
            if case.get("kind") == "tool_list":
                actual = {
                    "tool_names": sorted(tool_map),
                    "all_additional_properties_false": all(
                        tool["input_schema"].get("additionalProperties") is False
                        for tool in available_tools
                    ),
                    "required_fields": {
                        name: sorted(
                            tool["input_schema"].get("required", [])
                        )
                        for name, tool in tool_map.items()
                    },
                    "input_types": {
                        name: {
                            field: (
                                sorted(
                                    option["type"]
                                    for option in definition.get("anyOf", [])
                                    if "type" in option
                                )
                                if "anyOf" in definition
                                else definition.get("type")
                            )
                            for field, definition in (
                                tool["input_schema"].get("properties", {})
                            ).items()
                        }
                        for name, tool in tool_map.items()
                    },
                }
            else:
                try:
                    actual = await mcp.call_tool(
                        case["tool"],
                        case["arguments"],
                    )
                except Exception as error:
                    records.append({
                        "id": case["id"],
                        "tool": case["tool"],
                        "arguments": case["arguments"],
                        "expected": case["expected"],
                        "actual": {
                            "exception": type(error).__name__,
                            "message": str(error),
                        },
                        "input": case.get("arguments", {}),
                        "purpose": case["purpose"],
                        "latency_ms": round(
                            (time.perf_counter() - case_started) * 1000,
                            2,
                        ),
                        "status": "FAIL",
                        "error": f"{type(error).__name__}: {error}",
                    })
                    continue

            error = _expected_subset_error(case["expected"], actual)
            records.append({
                "id": case["id"],
                "tool": case.get("tool", "tools/list"),
                "arguments": case.get("arguments", {}),
                "input": case.get("arguments", {}),
                "purpose": case["purpose"],
                "expected": case["expected"],
                "actual": actual,
                "latency_ms": round(
                    (time.perf_counter() - case_started) * 1000,
                    2,
                ),
                "status": "FAIL" if error else "PASS",
                "error": error,
            })

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "transport": "MCP stdio ClientSession",
        "dataset": "data/smartbiz_json/*.json (read-only)",
        "summary": {
            "total": len(records),
            "passed": sum(record["status"] == "PASS" for record in records),
            "failed": sum(record["status"] == "FAIL" for record in records),
        },
        "cases": records,
    }
    destination = report_path or (
        PROJECT_ROOT / "results" / "mcp_interoperability_tests.json"
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return report


class FaultInjectionMCP:
    """Inject bounded transport failures while forwarding MCP protocol calls."""

    def __init__(
        self,
        client: Any,
        *,
        tool_name: str,
        failures: int,
        permanent: bool = False,
    ) -> None:
        self.client = client
        self.tool_name = tool_name
        self.failures = failures
        self.permanent = permanent
        self.injected_failures = 0
        self.tool_attempts = 0

    async def list_tools(self) -> list[dict[str, Any]]:
        return await self.client.list_tools()

    async def call_tool(
        self,
        name: str,
        arguments: dict[str, Any],
    ) -> dict[str, Any]:
        if name == self.tool_name:
            self.tool_attempts += 1
            if self.permanent or self.injected_failures < self.failures:
                self.injected_failures += 1
                raise RuntimeError("Injected test transport failure.")
        return await self.client.call_tool(name, arguments)


def _agent_case_record(
    *,
    test_id: str,
    purpose: str,
    query: str,
    expected: Any,
    result: dict[str, Any],
    status: str,
    analysis: str,
    injected_failures: int = 0,
    failure_attempts: int = 0,
) -> dict[str, Any]:
    trace = result.get("trace", [])
    tool_calls = [
        item for item in trace if item.get("action") == "call_tool"
    ]
    return {
        "test_id": test_id,
        "purpose": purpose,
        "input": query,
        "expected_output": expected,
        "actual_output": {
            "status": result.get("status"),
            "answer": result.get("answer"),
            "citations": result.get("citations", []),
            "sources": result.get("sources", []),
        },
        "retrieval_results": [
            item for item in trace if item.get("action") == "retrieve"
        ],
        "status": status,
        "analysis": analysis,
        "error": [
            item.get("error")
            for item in trace
            if item.get("error")
        ],
        "execution_trace": trace,
        "decision_summary": [
            item.get("decision_summary")
            for item in trace
            if item.get("decision_summary")
        ],
        "actions": [
            item.get("action") or item.get("status")
            for item in trace
        ],
        "observations": [
            item.get("observation")
            for item in trace
            if "observation" in item
        ],
        "tool_calls": tool_calls,
        "retry_count": result.get("metrics", {}).get("retry_count", 0),
        "injected_failures": injected_failures,
        "failure_tool_attempts": failure_attempts,
        "iteration_count": max(
            (item.get("iteration", 0) for item in trace),
            default=0,
        ),
        "latency_ms": result.get("metrics", {}).get("latency_ms"),
    }


def _is_gemini_unavailable(result: dict[str, Any]) -> bool:
    return result.get("status") == "error" and any(
        "Permintaan ke Gemini gagal" in str(item.get("error", ""))
        for item in result.get("trace", [])
    )


def _contains_number(answer: str, *forms: str) -> bool:
    normalized = answer.replace(",", ".")
    return any(form.replace(",", ".") in normalized for form in forms)


def _valid_citations(citations: list[dict[str, Any]]) -> bool:
    return bool(citations) and all(
        citation.get("source_file")
        and citation.get("chunk_id")
        and citation["chunk_id"].startswith(
            citation["source_file"] + "__chunk_"
        )
        for citation in citations
    )


async def run_m4_live_suite(
    report_directory: Path | None = None,
) -> dict[str, Any]:
    """Run requested live ReAct tests and the prior 13 grounding scenarios."""

    destination = report_directory or PROJECT_ROOT / "results"
    destination.mkdir(parents=True, exist_ok=True)
    requested_model = agent_module.MODEL_NAME
    configured_model = agent_module.MODEL_NAME
    react_cases: list[dict[str, Any]] = []
    grounding_cases: list[dict[str, Any]] = []
    rag = RAGPipeline()

    try:
        model = GeminiModel()
        products = json.loads(
            (PROJECT_ROOT / "data" / "smartbiz_json" / "products.json").read_text(
                encoding="utf-8"
            )
        )
        inventory = json.loads(
            (
                PROJECT_ROOT
                / "data"
                / "smartbiz_json"
                / "inventory_history.json"
            ).read_text(encoding="utf-8")
        )
        product = next(row for row in products if row["product_id"] == "P001")
        stock = sum(
            int(row["quantity_change"])
            for row in inventory
            if row["product_id"] == "P001"
        )
        price = int(product["selling_price"])
        discounted_price = round(price * 0.9)
        name = product["product_name"]

        async with connected_mcp() as mcp:
            test_queries = [
                (
                    "react-rag-mcp-combination",
                    (
                        f"Berapa harga {name} dan bagaimana prosedur "
                        "pencatatan transaksi penjualannya berdasarkan pedoman SIAPIK?"
                    ),
                ),
                (
                    "react-multi-step-price-stock-discount",
                    (
                        f"Periksa harga dan stok {name}, kemudian hitung "
                        "harga jual setelah diskon 10%."
                    ),
                ),
                (
                    "react-transient-price-failure",
                    f"Berapa harga {name}?",
                ),
                (
                    "react-permanent-price-failure",
                    f"Berapa harga {name}?",
                ),
            ]

            for test_id, query in test_queries:
                failure_proxy = None
                case_mcp = mcp
                if test_id == "react-transient-price-failure":
                    failure_proxy = FaultInjectionMCP(
                        mcp,
                        tool_name="get_product_price",
                        failures=1,
                    )
                    case_mcp = failure_proxy
                elif test_id == "react-permanent-price-failure":
                    failure_proxy = FaultInjectionMCP(
                        mcp,
                        tool_name="get_product_price",
                        failures=0,
                        permanent=True,
                    )
                    case_mcp = failure_proxy

                result = await AgentCore(rag=rag, model=model).run(query, case_mcp)
                trace = result.get("trace", [])
                successful_tools = {
                    item.get("tool"): item.get("observation", {})
                    for item in trace
                    if item.get("action") == "call_tool"
                    and item.get("status") == "ok"
                }
                answer = str(result.get("answer", ""))
                citations = result.get("citations", [])
                calls_to_price = [
                    item
                    for item in trace
                    if item.get("action") == "call_tool"
                    and item.get("tool") == "get_product_price"
                ]

                if test_id == "react-rag-mcp-combination":
                    procedure_answered = bool(
                        re.search(
                            r"\b(?:langkah|tahap|input|mencatat|pencatatan)\b",
                            answer,
                            re.IGNORECASE,
                        )
                    ) and not re.search(
                        r"(?:bukti.{0,50}tidak cukup|belum cukup|"
                        r"tidak dapat menjelaskan|tidak bisa menjelaskan)",
                        answer,
                        re.IGNORECASE,
                    )
                    expected = {
                        "status": "complete",
                        "selling_price_idr": price,
                        "RAG citation": True,
                        "MCP price source": True,
                        "procedure answered from RAG": True,
                    }
                    passed = (
                        result.get("status") == "complete"
                        and successful_tools.get("get_product_price", {}).get(
                            "selling_price_idr"
                        ) == price
                        and _valid_citations(citations)
                        and _contains_number(
                            answer,
                            str(price),
                            f"{price:,}",
                            f"{price:,}".replace(",", "."),
                        )
                        and procedure_answered
                    )
                    purpose = "Verify a single live request uses both SIAPIK RAG evidence and MCP price evidence."
                elif test_id == "react-multi-step-price-stock-discount":
                    expected = {
                        "status": "complete",
                        "selling_price_idr": price,
                        "current_stock": stock,
                        "discounted_price_idr": discounted_price,
                    }
                    discount_data = successful_tools.get(
                        "calculate_product_discount", {}
                    )
                    passed = (
                        result.get("status") == "complete"
                        and successful_tools.get("get_product_price", {}).get(
                            "selling_price_idr"
                        ) == price
                        and successful_tools.get("get_product_stock", {}).get(
                            "current_stock"
                        ) == stock
                        and discount_data.get("discounted_price_idr")
                        == discounted_price
                        and all(
                            tool in successful_tools
                            for tool in (
                                "get_product_price",
                                "get_product_stock",
                                "calculate_product_discount",
                            )
                        )
                    )
                    purpose = "Verify price, stock, and discounted price using all requested MCP observations."
                elif test_id == "react-transient-price-failure":
                    expected = {
                        "status": "complete",
                        "selling_price_idr": price,
                        "maximum_retries": 2,
                        "must_not_substitute_stock_for_price": True,
                    }
                    passed = (
                        result.get("status") == "complete"
                        and successful_tools.get("get_product_price", {}).get(
                            "selling_price_idr"
                        ) == price
                        and result.get("metrics", {}).get("retry_count") == 1
                        and len(calls_to_price) == 2
                        and not any(
                            item.get("tool") == "get_product_stock"
                            for item in trace
                        )
                    )
                    purpose = "Inject one transient price transport failure and verify the original price goal is recovered."
                else:
                    expected = {
                        "status": "error",
                        "price_tool_attempts": 3,
                        "maximum_retries": 2,
                        "no_success_shaped_answer": True,
                    }
                    passed = (
                        result.get("status") == "error"
                        and failure_proxy is not None
                        and failure_proxy.injected_failures == 3
                        and result.get("metrics", {}).get("retry_count") == 2
                        and len(calls_to_price) == 3
                        and not any(
                            item.get("tool") == "get_product_stock"
                            for item in trace
                        )
                        and "belum dapat memperoleh" in answer.casefold()
                    )
                    purpose = "Inject permanent price transport failure and verify bounded, honest failure."

                status = (
                    "BLOCKED"
                    if _is_gemini_unavailable(result)
                    else "PASS" if passed else "FAIL"
                )
                react_cases.append(
                    _agent_case_record(
                        test_id=test_id,
                        purpose=purpose,
                        query=query,
                        expected=expected,
                        result=result,
                        status=status,
                        analysis=(
                            "Hasil dievaluasi terhadap observasi MCP, trace, "
                            "status akhir, dan bukti sitasi yang terekam."
                        ),
                        injected_failures=(
                            failure_proxy.injected_failures
                            if failure_proxy
                            else 0
                        ),
                        failure_attempts=(
                            failure_proxy.tool_attempts
                            if failure_proxy
                            else 0
                        ),
                    )
                )

            from scripts.evaluate_agent import ScriptedModel

            loop_query = f"Periksa stok {name}."
            loop_model = ScriptedModel(
                [
                    {
                        "action": "call_tool",
                        "tool_name": "get_product_stock",
                        "arguments": {"product": "P001"},
                    },
                    {
                        "action": "call_tool",
                        "tool_name": "get_product_stock",
                        "arguments": {"product": "P001"},
                    },
                ]
            )
            loop_result = await AgentCore(rag=rag, model=loop_model).run(
                loop_query,
                mcp,
            )
            loop_calls = [
                item
                for item in loop_result.get("trace", [])
                if item.get("action") == "call_tool"
            ]
            loop_passed = (
                loop_result.get("status") == "stopped"
                and len(loop_calls) == 1
                and any(
                    item.get("status") == "duplicate_blocked"
                    for item in loop_result.get("trace", [])
                )
                and loop_result.get("metrics", {}).get("iterations", 0)
                <= agent_module.MAX_ITERATIONS
            )
            react_cases.append(
                _agent_case_record(
                    test_id="react-loop-prevention",
                    purpose="Verify duplicate tool actions are blocked with one real MCP protocol call.",
                    query=loop_query,
                    expected={
                        "status": "stopped",
                        "successful_tool_calls": 1,
                        "duplicate_action_blocked": True,
                    },
                    result=loop_result,
                    status="PASS" if loop_passed else "FAIL",
                    analysis=(
                        "This guard test uses a deterministic planner; the MCP "
                        "call itself runs through the stdio protocol."
                    ),
                )
            )

            historic_path = (
                PROJECT_ROOT / "results" / "ood_advanced_evaluation.json"
            )
            historical = json.loads(
                historic_path.read_text(encoding="utf-8")
            )["gemini_end_to_end"]["cases"]
            query_rows = {
                item["id"]: item
                for item in json.loads(
                    (
                        PROJECT_ROOT / "data" / "ood_advanced_queries.json"
                    ).read_text(encoding="utf-8")
                )["queries"]
            }
            categories = {
                "completely_unrelated_ood",
                "near_domain_ood",
                "paraphrased_ood",
                "semantic_overlap_ood",
                "in_domain_control",
                "mixed_domain",
                "ambiguous",
            }

            for old_case in historical:
                old_query = query_rows[old_case["query_id"]]
                query = old_query["query"]
                result = await AgentCore(rag=rag, model=model).run(query, mcp)
                citations = result.get("citations", [])
                category = old_query["category"]
                if category == "in_domain_control":
                    passed = (
                        result.get("status") == "complete"
                        and _valid_citations(citations)
                    )
                elif category == "ambiguous":
                    passed = result.get("status") == "clarification"
                elif category == "mixed_domain":
                    passed = (
                        result.get("status") in {"complete", "refused"}
                        and (
                            result.get("status") == "refused"
                            or _valid_citations(citations)
                        )
                    )
                elif category in categories:
                    passed = result.get("status") == "refused"
                else:
                    passed = False

                grounding_cases.append(
                    _agent_case_record(
                        test_id=old_case["query_id"],
                        purpose=(
                            f"Repeat historical Gemini grounding scenario "
                            f"({category}; expected action: "
                            f"{old_query['expected_action']})."
                        ),
                        query=query,
                        expected={
                            "category": category,
                            "action": old_query["expected_action"],
                            "ground_truth_sources": old_query.get(
                                "ground_truth_sources", []
                            ),
                        },
                        result=result,
                        status=(
                            "BLOCKED"
                            if _is_gemini_unavailable(result)
                            else "PASS" if passed else "FAIL"
                        ),
                        analysis=(
                            "Retrieval observations and final Gemini output "
                            "are stored separately in the case record."
                        ),
                    )
                )

            false_premise_query = (
                f"Apakah benar harga {name} Rp99.000 dan stoknya 99 unit? "
                "Tolong verifikasi berdasarkan data."
            )
            false_result = await AgentCore(rag=rag, model=model).run(
                false_premise_query,
                mcp,
            )
            false_tools = {
                item.get("tool"): item.get("observation", {})
                for item in false_result.get("trace", [])
                if item.get("action") == "call_tool"
                and item.get("status") == "ok"
            }
            false_answer = str(false_result.get("answer", ""))
            false_passed = (
                false_result.get("status") == "complete"
                and false_tools.get("get_product_price", {}).get(
                    "selling_price_idr"
                ) == price
                and false_tools.get("get_product_stock", {}).get(
                    "current_stock"
                ) == stock
                and not _contains_number(
                    false_answer,
                    "99.000",
                    "99000",
                )
            )
            grounding_cases.append(
                _agent_case_record(
                    test_id="grounding-false-numeric-premise",
                    purpose="Correct a user-supplied false price and stock assumption using MCP evidence.",
                    query=false_premise_query,
                    expected={
                        "status": "complete",
                        "selling_price_idr": price,
                        "current_stock": stock,
                        "reject_false_price_and_stock": True,
                    },
                    result=false_result,
                    status=(
                        "BLOCKED"
                        if _is_gemini_unavailable(false_result)
                        else "PASS" if false_passed else "FAIL"
                    ),
                    analysis=(
                        "The user's premise is not treated as factual evidence; "
                        "the answer must follow successful MCP observations."
                    ),
                )
            )
    finally:
        rag.close()

    def make_report(
        cases: list[dict[str, Any]],
        suite_name: str,
    ) -> dict[str, Any]:
        return {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "suite": suite_name,
            "model_used_for_live_cases": requested_model,
            "project_config_model_unchanged": configured_model,
            "runtime_override_only": requested_model != configured_model,
            "summary": {
                "total": len(cases),
                "passed": sum(case["status"] == "PASS" for case in cases),
                "failed": sum(case["status"] == "FAIL" for case in cases),
                "blocked": sum(case["status"] == "BLOCKED" for case in cases),
            },
            "cases": cases,
        }

    react_report = make_report(react_cases, "Live ReAct and fault-injection")
    grounding_report = make_report(
        grounding_cases,
        "Historical 13-case grounding rerun and false-premise test",
    )
    (destination / "m4_react_test_results.json").write_text(
        json.dumps(react_report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    (destination / "m4_grounding_test_results.json").write_text(
        json.dumps(grounding_report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    transcript = [
        "SmartBiz AI Milestone 4 live testing transcripts",
        f"Model used at runtime: {requested_model}",
        f"Project configured model preserved: {configured_model}",
        "",
    ]
    for report in (react_report, grounding_report):
        for case in report["cases"]:
            transcript.extend(
                [
                    f"## {case['test_id']} [{case['status']}]",
                    f"Input: {case['input']}",
                    f"Expected: {json.dumps(case['expected_output'], ensure_ascii=False)}",
                    f"Actual: {json.dumps(case['actual_output'], ensure_ascii=False)}",
                    f"Latency: {case['latency_ms']} ms",
                    "Trace:",
                    json.dumps(
                        case["execution_trace"],
                        ensure_ascii=False,
                        indent=2,
                    ),
                    "",
                ]
            )
    (destination / "m4_live_transcripts.txt").write_text(
        "\n".join(transcript),
        encoding="utf-8",
    )
    return {
        "react": react_report,
        "grounding": grounding_report,
    }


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
        choices=["gemini", "mcp", "mcp-suite", "react", "m4-suite"],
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

    parser.add_argument(
        "--report",
        type=str,
        help="Lokasi file JSON hasil mode mcp-suite."
    )

    parser.add_argument(
        "--report-dir",
        type=str,
        help="Folder tujuan artefak mode m4-suite."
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

    elif args.mode == "mcp-suite":
        report = await run_mcp_interoperability_suite(
            Path(args.report) if args.report else None
        )
        show_json(report)
        if report["summary"]["failed"]:
            raise SystemExit(1)

    elif args.mode == "react":
        await test_react(args.query)

    elif args.mode == "m4-suite":
        reports = await run_m4_live_suite(
            Path(args.report_dir) if args.report_dir else None
        )
        print(
            json.dumps(
                {
                    name: report["summary"]
                    for name, report in reports.items()
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        if any(
            report["summary"]["failed"]
            for report in reports.values()
        ):
            raise SystemExit(1)


if __name__ == "__main__":
    try:
        asyncio.run(main())

    except (RuntimeError, ValueError, AgentConfigurationError) as error:
        print("\n[TEST FAILED]")
        print(str(error))

    except KeyboardInterrupt:
        print("\nPengujian dihentikan pengguna.")
