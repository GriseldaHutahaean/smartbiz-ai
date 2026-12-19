"""MCP protocol contract tests for all SmartBiz business data tools."""

from __future__ import annotations

import asyncio
import json
from collections import defaultdict
from datetime import date
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

from agent_core import MCPConnection
from scripts.live_tests import run_mcp_interoperability_suite


def test_six_mcp_tools_over_stdio_against_real_dataset():
    report = asyncio.run(run_mcp_interoperability_suite())

    assert report["transport"] == "MCP stdio ClientSession"
    assert report["summary"] == {
        "total": 45,
        "passed": 45,
        "failed": 0,
    }
    assert all(
        case["status"] == "PASS" and case["error"] is None
        for case in report["cases"]
    )


def test_sales_analytics_aggregates_and_period_match_active_dataset():
    root = Path(__file__).resolve().parents[1]
    sales = json.loads((root / "data/smartbiz_json/sales.json").read_text(encoding="utf-8"))
    products = json.loads((root / "data/smartbiz_json/products.json").read_text(encoding="utf-8"))
    product_names = {item["product_id"]: item["product_name"] for item in products}

    async def run():
        async with MCPConnection() as connection:
            return await connection.call_tool("summarize_sales", {})

    result = asyncio.run(run())
    assert result["status"] == "ok"
    assert result["sale_count"] == len(sales)
    assert result["units_sold"] == sum(int(row["quantity_sold"]) for row in sales)
    revenue = sum(int(row["quantity_sold"]) * int(row["selling_price"]) for row in sales)
    assert result["revenue_idr"] == revenue
    assert result["average_transaction_value_idr"] == int(
        (Decimal(revenue) / Decimal(len(sales))).quantize(Decimal("1"), rounding=ROUND_HALF_UP)
    )
    dates = [date.fromisoformat(row["date"]) for row in sales]
    assert result["dataset_period_start"] == min(dates).isoformat()
    assert result["dataset_period_end"] == max(dates).isoformat()
    assert result["dataset_period_days"] == (max(dates) - min(dates)).days + 1

    totals = defaultdict(lambda: {"quantity_sold": 0, "revenue_idr": 0})
    for row in sales:
        product = totals[row["product_id"]]
        product["quantity_sold"] += int(row["quantity_sold"])
        product["revenue_idr"] += int(row["quantity_sold"]) * int(row["selling_price"])
    by_units = min(totals, key=lambda key: (-totals[key]["quantity_sold"], -totals[key]["revenue_idr"], product_names[key]))
    by_revenue = min(totals, key=lambda key: (-totals[key]["revenue_idr"], -totals[key]["quantity_sold"], product_names[key]))
    assert result["top_product_by_units"]["product_id"] == by_units
    assert result["top_product_by_revenue"]["product_id"] == by_revenue
