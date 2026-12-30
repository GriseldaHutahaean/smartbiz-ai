"""Acceptance cases separate from the five browser reports (no prompt imports in production)."""
import asyncio
import json
from pathlib import Path

import pytest

from agent_core import AgentCore, MCPConnection, _numeric_claims_supported, _required_tools_for_query
from scripts.evaluate_agent import ScriptedModel


@pytest.mark.parametrize(("query", "tool"), [
    ("Ikhtisar jualan dong", "summarize_sales"),
    ("How is sales performance looking?", "summarize_sales"),
    ("Produk apa aja yang tersedia?", "list_products"),
    ("Can I see your product catalogue?", "list_products"),
    ("Daftar prodduk dong", "list_products"),
    ("Check the stock of Matcha Latte", "get_product_stock"),
    ("Berapa harga Roti Keju dengan potongan 25%?", "calculate_product_discount"),
])
def test_held_out_concepts(query, tool):
    assert _required_tools_for_query(query) == {tool}


def test_independent_catalog_and_price_requests_retain_both_sources():
    assert _required_tools_for_query("Tampilkan katalog dan cek harga Roti Keju") == {
        "list_products", "get_product_price"}


def test_real_discounts_entire_catalog_and_repeat_across_turns():
    catalog = json.loads((Path(__file__).resolve().parents[1] / "data/smartbiz_json/products.json").read_text())

    async def check():
        core = AgentCore(model=ScriptedModel([]))
        async with MCPConnection() as mcp:
            for row in catalog:
                query = f"Berapa harga {row['product_name']} jika diskon 50%?"
                for history in ([], [{"role": "user", "content": query}]):
                    result = await core.run(query, mcp, conversation_history=history)
                    assert result["status"] == "complete", (query, result["trace"])
                    steps = [s for s in result["trace"] if s.get("tool")]
                    assert len(steps) == 1
                    data = steps[0]["observation"]
                    assert data["product_id"] == row["product_id"]
                    assert data["discounted_price_idr"] == row["selling_price"] // 2

    asyncio.run(check())


def test_list_ordinals_ids_counts_and_neighboring_units():
    evidence = [{"kind": "mcp", "text": '{"count": 1, "products": [{"product_id":"P018"}]}'}]
    assert _numeric_claims_supported("1. P018\nTotal produk: 1 produk.", evidence, "")
    assert not _numeric_claims_supported("1. P999", evidence, "")
    assert not _numeric_claims_supported("Total produk: 2 produk.", evidence, "")
    sales = [{"kind": "mcp", "text": '{"top_product_by_revenue":{"product_id":"P018","quantity_sold":4369,"sale_count":181}}'}]
    assert _numeric_claims_supported("ID: P018 dengan 4.369 unit dari 181 penjualan.", sales, "")
