import asyncio

import pytest

from agent_core import AgentCore, MCPConnection, _numeric_claims_supported
from business_rules import MAX_DISCOUNT_PERCENT
from scripts.evaluate_agent import ScriptedModel


@pytest.mark.parametrize("question,expected_tools", [
    ("Coba cek harga, stok, dan harga setelah promo 25% untuk Kopi Susu Gula Aren.",
     ["get_product_price", "get_product_stock", "calculate_product_discount"]),
    ("Kenapa Donat Gula lebih diprioritaskan untuk restock daripada Nasi Ayam Sambal?",
     ["get_product_stock", "get_product_stock"]),
    ("Is stock of Cheesecake Slice currently 999 units?", ["get_product_stock"]),
])
def test_live_mcp_facts(question, expected_tools):
    async def exercise():
        async with MCPConnection() as mcp:
            result = await AgentCore(model=ScriptedModel([])).run(question, mcp)
        print(question, result["answer"])
        assert result["status"] == "complete", result["trace"]
        calls = [s for s in result["trace"] if s.get("action") == "call_tool"]
        assert [s["tool"] for s in calls] == expected_tools
        for call in calls:
            if call["tool"] == "get_product_stock":
                stock = call["observation"]
                assert stock["product_name"] in result["answer"]
                assert str(stock["current_stock"]) in result["answer"]
        if expected_tools.count("get_product_stock") == 2:
            assert len({s["observation"]["product_id"] for s in calls}) == 2
            assert all("quantity_sold" in s["observation"] for s in calls)
    asyncio.run(exercise())


def test_invalid_percentage_before_tool_discovery():
    question = f"Kalau Donat Gula diskon {MAX_DISCOUNT_PERCENT + 30}%, pelanggan bayar berapa?"
    result = asyncio.run(AgentCore(model=ScriptedModel([])).run(question, object()))
    assert result["status"] == "clarification"
    assert str(MAX_DISCOUNT_PERCENT) in result["answer"]
    assert not any(s.get("action") == "call_tool" for s in result["trace"])


def test_stock_thresholds_are_checked_against_their_own_products():
    evidence = [
        {"kind": "mcp", "citation": {"tool": "get_product_stock"}, "text":
         '{"product_name":"Donat Gula","current_stock":18,"stock_threshold":25,"quantity_sold":3522}'},
        {"kind": "mcp", "citation": {"tool": "get_product_stock"}, "text":
         '{"product_name":"Nasi Ayam Sambal","current_stock":101,"stock_threshold":20,"quantity_sold":4369}'},
    ]
    answer = (
        "Donat Gula: 3522 unit terjual; stok 18 unit; ambang minimum 25 unit.\n\n"
        "Nasi Ayam Sambal: 4369 unit terjual; stok 101 unit; ambang minimum 20 unit."
    )
    assert _numeric_claims_supported(answer, evidence, "")


def test_wrong_stock_threshold_is_still_rejected():
    evidence = [
        {"kind": "mcp", "citation": {"tool": "get_product_stock"}, "text":
         '{"product_name":"Donat Gula","current_stock":18,"stock_threshold":25,"quantity_sold":3522}'},
        {"kind": "mcp", "citation": {"tool": "get_product_stock"}, "text":
         '{"product_name":"Nasi Ayam Sambal","current_stock":101,"stock_threshold":20,"quantity_sold":4369}'},
    ]
    answer = (
        "Donat Gula: 3522 unit terjual; stok 18 unit; ambang minimum 24 unit.\n\n"
        "Nasi Ayam Sambal: 4369 unit terjual; stok 101 unit; ambang minimum 20 unit."
    )
    assert not _numeric_claims_supported(answer, evidence, "")
