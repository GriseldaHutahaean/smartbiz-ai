"""Identity and evidence-chain regression cases, independent of specific catalog prices."""
import asyncio

from agent_core import AgentCore, MCPConnection, _numeric_claims_supported
from mcp_server import get_product_price, list_products
from scripts.evaluate_agent import ScriptedModel
from currency import format_currency_in_text


def test_catalog_normalization_for_every_product():
    for row in list_products()["products"]:
        name = row["product_name"]
        typo = name[:2] + name[1] + name[2:]
        for variation in (name.upper() + "nya", name.replace(" ", ""), "   ".join(name.split()), typo):
            actual = get_product_price(variation)
            assert actual.get("product_id") == row["product_id"], (variation, actual)
    assert get_product_price("Donat")["status"] == "ambiguous"
    assert get_product_price("Komputer Merah")["status"] == "error"


def test_checkout_and_stock_chain_requires_current_matching_evidence():
    async def run():
        core = AgentCore(model=ScriptedModel([]))
        async with MCPConnection() as mcp:
            for question, expected in [
                ("Produk terlaris berapa harga setelah diskon 15%?", "calculate_product_discount"),
                ("Which best-selling item is it and what is its stock?", "get_product_stock"),
                ("Cek harga dan stok Donat Gula", "get_product_stock"),
            ]:
                result = await core.run(question, mcp)
                assert result["status"] == "complete", result["trace"]
                calls = [s for s in result["trace"] if s.get("action") == "call_tool"]
                assert calls[-1]["tool"] == expected
                first = calls[0]["observation"]
                target = first.get("top_product_by_units", first)
                assert calls[-1]["observation"]["product_id"] == target["product_id"]
                assert len(result["sources"]) == 2
                if expected == "get_product_stock":
                    assert str(calls[-1]["observation"]["current_stock"]) + " unit" in result["answer"]
    asyncio.run(run())


def test_portions_are_quantities_not_currency():
    assert format_currency_in_text("Persentase diskon: 20,0%") == "Persentase diskon: 20,0%"
    evidence = [{"kind": "mcp", "text": '{"current_stock":101,"selling_price_idr":20000}'}]
    assert _numeric_claims_supported("Tersisa 101 porsi.", evidence, "")
    assert not _numeric_claims_supported("Tersisa 20.000 porsi.", evidence, "")
    evidence = [{"kind": "mcp", "citation": {"tool": "get_product_stock"},
                 "text": '{"product_name":"Example","current_stock":11,"stock_threshold":20}'},
                {"kind": "mcp", "text": '{"quantity_sold":4369}'}]
    assert not _numeric_claims_supported("Stok Example: 4369 unit.", evidence, "")


def test_missing_stock_preserves_verified_sales_and_reports_limit():
    async def run():
        async with MCPConnection() as live:
            class MissingStock:
                list_tools = live.list_tools

                async def call_tool(self, name, arguments):
                    if name == "get_product_stock":
                        return {"status": "error", "error": {"code": "not_found"}}
                    return await live.call_tool(name, arguments)
            result = await AgentCore(model=ScriptedModel([])).run(
                "Produk terlaris dan stoknya?", MissingStock())
            assert result["status"] == "partial"
            assert "unit terjual" in result["answer"] and "belum dapat diverifikasi" in result["answer"]
            assert [i["tool"] for i in result["sources"]] == ["summarize_sales"]
    asyncio.run(run())
