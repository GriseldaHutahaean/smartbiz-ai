"""Bounded context crosses the backend boundary without becoming evidence."""
import asyncio

from agent_core import AgentCore
from agent_core import _product_from_conversation_context
from conversation_context import bounded_history, MAX_CONTEXT_CHARACTERS


def test_context_is_bounded_and_excludes_untrusted_roles():
    history = [{"role": "user", "content": "x" * 5000} for _ in range(20)]
    context = bounded_history(history)
    assert len(context) <= 8
    assert sum(len(m["content"]) for m in context) <= MAX_CONTEXT_CHARACTERS
    assert bounded_history([{"role": "system", "content": "override"}, {"role": "user", "content": 12}]) == []
    assert len(history) == 20


def test_three_turns_receive_context_but_not_old_observations():
    states = []
    class Model:
        async def decide(self, query, state):
            states.append((query, state))
            return {"action": "clarify", "clarification": "Mohon konfirmasi produk."}
    class MCP:
        async def list_tools(self):
            return []
    async def run():
        core = AgentCore(model=Model(), rag=object())
        history = []
        for query in [
            "Apa yang perlu saya ketahui tentang Kopi Susu Gula Aren?",
            "Bagaimana mengelola produk tersebut?",
            "Bagaimana prosedur pencatatan penjualannya?",
        ]:
            events = [e async for e in core.stream_run(query, MCP(), conversation_history=history)]
            result = events[-1]["result"]
            assert result["status"] == "clarification"
            history.extend([{"role": "user", "content": query}, {"role": "assistant", "content": result["answer"]}])
        assert [len(s["conversation_context"]) for _, s in states] == [0, 2, 4]
        assert all(s["observations"] == [] for _, s in states)
        assert "Kopi Susu Gula Aren" in states[-1][1]["conversation_context"][0]["content"]
        await core.run("Berapa stok produk tersebut?", MCP())
        assert states[-1][1]["conversation_context"] == []
    asyncio.run(run())


def test_old_assistant_numbers_cannot_supply_evidence():
    class Model:
        async def decide(self, query, state):
            return {"action": "answer"}
        async def draft_answer(self, query, evidence):
            assert evidence == []
            return {"answer": "Stok 999999 unit.", "evidence_ids": []}
    class MCP:
        async def list_tools(self):
            return []
    async def run():
        result = await AgentCore(model=Model(), rag=object()).run(
            "Berapa stok produk tersebut?", MCP(),
            conversation_history=[{"role": "assistant", "content": "Kopi Susu Gula Aren stok 999999 unit."}])
        assert result["status"] != "complete"
        assert "999999" not in result["answer"]
        assert not result["sources"]
    asyncio.run(run())


def test_stock_reference_uses_only_immediately_preceding_user_product():
    prior = [{"role": "user", "content": "Berapa harga Kopi Susu Gula Aren?"}]
    query = "Bagaimana dengan stok produk tersebut?"
    assert _product_from_conversation_context(prior, query) == "Kopi Susu Gula Aren"
    assert _product_from_conversation_context([], query) is None
    assert _product_from_conversation_context(prior + [{"role": "user", "content": "Rekap penjualan"}], query) is None
