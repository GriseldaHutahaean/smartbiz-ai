"""Run the six real Gradio submit callbacks without a browser or test doubles."""
import asyncio
import sys
from pathlib import Path
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from gradio.state_holder import SessionState
from app import SUGGESTED_QUESTIONS, build_demo


async def main():
    demo = build_demo()
    submit = next(index for index, fn in demo.fns.items() if fn.name == "submit_visible")
    queries = [(key, query) for key, _, query in SUGGESTED_QUESTIONS]
    queries.extend([
        ("sales-manual", "Berikan aku insight penjualan yang terdata pada sistem SmartBiz AI ini"),
        ("semantic", "What sold best in my business, and what would you recommend?"),
    ])
    expected_tools = {"price": "get_product_price", "stock": "get_product_stock",
                      "discount": "calculate_product_discount", "sales": "summarize_sales",
                      "sales-manual": "summarize_sales", "semantic": "summarize_sales"}
    failures = []
    for key, query in queries:
        state = SessionState(demo)
        iterator = None
        started = perf_counter()
        while True:
            frame = await demo.process_api(submit, [query, None], state=state,
                                           iterator=iterator, session_hash=key)
            if not frame["is_generating"]:
                break
            iterator = frame["iterator"]
        result = state[demo.smartbiz_components["last_result_state"]._id]
        sources = [source.get("tool") for source in result.get("sources", [])]
        citations = len(result.get("citations", []))
        grounded = expected_tools[key] in sources if key in expected_tools else citations > 0
        if result.get("status") != "complete" or not grounded:
            failures.append(key)
        print(key, result.get("status"), round(perf_counter() - started, 3),
              sources, citations, flush=True)
    if failures:
        raise SystemExit(f"Failed live checks: {', '.join(failures)}")


if __name__ == "__main__":
    asyncio.run(main())
