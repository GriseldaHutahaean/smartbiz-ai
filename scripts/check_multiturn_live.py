"""Explicit, bounded live Gemini smoke check; never imported by pytest."""
import asyncio
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app import run_smartbiz_query


async def main():
    history = []
    checks = []
    for query in ["Berapa harga Kopi Susu Gula Aren?", "Bagaimana dengan stok produk tersebut?",
                  "Bagaimana prosedur pencatatan penjualannya?"]:
        try:
            result = await asyncio.wait_for(run_smartbiz_query(
                query, conversation_history=history, timeout_seconds=30), timeout=35)
        except TimeoutError:
            result = {"status": "timeout"}
        checks.append({"turn": len(checks) + 1, "status": result.get("status"),
                       "citations": len(result.get("citations", [])),
                       "tools": [item.get("tool") for item in result.get("sources", [])]})
        if result.get("status") != "complete":
            break
        history.extend([{"role": "user", "content": query},
                        {"role": "assistant", "content": result["answer"]}])
    print(json.dumps({"live": True, "checks": checks,
                      "three_turn_pass": len(checks) == 3 and all(c["status"] == "complete" for c in checks)}))


if __name__ == "__main__":
    asyncio.run(main())
