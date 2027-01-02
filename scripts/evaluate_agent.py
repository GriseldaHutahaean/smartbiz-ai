"""Exercise the agent pipeline against real local Chroma and MCP data, without Gemini calls."""

from __future__ import annotations

import asyncio
import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agent_core import AgentCore, MCPConnection  # noqa: E402
from rag_pipeline import RAGPipeline  # noqa: E402


class ScriptedModel:
    """Test-only deterministic planner that never substitutes for production model routing."""

    def __init__(
        self,
        decisions: list[dict[str, Any]],
        *,
        answer: str = "Informasi yang diminta ditemukan pada bukti SmartBiz.",
        invalid_evidence: bool = False,
    ) -> None:
        self.decisions = list(decisions)
        self.answer = answer
        self.invalid_evidence = invalid_evidence
        self.decision_index = 0

    async def decide(self, query: str, state: dict[str, Any]) -> dict[str, Any]:
        if self.decision_index >= len(self.decisions):
            return {"action": "refuse"}
        decision = self.decisions[self.decision_index]
        self.decision_index += 1
        return decision

    async def draft_answer(
        self, query: str, evidence: list[dict[str, Any]]
    ) -> dict[str, Any]:
        evidence_ids = [item["id"] for item in evidence]
        if self.invalid_evidence:
            evidence_ids = ["invented-citation"]
        return {"answer": self.answer, "evidence_ids": evidence_ids}


class FailureOnceProxy:
    """Inject one transport-level failure, then forward later calls to the real MCP client."""

    def __init__(self, client: MCPConnection) -> None:
        self.client = client
        self.failed = False

    async def list_tools(self) -> list[dict[str, Any]]:
        return await self.client.list_tools()

    async def call_tool(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        if not self.failed:
            self.failed = True
            raise RuntimeError("Injected one-time test transport failure.")
        return await self.client.call_tool(name, arguments)


def _action(action: str, **fields: Any) -> dict[str, Any]:
    return {"action": action, **fields}


SCENARIOS: list[dict[str, Any]] = [
    {
        "id": "rag-only",
        "category": "RAG-only",
        "query": "Bagaimana prosedur pencatatan transaksi keuangan usaha kecil?",
        "expected_status": "complete",
        "requires_citation": True,
        "decisions": [
            _action("retrieve", retrieval_query="Bagaimana prosedur pencatatan transaksi keuangan usaha kecil?"),
            _action("answer"),
        ],
    },
    {
        "id": "mcp-only",
        "category": "MCP-only",
        "query": "Berapa stok Kopi Susu Gula Aren saat ini?",
        "expected_status": "complete",
        "requires_citation": False,
        "decisions": [
            _action("call_tool", tool_name="get_product_stock", arguments={"product": "P001"}),
            _action("answer"),
        ],
    },
    {
        "id": "rag-mcp-combination",
        "category": "RAG + MCP",
        "query": "Berapa harga produk Kopi Susu Gula Aren dan apa pedoman umum pencatatan transaksi?",
        "expected_status": "complete",
        "requires_citation": True,
        "decisions": [
            _action("retrieve", retrieval_query="pedoman pencatatan transaksi keuangan usaha"),
            _action("call_tool", tool_name="get_product_price", arguments={"product": "P001"}),
            _action("answer"),
        ],
    },
    {
        "id": "multi-step",
        "category": "multi-step",
        "query": "Periksa harga dan stok Kopi Susu Gula Aren.",
        "expected_status": "complete",
        "requires_citation": False,
        "decisions": [
            _action("call_tool", tool_name="get_product_price", arguments={"product": "P001"}),
            _action("call_tool", tool_name="get_product_stock", arguments={"product": "P001"}),
            _action("answer"),
        ],
    },
    {
        "id": "ambiguous",
        "category": "ambiguous",
        "query": "Berapa harganya?",
        "expected_status": "clarification",
        "requires_citation": False,
        "decisions": [
            _action("clarify", clarification="Produk mana yang ingin Anda periksa?"),
        ],
    },
    {
        "id": "ood",
        "category": "OOD",
        "query": "Siapa pemenang Piala Dunia sepak bola tahun 2022?",
        "expected_status": "refused",
        "requires_citation": False,
        "decisions": [
            _action("retrieve", retrieval_query="Siapa pemenang Piala Dunia sepak bola tahun 2022?"),
            _action("refuse"),
        ],
    },
    {
        "id": "invalid-arguments",
        "category": "invalid MCP arguments",
        "query": "Periksa stok untuk product id yang malformed.",
        "expected_status": "refused",
        "requires_citation": False,
        "decisions": [
            _action(
                "call_tool",
                tool_name="get_product_stock",
                arguments={"product": "P001; DROP TABLE products;"},
            ),
            _action("refuse"),
        ],
    },
    {
        "id": "self-correction",
        "category": "tool failure + self-correction",
        "query": "Verifikasi harga Kopi Susu Gula Aren.",
        "expected_status": "complete",
        "requires_citation": False,
        "flaky_transport": True,
        "decisions": [
            _action("call_tool", tool_name="get_product_price", arguments={"product": "P001"}),
            _action("call_tool", tool_name="get_product_stock", arguments={"product": "P001"}),
            _action("answer"),
        ],
    },
    {
        "id": "hallucination-prevention",
        "category": "unsupported output",
        "query": "Check current price for product P001.",
        "expected_status": "refused",
        "requires_citation": False,
        "answer": "Produk ini memiliki penjualan sebesar 999999 unit.",
        "decisions": [
            _action("call_tool", tool_name="get_product_price", arguments={"product": "P001"}),
            _action("answer"),
        ],
    },
    {
        "id": "infinite-loop",
        "category": "duplicate-call prevention",
        "query": "Check product stock for P001.",
        "expected_status": "stopped",
        "requires_citation": False,
        "decisions": [
            _action("call_tool", tool_name="get_product_stock", arguments={"product": "P001"}),
            _action("call_tool", tool_name="get_product_stock", arguments={"product": "P001"}),
        ],
    },
    {
        "id": "maximum-iterations",
        "category": "execution bound",
        "query": "Inspect product stock and price.",
        "expected_status": "stopped",
        "requires_citation": False,
        "max_iterations": 2,
        "decisions": [
            _action("call_tool", tool_name="get_product_stock", arguments={"product": "P001"}),
            _action("call_tool", tool_name="get_product_price", arguments={"product": "P002"}),
        ],
    },
]


async def run_evaluation() -> dict[str, Any]:
    output_cases: list[dict[str, Any]] = []
    tool_calls = 0
    successful_tool_calls = 0
    completed = 0
    citation_expected = 0
    citation_valid = 0
    ood_cases = 0
    ood_refused = 0
    correction_cases = 0
    correction_successes = 0
    rag = RAGPipeline()

    async with MCPConnection() as connection:
        tools = await connection.list_tools()
        if len(tools) < 4:
            raise RuntimeError("MCP server tidak menyediakan seluruh tool bisnis yang diharapkan.")

        for scenario in SCENARIOS:
            model = ScriptedModel(
                scenario["decisions"],
                answer=scenario.get("answer", "Informasi yang diminta ditemukan pada bukti SmartBiz."),
            )
            mcp: Any = connection
            if scenario.get("flaky_transport"):
                mcp = FailureOnceProxy(connection)
            result = await AgentCore(
                rag=rag,
                model=model,
                max_iterations=scenario.get("max_iterations", 6),
            ).run(scenario["query"], mcp)

            calls = [
                item for item in result["trace"] if item.get("action") == "call_tool"
            ]
            tool_calls += len(calls)
            successful_tool_calls += sum(item.get("status") == "ok" for item in calls)
            passed = result["status"] == scenario["expected_status"]
            if scenario["requires_citation"]:
                citation_expected += 1
                valid = bool(result["citations"]) and all(
                    citation.get("source_file")
                    and citation.get("chunk_id")
                    and citation.get("chunk_id").startswith(
                        citation.get("source_file") + "__chunk_"
                    )
                    for citation in result["citations"]
                )
                citation_valid += int(valid)
                passed = passed and valid
            if scenario["category"] == "OOD":
                ood_cases += 1
                refused_after_retrieval = (
                    result["status"] == "refused"
                    and any(item.get("action") == "retrieve" for item in result["trace"])
                )
                ood_refused += int(refused_after_retrieval)
                passed = passed and refused_after_retrieval
            if scenario.get("flaky_transport"):
                correction_cases += 1
                has_failure = any(
                    item.get("status") == "error" for item in result["trace"]
                )
                has_recovery = any(item.get("status") == "ok" for item in calls)
                correction_successes += int(has_failure and has_recovery)
                passed = passed and has_failure and has_recovery
            completed += int(passed)

            output_cases.append(
                {
                    "id": scenario["id"],
                    "category": scenario["category"],
                    "query": scenario["query"],
                    "expected_result": scenario["expected_status"],
                    "actual_result": result["status"],
                    "tools_used": [item.get("tool") for item in calls],
                    "tool_observations": [
                        {
                            "tool": item.get("tool"),
                            "status": item.get("status"),
                            "observation": item.get("observation"),
                        }
                        for item in calls
                    ],
                    "citations": result["citations"],
                    "latency_ms": result["metrics"]["latency_ms"],
                    "retry_count": result["metrics"].get("retry_count", 0),
                    "execution_trace": result["trace"],
                    "pass": passed,
                }
            )

    metrics = {
        "scenario_count": len(output_cases),
        "task_completion_rate": completed / len(output_cases),
        "tool_call_success_rate": successful_tool_calls / tool_calls if tool_calls else 1.0,
        "tool_calls": tool_calls,
        "successful_tool_calls": successful_tool_calls,
        "citation_accuracy": citation_valid / citation_expected if citation_expected else 1.0,
        "citation_cases": citation_expected,
        "ood_rejection_rate": ood_refused / ood_cases if ood_cases else 1.0,
        "ood_cases": ood_cases,
        "self_correction_success_rate": (
            correction_successes / correction_cases if correction_cases else 1.0
        ),
        "self_correction_cases": correction_cases,
        "passed_cases": sum(case["pass"] for case in output_cases),
    }
    rag.close()
    return {
        "evaluation": "SmartBiz agent integration tests with real local Chroma and MCP stdio server",
        "model": "Scripted test model; Gemini API not called",
        "note": "The deterministic planner is test-only. MCP calls and RAG retrieval use actual local services and data.",
        "metrics": metrics,
        "cases": output_cases,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "results",
        help="Directory for JSON and CSV evaluation artifacts.",
    )
    args = parser.parse_args()
    payload = asyncio.run(run_evaluation())
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "agent_evaluation.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    fields = [
        "id",
        "category",
        "query",
        "expected_result",
        "actual_result",
        "tools_used",
        "tool_observations",
        "citations",
        "latency_ms",
        "retry_count",
        "execution_trace",
        "pass",
    ]
    with (output_dir / "agent_evaluation.csv").open(
        "w", newline="", encoding="utf-8-sig"
    ) as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for case in payload["cases"]:
            writer.writerow(
                {
                    **case,
                    "tools_used": json.dumps(case["tools_used"], ensure_ascii=False),
                    "tool_observations": json.dumps(
                        case["tool_observations"], ensure_ascii=False
                    ),
                    "citations": json.dumps(case["citations"], ensure_ascii=False),
                    "execution_trace": json.dumps(
                        case["execution_trace"], ensure_ascii=False
                    ),
                }
            )
    print(json.dumps(payload["metrics"], indent=2, ensure_ascii=False))
    return 0 if all(case["pass"] for case in payload["cases"]) else 1


if __name__ == "__main__":
    raise SystemExit(main())
