"""MCP protocol contract tests for all SmartBiz business data tools."""

from __future__ import annotations

import asyncio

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
