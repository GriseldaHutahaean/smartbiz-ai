"""Deterministic session and callback regressions; no Gemini calls."""
import asyncio

from session_manager import (create_workspace, add_conversation, active_conversation,
                             save_turn, clear_conversation, select_conversation, MAX_MESSAGES)
from workspace_ui import submit_workspace, switch_chat


def test_independent_sessions_and_switch_clear():
    a, b = create_workspace(), create_workspace()
    original = a["active_id"]
    a = save_turn(a, [{"role": "user", "content": "Kopi Susu Gula Aren"}], {"status": "complete"})
    a = add_conversation(a)
    assert a["session_id"] != b["session_id"]
    assert not active_conversation(a)["messages"]
    assert not active_conversation(b)["messages"]
    assert select_conversation(b, original)["active_id"] == b["active_id"]
    a = select_conversation(a, original)
    assert active_conversation(a)["messages"][0]["content"] == "Kopi Susu Gula Aren"
    assert not active_conversation(clear_conversation(a))["messages"]
    assert active_conversation(a)["messages"]  # no alias mutation


def test_bounded_messages_and_conversations():
    workspace = create_workspace()
    workspace = save_turn(workspace, [{"role": "user", "content": str(i)} for i in range(100)], {})
    assert len(active_conversation(workspace)["messages"]) == MAX_MESSAGES
    for _ in range(30):
        workspace = add_conversation(workspace)
    assert len(workspace["conversations"]) == 20


def test_three_turn_callback_context_and_session_isolation():
    seen = []
    async def stream(query, *, conversation_history):
        seen.append((query, list(conversation_history)))
        yield {"type": "result", "result": {"status": "complete", "answer": "Jawaban terverifikasi.",
               "trace": [], "sources": [], "citations": []}}
    async def run():
        workspace = create_workspace()
        for query in ["Berapa harga Kopi Susu Gula Aren?", "Bagaimana stok produk tersebut?", "Prosedur pencatatan penjualannya?"]:
            frames = [frame async for frame in submit_workspace(query, workspace, query_stream_fn=stream)]
            workspace = frames[-1][9]
        assert [len(history) for _, history in seen] == [0, 2, 4]
        assert "Kopi Susu Gula Aren" in seen[-1][1][0]["content"]
        restored = switch_chat(workspace["active_id"], workspace)
        assert len(active_conversation(workspace)["activities"]) == 3
        assert restored[7].count("<details>") == 2
        assert len(restored[1]) == 6
        assert restored[2]["status"] == "complete"
        other = create_workspace()
        _ = [frame async for frame in submit_workspace("Stok produk tersebut?", other, query_stream_fn=stream)]
        assert seen[-1][1] == []
    asyncio.run(run())


def test_stream_failure_is_recoverable_and_hides_exception():
    async def broken(query, *, conversation_history):
        yield {"type": "stage", "message": "Memproses"}
        raise RuntimeError("private-api-key-value")
    async def run():
        frames = [frame async for frame in submit_workspace("Cek stok", create_workspace(), query_stream_fn=broken)]
        assert frames[-1][2]["status"] == "error"
        assert "private-api-key-value" not in str(frames)
        assert len(active_conversation(frames[-1][9])["messages"]) == 2
    asyncio.run(run())


def test_gradio_load_initializes_independent_session_states():
    from app import build_demo
    from gradio.state_holder import SessionState

    async def run():
        demo = build_demo()
        state_component = demo.smartbiz_components["workspace_state"]
        load_id = next(index for index, fn in demo.fns.items()
                       if any(event == "load" for _, event in fn.targets)
                       and state_component in fn.inputs)
        sessions = [SessionState(demo), SessionState(demo)]
        for index, state in enumerate(sessions):
            response = await demo.process_api(load_id, [None], state=state,
                                              session_hash=f"startup-{index}")
            assert len(response["data"]) == len(demo.smartbiz_components["workspace_outputs"])
            assert response["data"][1]["visible"] is False
            assert isinstance(state[state_component._id], dict)
        assert sessions[0][state_component._id]["session_id"] != sessions[1][state_component._id]["session_id"]
    asyncio.run(run())
