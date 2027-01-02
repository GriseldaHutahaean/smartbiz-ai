"""Exercise the script entry point, not just an ordinary import of app."""
import asyncio
import runpy
import sys
from pathlib import Path
from unittest.mock import patch

import gradio as gr
from gradio.state_holder import SessionState


def test_script_entrypoint_load_callback_does_not_rebuild_blocks():
    with patch.dict(sys.modules), patch.object(gr.Blocks, "launch", return_value=None):
        namespace = runpy.run_path(str(Path(__file__).resolve().parents[1] / "app.py"),
                                  run_name="__main__")
        demo = namespace["demo"]
        workspace = demo.smartbiz_components["workspace_state"]
        load_id = next(index for index, fn in demo.fns.items()
                       if any(event == "load" for _, event in fn.targets)
                       and workspace in fn.inputs)
        state = SessionState(demo)
        response = asyncio.run(demo.process_api(load_id, [None], state=state,
                                               session_hash="entrypoint-smoke"))
        assert len(response["data"]) == len(demo.smartbiz_components["workspace_outputs"])
        assert state[workspace._id]["session_id"]
        assert sys.modules["app"].demo is demo
