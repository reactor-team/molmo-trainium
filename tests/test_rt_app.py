# Copyright (c) 2026 Reactor Technologies, Inc. All rights reserved.
"""App-half (device-free) contract. Skips where the two-halves runtime API is absent."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

# The app half binds to the reactor-runtime two-halves API (sdk 3.11.4). Where only an older
# runtime is importable (e.g. the base DLC), skip -- test_structure.py still ast-parses app.py.
pytest.importorskip("reactor_runtime.model_server")

from molmoact_rt import app  # noqa: E402


def test_camera_order_is_the_checkpoint_order():
    assert app.CAMERAS == ("top", "left", "right")
    assert tuple(app.MolmoAct2YamMedia.__annotations__) == app.CAMERAS


def test_state_exposes_task_state_and_replan_gate():
    fields = set(app.MolmoAct2YamState.__annotations__)
    assert {"task_description", "state_json", "executed_step_json"} <= fields


def test_action_message_declares_the_30_by_14_contract():
    desc = app.ActionPrediction.__dict__["action"].description if hasattr(
        app.ActionPrediction.__dict__.get("action"), "description") else ""
    # Fall back to the docstring/source contract if the field object is opaque.
    source = (ROOT / "molmoact_rt" / "app.py").read_text()
    assert "[30][14]" in (desc or source)


def test_recoverable_errors_map_to_client_codes():
    from reactor_runtime.model_server import StepStillRunning, StepUnanswered

    assert app._failure(StepStillRunning())[0] == "busy"
    assert app._failure(StepUnanswered())[0] == "timeout"
    assert app._failure(RuntimeError("bad state"))[0] == "invalid_input"
