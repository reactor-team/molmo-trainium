# Copyright (c) 2026 Reactor Technologies, Inc. All rights reserved.
"""Model-half (device) contract. Skips where the two-halves runtime API is absent."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

pytest.importorskip("reactor_runtime.model_server")

from molmoact_rt import server  # noqa: E402
from molmoact_rt.types import MolmoActStepIn, MolmoActStepOut  # noqa: E402


def test_server_serves_one_call_at_a_time():
    assert server.MolmoAct2YamServer.max_batch == 1


def test_step_isolates_a_failing_call(monkeypatch):
    # A bad call returns an exception in the result list rather than sinking the server.
    srv = server.MolmoAct2YamServer()

    class Boom:
        @property
        def payload(self):
            raise RuntimeError("corrupt payload")

    out = srv.step([Boom()])
    assert len(out) == 1 and isinstance(out[0], BaseException)


def test_step_returns_step_out_for_a_good_call():
    import numpy as np

    srv = server.MolmoAct2YamServer()

    class FakeEngine:
        def predict(self, images, state, task):
            return np.zeros((30, 14), dtype=np.float32)

    srv._engine = FakeEngine()

    class Req:
        payload = MolmoActStepIn(
            top=np.zeros((4, 4, 3), np.uint8), left=np.zeros((4, 4, 3), np.uint8),
            right=np.zeros((4, 4, 3), np.uint8), state=np.zeros(14, np.float32),
            task="t", request_step=3,
        )

    out = srv.step([Req()])
    assert len(out) == 1 and isinstance(out[0], MolmoActStepOut)
    assert out[0].action.shape == (30, 14)
    assert out[0].request_step == 3
