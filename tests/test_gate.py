# Copyright (c) 2026 Reactor Technologies, Inc. All rights reserved.
"""On-device behavioral gate: the warm Neuron pipeline matches the CPU oracle under matched noise.

This is the port's correctness contract: with the flow noise pinned to seed 0, the compiled
NeuronCore pipeline must reproduce the fp32 CPU oracle's [30, 14] action chunk to within the
bf16 tolerance recorded in tests/data/seed_variance.json (0.02; measured max|dz| ~= 0.0113).

It needs the checkpoint weights and a NeuronCore, so it is opt-in:

    MOLMO_RUN_DEVICE_GATE=1 MOLMO_WEIGHTS=/weights pytest tests/test_gate.py -q
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
DATA = Path(__file__).resolve().parent / "data"

if not os.environ.get("MOLMO_RUN_DEVICE_GATE"):
    pytest.skip("device gate is opt-in (set MOLMO_RUN_DEVICE_GATE=1)", allow_module_level=True)


def test_neuron_pipeline_matches_oracle_under_matched_noise():
    from molmoact_rt.engine import MolmoAct2Engine

    weights = os.environ.get("MOLMO_WEIGHTS", "/weights")
    fixtures = np.load(DATA / "inputs.npz", allow_pickle=True)
    images = [fixtures["top"], fixtures["left"], fixtures["right"]]
    state = fixtures["state"].astype(np.float32)
    task = str(fixtures["task"])
    golden = np.load(DATA / "action_seed0.npy")
    tol = json.loads((DATA / "seed_variance.json").read_text())["gate_tol_abs_matched_noise"]

    eng = MolmoAct2Engine(weights, mode="neuron")
    eng.load()
    action = eng.predict(images, state, task, seed=0)  # matched noise (seed 0)

    max_abs = float(np.max(np.abs(action - golden)))
    assert action.shape == (30, 14)
    assert max_abs <= tol, f"gate max|dz|={max_abs:.6f} exceeds tol={tol}"
