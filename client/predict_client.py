#!/usr/bin/env python
"""Minimal MolmoAct2-BimanualYAM inference example.

One policy call: three dummy camera views + a 14-value joint state + a task string in,
one [30, 14] absolute-joint action chunk out.

Run the CPU fp32 reference anywhere:

    python client/predict_client.py --weights /path/to/MolmoAct2-BimanualYAM

Run the compiled Trainium path on a Neuron host (first call compiles, then warm):

    python client/predict_client.py --weights /path/to/MolmoAct2-BimanualYAM --mode neuron

Download the checkpoint first with scripts/download_weights.sh (not shipped here).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

# The engine package sits at the repo root; make it importable when this client is run
# standalone from the repo root or from client/.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# On a Neuron host, torch_neuronx must be imported before any mujoco/OSMesa code; this
# example imports neither, but we keep torch first for consistency with the sim drivers.
import torch  # noqa: E402,F401


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True, help="MolmoAct2-BimanualYAM checkpoint dir")
    ap.add_argument("--mode", default="reference", choices=["reference", "neuron"])
    ap.add_argument("--task", default="pick up the red block and hand it over")
    args = ap.parse_args()

    from molmoact_rt.engine import MolmoAct2Engine

    engine = MolmoAct2Engine(args.weights, mode=args.mode)
    engine.load()  # loads weights; mode="neuron" also compiles+warms the Neuron graphs

    # Three RGB views in fixed [top, left, right] order; replace with real frames.
    views = [np.zeros((224, 224, 3), dtype=np.uint8) for _ in range(3)]
    # 14-value joint state: left j0-5, left gripper, right j0-5, right gripper.
    state = np.zeros(14, dtype=np.float32)

    chunk = engine.predict(views, state, args.task, seed=0)
    print("action chunk shape:", np.asarray(chunk).shape, "(expected (30, 14))")
    print("first action row:", np.round(np.asarray(chunk)[0], 4))


if __name__ == "__main__":
    main()
