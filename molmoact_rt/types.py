"""Inner contract between the app half and the model half (device-free dataclasses).

Device-free StepIn/StepOut. Byte-identical robot surface to the GPU bimanual-YAM policy:
3 cameras (top,left,right) + 14-state + task -> [30,14] chunk.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class MolmoActStepIn:
    """One aligned bimanual observation."""
    top: np.ndarray          # HxWx3 uint8
    left: np.ndarray         # HxWx3 uint8
    right: np.ndarray        # HxWx3 uint8
    state: np.ndarray        # float32[14], checkpoint order; grippers [0,1] at 6 & 13
    task: str
    request_step: int        # the executed_step gate value that triggered this call


@dataclass
class MolmoActStepOut:
    """One action chunk."""
    action: np.ndarray       # float32[30,14] absolute YAM targets (unnormalized)
    step: int                # prediction step counter
    request_step: int
    latency_ms: float
