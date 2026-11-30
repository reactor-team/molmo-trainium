# Copyright (c) 2026 Reactor Technologies, Inc. All rights reserved.
"""Model half of MolmoAct2-BimanualYAM on Trainium: ``python -m reactor_runtime.model_server``.

One process loads the policy once and holds the compiled Neuron pipeline resident. The runtime
hands :meth:`MolmoAct2YamServer.step` one call at a time (``max_batch = 1``); each call runs the
full raw-obs -> [30, 14] forward on a NeuronCore and returns the action chunk. This half owns the
weights and the device; the app half (:mod:`molmoact_rt.app`) owns the client surface.

Mirrors the GPU bimanual-YAM model half, simplified to a single bimanual session (MolmoAct2
is a single-session policy, like its GPU sibling).
"""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any

import yaml
from reactor_runtime import get_weights_path
from reactor_runtime.core import Health, HealthStatus
from reactor_runtime.model_server import ModelServer

from molmoact_rt.engine import engine_from_config
from molmoact_rt.types import MolmoActStepIn, MolmoActStepOut

logger = logging.getLogger(__name__)


class MolmoAct2YamServer(ModelServer[MolmoActStepIn, MolmoActStepOut]):
    """One MolmoAct2 BimanualYAM policy, resident warm on a NeuronCore."""

    #: One call at a time on the exact warm path.
    max_batch = 1
    batch_window = 0.0

    def __init__(self) -> None:
        super().__init__()
        self._engine: Any = None
        self._unhealthy: str | None = None

    def load(self, config_path: Path | None) -> None:
        cfg: dict = {}
        if config_path is not None and Path(config_path).exists():
            cfg = yaml.safe_load(Path(config_path).read_text()) or {}
        # Serve on the device by default; MOLMO_ENGINE_MODE=reference forces the CPU reference.
        cfg.setdefault("engine_mode", "neuron")
        weights = str(get_weights_path())
        t0 = time.time()
        self._engine = engine_from_config(weights, cfg)
        self._engine.load()  # builds + warms the compiled Neuron graphs
        logger.info(
            "molmoact2 loaded + warmed in %.1fs (mode=%s)", time.time() - t0, self._engine.mode)

    def step(self, requests: list[Any]) -> list[MolmoActStepOut | BaseException]:
        out: list[MolmoActStepOut | BaseException] = []
        for request in requests:
            try:
                payload: MolmoActStepIn = request.payload
                t0 = time.perf_counter()
                action = self._engine.predict(
                    [payload.top, payload.left, payload.right], payload.state, payload.task
                )
                out.append(
                    MolmoActStepOut(
                        action=action,
                        step=0,
                        request_step=payload.request_step,
                        latency_ms=(time.perf_counter() - t0) * 1000.0,
                    )
                )
            except Exception as error:  # noqa: BLE001 - one bad call must not sink the server
                logger.exception("prediction failed")
                out.append(error)
        return out

    def health(self) -> Health:
        if self._unhealthy is not None:
            return Health(HealthStatus.UNHEALTHY, self._unhealthy)
        return Health.healthy()
