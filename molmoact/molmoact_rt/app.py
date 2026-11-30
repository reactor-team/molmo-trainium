# Copyright (c) 2026 Reactor Technologies, Inc. All rights reserved.
"""Application half of MolmoAct2-BimanualYAM on Trainium: the device-free robot contract.

One single-session bimanual robot drives this half. It publishes three cameras (top, left,
right) as input tracks and its task, raw 14-value state and executed-step echo as state. This
half holds no weights and runs nothing on a NeuronCore: it aligns the three views at a common
capture instant, gates each prediction behind a strictly increasing ``executed_step``, forwards
one :class:`~molmoact_rt.types.MolmoActStepIn` to the pod's model server
(:class:`molmoact_rt.server.MolmoAct2YamServer`), and returns the chunk as an
``action_prediction``.

The client surface (camera order, the 14-value checkpoint state layout, the replan gate, the
[30, 14] absolute-joint chunk) is byte-identical to the GPU sibling policy; the
alignment/validation logic is its device-free :mod:`molmoact_rt.serving`, reused verbatim. The
app/model split mirrors the bimanual-YAM GPU policy, simplified to one session.
"""

from __future__ import annotations

import logging
import time
from collections import deque
from pathlib import Path
from typing import cast

import numpy as np
from reactor_runtime import (
    ApplicationError,
    InputBuffer,
    InputField,
    InputState,
    MediaInput,
    MessageField,
    ModelMessage,
    ReactorApp,
    ReadMode,
    StepOutcome,
    Video,
    event,
    session_started,
)
from reactor_runtime.model_server import (
    ModelClient,
    ModelServerLost,
    ModelServerRejected,
    ResetRequired,
    StepStillRunning,
    StepUnanswered,
)

from molmoact_rt import serving
from molmoact_rt.types import MolmoActStepIn, MolmoActStepOut

_log = logging.getLogger(__name__)

#: Checkpoint camera order; must never change (the backbone was trained on this view order).
CAMERAS = ("top", "left", "right")
#: Frames kept per camera; a small ring is enough since a call uses only the newest aligned frame.
WINDOW = 16
#: Default largest capture-time spread, in microseconds, across the committed three views.
DEFAULT_SKEW_US = 75_000
#: Seconds to wait after a failed prediction before the next attempt.
RETRY_S = 0.5


class MolmoAct2YamMedia(MediaInput):
    """The robot's three RGB cameras, in checkpoint order: top, then left, then right."""

    top: Video
    left: Video
    right: Video


class MolmoAct2YamState(InputState):
    """Task, raw 14-D state, and the explicit replan gate the client sets."""

    task_description: str = InputField(
        default="",
        max_length=300,
        moderate=False,
        description="Natural-language task. An empty task never requests robot actions.",
    )
    state_json: str = InputField(
        default="",
        max_length=4000,
        moderate=False,
        description=(
            'Raw state as JSON: {"state": [left_joint_0..5, left_gripper, '
            'right_joint_0..5, right_gripper], "capture_us": int, "seq": int}. '
            "The six joint values for each arm are absolute angles in radians. Each "
            "gripper is normalized to [0, 1], where 0 is fully closed and 1 is fully "
            "open. Send raw YAM positions without further normalization. "
            "Preferred: attach this complete JSON to each video frame as metadata and "
            "give all three frames from one observation the same capture_time_us. "
            "This field is only a fallback when committed frame metadata is unavailable."
        ),
    )
    executed_step_json: str = InputField(
        default="",
        max_length=8000,
        moderate=False,
        description=(
            'Explicit replan gate: {"step": int}. It must strictly increase for every '
            "action request, including the first. A request is held until all three "
            "camera tracks have supplied fresh aligned frames and a valid state."
        ),
    )


class ActionPrediction(ModelMessage):
    """A checkpoint-scale absolute bimanual joint-pose action chunk."""

    action: list[list[float]] = MessageField(
        default=None,
        description=(
            "Absolute YAM targets with shape [30][14], in the same left-arm, "
            "left-gripper, right-arm, right-gripper order as state_json. Joint targets "
            "are radians. Gripper targets are normalized to [0, 1], where 0 is fully "
            "closed and 1 is fully open."
        ),
    )
    step: int = MessageField(default=0, description="Monotonic prediction counter.")
    request_step: int = MessageField(
        default=0, description="The executed_step_json step that requested this chunk."
    )
    source_capture_us: int | None = MessageField(
        default=None,
        description="Client capture timestamp from the state used for this prediction.",
    )
    source_seq: int | None = MessageField(
        default=None,
        description="Client observation sequence number from the state, when supplied.",
    )
    view_skew_us: int | None = MessageField(
        default=None,
        description=(
            "Capture-time spread across the committed top, left, and right frames; null "
            "when the client did not supply valid capture timestamps."
        ),
    )


class PredictionFailed(ModelMessage):
    """The next chunk could not be computed; the session retries shortly."""

    step: int = MessageField(description="The step the chunk would have had.")
    code: str = MessageField(
        description="Why: timeout, busy, rejected, or invalid_input.",
    )
    reason: str = MessageField(description="A sentence for a human.")


def _failure(error: BaseException) -> tuple[str, str]:
    """Map a model-server error to a (code, reason) for the client."""
    if isinstance(error, StepStillRunning):
        return "busy", "The previous attempt is still running."
    if isinstance(error, StepUnanswered):
        return "timeout", "The prediction did not finish in time."
    if isinstance(error, ModelServerRejected):
        return "rejected", "The prediction was refused."
    return "invalid_input", "The robot state or the frames could not be used."


class MolmoAct2YamApp(ReactorApp):
    """Three capture-aligned cameras plus state/task in; one action chunk out per executed step."""

    media: MolmoAct2YamMedia
    state: MolmoAct2YamState

    def load(self, config_path: Path | None) -> None:
        """Connect to the pod's model server; a lost model server ends this runtime."""
        import yaml

        cfg = {}
        if config_path is not None and Path(config_path).exists():
            cfg = yaml.safe_load(Path(config_path).read_text()) or {}
        skew_ms = cfg.get("max_view_skew_ms", 75)
        if isinstance(skew_ms, bool) or not isinstance(skew_ms, int) or skew_ms <= 0:
            raise ValueError("max_view_skew_ms must be a positive integer")
        self._max_skew_us = skew_ms * 1_000
        if tuple(MolmoAct2YamMedia.__annotations__) != CAMERAS:
            raise ValueError("input camera order must remain top, left, right")
        self.model: ModelClient[MolmoActStepIn, MolmoActStepOut] = ModelClient.connect(
            on_lost=self.crash
        )
        self._reset()

    def _reset(self) -> None:
        self._frames: dict[str, deque] = {c: deque(maxlen=WINDOW) for c in CAMERAS}
        self._fresh = dict.fromkeys(CAMERAS, False)
        self._last_executed = -1
        self._next_step = 0
        self._retry_at = 0.0
        self._waiting = ""

    @session_started
    def on_session_started(self) -> None:
        self._reset()
        self.model.reset()

    def _pull_frames(self) -> None:
        for name, window in self._frames.items():
            buffer = cast(InputBuffer, getattr(self.media, name))
            available = getattr(buffer, "available", 0)
            if available:
                for frame in buffer.try_read(available, ReadMode.FIFO) or []:
                    window.append(frame)
                    self._fresh[name] = True

    def _wait(self, reason: str) -> ApplicationError:
        self._waiting = reason
        return ApplicationError(reason)

    async def process_input(self) -> MolmoActStepIn:
        """Refuse until the replan gate opens on a fresh, aligned, valid observation."""
        self._pull_frames()
        requested = serving.parse_executed_step(self.state.executed_step_json)
        if not self.state.task_description.strip():
            raise self._wait("a task")
        if requested is None or requested <= self._last_executed:
            raise self._wait("a strictly increasing executed_step")
        if not all(self._frames.values()) or not all(self._fresh.values()):
            raise self._wait("fresh frames on all three cameras")
        frames = serving.select_aligned_frames(
            [self._frames[c] for c in CAMERAS], max_skew_us=self._max_skew_us
        )
        if frames is None:
            raise self._wait("three views aligned within the skew window")
        sample = serving.state_from_aligned_frames(frames, fallback_raw=self.state.state_json)
        if sample is None:
            raise self._wait("a valid 14-value state")

        self._last_executed = requested
        self._fresh = dict.fromkeys(CAMERAS, False)
        for window in self._frames.values():
            window.clear()
        self._waiting = ""
        self._pending = {
            "request_step": requested,
            "capture_us": sample.capture_us,
            "seq": sample.seq,
            "skew_us": serving.view_skew_us(frames),
        }
        return MolmoActStepIn(
            top=np.asarray(frames[0].data),
            left=np.asarray(frames[1].data),
            right=np.asarray(frames[2].data),
            state=sample.values,
            task=self.state.task_description.strip(),
            request_step=requested,
        )

    def generate(self, input: MolmoActStepIn) -> MolmoActStepOut:
        """One policy call, on the model server."""
        return self.model.step(input)

    async def process_output(self, outcome: StepOutcome) -> None:
        """Send the chunk as action_prediction, or fail this chunk only on a recoverable error."""
        if outcome.error is not None:
            if isinstance(outcome.error, (ModelServerLost, ResetRequired)):
                raise outcome.error
            code, reason = _failure(outcome.error)
            self._retry_at = time.monotonic() + RETRY_S
            await self.send(
                PredictionFailed(step=self._next_step, code=code, reason=reason)
            )
            return None
        result: MolmoActStepOut = outcome.result
        pending = getattr(self, "_pending", {})
        step = self._next_step
        self._next_step += 1
        await self.send(
            ActionPrediction(
                action=np.asarray(result.action, dtype=np.float32).tolist(),
                step=step,
                request_step=pending.get("request_step", result.request_step),
                source_capture_us=pending.get("capture_us"),
                source_seq=pending.get("seq"),
                view_skew_us=pending.get("skew_us"),
            )
        )
        return None

    @event(name="reset", description="Discard camera history and require a fresh action request.")
    async def reset(self) -> None:
        self._reset()
        self.model.reset()
