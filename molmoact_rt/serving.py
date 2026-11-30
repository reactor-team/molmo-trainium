# Copyright (c) 2026 Reactor Technologies, Inc. All rights reserved.
"""CPU-only validation and capture-time alignment helpers."""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

STATE_DIM = 14
GRIPPER_INDICES = (6, 13)


@dataclass(frozen=True)
class StateSample:
    """A validated checkpoint-order state and optional client timeline data."""

    values: np.ndarray
    capture_us: int | None
    seq: int | None


def parse_state_sample(raw: str) -> StateSample | None:
    """Validate the exact raw bimanual state layout required by the checkpoint."""
    if not raw:
        return None
    try:
        payload = json.loads(raw)
        state = np.asarray(payload["state"], dtype=np.float32)
    except (ValueError, TypeError, KeyError):
        return None
    if state.shape != (STATE_DIM,) or not np.isfinite(state).all():
        return None
    grippers = state[list(GRIPPER_INDICES)]
    if bool(((grippers < 0.0) | (grippers > 1.0)).any()):
        return None

    capture_us = _optional_nonnegative_int(payload.get("capture_us"))
    seq = _optional_nonnegative_int(payload.get("seq"))
    if (payload.get("capture_us") is not None and capture_us is None) or (
        payload.get("seq") is not None and seq is None
    ):
        return None
    return StateSample(values=state, capture_us=capture_us, seq=seq)


def _optional_nonnegative_int(value: object) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return None
    return value


def parse_executed_step(raw: str) -> int | None:
    """Parse the client's monotonic replan gate; malformed values are ignored."""
    if not raw:
        return None
    try:
        step = json.loads(raw)["step"]
    except (ValueError, TypeError, KeyError):
        return None
    if isinstance(step, bool) or not isinstance(step, int) or step < 0:
        return None
    return step


def frame_capture_us(frame: Any) -> int | None:
    """Read Runtime's sender capture timestamp, if the client supplied one."""
    capture_us = getattr(frame, "capture_time_us", None)
    if isinstance(capture_us, bool) or not isinstance(capture_us, int) or capture_us < 0:
        return None
    return capture_us


def select_aligned_frames(
    frame_groups: Sequence[Sequence[Any]], *, max_skew_us: int
) -> list[Any] | None:
    """Choose one frame per view at the newest common capture-time instant."""
    if isinstance(max_skew_us, bool) or not isinstance(max_skew_us, int) or max_skew_us <= 0:
        raise ValueError("max_skew_us must be a positive integer")
    if not frame_groups or any(not group for group in frame_groups):
        return None

    newest = [group[-1] for group in frame_groups]
    newest_times = [frame_capture_us(frame) for frame in newest]
    if any(value is None for value in newest_times):
        return newest
    reference_us = min(value for value in newest_times if value is not None)

    selected: list[Any] = []
    selected_times: list[int] = []
    for group in frame_groups:
        stamped = [(frame, frame_capture_us(frame)) for frame in group]
        stamped = [(frame, timestamp) for frame, timestamp in stamped if timestamp is not None]
        if not stamped:
            return None
        frame, timestamp = min(stamped, key=lambda item: abs(item[1] - reference_us))
        selected.append(frame)
        selected_times.append(timestamp)
    if max(selected_times) - min(selected_times) > max_skew_us:
        return None
    return selected


def view_skew_us(frames: Sequence[Any]) -> int | None:
    """Return committed-view capture spread, or None when timestamps are absent."""
    timestamps = [frame_capture_us(frame) for frame in frames]
    if any(value is None for value in timestamps):
        return None
    stamped = [value for value in timestamps if value is not None]
    return max(stamped) - min(stamped)


def state_from_aligned_frames(frames: Sequence[Any], *, fallback_raw: str) -> StateSample | None:
    """Use state metadata from a committed view, never from a newer held-back frame."""
    candidates: list[tuple[Any, StateSample]] = []
    for frame in frames:
        metadata = getattr(frame, "metadata", None)
        if not metadata:
            continue
        try:
            sample = parse_state_sample(bytes(metadata).decode("utf-8"))
        except (TypeError, UnicodeDecodeError):
            continue
        if sample is not None:
            candidates.append((frame, sample))
    if not candidates:
        return parse_state_sample(fallback_raw)

    reference_us = (
        min(
            timestamp
            for timestamp in (frame_capture_us(frame) for frame in frames)
            if timestamp is not None
        )
        if any(frame_capture_us(frame) is not None for frame in frames)
        else None
    )
    if reference_us is None:
        return candidates[-1][1]
    return min(
        candidates,
        key=lambda candidate: abs((frame_capture_us(candidate[0]) or reference_us) - reference_us),
    )[1]
