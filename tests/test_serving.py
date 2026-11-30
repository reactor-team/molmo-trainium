# Copyright (c) 2026 Reactor Technologies, Inc. All rights reserved.
"""CPU-only tests for the BimanualYAM serving contract."""

from __future__ import annotations

import json
import math

import numpy as np

from molmoact_rt.serving import (
    STATE_DIM,
    frame_capture_us,
    parse_executed_step,
    parse_state_sample,
    select_aligned_frames,
    state_from_aligned_frames,
    view_skew_us,
)


class FakeFrame:
    def __init__(self, value: int, capture_us: int | None, metadata: bytes | None = None):
        self.data = np.asarray([value])
        self.capture_time_us = capture_us
        self.metadata = metadata


def _state(value: float = 0.0) -> list[float]:
    state = [value] * STATE_DIM
    state[6] = 0.5
    state[13] = 0.5
    return state


def test_state_accepts_exactly_fourteen_finite_values():
    sample = parse_state_sample(json.dumps({"state": _state(0.5), "capture_us": 10, "seq": 2}))
    assert sample is not None
    assert sample.values.shape == (14,)
    assert sample.capture_us == 10
    assert sample.seq == 2
    assert parse_state_sample(json.dumps({"state": _state()[:-1]})) is None
    assert parse_state_sample(json.dumps({"state": _state() + [0]})) is None
    assert parse_state_sample(json.dumps({"state": _state()[:-1] + [math.inf]})) is None


def test_state_rejects_grippers_outside_normalized_range():
    state = _state()
    state[6] = -0.01
    assert parse_state_sample(json.dumps({"state": state})) is None
    state = _state()
    state[13] = 1.01
    assert parse_state_sample(json.dumps({"state": state})) is None


def test_replan_gate_requires_a_nonnegative_integer():
    assert parse_executed_step(json.dumps({"step": 0})) == 0
    assert parse_executed_step(json.dumps({"step": 7})) == 7
    assert parse_executed_step(json.dumps({"step": -1})) is None
    assert parse_executed_step(json.dumps({"step": True})) is None
    assert parse_executed_step(json.dumps({"step": "7"})) is None


def test_three_views_select_the_newest_common_instant():
    top = [FakeFrame(1, 1_000), FakeFrame(2, 1_100)]
    left = [FakeFrame(3, 1_050), FakeFrame(4, 1_120)]
    right = [FakeFrame(5, 1_020), FakeFrame(6, 1_095)]
    selected = select_aligned_frames([top, left, right], max_skew_us=75)
    assert selected is not None
    assert [int(frame.data[0]) for frame in selected] == [2, 4, 6]
    assert view_skew_us(selected) == 25


def test_alignment_holds_excessively_skewed_observation():
    assert (
        select_aligned_frames(
            [[FakeFrame(1, 1_000)], [FakeFrame(2, 1_100)], [FakeFrame(3, 1_200)]],
            max_skew_us=75,
        )
        is None
    )


def test_untagged_views_use_newest_frame_and_state_fallback():
    selected = select_aligned_frames(
        [[FakeFrame(1, None), FakeFrame(2, None)], [FakeFrame(3, None)], [FakeFrame(4, None)]],
        max_skew_us=75,
    )
    assert selected is not None
    assert [int(frame.data[0]) for frame in selected] == [2, 3, 4]
    assert frame_capture_us(selected[0]) is None
    fallback = json.dumps({"state": _state(3.0), "seq": 4})
    state = state_from_aligned_frames(selected, fallback_raw=fallback)
    assert state is not None
    np.testing.assert_array_equal(state.values, _state(3.0))


def test_committed_frame_metadata_beats_fallback_state():
    metadata = json.dumps({"state": _state(2.0), "capture_us": 1_000, "seq": 8}).encode()
    state = state_from_aligned_frames(
        [FakeFrame(1, 1_000, metadata), FakeFrame(2, 1_000), FakeFrame(3, 1_000)],
        fallback_raw=json.dumps({"state": _state(0.0)}),
    )
    assert state is not None
    np.testing.assert_array_equal(state.values, _state(2.0))
    assert state.seq == 8
