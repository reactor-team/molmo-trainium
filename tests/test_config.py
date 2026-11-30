# Copyright (c) 2026 Reactor Technologies, Inc. All rights reserved.
"""The shipped config.yml loads and carries the serving contract. CPU only."""

from __future__ import annotations

import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def _cfg() -> dict:
    return yaml.safe_load((ROOT / "config.yml").read_text())


def test_behavior_knobs_mirror_the_gpu_sibling():
    cfg = _cfg()
    assert cfg["norm_tag"] == "yam_dual_molmoact2"
    assert cfg["num_steps"] == 10
    assert cfg["normalize_language"] is True
    assert cfg["max_view_skew_ms"] == 75


def test_engine_serves_on_device_by_default():
    assert _cfg()["engine_mode"] == "neuron"


def test_trainium_topology_is_single_core_bf16():
    serving = _cfg()["serving"]
    assert serving["logical_nc_config"] == 2
    assert serving["tp_degree"] == 1       # tp>1 is documented headroom, not enabled
    assert _cfg()["precision"] == "bf16"


def test_engine_from_config_reads_the_shipped_knobs(monkeypatch):
    # engine_from_config is pure config plumbing (no torch import at construction time).
    monkeypatch.syspath_prepend(str(ROOT))
    monkeypatch.delenv("MOLMO_ENGINE_MODE", raising=False)
    from molmoact_rt.engine import engine_from_config

    eng = engine_from_config("/weights", _cfg())
    assert eng.mode == "neuron"
    assert eng.num_steps == 10
    assert eng.normalize_language is True
