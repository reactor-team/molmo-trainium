# Copyright (c) 2026 Reactor Technologies, Inc. All rights reserved.
"""The OSS package matches the dreamzero-fast layout + ships the two-halves closure. CPU only."""

from __future__ import annotations

import ast
import sys
from pathlib import Path

import yaml

#: Flat standalone repo — ROOT == REPO == the repo root (tests/ is one level down).
ROOT = Path(__file__).resolve().parent.parent
REPO = ROOT
sys.path.insert(0, str(ROOT))

#: The six checkpoint files vendored byte-identically; __init__.py is Reactor code.
VENDORED = (
    "configuration_molmoact2.py",
    "image_processing_molmoact2.py",
    "inference.py",
    "modeling_molmoact2.py",
    "processing_molmoact2.py",
    "video_processing_molmoact2.py",
)


def test_reactor_yaml_is_a_trainium_two_halves_spec():
    spec = yaml.safe_load((ROOT / "reactor.yaml").read_text())
    assert spec["$schema"] == "reactor/v2"
    assert spec["model"]["name"] == "molmoact2-bimanual-yam-trainium"
    assert spec["runtime"]["resources"]["gpu"]["type"] == "AWS_TRAINIUM_3"
    # Two-halves: an app role plus a model-server role (GPU bimanual-YAM pattern).
    assert spec["runtime"]["import"] == "molmoact_rt.app:MolmoAct2YamApp"
    assert spec["runtime"]["model_server"]["import"] == "molmoact_rt.server:MolmoAct2YamServer"
    # No Dockerfile — the image is rendered from the build block (dreamzero-fast pattern).
    assert str(spec["build"]["runtime_version"]) == "3.11.4"
    assert not (ROOT / "Dockerfile").exists()
    assert not (REPO / "Dockerfile").exists()


def test_package_layout_matches_dreamzero_mold():
    # Flat standalone repo: spec + code + tooling + docs all at the repo root.
    for f in ("reactor.yaml", "config.yml", "requirements.txt", "ruff.toml", "pytest.ini",
              "Makefile"):
        assert (ROOT / f).is_file(), f
    for f in ("README.md", "LICENSE", "NOTICE", "CONTRIBUTING.md", "OPEN_SOURCE.md",
              ".gitignore"):
        assert (REPO / f).is_file(), f
    assert (REPO / "client" / "predict_client.py").is_file()
    assert (REPO / "docs").is_dir()
    assert (REPO / "results").is_dir()


def test_internal_infra_is_stripped():
    # The private serving infra must not ship (dreamzero-fast ships no Dockerfile/entrypoints).
    for f in ("Dockerfile", "kicker.sh", "launcher_tp.py", "stage-weights.sh",
              "deployment.yaml", "requirements-serve.txt", ".env.example"):
        assert not (ROOT / f).exists(), f
        assert not (REPO / f).exists(), f


def test_two_halves_package_is_complete():
    pkg = ROOT / "molmoact_rt"
    for f in ("__init__.py", "app.py", "server.py", "engine.py", "serving.py", "types.py"):
        assert (pkg / f).is_file(), f


def test_checkpoint_model_code_is_vendored():
    hf = ROOT / "molmoact_hf"
    assert (hf / "__init__.py").is_file()
    for f in VENDORED:
        assert (hf / f).is_file(), f


def test_ruff_excludes_every_vendored_file():
    text = (ROOT / "ruff.toml").read_text()
    for f in VENDORED:
        assert f"molmoact_hf/{f}" in text, f


def test_device_modules_parse_without_a_device():
    # app.py/server.py/engine.py import reactor_runtime / torch_neuronx; parse the structure only.
    for f in ("molmoact_rt/app.py", "molmoact_rt/server.py", "molmoact_rt/engine.py"):
        ast.parse((ROOT / f).read_text())


def test_no_weights_committed():
    # The download hook pattern: no checkpoint shards in the tree.
    for pat in ("*.safetensors", "*.pt", "*.pth", "*.bin"):
        assert not list(REPO.rglob(pat)), pat
