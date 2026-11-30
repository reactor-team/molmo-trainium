# Copyright (c) 2026 Reactor Technologies, Inc. All rights reserved.
.PHONY: test lint

# CPU-only: serving contract, structure, config, two-halves. No GPU/Trainium or weights.
# (The on-device behavioral gate is opt-in: MOLMO_RUN_DEVICE_GATE=1 pytest tests/test_gate.py)
test:
	uv run --python 3.12 --with reactor-runtime==3.11.4 --with pytest --with pyyaml --with numpy --with pillow pytest

lint:
	uv run --with ruff ruff check molmoact_rt sim tests client
	uv run --with ruff ruff format --check molmoact_rt sim tests client
