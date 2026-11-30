# Copyright (c) 2026 Reactor Technologies, Inc. All rights reserved.
.PHONY: lint

# Lint the runtime layer and the sim harness. The vendored molmoact_hf/ files are
# upstream code and are not linted (see ../CONTRIBUTING.md).
lint:
	uv run --with ruff ruff check molmoact_rt ../client/sim
	uv run --with ruff ruff format --check molmoact_rt ../client/sim
