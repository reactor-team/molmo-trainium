# Copyright (c) 2026 Reactor Technologies, Inc. All rights reserved.
"""Place the model directory on sys.path for CPU-only tests."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
