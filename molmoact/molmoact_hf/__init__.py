# Copyright (c) 2026 Reactor Technologies, Inc. All rights reserved.
"""Vendored MolmoAct2 checkpoint code (see the "License & attribution" section of
README.md — byte-identical to the `allenai/MolmoAct2-BimanualYAM` remote-code
files at commit 8dcbed66f2380e4393189c303ea72488eb9e63c2; only this shim is ours).

Importing this package registers the MolmoAct2 classes with the transformers
Auto registries, so the processor's `AutoImageProcessor`/`AutoVideoProcessor`/
`AutoProcessor` indirection resolves to the vendored classes instead of
executing code shipped inside the weights bundle (`trust_remote_code` stays
off, `HF_HUB_OFFLINE` stays on).
"""

from __future__ import annotations

from transformers import (
    AutoConfig,
    AutoImageProcessor,
    AutoModelForImageTextToText,
    AutoProcessor,
    AutoVideoProcessor,
)

from .configuration_molmoact2 import MolmoAct2Config
from .image_processing_molmoact2 import MolmoAct2ImageProcessor
from .modeling_molmoact2 import MolmoAct2ForConditionalGeneration
from .processing_molmoact2 import MolmoAct2Processor
from .video_processing_molmoact2 import MolmoAct2VideoProcessor

# CRITICAL: transformers 5's loader re-runs `_init_weights` over every module
# after loading unless the class declares itself remote code (`cls._auto_class`
# set). MolmoAct2's `_init_weights` writes tensors in-place rather than through
# the guarded torch/transformers init functions, so for a plain local class the
# post-load init pass SILENTLY RE-RANDOMIZES every loaded weight (0 missing
# keys, garbage actions — clipped at the norm-stats q01/q99 bounds). Setting
# the auto class flips `is_remote_code()` and makes the loader honor the
# per-param `_is_hf_initialized` flags, exactly as the trust_remote_code path
# does. See transformers modeling_utils._initialize_weights (v5.3.0:2359).
MolmoAct2ForConditionalGeneration.register_for_auto_class("AutoModelForImageTextToText")

AutoConfig.register("molmoact2", MolmoAct2Config)
AutoModelForImageTextToText.register(MolmoAct2Config, MolmoAct2ForConditionalGeneration)
AutoImageProcessor.register(MolmoAct2Config, slow_image_processor_class=MolmoAct2ImageProcessor)
AutoVideoProcessor.register(MolmoAct2Config, MolmoAct2VideoProcessor)
AutoProcessor.register(MolmoAct2Config, MolmoAct2Processor)

__all__ = [
    "MolmoAct2Config",
    "MolmoAct2ForConditionalGeneration",
    "MolmoAct2ImageProcessor",
    "MolmoAct2Processor",
    "MolmoAct2VideoProcessor",
]
