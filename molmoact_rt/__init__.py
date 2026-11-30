# Copyright (c) 2026 Reactor Technologies, Inc. All rights reserved.
"""MolmoAct2-BimanualYAM on Trainium -- two-halves serving package.

- app half (device-free robot contract): :mod:`molmoact_rt.app`, :mod:`molmoact_rt.serving`,
  :mod:`molmoact_rt.types`
- model half (resident warm on a NeuronCore): :mod:`molmoact_rt.server` +
  :mod:`molmoact_rt.engine` (the compiled Neuron pipeline / CPU reference)
"""
