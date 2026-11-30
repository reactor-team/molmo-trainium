# Serving

The model is served warm on a single AWS Trainium3 NeuronCore via a two-halves split
declared in [`../molmoact/reactor.yaml`](../molmoact/reactor.yaml). There is no Dockerfile:
`reactor build --no-dockerfile` renders the serving image from the `build:` block (the
reactor-team/dreamzero-fast convention).

## Two halves

| half | class | role |
|------|-------|------|
| app (device-free) | `molmoact_rt.app:MolmoAct2YamApp` | robot contract: camera-view alignment, state/replan validation, one chunk out. Byte-identical contract to the GPU sibling's `serving.py`. |
| model (device) | `molmoact_rt.server:MolmoAct2YamServer` | holds the resident warm engine (`molmoact_rt/engine.py`); one call at a time. |

The app half is pure Python and runs with no accelerator. The model half binds the
NeuronCore and holds the compiled pipeline resident between calls.

## Configuration

Behavior and topology knobs are in [`../molmoact/config.yml`](../molmoact/config.yml) and
passed to both halves:

- **behavior** (mirrors the GPU sibling): `norm_tag`, `num_steps`, `normalize_language`,
  `max_view_skew_ms`.
- **engine**: `engine_mode` (`neuron` warm on-device, or `reference` CPU fp32). Overridable at
  runtime with `MOLMO_ENGINE_MODE`.
- **Trainium topology / precision**: `serving.logical_nc_config` (LNC2), `serving.tp_degree`
  (1 core serves the ~5.44B dense model warm; tp>1 is documented headroom, not enabled),
  `precision: bf16`.

## Engine

`molmoact_rt/engine.py` exposes one interface with two interchangeable modes:

- `reference` — CPU fp32 oracle, correct everywhere, ~2–4 s/call.
- `neuron` — compiled NeuronCore graphs (`torch.compile(backend="neuron")`), bf16 matmuls,
  warm p50 ≈ 383 ms/call. The flow-matching noise is pinned CPU-side so matched-noise
  behavior is exactly reproducible against the oracle.

The compiled path needs the AWS Neuron SDK (`torch-neuronx` / `neuronx-cc`) from an AWS Neuron
environment (bring-your-own; see the README "Run it" section).
