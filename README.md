# molmo-trainium

A serving port of Ai2's [MolmoAct2-BimanualYAM](https://huggingface.co/allenai/MolmoAct2-BimanualYAM)
to AWS Trainium.

This is a serving port, not a new model. It runs the upstream checkpoint unchanged on a
Trainium3 NeuronCore instead of a GPU. The weights are not modified, retrained, or quantized
away from their behavior; the model is compiled to NeuronCore graphs
(`torch.compile(backend="neuron")`) and served warm.

## What it is

The policy takes three synchronized RGB camera views (top, left, right), a 14-value bimanual
joint state, and a natural-language task. It returns one chunk of 30 absolute joint poses
(14 values each) in robot scale per call. Inference is continuous-action only
(`enable_depth_reasoning=False`, 10 flow-matching steps). One session runs one call at a time.

The package (`molmoact/`) has two halves:

- **`molmoact_hf/`** — the MolmoAct2 architecture. These are the upstream model-code files,
  vendored byte-identically from the checkpoint (see [License & attribution](#license--attribution)).
  We do not edit them.
- **`molmoact_rt/`** — the Trainium runtime layer. This is our code: the inference engine
  (`engine.py`, with a CPU reference mode and a compiled Neuron mode) and the two-process
  serving split (a device-free app half that holds the robot contract, and a model half that
  holds the resident warm engine). See [`docs/serving.md`](docs/serving.md).

## Inputs and outputs

| field | shape / type | notes |
|-------|--------------|-------|
| images | 3 × RGB | fixed order `[top, left, right]` |
| state | 14 floats | left joints 0–5, left gripper, right joints 0–5, right gripper |
| task | string | natural-language instruction |
| **action** | `[30, 14]` | 30-step absolute-joint chunk, robot scale; `norm_tag = yam_dual_molmoact2` |

The same engine also serves the Franka single-arm
[`allenai/MolmoAct2-LIBERO`](https://huggingface.co/allenai/MolmoAct2-LIBERO) checkpoint
(`norm_tag=libero`, 8-D proprio, 2 cameras, `[10, 7]` delta-EEF); see
[`client/sim/libero_eval.py`](client/sim/libero_eval.py).

## Engine modes

- **`reference`** — CPU fp32. The behavioral oracle, correct everywhere, ~2–4 s per call. No
  Neuron dependencies; runs anywhere.
- **`neuron`** — the compiled Trainium path (bf16 matmuls). Warm p50 ≈ 383 ms, p99 ≈ 408 ms
  per call. First call compiles (≈ 60 s), then the NEFFs are cached.

With matched flow-matching noise the `neuron` path reproduces the fp32 `reference` chunk to
max|Δ| = 0.0113, within the 0.02 bf16 tolerance. bf16 on device is behaviorally within that
gate, not bit-identical to fp32. Measured on a `trn3.48xlarge` NeuronCore. See
[`docs/benchmarking.md`](docs/benchmarking.md).

## Run it

Bring your own Neuron environment. This repo does not ship or pin an AWS Neuron base image.
The AWS Neuron SDK (`torch-neuronx` / `neuronx-cc`) is distributed by Amazon under its own
terms. Supply it yourself, either as a base image you pass to the build or by running on a
Trainium host that already has the Neuron SDK from AWS's Neuron pip index.

```sh
cd molmoact

# 1. Download the checkpoint into ./weights. You accept the model's Hugging Face license
#    terms by downloading it.
hf download allenai/MolmoAct2-BimanualYAM --local-dir weights

# 2. Build the image on top of your Neuron base. There is no Dockerfile; reactor renders
#    the image from the build block of reactor.yaml.
reactor build --no-dockerfile --base-image <your-aws-neuron-dlc>

# 3. Serve it warm on the Trainium host.
reactor run
```

No Trainium? The CPU `reference` engine runs anywhere with no Neuron dependencies (see below).

## Use it

```python
from molmoact_rt.engine import MolmoAct2Engine

engine = MolmoAct2Engine("<weights-dir>", mode="reference")  # or mode="neuron" on a Neuron host
engine.load()

action = engine.predict(
    images=[top, left, right],          # 3 × HxWx3 uint8, fixed order
    state=state_14,                     # 14 floats
    task="pick up the red block and hand it over",
)                                       # -> [30, 14] absolute-joint chunk
```

Run this from the `molmoact/` directory so `molmoact_rt` is importable. The serving contract
(tracks, state, outbound messages) is in [`docs/serving.md`](docs/serving.md).

## Evaluation

The Neuron engine drives the simulated bimanual YAM in a closed loop (render → `[30,14]` →
`step_joints` → physics → next frame) at in-loop p50 ≈ 383 ms per call. Six episodes across
three tasks and two seeds:

![Trainium closed-loop YAM rollouts](docs/trainium_yam_grid.png)

Task success on this scene is low and labeled visual-OOD: the synthetic-texture sim is not the
real-cell camera appearance the policy trained on. This measures the port's wiring and latency,
not real-world task success. The `allenai/MolmoAct2-LIBERO` checkpoint runs closed-loop through
the LIBERO simulator on the same engine. Details and framing are in
[`docs/benchmarking.md`](docs/benchmarking.md).

## Development

```sh
cd molmoact
make lint
```

## Contributing

See [`CONTRIBUTING.md`](CONTRIBUTING.md). Commits are signed off (DCO).

## License & attribution

This port's code is licensed under Apache-2.0 (see [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE)).
Copyright (c) 2026 Reactor Technologies, Inc.

The checkpoints are not redistributed here. The bimanual-YAM weights
(`allenai/MolmoAct2-BimanualYAM`) and the LIBERO weights (`allenai/MolmoAct2-LIBERO`) must be
downloaded from their original Hugging Face pages under the terms attached there. This code
license does not cover those model assets.

Third-party components keep their own licenses:

- **MolmoAct2** — [Ai2](https://github.com/allenai/molmoact2), Apache-2.0
  (*MolmoAct2: Action Reasoning Models for Real-world Deployment*,
  [arXiv:2605.02881](https://arxiv.org/abs/2605.02881)). `molmoact/molmoact_hf/` vendors the
  six remote-code files byte-identically from `allenai/MolmoAct2-BimanualYAM` at commit
  `8dcbed66f2380e4393189c303ea72488eb9e63c2`. Only `molmoact/molmoact_hf/__init__.py` is our
  code: it registers the vendored classes with Transformers so loading never executes files
  from a weight snapshot. Upstream headers are preserved.
- **LIBERO** ([repo](https://github.com/Lifelong-Robot-Learning/LIBERO), MIT,
  [arXiv:2306.03310](https://arxiv.org/abs/2306.03310)), **robosuite** (MIT) and **MuJoCo**
  (Apache-2.0) — used by `client/sim/libero_eval.py`, installed as dependencies, not vendored.
- **AWS Neuron SDK** — distributed by Amazon under its own terms, not redistributed here. The
  Neuron runtime is bring-your-own (see [Run it](#run-it)).
