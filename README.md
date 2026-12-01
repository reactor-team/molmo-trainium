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
  per call. First call compiles (≈ 60 s), then the NEFFs are cached. This path depends on
  **TorchNeuron** (the eager `neuron` device + `torch.compile(backend="neuron")`), which is
  **public beta** in AWS Neuron SDK 2.33+ — treat it as a beta dependency. The CPU `reference`
  engine and the sim drivers do not use TorchNeuron and are unaffected.

With matched flow-matching noise the `neuron` path reproduces the fp32 `reference` chunk to
max|Δ| = 0.0113, within the 0.02 bf16 tolerance. bf16 on device is behaviorally within that
gate, not bit-identical to fp32. Measured on a `trn3.48xlarge` NeuronCore. This was reproduced
end-to-end on the pinned **public** TorchNeuron DLC (below) on a `trn3.48xlarge` NeuronCore:
BimanualYAM max|Δ| = 0.0084 ≤ 0.02, in-loop neuron latency p50 ≈ 365 ms. See
[`docs/benchmarking.md`](docs/benchmarking.md).

## Run it

The image builds on the public AWS Neuron **TorchNeuron** Deep Learning Container from the
[Amazon ECR Public Gallery](https://gallery.ecr.aws/neuron/torch-neuronx). TorchNeuron
([`aws-neuron/torch-neuronx`](https://github.com/aws-neuron/torch-neuronx)) is the native
PyTorch backend for Trainium: it adds the eager `neuron` device and the
`torch.compile(backend="neuron")` path this engine uses, and it supports Trainium3. It went
public beta in **AWS Neuron SDK 2.33** ([announcement](https://aws.amazon.com/about-aws/whats-new/2026/10/aws-announce-neuron-2-33-0/)).
The exact tag is pinned as `build.base_image` in [`molmoact/reactor.yaml`](molmoact/reactor.yaml):

```
public.ecr.aws/neuron/torch-neuronx:2.14.3.1-neuronx-py314-sdk2.34.0-ubuntu26.04
```

This is the public GA of the stack we measured against (`torch 2.14` / `torch-neuronx 2.14.3`).
Verified on a `trn3.48xlarge`: `python -m torch_neuronx.collect_env` reports
`device usable from torch: yes`, and `mode="neuron"` runs the compiled path on the NeuronCore
(gate above). Earlier `pytorch-inference-neuronx` DLCs ship the *archived XLA* `torch-neuronx`
(PyTorch/XLA), which has no eager `neuron` device and whose runtime did not enable Trainium3 —
use the TorchNeuron image above for the compiled on-device path.

**Prerequisites** (all public):

- **Python** — the local CPU `reference` engine runs on Python 3.12+; the Trainium DLC above is
  Python 3.14 (its `python_version` pin in `reactor.yaml`).
- **The Reactor CLI**, which drives the build/serve. It is public. On macOS install it with
  Homebrew:
  ```sh
  brew install reactor-team/homebrew-tools/reactor-cli
  ```
  On Linux (no Homebrew) grab the release tarball and put the binary on your `PATH`:
  ```sh
  curl -fsSL https://releases.reactor.inc/reactor-cli/v1.20261201.18/reactor-cli_v1.20261201.18_linux-amd64.tar.gz \
    | tar -xz && sudo install reactor /usr/local/bin/reactor
  ```
  `reactor build` and `reactor run` are local (BuildKit + your Docker daemon) and need no
  Reactor account; only `reactor model deploy` talks to the platform.
- **The Hugging Face CLI** for the weights step: `pip install "huggingface_hub>=1.3,<2"`.
  (The `hf` command ships with `huggingface_hub` 1.x; do not use `-U` or the removed `[cli]`
  extra — upgrading past 2.0 breaks `transformers==5.3.0`, which requires `huggingface-hub<2`.)

```sh
cd molmoact

# 1. Download the checkpoint into ./weights. You accept the model's Hugging Face license
#    terms by downloading it.
hf download allenai/MolmoAct2-BimanualYAM --local-dir weights

# 2. Build the image. There is no Dockerfile; reactor renders it from the build block of
#    reactor.yaml, FROM the public AWS Neuron DLC pinned there, and installs requirements.txt.
reactor build

# 3. Serve it. See the note below on local vs on-device Trainium serving.
reactor run
```

`reactor build` installs [`molmoact/requirements.txt`](molmoact/requirements.txt), which is
already set up for the TorchNeuron DLC: it pulls the DLC-matched `torch==2.14.0` /
`torchvision==0.29.2+cpu` from the PyTorch CPU index (`--extra-index-url
https://download.pytorch.org/whl/cpu`, wired into the file) and installs `torchao` so
`transformers` imports cleanly on the DLC. No extra steps are needed. Installing the deps by
hand (e.g. running the image directly) is the same one line — from `molmoact/`:

```sh
pip install -r requirements.txt   # picks up the CPU index + torchvision==0.29.2+cpu + torchao
```

**Local serving vs on-device Trainium.** `reactor run` exposes NVIDIA GPUs (`--gpus`) but has
no documented NeuronCore (`/dev/neuron*`) passthrough, so a local `reactor run` serves the CPU
`reference` engine. To serve the compiled `neuron` path on a NeuronCore, deploy through the
Reactor platform (`reactor model deploy`, which schedules `AWS_TRAINIUM_3`) or run the image by
hand with the Neuron devices mounted (`docker run --device /dev/neuron0 ...`). No Trainium at
all? The CPU `reference` engine runs anywhere with no Neuron dependencies (see below).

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

The same engine runs the Franka single-arm `allenai/MolmoAct2-LIBERO` checkpoint closed-loop
through the LIBERO simulator. On the GPU Franka LIBERO run it scores **spatial 98.6%** and
**object 100%** — one SUCCESS episode per task across the spatial and object suites:

![MolmoAct2-LIBERO — GPU Franka LIBERO, spatial 98.6% / object 100%](docs/libero_success_grid.png)

[Full grid clip — 20 tiles, all SUCCESS ›](docs/libero_grid_spatial_object_5x4.mp4)

The bimanual YAM checkpoint also drives the simulated YAM in a closed loop (render → `[30,14]`
→ `step_joints` → physics → next frame) at in-loop p50 ≈ 383 ms per call. Task success on that
synthetic-texture scene is low and labeled visual-OOD — the sim is not the real-cell camera
appearance the policy trained on — so it validates the port's wiring and latency, not
real-world task success. Details and framing are in [`docs/benchmarking.md`](docs/benchmarking.md).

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
- **AWS Neuron SDK & Deep Learning Containers** — the image builds FROM a public AWS Neuron
  DLC (`public.ecr.aws/neuron/...`) from the
  [Amazon ECR Public Gallery](https://gallery.ecr.aws/neuron). The base container and the
  Neuron SDK it ships (`torch-neuronx` / `neuronx-cc` / `nki`) are © Amazon.com, Inc. or its
  affiliates, distributed by Amazon under their own license terms and not relicensed here.
  See [`NOTICE`](NOTICE).
