<div align="center">

<!-- Placeholder banner borrowed from dreamzero-fast until this repo has its own. -->
<img src="https://inc-reactor-static.b-cdn.net/assets/repo-banners/dreamzero-fast/dreamzero-fast-dune-28b7ec0067a9.png" alt="MolmoAct2 on AWS Trainium" width="100%" />

**Ai2's MolmoAct2 bimanual policy on a single AWS Trainium3 NeuronCore: an action chunk in under 400 ms.**

[🌐 Reactor](https://reactor.inc) · [📚 Docs](https://docs.reactor.inc) · [🛠️ Client SDKs](https://github.com/reactor-team/reactor-client-sdks) · [📖 Cookbook](https://github.com/reactor-team/reactor-cookbook)

</div>

---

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

## Deploy on Reactor

The model is deployed on [Reactor](https://reactor.inc), which serves it on an AWS Trainium3
NeuronCore (`AWS_TRAINIUM_3` in [`molmoact/reactor.yaml`](molmoact/reactor.yaml)).

**Prerequisites:**

- A Reactor account.
- **The Reactor CLI:**
  ```sh
  brew install reactor-team/homebrew-tools/reactor-cli
  ```
- **The Hugging Face CLI** for the weights: `pip install -U "huggingface_hub[cli]"`.
- Docker, to build the image.

```sh
cd molmoact

# 1. Download the checkpoint into ./weights. You accept the model's Hugging Face license
#    terms by downloading it.
hf download allenai/MolmoAct2-BimanualYAM --local-dir weights

# 2. Build the image, push it and upload the weights as a release. The model name and
#    version come from reactor.yaml.
reactor model publish --weights weights

# 3. Deploy that release.
reactor model deploy
```

The image builds on the public AWS Neuron Deep Learning Container for Trainium / Inferentia,
from the [Amazon ECR Public Gallery](https://gallery.ecr.aws/neuron). The Neuron SDK
(`torch-neuronx` / `neuronx-cc` / `nki`) ships inside that base; the exact tag is pinned as
`build.base_image` in [`molmoact/reactor.yaml`](molmoact/reactor.yaml). Our measurements were
taken on an internal pre-GA build that runs ahead of public GA (`torch 2.14` /
`torch-neuronx 2.14.3` / `nki 0.7.0b1`); see [`docs/benchmarking.md`](docs/benchmarking.md) for
the gap.

### Connecting a client

A robot connects to the deployed model with one of the
[Reactor client SDKs](https://github.com/reactor-team/reactor-client-sdks) and exchanges:

| Direction | Name | Content |
|---|---|---|
| Video tracks (in) | `top`, `left`, `right` | The three RGB cameras. |
| State (in) | `task_description` | The task instruction. An empty task never produces actions. |
| State (in) | `state_json` | `{"state": [14 floats], "capture_us": int, "seq": int}`: left arm joints 0–5 in radians, left gripper (0 closed, 1 open), right arm joints 0–5, right gripper. |
| State (in) | `executed_step_json` | `{"step": int}`. Each increase asks for one new chunk; it must start at 0 or above and always go up. |
| Message (out) | `action_prediction` | `action`: 30 rows of 14 absolute targets, in the same order as the state. |
| Message (out) | `prediction_failed` | `code` (`timeout`, `busy`, `rejected` or `invalid_input`) and `reason`. The model retries shortly. |
| Event (in) | `reset` | Drops the camera history and the step count; the next chunk waits for fresh frames on all three cameras. |

The robot state can also travel as metadata on each video frame, with the same capture time on
all three frames of one observation; `state_json` is then the fallback. The model waits until all
three cameras have a fresh frame captured within 75 ms of each other
(`max_view_skew_ms` in [`config.yml`](molmoact/config.yml)).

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

Run this from the `molmoact/` directory so `molmoact_rt` is importable.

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
