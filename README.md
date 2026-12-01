<div align="center">

<!-- Placeholder banner borrowed from dreamzero-fast until this repo has its own. -->
<img src="https://inc-reactor-static.b-cdn.net/assets/repo-banners/dreamzero-fast/dreamzero-fast-dune-28b7ec0067a9.png" alt="MolmoAct2 on AWS Trainium" width="100%" />

**Ai2's MolmoAct2 bimanual policy on a single AWS Trainium3 NeuronCore: an action chunk in under 400 ms.**

[🌐 Reactor](https://reactor.inc) · [📚 Docs](https://docs.reactor.inc) · [🛠️ Client SDKs](https://github.com/reactor-team/reactor-client-sdks) · [📖 Cookbook](https://github.com/reactor-team/reactor-cookbook)

</div>

---

[MolmoAct2](https://github.com/allenai/molmoact2) is Ai2's vision-language-action model. The
[MolmoAct2-BimanualYAM](https://huggingface.co/allenai/MolmoAct2-BimanualYAM) checkpoint drives a
two-arm YAM robot: a client sends three camera views, the robot's 14 joint and gripper values and a
task instruction, and receives a chunk of 30 future poses for both arms. This repository serves that
checkpoint, unchanged, on AWS Trainium with the [Reactor Runtime](https://docs.reactor.inc/deploy).
The weights are not retrained or quantized; the heavy parts of the model are compiled to NeuronCore
graphs and kept warm between calls.

| Engine | Hardware | Time per action chunk |
|---|---|---|
| **`neuron`** (shipped `config.yml`) | 1 Trainium3 NeuronCore | **383 ms median**, 408 ms p99 |
| `reference`, fp32 PyTorch | CPU | 2–4 s |

Measured warm on a `trn3.48xlarge`, one session, one call at a time. The first call after start-up
compiles the graphs and takes about a minute; a restart that keeps the compile cache skips it. See
[benchmarking](docs/benchmarking.md).

## How it runs on Trainium

### 🧩 Three compiled regions

[`molmoact_rt/engine.py`](molmoact/molmoact_rt/engine.py) keeps the upstream inference code for
everything except the three parts that do most of the work, which it replaces with graphs compiled by
`torch.compile(backend="neuron")`:

| Region | What runs on the NeuronCore | Time per call |
|---|---|---|
| Vision | image encoder and projector | ~93 ms |
| Text backbone | the 36-layer decoder; its key/value cache stays on the device | ~109 ms |
| Action expert | context projection, then one compiled flow-matching step run 10 times | ~9 + 53 ms |

The remaining ~120 ms is image preprocessing and data movement on the host.

### 🎯 Same actions as the CPU model

Weights are stored in fp32 and the matrix multiplications run in bf16. The random noise that starts
each flow-matching run is drawn on the CPU, so the `neuron` and `reference` engines can be fed the
same noise and compared directly. With matched noise, the largest difference in the `[30, 14]` chunk
is 0.0113, under the 0.02 tolerance we set for bf16.

### 🔥 Warm between calls

The model server loads the weights and compiles the graphs once, then holds them on the NeuronCore
for the life of the process. Compiled graphs are written to `/opt/neuron-cache`; keep that directory
across restarts to skip the compile.

### 🤖 Robot logic off the accelerator

Serving is split in two processes. The app process holds the robot contract: it lines up the three
camera views by capture time, validates the state and waits for the client to ask for a new chunk.
It needs no accelerator. The model process owns the NeuronCore and only runs predictions. See
[the serving guide](docs/serving.md).

## Run it on Trainium

You need a Trainium3 host (for example a `trn3.48xlarge`) with the AWS Neuron driver, Docker, the
[`reactor` CLI](https://docs.reactor.inc/deploy) and the
[Hugging Face CLI](https://huggingface.co/docs/huggingface_hub/guides/cli):

```sh
brew install reactor-team/homebrew-tools/reactor-cli
pip install -U "huggingface_hub[cli]"
```

**1. Download the weights** into `molmoact/weights/`. Downloading them means accepting the terms on
the model's Hugging Face page.

```sh
cd molmoact
hf download allenai/MolmoAct2-BimanualYAM --local-dir weights
```

**2. Build the image.** `reactor build` renders it from the `build:` block of
[`reactor.yaml`](molmoact/reactor.yaml), on top of the public
[AWS Neuron Deep Learning Container](https://gallery.ecr.aws/neuron), which ships the Neuron SDK. It
tags the image `reactor-local/molmoact:dev`.

```sh
reactor build
```

**3. Serve it on a NeuronCore.** The container needs the Neuron device and the weights. Mount a
volume for the compile cache so only the first start compiles.

```sh
docker run --rm -i --device /dev/neuron0 -p 8080:8080 \
  -v "$PWD/weights:$PWD/weights" -e REACTOR_WEIGHTS_PATH="$PWD/weights" \
  -v molmo-neuron-cache:/opt/neuron-cache \
  -e PORT=8080 reactor-local/molmoact:dev run --port 8080
```

The model compiles its graphs on first start, which takes about a minute, then accepts a session.

**4. Drive it.** From the repository root, in a second terminal:

```sh
uv run client/policy_client.py --local
```

The client sends three camera views and the robot state, asks for a chunk and prints the actions
without executing them.

The latency above was measured on a pre-release Neuron SDK build (`torch-neuronx 2.14.3`). The image
uses the newest public container that was available, which is on an older SDK line; see
[benchmarking](docs/benchmarking.md).

### Without Trainium

`reactor run` serves the same image with the CPU `reference` engine, at 2–4 s per chunk. Use it to
try the session contract on any machine:

```sh
cd molmoact
reactor run
```

## Use it

A robot connects to a Reactor session and talks to the model through three camera tracks, three state
fields and one message:

| Direction | Name | Content |
|---|---|---|
| Video tracks | `top`, `left`, `right` | RGB cameras, always in this order |
| State | `task_description` | The task instruction. An empty task never produces actions. |
| State | `state_json` | `{"state": [...14 values], "capture_us": int, "seq": int}`: left arm joints 0–5 in radians, left gripper 0–1, right arm joints 0–5, right gripper 0–1 |
| State | `executed_step_json` | `{"step": int}`. Each increase asks for one new chunk. |
| Message | `action_prediction` | `action`: 30 rows of 14 absolute targets, in the same order as the state |

The preferred way to send the robot state is as metadata on each video frame, with the same capture
time on all three frames of one observation; `state_json` is the fallback. The model waits until all
three cameras have a fresh frame within 75 ms of each other. [The serving guide](docs/serving.md)
covers the rest, including the `prediction_failed` message and the `reset` event.

To call the model without a session, use the engine directly from the `molmoact/` directory:

```python
from molmoact_rt.engine import MolmoAct2Engine

engine = MolmoAct2Engine("weights", mode="neuron")  # mode="reference" runs on CPU
engine.load()

action = engine.predict(
    images=[top, left, right],  # three H×W×3 uint8 arrays
    state=state,                # 14 floats
    task="pick up the red block and hand it over",
)                               # [30, 14] absolute joint targets
```

The same engine also runs the single-arm
[MolmoAct2-LIBERO](https://huggingface.co/allenai/MolmoAct2-LIBERO) checkpoint (two cameras, 8 state
values, `[10, 7]` actions); see [`client/sim/libero_eval.py`](client/sim/libero_eval.py).

## Deploy on Reactor

No Trainium of your own? [Reactor](https://reactor.inc) serves this model on Trainium3 as a hosted
endpoint. The manifest in [`reactor.yaml`](molmoact/reactor.yaml) already requests one
`AWS_TRAINIUM_3`; with a Reactor account, publish and deploy it from `molmoact/`:

```sh
reactor model publish
reactor model deploy
```

The client then connects without `--local`. See the [deploy docs](https://docs.reactor.inc/deploy).

## Simulation

[`client/sim/`](client/sim/) drives the model in closed loop in two simulators.

**LIBERO.** In a GPU reference run, not on Trainium, the LIBERO checkpoint completes 98.6% of the
spatial suite and 100% of the object suite with our evaluation script. These are not the paper's
full-protocol numbers. One successful episode per task:

<img src="docs/libero_success_grid.png" alt="MolmoAct2-LIBERO, one successful episode per task in the LIBERO spatial and object suites" width="640">

[Full grid video](docs/libero_grid_spatial_object_5x4.mp4)

**Bimanual YAM.** The `neuron` engine drives a simulated YAM at the same 383 ms per call. The simulated
scene does not look like the real cell the policy was trained in, so task success there is low; this
run checks the wiring and the latency, not real-world performance.

## Development

```sh
cd molmoact
make lint
```

## Contributing

Contributions are welcome. See [`CONTRIBUTING.md`](CONTRIBUTING.md).

## License

The code is licensed under the [Apache License 2.0](LICENSE); see also [`NOTICE`](NOTICE).

The checkpoints are not included. Download
[MolmoAct2-BimanualYAM](https://huggingface.co/allenai/MolmoAct2-BimanualYAM) and
[MolmoAct2-LIBERO](https://huggingface.co/allenai/MolmoAct2-LIBERO) from Hugging Face under the terms
on their pages; this license does not cover them.

Third-party code keeps its own license:

- **MolmoAct2** by [Ai2](https://github.com/allenai/molmoact2), Apache-2.0
  ([arXiv:2605.02881](https://arxiv.org/abs/2605.02881)). [`molmoact/molmoact_hf/`](molmoact/molmoact_hf/)
  holds the six model-code files from `allenai/MolmoAct2-BimanualYAM` at commit
  `8dcbed66f2380e4393189c303ea72488eb9e63c2`, unmodified and with their headers. Only its
  `__init__.py` is ours: it registers those classes with Transformers so loading never runs code from
  a downloaded snapshot.
- **LIBERO** ([repo](https://github.com/Lifelong-Robot-Learning/LIBERO), MIT,
  [arXiv:2306.03310](https://arxiv.org/abs/2306.03310)), **robosuite** (MIT) and **MuJoCo**
  (Apache-2.0) are installed as dependencies by the simulation scripts, not included.
- **AWS Neuron SDK and Deep Learning Containers**: the image is built on a public AWS Neuron
  container. That container and the Neuron SDK in it are © Amazon.com, Inc. or its affiliates, under
  Amazon's license terms, and are not relicensed here.
