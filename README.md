# MolmoAct2 BimanualYAM · Trainium

**Ai2's [MolmoAct2](https://github.com/allenai/molmoact2) vision-language-action policy,
fine-tuned for bimanual YAM control (~5.44B dense VLA), served warm on a single AWS
Trainium3 NeuronCore.**

[Model card](#model-card) · [Run it](#run-it) · [Use it](#use-it) · [Evaluation](#evaluation) ·
[Development](#development) · [License](#license--attribution) · [Open-source status](OPEN_SOURCE.md)

This is a **serving port**, not a new model. It runs the upstream
[`allenai/MolmoAct2-BimanualYAM`](https://huggingface.co/allenai/MolmoAct2-BimanualYAM)
checkpoint unchanged, as compiled NeuronCore graphs (`torch.compile(backend="neuron")`)
instead of on a GPU. It consumes three synchronized RGB camera views (top, left, right), a
raw 14-value robot state and a natural-language task, and emits one 30-step × 14-value
absolute joint-pose chunk in robot scale per policy call. Continuous action inference only
(`enable_depth_reasoning=False`, `num_steps=10`); one session, one call at a time.

The package is split into two halves: a **device-free app half** that holds the robot
contract (camera-view alignment, state/replan validation) and a **model half** that holds
the resident warm engine. The app half is byte-identical to the GPU sibling's `serving.py`;
the model half runs the compiled Neuron pipeline.

## Model card

### Inputs / outputs (bimanual-YAM contract)

| field | shape / type | notes |
|-------|--------------|-------|
| images | 3 × RGB | fixed order `[top, left, right]` |
| state | 14 floats | left joints 0–5, left gripper, right joints 0–5, right gripper |
| task | string | natural-language instruction |
| **action** | `[30, 14]` | 30-step absolute-joint chunk, robot scale; `norm_tag = yam_dual_molmoact2` |

The engine is generalized: the same Neuron wiring also serves the Franka single-arm
[`allenai/MolmoAct2-LIBERO`](https://huggingface.co/allenai/MolmoAct2-LIBERO) checkpoint
(`norm_tag=libero`, 8-D proprio, 2 cameras, `[10, 7]` delta-EEF) — see `sim/libero_eval.py`.

### Engine modes

- **`reference`** — CPU fp32, the behavioral oracle (always correct, ~2–4 s/call). Runs anywhere.
- **`neuron`** — the compiled Trainium path (bf16 matmuls), warm **p50 ≈ 383 ms / p99 ≈ 408 ms**
  per call (cold compile ≈ 60 s, then cached).

### Correctness & latency

Verified on a `trn3.48xlarge` NeuronCore. With matched flow-matching noise, the Neuron
pipeline reproduces the fp32 CPU oracle's `[30, 14]` chunk to **max|Δ| = 0.0113 ≤ 0.02**
(bf16 tolerance; `tests/test_gate.py`).

| | value |
|---|---|
| behavioral gate (neuron vs fp32 oracle) | max\|Δ\| = 0.0113 (≤ 0.02) |
| warm latency | p50 ≈ 383 ms · p99 ≈ 408 ms |
| cold compile | ≈ 60 s (then cached) |

### Limitations

- bf16 on device is lossless within the 0.02 behavioral gate, not bit-identical to fp32.
- One session, one call at a time (resident warm engine).
- The YAM simulation scene used for closed-loop validation is **visual out-of-distribution**;
  it validates the port's wiring and latency, not real-world task success (see
  [Evaluation](#evaluation) and [`docs/benchmarking.md`](docs/benchmarking.md)).

## Pipeline

```
raw obs ─ processor + embed (host) ─ ViT+adapter (device) ─ text backbone prefill 36L→KV (device)
        └ action-expert: context proj from KV (device) ─ 10 Euler flow steps, cross-attn (device) ─ [30,14]
```

The three heavy regions (vision, the 36-block Qwen3-style text backbone → per-layer KV, and
the 36-layer flow-matching action expert) run as compiled NeuronCore graphs in bf16; the KV
stays on-device between the backbone and the action expert, and the flow noise is pinned
CPU-side so matched-noise behavior is exactly reproducible. See [`docs/serving.md`](docs/serving.md).

## Run it

Weights are **not** shipped in this repo (see [License & attribution](#license--attribution)).

**Bring your own Neuron env.** This repo does not ship or pin an AWS Neuron base image —
the AWS Neuron SDK (`torch-neuronx` / `neuronx-cc`) is distributed by Amazon under its own
terms. You supply the Neuron runtime, either as a base image you pass to the build, or by
running on a Trainium host that already has the Neuron SDK installed from AWS's Neuron pip
index.

```bash
# 1. Fetch the checkpoint (you accept the model's HF license terms by downloading).
scripts/download_weights.sh          # allenai/MolmoAct2-BimanualYAM

# 2. Build on top of YOUR Neuron base (no Dockerfile — rendered from reactor.yaml's build block).
reactor build --no-dockerfile --base-image <your-aws-neuron-dlc>

# 3. Serve warm on a Trainium host.
reactor run --weights <weights-dir>
```

On a Trainium host that already has the Neuron SDK, you can skip the base image and run the
`neuron` engine directly against your environment. No Trainium at all? The CPU fp32
**reference** engine runs anywhere with no Neuron deps — see [Use it](#use-it).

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

A runnable one-call example is in [`client/predict_client.py`](client/predict_client.py):

```bash
python client/predict_client.py --weights <weights-dir>              # CPU reference
python client/predict_client.py --weights <weights-dir> --mode neuron # Trainium
```

## Evaluation

**Closed-loop on Trainium (bimanual YAM sim).** The Neuron engine drives the simulated
bimanual YAM in a true closed loop (render → `[30,14]` → `step_joints` → physics → next
frame) at in-loop p50 ≈ 383 ms/call. Six episodes across three tasks × two seeds:

![Trainium closed-loop YAM rollouts](docs/trainium_yam_grid.png)

Full grid video: [`results/trainium_yam_grid_2x3.mp4`](results/trainium_yam_grid_2x3.mp4).
Task success on the synthetic-texture YAM scene is low and labeled **visual-OOD** — the
scene is not the real-cell camera appearance the policy trained on. This is a
distribution-shift result, **not** a port defect.

**LIBERO (Franka single-arm).** `allenai/MolmoAct2-LIBERO` run closed-loop through the
LIBERO simulator via the same engine. See [`docs/benchmarking.md`](docs/benchmarking.md) for
checkpoint, suites, and the on-device-vs-reference / reimplemented-harness framing. The paper's
headline 97.2% is the upstream full-protocol number.

Benchmarking details: [`docs/benchmarking.md`](docs/benchmarking.md). Serving internals:
[`docs/serving.md`](docs/serving.md).

## Development

```bash
make test     # CPU: serving contract, structure, config, two-halves
make lint

# On a trn3 host, the opt-in on-device behavioral gate:
MOLMO_RUN_DEVICE_GATE=1 pytest tests/test_gate.py -q
```

## Contributing

See [`CONTRIBUTING.md`](CONTRIBUTING.md). Commits are signed off (DCO).

## License & attribution

This port's code is licensed under **Apache-2.0** (see [`LICENSE`](LICENSE) and
[`NOTICE`](NOTICE)). Copyright (c) 2026 Reactor Technologies, Inc.

**Checkpoints are NOT redistributed here.** The bimanual-YAM policy weights
(`allenai/MolmoAct2-BimanualYAM`) and the LIBERO policy weights (`allenai/MolmoAct2-LIBERO`)
must be downloaded from their original Hugging Face pages under the terms attached there.
This code license is not a substitute for the terms on those model assets.

Third-party components (each keeps its own license):

- **MolmoAct2** — [Ai2](https://github.com/allenai/molmoact2), Apache-2.0
  (*MolmoAct2: Action Reasoning Models for Real-world Deployment*,
  [arXiv:2605.02881](https://arxiv.org/abs/2605.02881)). `molmoact_hf/` vendors the
  six remote-code files byte-identically from `allenai/MolmoAct2-BimanualYAM` at immutable
  commit `8dcbed66f2380e4393189c303ea72488eb9e63c2`; only `molmoact_hf/__init__.py` is Reactor
  code (it registers the vendored classes with Transformers so loading never executes files
  from a weight snapshot). Upstream headers are preserved.
- **LIBERO** ([repo](https://github.com/Lifelong-Robot-Learning/LIBERO), MIT,
  [arXiv:2306.03310](https://arxiv.org/abs/2306.03310)), **robosuite** (MIT) and **MuJoCo**
  (Apache-2.0) — used by `sim/libero_eval.py`, installed as dependencies, not vendored.
- **AWS Neuron SDK / Trainium DLC** — distributed by Amazon under its own terms; **not**
  redistributed here. The Neuron runtime is **bring-your-own** (see [Run it](#run-it)).

## Open-source status

This standalone repo has been **prepared** for open source but is currently **private**.
Resolved for release: checkpoint licensing (cleared — keep the download hook), the Neuron
base image (**bring-your-own**, nothing proprietary shipped), and the copyright/org
(Reactor). Before this is made **public**, work through [`OPEN_SOURCE.md`](OPEN_SOURCE.md) for
the one remaining human item: confirming the `sim/` (praxis-sim) provenance is cleared for
public release.
