# Open-source preparation manifest

This is a **standalone** repository prepared for open source. It is currently **private**
(`github.com/reactor-team/molmo-trainium-oss`), so this content is safe to push here as PREP.
This file is the checklist for making it **public**: what is safe to release, what was
stripped/reshaped from the internal serving version, the decisions already applied, and the
one human item that must be cleared before the repo is flipped public.

**Do not make this repo public without clearing the "Needs a human decision" section below.**

## Layout (standalone, matches reactor-team/dreamzero-fast)

The package sits flat at the repo root (the dreamzero-fast extracted shape): the model spec,
engine, serving halves, sim and tooling at the root, with the docs/entry layer alongside. No
Dockerfile — the serving image is rendered from `reactor.yaml`'s `build:` block
(`reactor build --no-dockerfile`) on top of a bring-your-own Neuron base.

```
README.md  LICENSE  NOTICE  CONTRIBUTING.md  OPEN_SOURCE.md  .gitignore
reactor.yaml  config.yml  requirements.txt  Makefile  ruff.toml  pytest.ini  .dockerignore
molmoact_rt/  molmoact_hf/  sim/  scripts/  tests/
client/predict_client.py
docs/{serving.md, benchmarking.md, trainium_yam_grid.png}
results/{trainium_yam_grid_2x3.mp4, trainium_yam_grid_top_2x3.mp4}
```

## Safe to release

| path | what |
|------|------|
| `molmoact_rt/engine.py` | the Trainium inference engine (reference + neuron modes) — Reactor code |
| `molmoact_rt/{app,server,types,serving}.py` | serving halves — Reactor code (no secrets) |
| `molmoact_hf/` | vendored MolmoAct2 model code (Apache-2.0 upstream; provenance in README "License & attribution") |
| `sim/` | bimanual-YAM closed-loop harness + `libero_eval.py` LIBERO evaluator |
| `tests/` | CPU contract/structure/config tests + the opt-in on-device gate |
| `scripts/download_weights.sh` | checkpoint download hook (weights are NOT committed) |
| `client/predict_client.py` | minimal usage example |
| `docs/`, `results/` | serving/benchmark docs + the clean grid demo videos |
| `README.md` | model card + usage + attribution (internal names scrubbed) |
| `LICENSE`, `NOTICE`, `CONTRIBUTING.md` | Apache-2.0 + Reactor copyright + DCO contributor terms |
| `reactor.yaml`, `config.yml`, `requirements.txt`, `ruff.toml`, `pytest.ini`, `Makefile`, `.gitignore` | spec + tooling |

## Stripped / reshaped from the internal serving version

This repo was extracted from the internal monorepo serving model. The following were removed or
folded on the way out:

- **Private serving infra removed:** the `Dockerfile` (pinned a private ECR Neuron base image),
  the launch/entry scripts, the deploy manifest, the staging helper, the private serving
  requirements pin, and the internal `.env.example`. The image is rendered from `reactor.yaml`'s
  `build:` block instead, on a bring-your-own Neuron base.
- **Docs folded:** the model card, third-party notices, vendor provenance and changelog were
  folded into `README.md` (model card + "License & attribution") and `NOTICE`.
- **`JOURNEY.md` dropped.** The internal build log named private sibling repos and internal infra;
  rather than scrub it line-by-line it was left out of this repo entirely. The useful external
  framing lives in the README model card and `docs/benchmarking.md`.
- **Internal names/paths scrubbed** from code and docs (private repo names, ECR/base-image refs,
  internal filesystem paths). Hardcoded internal paths in `sim/` are now environment-driven
  (`MOLMO_GPU_CODE`, `MOLMO_WEIGHTS`, `MOLMO_NORM_STATS`).

## Decisions already applied

1. **Checkpoint licensing — CLEARED.** Weights are cleared for an OSS download hook
   (`scripts/download_weights.sh`); they are not redistributed here and remain governed by the
   terms on their original Hugging Face pages.
2. **Neuron base image — BRING YOUR OWN.** No AWS Neuron DLC is pinned or shipped; `reactor.yaml`'s
   `build:` block and README "Run it" document a BYO Neuron env.
3. **Copyright / org — REACTOR.** `Copyright (c) 2026 Reactor Technologies, Inc.` in `LICENSE`
   (appendix), `NOTICE`, and the README attribution. Public org = Reactor.
4. **Serving scope — SHIP THE HALVES.** The two serving halves ship (no secrets), image rendered
   from the public build block — mirroring how dreamzero-fast ships its serving app.

## Weights

- **No checkpoints or large model binaries are committed.** `.gitignore` blocks `weights/`,
  `*.safetensors`, `*.pt`, `*.pth`, `*.bin`, etc.; `tests/test_structure.py` asserts no weight
  shards exist in the tree. The only binaries committed are the two clean grid demo `.mp4`s under
  `results/` (model-card demo).
- Inference and eval pull weights via `scripts/download_weights.sh` from the original Hugging Face
  repos. `molmoact_hf/` contains only model *code* (Apache-2.0), not weights.

## Needs a human decision (before this repo goes PUBLIC)

1. **praxis-sim provenance.** The closed-loop harness under `sim/` imports an internal MuJoCo
   bimanual-YAM sim package (`praxis_sim`). Confirm it is cleared for public release, vendor a
   public-safe version, or replace it with a public sim before flipping the repo public. The
   `neuron`/`reference` engine, the serving halves, the LIBERO evaluator wiring and the tests do
   not depend on it.
