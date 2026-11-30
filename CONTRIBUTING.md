# Contributing

Thanks for your interest in improving the MolmoAct2 BimanualYAM Trainium port.

## Getting set up

The model package lives in `molmoact/`: the runtime layer (`molmoact_rt/`), the vendored
model code (`molmoact_hf/`), and the spec (`reactor.yaml`, `config.yml`). The sim harness
lives in `client/sim/`. Lint runs through `uv`:

```bash
cd molmoact
make lint     # ruff check + format --check
```

The six files under `molmoact/molmoact_hf/` are vendored byte-identically from the upstream
checkpoint and are **not** linted — **do not edit them**. If upstream changes, re-vendor
them and update the commit hash recorded in the README's "License & attribution" section.

## Commit style

Use short, imperative subject lines with a conventional-commit prefix:

```
type(scope): summary

type ∈ {feat, fix, docs, test, refactor, perf, chore}
```

## Developer Certificate of Origin (DCO)

All commits must be signed off, certifying the [DCO](https://developercertificate.org/):

```bash
git commit -s -m "fix(engine): ..."
```

This adds a `Signed-off-by: Your Name <you@example.com>` trailer. PRs with unsigned commits
cannot be merged.

## License

By contributing you agree your contributions are licensed under Apache-2.0, matching the
project [`LICENSE`](LICENSE).
