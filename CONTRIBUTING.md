# Contributing

Thanks for your interest in improving the MolmoAct2 BimanualYAM Trainium port.

## Getting set up

The engine, serving code, tests and spec live at the repo root. All CPU-runnable checks go
through `uv`:

```bash
make test     # serving contract, structure, config, two-halves — CPU only
make lint     # ruff check + format --check
```

No Trainium host or weights are needed for `make test`. The on-device behavioral gate is
opt-in on a `trn3` host:

```bash
MOLMO_RUN_DEVICE_GATE=1 pytest tests/test_gate.py -q
```

The six files under `molmoact_hf/` are vendored byte-identically from the upstream
checkpoint and are excluded from lint — **do not edit them**. If upstream changes, re-vendor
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
