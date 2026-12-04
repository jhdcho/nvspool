# Contributing

## Running the tests

The tests use tiny random models and run on the CPU; no download is needed beyond the
dependencies.

```bash
uv sync --extra serve
```

```bash
PF_CPU=1 uv run python -m tests.test_small
```

Each file in `tests/` runs the same way (`python -m tests.<name>`). `tests/model/` needs a real
model under `$NVSPOOL_HOME` and is run by hand.

## Numbers

Every speed or accuracy number in this repository is measured, and says on what machine and
model. Anything estimated is labelled as an estimate. A change that alters a model's output
needs an accuracy run before it becomes a default.

## Adding a model

See `docs/ADDING-A-MODEL.md`.

## Licence of contributions

Contributions are accepted under the Apache License 2.0. Before a first pull request is merged
we will ask you to sign a contributor licence agreement (a licence grant; you keep your
copyright). It lets the project also offer a commercial licence; the open-source version stays
Apache-2.0.
