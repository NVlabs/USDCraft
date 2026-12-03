# Compile and export

This package runs an asset's `model.py`, checks it and exports it to URDF, USD and USDZ. Generation
and Reconstruction use it while the agent writes the asset; you can also run it on any `model.py`.

## Commands

```bash
uv run usdcraft check /absolute/model.py                            # the model's tests and diagnostics
uv run usdcraft compile /absolute/model.py --output /absolute/build # export and validate
```

`check` runs the model's own `run_tests()` and the compiler's authoring diagnostics and prints repair
feedback; it writes nothing. `compile` exports the model, validates the result and writes it to
`--output` (emptied first unless `--no-clean`; `--no-render` skips the preview renders).

`model.py` is Python code: both commands run it in a worker process that stops after
`USDCRAFT_COMPILE_TIMEOUT_SECONDS` (default 300). The worker is not a security sandbox, so only
compile models you trust.

## Output

```text
model.urdf
model.usdz
compile_report.json
isaac/
  asset.usda         # the USD entry point, with its physics layers
  model.usdc         # the same asset flattened into one file for PhysX
  textures/...       # when referenced
assets/...           # meshes the URDF references
renders/...          # optional preview renders
```

`compile_report.json` holds the export's status, warnings, metrics, the files it wrote with their
hashes, and the asset's declared `simulation_fidelity` and `simulation_limitations`.

## What is checked

Compilation fails when the model does not run, the export is structurally invalid (missing files,
broken references, non-finite values, an invalid articulation), or a model test fails. Physics
diagnostics (for cloth, soft solids, cables, attachments and colliders) are warnings the agent
uses to repair the model; they do not block the export.

## Source map

- [`command.py`](command.py): `check_model`, `compile_model` and the report.
- [`compiler.py`](compiler.py): model execution and export.
- [`physics_checks.py`](physics_checks.py): the compiler's physics diagnostics.
- [`feedback.py`](feedback.py), [`models.py`](models.py): repair feedback.

The authoring API and its rules are documented in [`sdk/README.md`](../../sdk/README.md).
