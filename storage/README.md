# Record storage

`storage/` keeps the records on disk: their layout, identifiers, validation, and the safe
publishing, rating and deletion of records. Generation and Reconstruction both store their results
through it.

## Layout

A record holds the source of one asset; its exported files are kept separately and can be rebuilt
from it.

```text
data/records/<record-id>/
  record.json                       # title, product, rating, declared simulation fidelity
  revisions/<revision-id>/
    model.py                        # the asset program
    inputs/...                      # request, images, source mesh (Reconstruction)
    traces/...                      # the run's trace
    provenance.json                 # model, settings, usage

data/cache/record_materialization/<record-id>/   # the compile output of model.py
data/cache/record_training/<record-id>/          # training annotations (usdcraft training-annotate)
data/cache/record_simulations/<record-id>/       # simulations run from the Viewer
data/cache/record_evals/<record-id>/             # action test results (usdcraft eval)
data/cache/refusals/                             # notes of runs the agent declined
```

A revision never changes after it is stored. Everything under `data/cache/` can be rebuilt or
deleted without losing a record.

## Changing records

- **Rating:** a 1-5 star rating in `record.json`, set from the Viewer.
- **Deletion:** removes a record and its exported files; it must be confirmed.
- **Rebuild:** `uv run usdcraft rematerialize <record-id>` recompiles a record's `model.py` and
  replaces its exported files, for example after an exporter update, and rewrites its training
  annotations to match.

Records are written atomically: a crash during publishing or deletion leaves either the old or the
new state, and the next run cleans up.

## Validation

```bash
uv run usdcraft generation-validate --all
uv run usdcraft reconstruction-validate --all
```

These check stored records and their exported files and exit with 0 when everything is valid, 1
when data is invalid and 2 for invalid arguments. They never modify records.
