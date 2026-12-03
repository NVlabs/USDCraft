# Local data

`data/` holds your records and everything derived from them. Its contents are ignored by git.

```text
data/
  records/                         # one folder per record (see storage/README.md)
  cache/
    record_materialization/        # exported files of each record
    record_training/               # training annotations
    record_simulations/            # simulations run from the Viewer
    record_evals/                  # action test results
    refusals/                      # notes of runs the agent declined
  local/                           # working folders of runs, and in-progress transactions
  exports/                         # your own packages (optional)
```

`uv run usdcraft init` (also run by `usdcraft setup`) creates the folders. Records live only under
`data/records/`; everything else can be rebuilt or deleted.

## Packaging records for a simulator

To hand several assets to Isaac Sim, copy each record's `isaac/model.usdc` with the files it
references (find them with `pxr.UsdUtils.ComputeAllDependencies`) into its own folder under
`data/exports/<package>/<record-id>/`, keeping their relative paths. Do not merge two records'
`isaac/` folders, and do not modify the records themselves.
