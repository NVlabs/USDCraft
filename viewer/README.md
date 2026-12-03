# Viewer

The Viewer is a local web application for browsing records: the inputs, the 3D result with its
joints, diagnostics, declared interactions and stored simulations. `viewer/api/` serves the
records; `viewer/web/` is the React and Three.js interface.

## Starting it

```bash
uv run usdcraft viewer                                   # http://127.0.0.1:8770
uv run usdcraft viewer --read-only --host 0.0.0.0        # a review copy others can open
```

| Option | Use |
| --- | --- |
| `--host`, `--port` | Address and port (default `127.0.0.1:8770`) |
| `--read-only` | Hide star ratings and deletion |
| `--engine-python` | Python of an Isaac Sim 6.2.0 / Isaac Lab environment, which enables running simulations (default `$USDCRAFT_ENGINE_PYTHON`, else `usdcraft-isaac-env/venv`) |
| `--rebuild` | Rebuild the web page before serving |

The Viewer has no login. It answers only requests addressed to this computer, or to hosts listed
in `USDCRAFT_VIEWER_ALLOWED_HOSTS`; if you serve it beyond localhost, put your own access control in
front of it.

## What it shows

The header switches between **Generation** and **Reconstruction** records. For each record:

- **Model:** the request, joint controls, the physics summary (soft parts, liquids, attachments)
  and downloads of the compiled USD and USDZ.
- **View:** display options and snapshots; for Reconstruction, the source mesh overlaid on the
  result.
- **Source:** the `model.py` and the exported URDF.
- **Evidence** and **Runtime:** the inputs, the model and settings the run used, and any
  simulation limitation the asset declares.
- **Interaction:** the declared interactions (where a hand grasps, presses, pulls or pours), drawn
  on the model.
- **Simulation:** stored simulations played back on the model.
- **Inputs** and **Diagnostics** (Reconstruction): the source, the photo and how well the result
  fits the mesh.

Records can be rated and deleted, except in a `--read-only` Viewer.

## Simulation tab

With an Isaac Sim environment (see [`AGENTS.md`](../AGENTS.md#set-up-the-action-tests)), the Viewer
runs a record's action tests ([`usdcraft/simulation`](../usdcraft/simulation/README.md)), one at a
time: drop, pick (by the part a hand carries the asset by, or one you choose) and the tests the
asset declares with `model.action_tests(...)`; an asset without a declaration is offered the tests
its parts fit. The playback shows each test's fixtures (the drape sphere, the hang bar, squeeze
plates, the pour tray and its resting copy). Each result is stored under
`data/cache/record_simulations/` and played back with a timeline, so stored simulations play on any
machine, also without a GPU. The tab also lists the runs of `usdcraft eval` on the record, marked
`usdcraft eval` with their verdict, and replays them the same way; they are deleted with their
folder under `data/cache/record_evals/`.

## Development

```bash
npm --prefix viewer/web ci
npm --prefix viewer/web run dev     # frontend with hot reload, proxying the API
npm --prefix viewer/web test -- --run
```

`uv run usdcraft setup` builds the production bundle that `usdcraft viewer` serves.
