# Action tests (`usdcraft.simulation`)

`usdcraft eval` loads an asset into PhysX, runs scripted tests on it and judges whether it behaves
as the real object would. The tests are optional: USDCraft itself only compiles assets.

## Environment

The tests run in a separate Python environment with **Isaac Sim 6.2.0 and Isaac Lab 44.0.1** on an
NVIDIA GPU, at 1/120 s, the physics rate of Isaac Lab manager-based environments. USDCraft uses
`usdcraft-isaac-env/venv` in the repository root (set up as in [`AGENTS.md`](../../AGENTS.md)),
or the Python named by `--engine-python` or `$USDCRAFT_ENGINE_PYTHON`; the same Python renders the test videos and runs the Viewer's Simulation tab. Each run records the engine versions
and reports `env_ok: false` when they differ from the reference.

## Running

```bash
uv run usdcraft eval --record <record_id>               # drop, pick and the asset's declared tests
uv run usdcraft eval --record <record_id> --probe fold  # chosen tests only (repeat --probe)
uv run usdcraft eval --usd /tmp/out/isaac/asset.usda    # a compile output
```

| Option | Use |
| --- | --- |
| `--probe NAME` | Run only this test; repeat for more. `applicable` runs every test the asset's body models fit |
| `--skip-probe NAME` | Leave a test out |
| `--target PART` | The part `pick` lifts (default: the asset's declared pick, else one chosen automatically) |
| `--max-repeats N` | Run at most N repeats of each test |
| `--video first\|all\|problems\|none` | Which runs get a video (default `problems`: failed or flagged runs) |
| `--output DIR` | Where results go (default `data/cache/record_evals/<record>/<time>/`) |

Every asset gets `drop` and `pick`. The asset lists its other tests in `model.py` with
`model.action_tests(...)`; `check` and `compile` reject a listed test the asset has nothing for (a
`fold` without a sheet, an `open_close` without a joint operation).

## Tests

| Test | What it does |
| --- | --- |
| `drop` | Drops the asset from 25 cm onto the table |
| `pick` | Lets it rest, then lifts it 10 cm by the part a hand takes it by |
| `gravity_hold` | Holds the root and lets every joint settle under gravity |
| `joint_sweep` | Drives every free joint to its limits and back |
| `open_close` | Operates each declared joint operation (a door, a drawer, a lid) and brings it back |
| `squeeze` | Presses a soft part between plates and lets it go |
| `stretch` | Pulls an elastic part long by both ends and lets it retract |
| `fold` | Folds a sheet over on the table |
| `cloth_drape` | Drops a cloth onto a sphere |
| `hang` | Hangs the asset on a bar by its declared hang point |
| `place_in` | Sets the asset on a plate, or drops a block into a container |
| `turn_page` | Turns a bound page over |
| `rod_root_hold` | Lifts a cable or cord by its root, holds it level, then pointing down |
| `liquid_carry_pour` | Carries and swirls a filled container, then pours it into a tray |

`pick` runs three times with the same set-up, to catch a result that changes from one run to the
next (PhysX on the GPU is not bit-exact). Each run is judged and listed on its own: `physx_pick_r0`
to `physx_pick_r2` in the results, Pick 1/3 to 3/3 in the Viewer. `--max-repeats 1` runs it once.

A test whose starting state the asset cannot meet (a sheet too stiff to fold, a placement that
would start inside a fixture) is reported as `precondition_not_met` and is not a failure.

## Verdicts

Each run passes, is flagged (a warning) or fails. A failure or flag names the rule it broke, for
example `R2 penetration` or `R8 handling speed`:

| Rule | Checks that |
| --- | --- |
| R0 | the simulation finished and was observed |
| R1 | no closed joint or attachment parts by over 5 mm |
| R2 | nothing passes into the asset's parts or the test fixture (over 1 % fails, 0.1-1 % flags) |
| R3 | no joint passes its limit by over 2 degrees or 2 mm |
| R4 | nothing sinks into the table by over 5 mm |
| R5 | nothing reaches 50 m/s |
| R6 | the asset rests on the table before it is handled, and after a drop |
| R7 | a deformable keeps its area or volume, a shell its enclosed volume |
| R8 | nothing moves faster than handling speed while handled |
| R9 | the asset is set down over the table |
| R10 | `pick`: the asset rises with the grip and has a plausible mass |
| R11 | `squeeze`: a soft part gives way and comes back, a rigid one does not |
| R12 | `open_close`: the operated part opens far enough and the base stays |
| R13 | `pull`, run only when named (`--probe pull`): the pulled part follows, the rest of the asset as declared |
| R14 | `stretch`: the part lengthens and retracts |
| R15 | `hang`: the asset stays on the bar, off the table |
| R16 | `place_in`: the asset rests on the plate, or the block lands in the container |
| R17 | `fold`: the cloth ends folded (`partly` folded is flagged, `not_folded` fails) |
| R18 | `turn_page`: the page ends turned over |
| R19 | `liquid_carry_pour`: the liquid stays in at rest and in the hand, and pours into the tray |
| R20 | `gravity_hold`: a joint declared to hold (`gravity_hold=True`) stays within 2 degrees or 2 mm |

## Results

Each `usdcraft eval` writes one directory with a `summary.csv` (one row per run; the verdict is in
`problem`, warnings in `flag`) and one folder per run:

| File | Contents |
| --- | --- |
| `run.json` | Status, observations and verdict |
| `input.json`, `raw.json` | The run's inputs and the engine's report (versions, settings) |
| `traj.npz` | The recorded trajectory |
| `video.mp4` | The run's video, when recorded |
| `playback.json`, `playback.bin` | The run's 3D playback for the Viewer's Simulation tab |

The Viewer's Simulation tab runs the same tests on a record, one at a time, and plays the stored
trajectory back on the model with the test's fixtures; it also lists and replays the runs of
`usdcraft eval` on the record from their `playback.*` files.

## Lower-level runner

`python -m usdcraft.simulation.eval --usd <asset.usda> --engine-python <python> --backend physx`
runs the same tests on any flattened USD asset, from USDCraft or elsewhere; `--help` lists its
options.
