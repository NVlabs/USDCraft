# USDCraft architecture

The rules below span several components; each component's README covers its own part.

## Products

- **Generation** creates a new asset from a text request and/or a reference image. The image is a
  reference: the agent completes what it does not show.
- **Reconstruction** rebuilds one real object from a mesh plus one photo. The mesh is the
  geometric evidence; the photo decides what the object is and how it works.

The two products keep their own inputs, tasks and record formats; neither reuses the other's inputs
as its own evidence. Editing an existing asset is not implemented.

## Agent and Host

One agent (the Author) writes each asset as `model.py` and is responsible for its quality: shape,
function, articulation, contact and physics, which it checks and repairs with tests, diagnostics
and renders while the model is still editable.

The Host around it is deterministic. Its final gate checks only what can be checked mechanically:
that the model runs and exports, the files are complete and well formed, values are finite and
references resolve. It does not score quality or pick between candidates, and passing it does not
prove that the asset simulates well; the optional action tests (`usdcraft eval`) do that.

The Viewer only reads records. Its only writes are ratings, confirmed deletions and the stored
results of simulations it runs.

## Shared core and execution arms

`usdcraft/pipeline/` holds what both products share: the agent's rules (`policy.py`), tools,
execution on Codex or through an API key (`provider/`), batches and the final compile. Each product
has two arms, Codex and API key, that use the same task, tools, gate and record format; only the
transport and the API-key time and turn limits differ.

## Documentation

Code and tests are authoritative; each component README describes its current behavior. The SDK
documentation under `sdk/_docs` is written for the agent: keep storage, Viewer and repository
instructions out of it.
