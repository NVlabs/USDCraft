# Shared authoring pipeline

Generation and Reconstruction use this package to run the agent, give it its tools and compile the
final model. Each product supplies its own inputs, task and record format.

| Area | Files |
| --- | --- |
| Rules shared by both products' agent tasks | `policy.py`, `sdk_context.py` |
| Agent tools (read, search, edit, check, compile) | `tools.py`, `execution.py` |
| Running the agent with Codex | `codex.py`, `trace.py`, `runtime.py` |
| Running the agent with an API key | [`provider/`](provider/README.md) |
| Optional image description step | `observation.py` |
| Batches and per-row deadlines | `batch.py`, `deadline.py` and the `*_display.py` progress views |
| A run the agent declines (`status: blocked`, exit code 3) | `refusal.py` |
| Hashing, files and the image-only request text | `hashing.py`, `files.py`, `request.py` |

Candidate renders for the agent come from `usdcraft/render/`. The SDK documentation the agent
reads is listed in [`sdk/_profiles.py`](../../sdk/_profiles.py).
