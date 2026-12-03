# Provider (API key) runtime

This package runs the Generation and Reconstruction agent through the OpenAI API or an
OpenAI-compatible endpoint. The agent's task, tools and checks are the same as on the
Codex arm; only the transport differs.

## Endpoint and model

Set the endpoint in the repository `.env` (copied from [`.env.example`](../../../.env.example)):

| Setting | Default | Use |
| --- | --- | --- |
| `OPENAI_API_KEY` | | API key |
| `OPENAI_MODEL` | `gpt-6.2-astra` | Model |
| `OPENAI_BASE_URL` | `https://api.openai.com/v1` | Endpoint, for example an OpenAI-compatible proxy |
| `USDCRAFT_MAX_REQUEST_BYTES` | 64 MiB | Largest request sent to the model |

On the command line, `--model` and `--reasoning` override the model and reasoning effort, and
`--api-style chat-completions` uses the Chat Completions API instead of the Responses API.

## Limits

- A Generation run has 64 agent turns; a Reconstruction run `--max-turns` (default 80).
- `--timeout` (default 900 s) bounds each model request; a request that times out is retried.
- In a batch, `--run-timeout` (default 1920 s, `0` for none) bounds each row's total time.

## Transport and security

The API key is read only from `.env`; it is never passed on the command line, copied into the
environment or written into a record. Generated `model.py` code is compiled in a separate worker
process that does not hold the key, but it is still trusted local code: it runs
without a sandbox, so only run records from sources you trust. A run's trace keeps its usage and tool calls, not the raw
requests sent to the model.

## Source map

- [`client.py`](client.py): endpoint selection and HTTP transport.
- [`harness.py`](harness.py): the agent's conversation and tool calls.
- [`../batch.py`](../batch.py), [`../deadline.py`](../deadline.py): batches and per-row deadlines.
