# RoboTwin harness

`run_episode.py` lets a model operate a robot in [RoboTwin](https://github.com/RoboTwin-Platform/RoboTwin) through an OpenAI-compatible API. The model writes Python code, the code moves the simulated robot, and the result goes back to the model until it calls `finish`. You can use the [local model server](../README.md#1-download-and-start-deepseek) or any other API whose model reads images and calls tools.

The harness runs one episode at a time with D435 cameras (320 × 240).

## Install

You need Linux, Conda, Python 3.11 with pip 22.3 or newer, an NVIDIA GPU with Vulkan and driver 570 or newer and about 45 GB of disk. The simulator and SAM3 need about 10 GB of GPU memory, on a second GPU or on another machine.

Install Bubblewrap 0.8 or newer and make sure `/usr/bin/python3` (3.10–3.13) has `venv` support. The host must allow unprivileged user namespaces. Setup tests the isolated worker before installing SAM3 and RoboTwin. If the check fails, see the terminal output and `env/worker-check.log`.

SAM3 is gated. Request access to [facebook/sam3](https://huggingface.co/facebook/sam3) and log in with `hf auth login`, or set `SAM3_CHECKPOINT_PATH` to a `sam3.pt` that you already have. Then run:

```bash
cd harness
./setup.sh --gpu 1
```

Choose the simulation GPU for the SAM3 check. On a dedicated simulation machine with one GPU, use `--gpu 0` throughout. Without `--gpu`, the installer uses `SAM3_CHECK_GPU` if set and otherwise skips the check.

The script downloads PyRUA-Lean at a fixed commit. Its installers use Python 3.11 for SAM3 and create or reuse the `pyrua-robotwin` Conda environment (Python 3.10) for RoboTwin. If one of them fails, see `PyRUA-Lean/install/README.md`.

## Run

From the repository root, start SAM3 on GPU 1 in one terminal. If the model runs on another host, use GPU 0 for both simulator commands and supply its reachable API URL.

```bash
cd harness
source env/sam3/pyrua-sam3.env
python -m pyrualean.hosts.sam3_service --port 8455 --gpu 1
```

Run an episode in another terminal, here with the [local model server](../README.md#1-download-and-start-deepseek):

```bash
cd harness
source env/pyrua-robotwin.env
python run_episode.py --task click_bell --seed 100006 --gpu 1 --url http://127.0.0.1:8080/v1
```

To use a custom OpenAI-compatible endpoint, set `--url` to its base URL and `--model` to its model ID. The model must support images and tool calls. Use `--extra '{}'` to omit the local server’s default reasoning options.

`--seed` selects the RoboTwin scene. Model replies can vary between runs.

At the end, `run_episode.py` prints whether the task was solved. The `runs/` subdirectory printed as `records` has the prompt, the conversation, the images and the code.

## Execution limits

Model-generated Python runs in a separate Bubblewrap worker. Each code block has up to 120 seconds and 256 robot calls. If the worker times out, exits unexpectedly or exceeds the call limit, the harness starts a fresh worker and tells the model. Python variables are lost. Robot state and the remaining episode budget are preserved.

The harness requires isolation. Use a dedicated account or container and keep unrelated credentials out of the environment.
