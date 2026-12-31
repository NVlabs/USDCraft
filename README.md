# WoI-RUA

Code for [**The Weight of Intelligence: How Many Experts Does a Robot Need?**](https://github.com/NVlabs/USDCraft/blob/main/doc/woi-rua.pdf) · [Project website](https://nvlabs.github.io/USDCraft/woi-rua/)

Download DeepSeek V4.1 Flash 1214, prune it using the [provided expert list](tools/experts_keep128.json), then use the [harness](harness/README.md) to evaluate the pruned model in RoboTwin. Pruning keeps **128 of 384 routed experts per layer** without retraining. The router selects six per token.

The example runs one `click_bell` episode in `demo_randomized` with scene seed `100006`. Use it to try the model on a robot task.

## 1. Download and start DeepSeek

The [model tools](tools/) use Python 3.10+, Bash, Git, g++, curl, patch, tar, sha256sum and a driver compatible with CUDA 12.8 on Linux x86-64. Allow 305 GB free on NVMe for preparation, in addition to the build. The download is about 252 GB. If you already have a vision model with an OpenAI-compatible tool-calling API, go to step 2 and [configure your endpoint](harness/README.md#run).

**Terminal 1 · Model server.** The example uses GPU 0 for DeepSeek and GPU 1 for simulation. With a single GPU, run the simulator on a second machine as described in step 2. Start each terminal in the repository root.

```bash
git clone --branch woi-rua --single-branch https://github.com/NVlabs/USDCraft.git
cd USDCraft
./tools/setup.sh             # Install llama.cpp and build the cache plugin
python3 tools/download.py    # Download and verify the original GGUF files
python3 tools/prune.py       # Keep 128 experts per layer and verify the output
python3 tools/serve.py --gpu 0
```

The download resumes interrupted transfers of the [Unsloth weights](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1214-GGUF) in `models/original/`. Pruning runs offline with the [expert list](tools/experts_keep128.json) and writes to `models/keep128/`. **To restart the server, run only the last command.**

Already have the original files? Skip the download and run `python3 tools/prune.py --source /path/to/gguf`. Keep shard 5 and the vision projector in place. The pruned directory links to them. For an existing pruned model, skip both download and pruning. Use `python3 tools/serve.py --model /path/to/pruned`.

The server uses the model ID `deepseek-v4.1-flash-1214-keep128`. It listens on `http://127.0.0.1:8080/v1`. When the model is loaded, `curl http://127.0.0.1:8080/health` prints `{"status":"ok"}`.

### Memory observed during inference

| GPU | Peak sampled VRAM | Host memory |
|---|---:|---|
| RTX 5090 (32 GB) | 29.8 GiB | 46.6 GiB peak server RSS on a 64 GB host |
| RTX PRO 6000 (96 GB) | 50.4 GiB | 103 GiB shared embedding table (file size). Total process RSS was not recorded. |

These are observations from three recorded episodes with one inference slot. The 5090 used the default expert cache. The PRO 6000 research run kept all retained experts on the GPU and shared the embedding table in host RAM. The launcher above targets the 5090.

## 2. Install the RoboTwin environment

Use an isolated Linux account or container with Conda, Python 3.11, Git and an NVIDIA GPU with Vulkan. The SAM3 installer specifies NVIDIA driver 570 or newer. Allow about 45 GB of disk for the simulator environment. The [harness](harness/README.md#install) needs Bubblewrap 0.8+, user namespaces and a system Python with venv support to isolate model-generated code.

Obtain access to [SAM3](https://huggingface.co/facebook/sam3) and authenticate with Hugging Face, or set `SAM3_CHECKPOINT_PATH` to an existing `sam3.pt`. Run the installer once:

```bash
./harness/setup.sh --gpu 1
```

The installer pins PyRUA-Lean, creates a SAM3 virtual environment and installs RoboTwin in the `pyrua-robotwin` Conda environment. It reuses that environment if it exists. Here `--gpu 1` selects the GPU for the SAM3 installation check. Use `--gpu none` to skip that check.

SAM3 and RoboTwin need about 10 GB of VRAM. The commands in step 3 run them on GPU 1 of the same machine. To run them on another machine, clone this repository there and use `--gpu 0` for installation and both commands in step 3. Forward the model API to that machine and keep this running:

```bash
ssh -N -L 8080:127.0.0.1:8080 USER@MODEL_HOST
```

## 3. Evaluate one RoboTwin episode

**Terminal 2 · SAM3.** Leave the service running.

```bash
cd harness
source env/sam3/pyrua-sam3.env
python -m pyrualean.hosts.sam3_service --port 8455 --gpu 1
```

**Terminal 3 · RoboTwin.** Once both services are ready, run the same task and seed.

```bash
cd harness
source env/pyrua-robotwin.env
python run_episode.py --task click_bell --seed 100006 --gpu 1 --url http://127.0.0.1:8080/v1
```

Check `solved` in the final JSON for the task result. `records` points to the run directory under `harness/runs/` with the conversation, images and generated code. Change `--task` and `--seed` to run another valid scene. The seed selects the scene only. Model replies can vary.

## Acknowledgements

Our harness adapts [PyRUA-Lean](https://github.com/DAGroup-PKU/PyRUA-Lean) ([paper](https://arxiv.org/abs/2610.01939)). We thank the authors of [RoboTwin](https://github.com/RoboTwin-Platform/RoboTwin), [SAM3](https://github.com/facebookresearch/sam3), [llama.cpp](https://github.com/ggml-org/llama.cpp) and Unsloth.

## Citation

If you use this repository in your research, please cite our paper:

```bibtex
@misc{woirua2026,
  title        = {The Weight of Intelligence: How Many Experts Does a Robot Need?},
  author       = {Yang, Zaijia and Zhang, Chuanrui and Liu, Dikai and Shi, Lu and
                  Zhang, Ruihua and Wang, Duomin and Wang, Ziwei},
  year         = {2026},
  howpublished = {\url{https://github.com/NVlabs/USDCraft/tree/woi-rua}},
  note         = {Technical report}
}
```

## License

The original code and documentation in this repository use [Apache 2.0](LICENSE). DeepSeek V4.1 Flash 1214 uses the [MIT License](licenses/DeepSeek-MIT.txt). See [third-party notices](THIRD_PARTY_NOTICES.md) for upstream terms.
