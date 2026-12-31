#!/usr/bin/env python3
"""Start llama-server with the pruned model on one GPU. Options that are not listed here are passed on to llama-server."""

import argparse
import os
import sys
from pathlib import Path

from model_files import (
    KEPT,
    LAYERS,
    MMPROJ,
    NAME,
    ORIGINAL,
    PRUNED_DIR,
    ROOT,
    expert_ranking,
)

LLAMA, RUN = ROOT / "llama.cpp", ROOT / "run"
EXPERT_GIB = 22.45 / 70  # one expert in each of the 40 layers
OTHERS_GIB = 12  # host memory for the server and the system beside the locked experts


def available():
    lines = dict(line.split(":") for line in Path("/proc/meminfo").read_text().splitlines())
    return int(lines["MemAvailable"].split()[0]) / 2**20


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument(
        "--model", type=Path, default=PRUNED_DIR, help="Pruned GGUF directory (default: models/keep128)"
    )
    parser.add_argument("--gpu-experts", type=int, default=58, help="experts per layer that start on the GPU")
    parser.add_argument(
        "--pin", type=int, default=70, help="number of least-used experts to pin in host RAM per layer"
    )
    parser.add_argument("--batch", type=int, default=512, help="tokens per prefill batch")
    parser.add_argument("--ctx", type=int, default=458752, help="context length")
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--gpu", type=int, default=0, help="GPU index (default: 0)")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    args, more = parser.parse_known_args()
    if args.gpu < 0:
        parser.error("--gpu must be a nonnegative GPU index")

    if not 6 <= args.gpu_experts <= KEPT or not 1 <= args.pin <= KEPT:
        sys.exit("--gpu-experts must be from 6 to 128, --pin from 1 to 128")
    files = [args.model / name for name in ORIGINAL]
    if missing := [p for p in files if not p.is_file()]:
        sys.exit(f"{missing[0]} is missing. Run python3 tools/prune.py or pass --model PATH.")
    for binary in ("llama-server", "woi-cache.so"):
        if not (LLAMA / "bin" / binary).is_file():
            sys.exit(f"{binary} is missing. Run ./tools/setup.sh first.")
    need, have = args.pin * EXPERT_GIB + OTHERS_GIB, available()
    if have < need:
        sys.exit(
            f"{need:.0f} GiB of host memory are needed, {have:.0f} GiB are available. Close other programs or lower --pin."
        )

    # Translate original expert IDs to positions in each pruned layer.
    ranks = expert_ranking()
    ranks = [[sorted(row).index(e) for e in row] for row in ranks]
    RUN.mkdir(exist_ok=True)

    def text(rows):
        return "".join(" ".join(map(str, row)) + "\n" for row in rows)

    (RUN / "gpu.txt").write_text(text(row[: args.gpu_experts] for row in ranks))
    (RUN / "pinned.txt").write_text(text(row[KEPT - args.pin :] for row in ranks))
    (RUN / "loaded.txt").write_text("")
    (RUN / "pinned.log").write_text("")
    (RUN / "counters").write_bytes(bytes(LAYERS * 8 * 8))

    command = [
        LLAMA / "bin/llama-server",
        "--offline",
        "--host",
        args.host,
        "--port",
        args.port,
        "--alias",
        "deepseek-v4.1-flash-1214-keep128",
        "-m",
        args.model / NAME.format(1),
        "--mmproj",
        args.model / MMPROJ,
        "--no-mmproj-offload",
        "--fit",
        "off",
        "-ngl",
        99,
        "--device",
        "CUDA0",
        "--split-mode",
        "none",
        "-cmoe",
        "--moe-cache-mib",
        94 * 1024,
        "--moe-cache-cpu-share",
        0,  # The plugin reads the per-layer allocation from gpu.txt.
        "-ot",
        "per_layer_token_embd.*=CPU",
        "--load-mode",
        "mmap",  # Map the embedding table on the CPU.
        "-np",
        1,
        "-ub",
        args.batch,
        "-c",
        args.ctx,
        "-t",
        args.threads,
        "-tb",
        args.threads,
        "--cache-ram",
        0,
        "--no-cache-idle-slots",
        "--no-warmup",
        "--no-webui",
        "--reasoning",
        "on",
        "--reasoning-format",
        "deepseek",
        *more,
    ]
    env = dict(
        os.environ,
        CUDA_VISIBLE_DEVICES=str(args.gpu),
        LD_LIBRARY_PATH=f"{LLAMA / 'bin'}:{LLAMA / 'cuda'}",
        LD_PRELOAD=str(LLAMA / "bin/woi-cache.so"),
        GGML_CUDA_REGISTER_HOST="0",
        LLAMA_MOE_CACHE_IN_GRAPH="0",
        LLAMA_MOE_CACHE_DIRECT_IO="0",
        MOE_PLACE=str(RUN / "gpu.txt"),
        MOE_LOCK=str(RUN / "pinned.txt"),
        MOE_LOCK_LOG=str(RUN / "pinned.log"),
        MOE_DUMP=str(RUN / "loaded.txt"),
        MOE_COUNT=str(RUN / "counters"),
    )
    print(
        f"{args.gpu_experts} experts per layer start on the GPU, {args.pin} are locked in {args.pin * EXPERT_GIB:.1f} GiB of host memory",
        flush=True,
    )
    command = [str(x) for x in command]
    os.execve(command[0], command, env)


if __name__ == "__main__":
    main()
