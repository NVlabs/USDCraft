#!/usr/bin/env python3
"""Download and verify the original DeepSeek V4.1 Flash 1214 GGUF shards and vision projector."""

import argparse
import shlex
import shutil
import subprocess
from pathlib import Path

from model_files import MMPROJ, ORIGINAL, ORIGINAL_DIR, sha256

URL = "https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1214-GGUF/resolve/d84dcdef7b153330554f89c54070152486b12b8f/"


def verify(path, size, expected):
    print(f"Verifying {path.name}", flush=True)
    if path.stat().st_size != size or sha256(path) != expected:
        raise SystemExit(f"Checksum or size mismatch for {path}. Move it aside and rerun the download.")


def download(folder):
    folder.mkdir(parents=True, exist_ok=True)
    remaining = 0
    for name, (size, _) in ORIGINAL.items():
        if not (folder / name).exists():
            partial = folder / (name + ".part")
            remaining += max(0, size - (partial.stat().st_size if partial.exists() else 0))
    free = shutil.disk_usage(folder).free
    if remaining > free:
        raise SystemExit(
            f"Download needs {remaining / 1e9:.1f} GB more. Only {free / 1e9:.1f} GB free in {folder}."
        )
    for name, (size, expected) in ORIGINAL.items():
        path, part = folder / name, folder / (name + ".part")
        if path.exists():
            verify(path, size, expected)
            continue
        print(f"Downloading {name} ({size / 1e9:.2f} GB)", flush=True)
        if not part.exists() or part.stat().st_size < size:
            url = URL + ("" if name == MMPROJ else "UD-IQ1_M/") + name
            subprocess.run(
                ["curl", "-fL", "--retry", "10", "--retry-delay", "5", "-C", "-", "-o", part, url], check=True
            )
        verify(part, size, expected)
        part.rename(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out", type=Path, default=ORIGINAL_DIR, help="Download directory (default: models/original)"
    )
    args = parser.parse_args()
    download(args.out)
    print(f"Verified {len(ORIGINAL)} files in {args.out}.")
    print(f"Next: python3 tools/prune.py --source {shlex.quote(str(args.out))}")


if __name__ == "__main__":
    main()
