#!/usr/bin/env python3
"""Keep 128 routed experts per layer in a local DeepSeek GGUF model.

Copy expert weights, router rows and both bias vectors in original expert ID order.
The remaining weights are unchanged. This step runs offline.
"""

import argparse
import hashlib
import os
import re
import shlex
import struct
import sys
from pathlib import Path

from model_files import (
    EXPERTS,
    ORIGINAL,
    ORIGINAL_DIR,
    PIECE,
    PRUNED_DIR,
    PRUNED_SHA256,
    expert_ranking,
    sha256,
)

EXPERT = re.compile(
    r"blk\.(\d+)\.(ffn_(?:gate|up|down)_exps\.weight|ffn_gate_inp\.weight|exp_probs_b(?:_vl)?\.bias)"
)
COUNT = "deepseek41.expert_count"
ALIGN = 32
NUMBER = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}


def header(f):
    """Read GGUF metadata and record byte positions for rewriting dimensions and offsets."""

    def number(fmt):
        return struct.unpack("<" + fmt, f.read(struct.calcsize("<" + fmt)))

    def text():
        return f.read(number("Q")[0])

    def value(kind):
        if kind == 8:
            return text()
        if kind == 9:
            kind, n = number("IQ")
            return list(number(f"{n}{NUMBER[kind]}")) if kind in NUMBER else [value(kind) for _ in range(n)]
        return number(NUMBER[kind])[0]

    if f.read(4) != b"GGUF" or number("I")[0] != 3:
        sys.exit("Expected a GGUF v3 file.")
    n_tensors, n_values = number("QQ")
    values, places, tensors = {}, {}, []
    for _ in range(n_values):
        name, kind = text().decode(), number("I")[0]
        places[name] = f.tell()
        values[name] = value(kind)
    for _ in range(n_tensors):
        name, n = text().decode(), number("I")[0]
        dims, at = number(f"{n}Q"), f.tell()
        _, offset = number("IQ")
        tensors.append((name, dims, offset, at - 8, at + 4))
    return values, places, tensors, up(f.tell())


def up(n):
    return -(-n // ALIGN) * ALIGN


def plan(f, size, keep):
    """Plan the new header and tensor copies. Output offsets are relative to the data section."""
    values, places, tensors, data = header(f)
    f.seek(0)
    head, at, out = bytearray(f.read(data)), 0, []
    head += bytes(data - len(head))
    if COUNT in values:
        if values[COUNT] != EXPERTS:
            sys.exit("this file does not have 384 experts per layer")
        struct.pack_into("<I", head, places[COUNT], len(keep[0]))
    ends = [t[2] for t in tensors[1:]] + [size - data]
    for (name, dims, offset, dim_at, offset_at), end in zip(tensors, ends):
        length, match = end - offset, EXPERT.fullmatch(name)
        if (EXPERTS in dims) != bool(match):
            sys.exit(f"unexpected tensor {name} {dims}")
        kept, new = None, length
        if match:
            kept = keep[int(match[1])]
            new = length // EXPERTS * len(kept)
            if dims[-1] != EXPERTS or length % EXPERTS or new % ALIGN:
                sys.exit(f"unexpected tensor {name} {dims}")
            struct.pack_into("<Q", head, dim_at, len(kept))
        struct.pack_into("<Q", head, offset_at, at)
        out.append((data + offset, length, at, kept))
        at = up(at + new)
    return head, out


def prune_shard(source, target, keep):
    """Writes one file and returns its SHA-256."""
    digest = hashlib.sha256()
    with open(source, "rb") as f, open(target, "wb") as g:

        def put(part):
            digest.update(part)
            g.write(part)

        def copy(start, length):
            f.seek(start)
            while length:
                part = f.read(min(length, PIECE))
                if not part:
                    sys.exit(f"{source} ends too early")
                put(part)
                length -= len(part)

        head, tensors = plan(f, os.path.getsize(source), keep)
        if not tensors:  # the first file has metadata only
            head = head[: os.path.getsize(source)]
        put(head)
        for start, length, at, kept in tensors:
            put(bytes(len(head) + at - g.tell()))
            if kept is None:
                copy(start, length)
            else:
                for e in kept:
                    copy(start + e * (length // EXPERTS), length // EXPERTS)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source", type=Path, default=ORIGINAL_DIR, help="Original GGUF directory (default: models/original)"
    )
    parser.add_argument(
        "--out", type=Path, default=PRUNED_DIR, help="Output directory (default: models/keep128)"
    )
    args = parser.parse_args()
    if args.source.resolve() == args.out.resolve():
        parser.error("Use separate directories for original and pruned weights.")
    keep = [sorted(row) for row in expert_ranking()]
    for name, (size, _) in ORIGINAL.items():
        source = args.source / name
        if not (args.out / name).exists() and (not source.is_file() or source.stat().st_size != size):
            sys.exit(
                f"Missing or incomplete file: {source}. Run python3 tools/download.py or check --source."
            )
    args.out.mkdir(parents=True, exist_ok=True)
    for name, (_, original_hash) in ORIGINAL.items():
        source, target = args.source / name, args.out / name
        expected = PRUNED_SHA256.get(name, original_hash)
        if target.exists():
            print(f"Verifying {target}", flush=True)
            if sha256(target) != expected:
                sys.exit(f"Checksum mismatch for {target}. Move it aside before retrying.")
        elif name in PRUNED_SHA256:
            print(f"Pruning {name}", flush=True)
            part = args.out / (name + ".part")
            if prune_shard(source, part, keep) != expected:
                sys.exit(f"Checksum mismatch for {part}. Verify the original weights and expert list.")
            part.rename(target)
        else:
            # Shard 5 and the vision projector contain no routed experts.
            if sha256(source) != expected:
                sys.exit(
                    f"Checksum mismatch for {source}. Run python3 tools/download.py to verify the weights."
                )
            try:
                os.link(source, target)
            except OSError:
                target.symlink_to(source.resolve())
    print(f"Verified pruned model in {args.out}.")
    print(f"Next: python3 tools/serve.py --model {shlex.quote(str(args.out))}")


if __name__ == "__main__":
    main()
