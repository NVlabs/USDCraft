"""File layout and expected checksums for the pinned Unsloth GGUF release."""

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ORIGINAL_DIR = ROOT / "models/original"
PRUNED_DIR = ROOT / "models/keep128"
EXPERT_LIST = Path(__file__).with_name("experts_keep128.json")
LAYERS, EXPERTS, KEPT = 40, 384, 128
PIECE = 16 << 20
NAME = "DeepSeek-V4.1-Flash-1214-UD-IQ1_M-0000{}-of-00005.gguf"
MMPROJ = "mmproj-F16.gguf"
ORIGINAL = {  # name: (bytes, SHA-256)
    NAME.format(1): (5782365, "0043c09c0d63783321477d5fafd0193f005630fb1c57e949b491e33548cbb183"),
    NAME.format(2): (49707334240, "36bc7270971093bad1e2300ef99302121973e85c5b124c96bbc5608fa4f406eb"),
    NAME.format(3): (49292779104, "630f1151db692d98b0f40d3c24c780233f741e5de2be0379454b51c57e3e3dc4"),
    NAME.format(4): (40803169120, "0d67a5048cb6c18923149553d6690c5baf0b7fa4870aaf356b88d43ffd06e751"),
    NAME.format(5): (110595290592, "64315411878314acf0910127e2c8693ad854d37517953218bf9570ac8bff5371"),
    MMPROJ: (971004064, "d3db8c80ef06a912622e9560d4a72e68f226a4c08e0c4779d475fbb001d7b24e"),
}
PRUNED_SHA256 = {  # Only shards 1–4 change during pruning.
    NAME.format(1): "fb09dd88da19cf7844fc7e712af1568fd5c12387e534dada7e96d802cf952c9f",
    NAME.format(2): "5788b52f2478fc4e7a390959f20f2df76a5c07d8273bd950dab0e67cebc2e12e",
    NAME.format(3): "c01874872849d60a5020fcd3ac757fc16b77e2ad88a6d358d1a24fbe670f65ef",
    NAME.format(4): "92173022193f990609fb05f64d158c62300c4e988c9fd1400596a78977443727",
}


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        while part := f.read(PIECE):
            digest.update(part)
    return digest.hexdigest()


def expert_ranking():
    """Read original expert IDs in descending order of usage for each layer."""
    rows = json.loads(EXPERT_LIST.read_text())
    if not isinstance(rows, list) or len(rows) != LAYERS:
        raise SystemExit(f"{EXPERT_LIST} must contain {LAYERS} layers.")
    for layer, row in enumerate(rows):
        if (
            not isinstance(row, list)
            or len(row) != KEPT
            or any(type(e) is not int or not 0 <= e < EXPERTS for e in row)
            or len(set(row)) != KEPT
        ):
            raise SystemExit(
                f"Layer {layer} must contain {KEPT} distinct expert IDs from 0 to {EXPERTS - 1}."
            )
    return rows
