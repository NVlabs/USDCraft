# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# SPDX-License-Identifier: Apache-2.0

"""Resolve a training-annotation target: a record id, a compile output directory or a USD file."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from storage.identifiers import RECORD_ID_RE
from storage.layout import StorageLayout

FLATTENED_PHYSX_ENTRY = Path("isaac") / "model.usdc"


@dataclass(frozen=True)
class AnnotationTarget:
    label: str
    usd_path: Path
    output_dir: Path
    record_id: str | None


def resolve_target(value: str, *, repo_root: Path, output: Path | None) -> AnnotationTarget:
    """Resolve ``value``; ``output`` (when given) is the parent of per-target output folders.

    A record id reads the record's derived materialization and writes beside it under
    ``data/cache/record_training/<record-id>``; the materialization itself is never modified.
    """

    path = Path(value).expanduser()
    if RECORD_ID_RE.fullmatch(value) and not path.exists():
        layout = StorageLayout(repo_root)
        usd_path = layout.record_materialization_dir(value) / FLATTENED_PHYSX_ENTRY
        if not usd_path.is_file():
            raise FileNotFoundError(f"record {value} has no materialized {FLATTENED_PHYSX_ENTRY}")
        default_output = layout.record_training_dir(value)
        return AnnotationTarget(
            label=value,
            usd_path=usd_path,
            output_dir=output / value if output is not None else default_output,
            record_id=value,
        )
    path = path.resolve()
    if path.is_dir():
        usd_path = path / FLATTENED_PHYSX_ENTRY
        if not usd_path.is_file():
            raise FileNotFoundError(f"{path} is not a compile output (missing {usd_path})")
        default_output = path / "training"
        label = path.name
    elif path.is_file() and path.suffix in {".usd", ".usda", ".usdc"}:
        usd_path = path
        default_output = path.parent / f"{path.stem}_training"
        label = path.stem
    else:
        raise FileNotFoundError(f"not a record id, compile output directory or USD file: {value}")
    return AnnotationTarget(
        label=label,
        usd_path=usd_path,
        output_dir=output / label if output is not None else default_output,
        record_id=None,
    )
