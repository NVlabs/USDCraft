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

"""Read-only projection of a record's training-ready interaction annotations.

The annotations are derived files written by ``usdcraft training-annotate`` under
``data/cache/record_training/<record-id>/``. The Viewer only reads them: it never runs the sampler
and never treats their presence as canonical validity or simulator readiness.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Literal

from storage.identifiers import validate_record_id
from storage.repo import StorageRepo
from usdcraft.training import ANNOTATIONS_FILE, SCHEMA, SCHEMA_VERSION
from viewer.api.schemas import InteractionAnnotationsResponse

_PHYSX_ENTRY = Path("isaac") / "model.usdc"


def _record_pipeline(repo: StorageRepo, record_id: str) -> str | None:
    try:
        payload = json.loads(repo.layout.record_metadata_path(record_id).read_text("utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(payload, dict):
        return None
    return str(payload.get("pipeline") or "generation")


def _sha256(path: Path) -> str | None:
    try:
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1 << 20), b""):
                digest.update(chunk)
        return digest.hexdigest()
    except OSError:
        return None


def read_interaction_annotations(
    repo: StorageRepo,
    record_id: str,
    *,
    pipeline: Literal["generation", "reconstruction"],
) -> InteractionAnnotationsResponse | None:
    """``None`` when the record does not exist in this pipeline; otherwise a projection."""

    try:
        validate_record_id(record_id)
    except ValueError:
        return None
    if _record_pipeline(repo, record_id) != pipeline:
        return None
    command = f"uv run usdcraft training-annotate {record_id}"
    path = repo.layout.record_training_dir(record_id) / ANNOTATIONS_FILE
    if not path.is_file():
        return InteractionAnnotationsResponse(available=False, command=command)
    try:
        document: Any = json.loads(path.read_text("utf-8"))
    except (OSError, ValueError) as exc:
        return InteractionAnnotationsResponse(
            available=False, command=command, issue=f"unreadable annotations: {exc}"
        )
    if not isinstance(document, dict) or document.get("schema") != SCHEMA:
        return InteractionAnnotationsResponse(
            available=False, command=command, issue="unrecognized annotation schema"
        )
    version = document.get("schema_version")
    if (
        isinstance(version, bool)
        or not isinstance(version, int)
        or not 1 <= version <= SCHEMA_VERSION
    ):
        return InteractionAnnotationsResponse(
            available=False,
            command=command,
            issue=(
                f"annotation format version {version!r} is not one this Viewer reads "
                f"(1 to {SCHEMA_VERSION}); rerun the command"
            ),
        )
    # Older versions stay readable: the Viewer shows the fields they share with the current one.
    outdated = (
        f"annotation format version {version} predates the current {SCHEMA_VERSION}; "
        "rerun the command for the current fields"
        if version < SCHEMA_VERSION
        else None
    )
    source = document.get("source")
    annotated_sha = source.get("usd_sha256") if isinstance(source, dict) else None
    current_sha = _sha256(repo.layout.record_materialization_dir(record_id) / _PHYSX_ENTRY)
    return InteractionAnnotationsResponse(
        available=True,
        command=command,
        stale=bool(annotated_sha and current_sha and annotated_sha != current_sha),
        issue=outdated,
        annotations=document,
    )
