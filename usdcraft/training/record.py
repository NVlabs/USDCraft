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

"""Write training annotations for a canonical record right after it is promoted.

Generation and Reconstruction call this once the record and its materialization are committed.
Annotations are derived data under ``data/cache/record_training/<record-id>/``: failing to write
them never undoes or fails the promotion, it only becomes a run warning with the command that
retries it.
"""

from __future__ import annotations

from pathlib import Path

from storage.layout import StorageLayout
from usdcraft.training.targets import FLATTENED_PHYSX_ENTRY

_NOT_WRITTEN = "Training annotations were not written"


def annotate_promoted_record(repo_root: Path, record_id: str) -> list[str]:
    """Annotate one record's declared interactions; returns run warnings."""

    retry = f"uv run usdcraft training-annotate {record_id}"
    try:
        from usdcraft.training.annotate import annotate_asset

        layout = StorageLayout(Path(repo_root).resolve())
        usd_path = layout.record_materialization_dir(record_id) / FLATTENED_PHYSX_ENTRY
        if not usd_path.is_file():
            raise FileNotFoundError(f"missing materialized {FLATTENED_PHYSX_ENTRY}")
        result = annotate_asset(
            usd_path, layout.record_training_dir(record_id), record_id=record_id
        )
    except Exception as exc:  # noqa: BLE001 - derived annotations never fail a promoted run
        return [f"{_NOT_WRITTEN} ({type(exc).__name__}: {exc}); retry with `{retry}`."]
    # Undeclared or unresolvable interactions are worth seeing in the run summary.
    return [f"Training annotations: {warning}" for warning in result.warnings]


def annotation_activity(warnings: list[str]) -> str:
    """The progress activity for ``annotate_promoted_record``'s warnings."""

    if any(warning.startswith(_NOT_WRITTEN) for warning in warnings):
        return "training annotations failed"
    if warnings:
        return "training annotations written with warnings"
    return "training annotations written"
