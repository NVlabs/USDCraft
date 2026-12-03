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

"""The refusal outcome shared by both products and both execution arms.

An Author that finishes ``blocked`` has refused the request: no usable asset remains under the
SDK and engine limits. A refusal is its own outcome, distinct from a failed run. The product
command raises an :class:`AuthorBlockedError` subclass carrying the Author's summary, and before
raising it writes one small JSON note under the product's refusal directory
(``StorageLayout.refusals_dir``). The note is derived, non-canonical local state: it never creates
or implies a record, and deleting it loses only the refusal history.
"""

from __future__ import annotations

import json
import os
import re
from collections.abc import Mapping
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REFUSAL_SCHEMA_VERSION = 1
# The process exit code of a single-item run whose Author refused the request; a failed run
# exits 1. Batch commands exit with it when rows were refused and none failed.
BLOCKED_EXIT_CODE = 3


class AuthorBlockedError(RuntimeError):
    """An Author's ``blocked`` finish: a refusal outcome, not a failure."""

    def __init__(
        self,
        message: str,
        *,
        summary: str,
        workspace_dir: Path,
        refusal_path: Path | None = None,
    ) -> None:
        super().__init__(message)
        self.summary = summary
        self.workspace_dir = workspace_dir
        self.refusal_path = refusal_path


def blocked_outcome(exc: BaseException) -> AuthorBlockedError | None:
    """Return ``exc`` when it is an Author refusal, else ``None``."""

    return exc if isinstance(exc, AuthorBlockedError) else None


def _safe_name(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", value).strip("._") or "run"


def write_refusal(
    refusals_dir: Path,
    *,
    product: str,
    arm: str,
    run_id: str,
    request: Mapping[str, Any],
    reason: str,
    model: str | None,
    reasoning_effort: str | None,
    workspace_dir: Path | None,
) -> Path | None:
    """Write one refusal note and return its path; a write failure returns ``None``.

    ``request`` holds only the user's request inputs (text and input file paths), never
    credentials. Recording is best effort: the refusal outcome itself never depends on it.
    """

    now = datetime.now(timezone.utc)
    payload = {
        "schema_version": REFUSAL_SCHEMA_VERSION,
        "status": "blocked",
        "product": product,
        "arm": arm,
        "run_id": run_id,
        "created_at": now.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "request": {
            key: (str(value) if isinstance(value, Path) else value)
            for key, value in request.items()
        },
        "blocked_reason": reason,
        "model": model,
        "reasoning_effort": reasoning_effort,
        "workspace_dir": str(workspace_dir) if workspace_dir is not None else None,
    }
    path = refusals_dir / f"{now:%Y%m%dT%H%M%SZ}-{_safe_name(run_id)}.json"
    temporary = path.with_name(f".{path.name}.tmp")
    try:
        refusals_dir.mkdir(parents=True, exist_ok=True)
        temporary.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        os.replace(temporary, path)
    except OSError:
        try:
            temporary.unlink(missing_ok=True)
        except OSError:
            pass
        return None
    return path


__all__ = [
    "BLOCKED_EXIT_CODE",
    "REFUSAL_SCHEMA_VERSION",
    "AuthorBlockedError",
    "blocked_outcome",
    "write_refusal",
]
