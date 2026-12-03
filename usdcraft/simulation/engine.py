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

"""The simulation engine interpreter shared by ``usdcraft eval`` and the Viewer.

USDCraft runs in its own environment; PhysX simulations run in a separate Isaac Sim / Isaac Lab
environment whose ``python`` the eval launches as a subprocess. ``--engine-python`` names it, else
``$USDCRAFT_ENGINE_PYTHON``, else the default environment ``usdcraft-isaac-env/venv`` in the
repository root when it exists. The reference engine is Isaac Sim 6.2.0 with Isaac Lab
(``usdcraft.simulation.eval.protocol.REFERENCE_ENVIRONMENT``); runs in another environment are
recorded with ``env_ok`` false.
"""

from __future__ import annotations

import os
from pathlib import Path

ENGINE_PYTHON_ENV = "USDCRAFT_ENGINE_PYTHON"


# The default engine environment, relative to the repository root (see AGENTS.md).
DEFAULT_ENGINE_DIR = Path("usdcraft-isaac-env") / "venv"
_REPO_ROOT = Path(__file__).resolve().parents[2]


def default_engine_python(repo_root: str | Path | None = None) -> Path:
    """The python of the default engine environment of ``repo_root`` (this checkout by default)."""

    root = Path(repo_root).expanduser() if repo_root else _REPO_ROOT
    return root / DEFAULT_ENGINE_DIR / "bin" / "python"


def resolve_engine_python(
    value: str | Path | None, repo_root: str | Path | None = None
) -> Path | None:
    """The engine interpreter: the explicit value, else ``$USDCRAFT_ENGINE_PYTHON``, else the
    default environment when it exists, else None."""

    raw = str(value) if value else os.getenv(ENGINE_PYTHON_ENV, "").strip()
    if raw:
        return Path(raw).expanduser()
    default = default_engine_python(repo_root)
    return default if default.is_file() else None
