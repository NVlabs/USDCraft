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

from pathlib import Path

import pytest

from usdcraft.simulation.engine import ENGINE_PYTHON_ENV, resolve_engine_python


def _default_python(root: Path) -> Path:
    python = root / "usdcraft-isaac-env" / "venv" / "bin" / "python"
    python.parent.mkdir(parents=True)
    python.write_text("")
    return python


def test_explicit_value_wins(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _default_python(tmp_path)
    monkeypatch.setenv(ENGINE_PYTHON_ENV, "/env/python")
    assert resolve_engine_python("/given/python", tmp_path) == Path("/given/python")


def test_environment_variable_before_default(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _default_python(tmp_path)
    monkeypatch.setenv(ENGINE_PYTHON_ENV, "/env/python")
    assert resolve_engine_python(None, tmp_path) == Path("/env/python")


def test_default_environment_in_the_repository(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv(ENGINE_PYTHON_ENV, raising=False)
    assert resolve_engine_python(None, tmp_path) is None
    python = _default_python(tmp_path)
    assert resolve_engine_python(None, tmp_path) == python
