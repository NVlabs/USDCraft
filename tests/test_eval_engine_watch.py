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

from __future__ import annotations

import os
import sys
from pathlib import Path

from usdcraft.simulation.eval.run import KIT_STARTED, _engine

WARP = "Warp 1.16.0 initialized:"


def _worker(tmp_path: Path, body: str) -> list[str]:
    script = tmp_path / "worker.py"
    script.write_text(
        "import pathlib, sys\n"
        f"count = pathlib.Path({str(tmp_path / 'attempts')!r})\n"
        "n = int(count.read_text()) + 1 if count.exists() else 1\n"
        "count.write_text(str(n))\n" + body
    )
    return [sys.executable, str(script)]


def test_a_kit_worker_that_dies_starting_is_started_once_more(tmp_path: Path) -> None:
    # The first attempt segfaults before Kit is up; the second starts and finishes.
    command = _worker(
        tmp_path, f"if n == 1:\n    sys.exit(139)\nprint({KIT_STARTED!r})\nsys.exit(0)\n"
    )
    log = tmp_path / "engine.log"
    result = _engine(
        command, log, env=dict(os.environ), cwd=tmp_path, timeout=60, startup_timeout=0, kit=True
    )
    assert result == (0, False)
    assert (tmp_path / "attempts").read_text() == "2"
    assert (tmp_path / "engine_startup_crash.log").is_file()


def test_a_kit_worker_that_crashes_before_cuda_is_up_is_started_once_more(
    tmp_path: Path,
) -> None:
    # Kit started, then segfaulted in its CUDA interop before Warp came up: nothing loaded yet.
    command = _worker(
        tmp_path,
        f"print({KIT_STARTED!r}, flush=True)\n"
        f"if n == 1:\n    sys.exit(139)\nprint({WARP!r})\nsys.exit(0)\n",
    )
    log = tmp_path / "engine.log"
    result = _engine(
        command, log, env=dict(os.environ), cwd=tmp_path, timeout=60, startup_timeout=0, kit=True
    )
    assert result == (0, False)
    assert (tmp_path / "attempts").read_text() == "2"
    assert (tmp_path / "engine_startup_crash.log").is_file()


def test_a_kit_worker_that_fails_after_starting_is_not_rerun(tmp_path: Path) -> None:
    command = _worker(
        tmp_path, f"print({KIT_STARTED!r})\nprint({WARP!r}, flush=True)\nsys.exit(1)\n"
    )
    result = _engine(
        command,
        tmp_path / "engine.log",
        env=dict(os.environ),
        cwd=tmp_path,
        timeout=60,
        startup_timeout=0,
        kit=True,
    )
    assert result == (1, False)
    assert (tmp_path / "attempts").read_text() == "1"


def test_a_worker_that_dies_starting_twice_reports_the_failure(tmp_path: Path) -> None:
    command = _worker(tmp_path, "sys.exit(139)\n")
    result = _engine(
        command,
        tmp_path / "engine.log",
        env=dict(os.environ),
        cwd=tmp_path,
        timeout=60,
        startup_timeout=0,
        kit=True,
    )
    assert result == (139, False)
    assert (tmp_path / "attempts").read_text() == "2"


def test_the_earlier_isaac_lab_start_line_counts_as_started() -> None:
    from usdcraft.simulation.eval.run import KIT_STARTED_RE

    assert KIT_STARTED_RE.search("[ISAACLAB] AppLauncher initialization complete")
    assert KIT_STARTED_RE.search(KIT_STARTED)
