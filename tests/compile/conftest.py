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

import pickle
from collections import deque
from collections.abc import Callable
from typing import Any

import pytest


class _InProcessConnection:
    """One end of an in-memory pipe that pickles payloads like `multiprocessing.Pipe`."""

    def __init__(self, buffer: deque[bytes]) -> None:
        self._buffer = buffer

    def send(self, obj: object) -> None:
        self._buffer.append(pickle.dumps(obj))

    def poll(self, timeout: float | None = None) -> bool:
        return bool(self._buffer)

    def recv(self) -> Any:
        if not self._buffer:
            raise EOFError
        return pickle.loads(self._buffer.popleft())

    def close(self) -> None:
        pass


class _InProcessProcess:
    """Runs the worker target synchronously in the test process on `start()`."""

    def __init__(
        self,
        *,
        target: Callable[..., None],
        args: tuple[object, ...] = (),
        daemon: bool | None = None,
    ) -> None:
        self._target = target
        self._args = args
        self.exitcode: int | None = None

    def start(self) -> None:
        self._target(*self._args)
        self.exitcode = 0

    def join(self, timeout: float | None = None) -> None:
        pass

    def is_alive(self) -> bool:
        return False

    def terminate(self) -> None:
        pass


class _InProcessContext:
    def Pipe(self, duplex: bool = True) -> tuple[_InProcessConnection, _InProcessConnection]:
        buffer: deque[bytes] = deque()
        return _InProcessConnection(buffer), _InProcessConnection(buffer)

    def Process(self, **kwargs: Any) -> _InProcessProcess:
        return _InProcessProcess(**kwargs)


@pytest.fixture
def in_process_compile(monkeypatch: pytest.MonkeyPatch) -> None:
    """Run `compile_urdf_report_maybe_timeout` without spawning the worker process.

    The real `_compile_worker` (which calls `compile_urdf_report`) runs synchronously and its
    payload is pickled through an in-memory pipe, so the parent-side result and error marshalling
    stay the production code paths. Only the spawn/timeout/crash handling is bypassed; tests of
    that behavior must not use this fixture.
    """
    monkeypatch.setattr("usdcraft.compile.compiler.get_mp_context", _InProcessContext)
