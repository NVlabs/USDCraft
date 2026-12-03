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

"""An Author refusal is its own outcome on all four run commands of both products (no real runs)."""

from __future__ import annotations

import json
from pathlib import Path
from threading import Event
from types import SimpleNamespace
from typing import Any

import pytest

from usdcraft import cli as usdcraft_cli
from usdcraft.cli import main
from usdcraft.generation.command import GenerationBlockedError
from usdcraft.generation.provider_batch import GENERATION_DEADLINE
from usdcraft.generation.provider_command import ProviderGenerationBlockedError
from usdcraft.pipeline import deadline as deadline_module
from usdcraft.pipeline.batch import ProviderBatchResult, ProviderBatchRowResult, run_provider_batch
from usdcraft.pipeline.refusal import BLOCKED_EXIT_CODE, AuthorBlockedError, write_refusal
from usdcraft.reconstruction.command import ReconstructionBlockedError
from usdcraft.reconstruction.provider_deadline import RECONSTRUCTION_DEADLINE


@pytest.fixture(autouse=True)
def temporary_checkout(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(usdcraft_cli, "_checkout_root", usdcraft_cli._repo_root)
    monkeypatch.setattr(usdcraft_cli, "_require_render_setup", lambda: None)


def _blocked(error_type: type[AuthorBlockedError], tmp_path: Path, prefix: str) -> BaseException:
    workspace = tmp_path / f"{prefix}_run"
    error = error_type("needs a fluid solver", workspace, refusal_path=tmp_path / "note.json")  # type: ignore[call-arg]
    setattr(
        error, f"{'generation' if prefix == 'gen' else 'reconstruction'}_run_id", workspace.name
    )
    setattr(
        error,
        f"{'generation' if prefix == 'gen' else 'reconstruction'}_workspace_dir",
        workspace,
    )
    return error


def test_refusal_note_holds_the_request_reason_and_runtime(tmp_path: Path) -> None:
    path = write_refusal(
        tmp_path / "data/cache/refusals/generation",
        product="generation",
        arm="provider",
        run_id="gen_1",
        request={"prompt": "a sand timer", "image_path": tmp_path / "a.png", "label": None},
        reason="granular sand cannot be simulated",
        model="model-a",
        reasoning_effort="high",
        workspace_dir=tmp_path / "ws",
    )
    assert path is not None and path.parent == tmp_path / "data/cache/refusals/generation"
    assert path.name.endswith("-gen_1.json")
    note = json.loads(path.read_text(encoding="utf-8"))
    assert note["status"] == "blocked" and note["product"] == "generation"
    assert note["arm"] == "provider" and note["blocked_reason"].startswith("granular")
    assert note["request"]["image_path"] == str(tmp_path / "a.png")
    assert (note["model"], note["workspace_dir"]) == ("model-a", str(tmp_path / "ws"))


def test_an_unwritable_refusal_note_does_not_change_the_outcome(tmp_path: Path) -> None:
    blocker = tmp_path / "file"
    blocker.write_text("")
    path = write_refusal(
        blocker / "refusals",
        product="reconstruction",
        arm="codex",
        run_id="recon_1",
        request={},
        reason="x",
        model=None,
        reasoning_effort=None,
        workspace_dir=None,
    )
    assert path is None


def _generation_codex(monkeypatch: pytest.MonkeyPatch, error: BaseException) -> list[str]:
    monkeypatch.setattr(
        "usdcraft.generation.command.preflight_generation", lambda **_kwargs: object()
    )

    def execute(**_kwargs: Any) -> None:
        raise error

    monkeypatch.setattr("usdcraft.generation.command.execute_generation", execute)
    return ["generation-codex", "a lamp", "--direct", "--model", "m", "--reasoning", "low"]


def _generation_provider(monkeypatch: pytest.MonkeyPatch, error: BaseException) -> list[str]:
    def execute(**_kwargs: Any) -> None:
        raise error

    monkeypatch.setattr("usdcraft.generation.provider_command.execute_provider_generation", execute)
    return ["generation", "a lamp"]


def _reconstruction_codex(monkeypatch: pytest.MonkeyPatch, error: BaseException) -> list[str]:
    monkeypatch.setattr(
        "usdcraft.reconstruction.command.preflight_reconstruction", lambda **_kwargs: object()
    )

    def execute(**_kwargs: Any) -> None:
        raise error

    monkeypatch.setattr("usdcraft.reconstruction.command.execute_reconstruction", execute)
    return ["reconstruction-codex", "s.glb", "--image", "i.png", "--direct"]


def _reconstruction_provider(monkeypatch: pytest.MonkeyPatch, error: BaseException) -> list[str]:
    def execute(**_kwargs: Any) -> None:
        raise error

    monkeypatch.setattr(
        "usdcraft.reconstruction.provider_command.execute_provider_reconstruction", execute
    )
    return ["reconstruction", "s.glb", "--image", "i.png"]


SINGLE_COMMANDS = [
    pytest.param(_generation_codex, GenerationBlockedError, "gen", "codex-cli", id="gen-codex"),
    pytest.param(
        _generation_provider, ProviderGenerationBlockedError, "gen", "openai", id="gen-provider"
    ),
    pytest.param(
        _reconstruction_codex, ReconstructionBlockedError, "recon", "codex-cli", id="recon-codex"
    ),
    pytest.param(
        _reconstruction_provider,
        ReconstructionBlockedError,
        "recon",
        "openai",
        id="recon-provider",
    ),
]


@pytest.mark.parametrize(("command", "error_type", "prefix", "provider"), SINGLE_COMMANDS)
def test_a_refused_single_run_reports_blocked_with_its_own_exit_code(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    command: Any,
    error_type: type[AuthorBlockedError],
    prefix: str,
    provider: str,
) -> None:
    error = _blocked(error_type, tmp_path, prefix)
    argv = command(monkeypatch, error)
    assert main([*argv, "--repo-root", str(tmp_path), "--json"]) == BLOCKED_EXIT_CODE
    payload = json.loads(capsys.readouterr().out)
    assert payload["status"] == "blocked" and payload["provider"] == provider
    assert payload["blocked_reason"] == "needs a fluid solver"
    assert payload["run_id"] == f"{prefix}_run"
    assert payload["refusal_path"] == str(tmp_path / "note.json")
    assert "error" not in payload

    assert main([*argv, "--repo-root", str(tmp_path)]) == BLOCKED_EXIT_CODE
    text = capsys.readouterr().out
    assert "status=blocked" in text and 'blocked_reason="needs a fluid solver"' in text


def test_a_failed_single_run_still_exits_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    argv = _generation_provider(monkeypatch, RuntimeError("transport down"))
    assert main([*argv, "--repo-root", str(tmp_path), "--json"]) == 1
    assert json.loads(capsys.readouterr().out)["status"] == "failed"


@pytest.mark.parametrize(
    ("error_type", "prefix"),
    [
        (GenerationBlockedError, "gen"),
        (ProviderGenerationBlockedError, "gen"),
        (ReconstructionBlockedError, "recon"),
    ],
)
def test_a_refused_batch_row_is_blocked_not_failed(
    tmp_path: Path, error_type: type[AuthorBlockedError], prefix: str
) -> None:
    rows = (SimpleNamespace(row_id="ok"), SimpleNamespace(row_id="refused"))
    error = _blocked(error_type, tmp_path, prefix)

    def execute_row(row: Any, *_args: Any) -> ProviderBatchRowResult:
        if row.row_id == "refused":
            raise error
        return ProviderBatchRowResult(row_id="ok", status="generation_ready", record_id="rec")

    def context(exc: BaseException) -> Any:
        workspace = getattr(exc, "workspace_dir")
        return SimpleNamespace(run_id=workspace.name, workspace_dir=workspace)

    result = run_provider_batch(
        csv_path=tmp_path / "jobs.csv",
        rows=rows,  # type: ignore[arg-type]
        repo_root=tmp_path,
        execute_row=execute_row,
        failure_context=context,
        provider="codex-cli",
    )
    assert (result.succeeded, result.blocked, result.failed) == (1, 1, 0)
    assert result.status == "complete"
    refused = result.to_dict()["rows"][1]
    assert refused["status"] == "blocked" and refused["error"] is None
    assert refused["blocked_reason"] == "needs a fluid solver"
    assert refused["refusal_path"] == str(tmp_path / "note.json")
    assert refused["run_id"] == f"{prefix}_run"


@pytest.mark.parametrize(
    ("argv", "target", "statuses", "exit_code"),
    [
        (
            ["generation-batch"],
            "usdcraft.generation.provider_batch.execute_provider_batch",
            ("generation_ready", "blocked"),
            BLOCKED_EXIT_CODE,
        ),
        (
            ["generation-codex-batch", "--model", "m", "--reasoning", "low"],
            "usdcraft.generation.codex_batch.execute_codex_generation_batch",
            ("blocked", "failed"),
            1,
        ),
        (
            ["reconstruction-batch"],
            "usdcraft.reconstruction.provider_batch.execute_reconstruction_batch",
            ("reconstruction_ready", "reconstruction_ready"),
            0,
        ),
        (
            ["reconstruction-codex-batch", "--model", "m", "--reasoning", "low"],
            "usdcraft.reconstruction.codex_batch.execute_codex_reconstruction_batch",
            ("blocked", "blocked"),
            BLOCKED_EXIT_CODE,
        ),
    ],
)
def test_batch_commands_count_and_print_refused_rows(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    argv: list[str],
    target: str,
    statuses: tuple[str, str],
    exit_code: int,
) -> None:
    rows = tuple(
        ProviderBatchRowResult(
            row_id=f"r{index}",
            status=status,
            blocked_reason="no usable asset" if status == "blocked" else None,
            error="RuntimeError: x" if status == "failed" else None,
        )
        for index, status in enumerate(statuses)
    )
    monkeypatch.setattr(
        target,
        lambda **_kwargs: ProviderBatchResult(csv_path=tmp_path / "jobs.csv", rows=rows),
    )
    base = [argv[0], str(tmp_path / "jobs.csv"), *argv[1:], "--repo-root", str(tmp_path)]
    assert main(base) == exit_code
    text = capsys.readouterr().out
    assert f"blocked={statuses.count('blocked')}" in text
    if "blocked" in statuses:
        assert 'status=blocked blocked_reason="no usable asset"' in text


@pytest.mark.parametrize(
    ("product", "error_type"),
    [
        (GENERATION_DEADLINE, ProviderGenerationBlockedError),
        (RECONSTRUCTION_DEADLINE, ReconstructionBlockedError),
    ],
)
def test_the_row_supervisor_carries_a_refusal_out_of_its_worker(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    product: Any,
    error_type: type[AuthorBlockedError],
) -> None:
    def refuse(_arguments: dict[str, Any], _arm: str, _report: Any) -> None:
        raise error_type(
            "cannot cinch a drawstring", tmp_path / "ws", refusal_path=tmp_path / "n.json"
        )  # type: ignore[call-arg]

    class InlineWorker:
        """Run the worker body in-process instead of a real child process group."""

        pid = 0
        returncode = 0

        def __init__(self, command: list[str], **_kwargs: Any) -> None:
            deadline_module.run_worker(Path(command[-1]), worker=refuse)

        def poll(self) -> int:
            return 0

    monkeypatch.setattr(deadline_module.subprocess, "Popen", InlineWorker)
    monkeypatch.setattr(deadline_module, "_stop_group", lambda _process: None)
    result = deadline_module.execute_with_deadline(
        product,
        {"repo_root": tmp_path},
        row_id="refused",
        timeout_seconds=None,
        progress=lambda _message: None,
        cancellation_event=Event(),
    )
    assert result.status == "blocked" and result.error is None
    assert result.blocked_reason == "cannot cinch a drawstring"
    assert result.refusal_path == tmp_path / "n.json"
