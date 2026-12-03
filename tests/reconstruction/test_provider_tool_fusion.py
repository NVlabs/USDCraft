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

"""Fused edit+checkpoint calls and oversized-result reduction on the Reconstruction Provider arm."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from tests.reconstruction.test_reconstruction_provider import _provider_workspace
from usdcraft.pipeline.tools import (
    DIAGNOSTIC_RESULT_LIMIT_BYTES,
    ProviderToolExecution,
    ProviderToolResult,
)
from usdcraft.reconstruction.provider_tools import (
    ReconstructionToolExecutor,
    build_reconstruction_tool_schemas,
)


def _executor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, check_output: Any = None
) -> tuple[ReconstructionToolExecutor, list[str], Path]:
    *_, workspace = _provider_workspace(tmp_path)
    calls: list[str] = []

    def check(_model: Path) -> ProviderToolResult:
        calls.append("check")
        return ProviderToolResult.ok(check_output or {})

    def compile(*_args: Any, **_kwargs: Any) -> ProviderToolResult:
        calls.append("compile")
        return ProviderToolResult.ok({})

    executor = ReconstructionToolExecutor(workspace, check_runner=check, compile_runner=compile)
    image = tmp_path / "candidate.png"

    def axial(_arguments: Any) -> dict[str, Any]:
        calls.append("axial")
        return {"ok": True, "revision": executor.revision}

    def feedback(name: str, _arguments: Any) -> ProviderToolExecution:
        calls.append(name)
        return ProviderToolExecution(
            {"ok": True, "revision": executor.revision, "images": [str(image)]},
            image_paths=(image,),
        )

    monkeypatch.setattr(executor, "_check_axial", axial)
    monkeypatch.setattr(executor, "_author_feedback", feedback)
    return executor, calls, image


def _content(workspace_model: Path, marker: str) -> str:
    return workspace_model.read_text() + f"# {marker}\n"


def test_reconstruction_edit_schemas_offer_the_fused_checkpoint() -> None:
    schemas = {schema["name"]: schema for schema in build_reconstruction_tool_schemas()}
    for name in ("write_model", "apply_patch"):
        parameters = schemas[name]["parameters"]
        assert parameters["properties"]["validate"] == {"type": ["boolean", "null"]}
        assert set(parameters["required"]) == set(parameters["properties"])
        assert "validate: true" in schemas[name]["description"]
    assert "validate: true" in schemas["validate_model"]["description"]


def test_fused_write_matches_a_separate_validate_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fused, fused_calls, image = _executor(tmp_path / "a", monkeypatch)
    content = _content(fused.workspace.model_path, "first")
    result = fused.execute("write_model", {"content": content, "validate": True})
    assert fused_calls == ["check", "compile", "axial", "render_candidate"]
    assert result.payload["ok"] and result.payload["validation"]["ran"] is True
    assert result.payload["validation"]["diagnostics_complete"] is True
    assert result.image_paths == (image,)

    separate, separate_calls, _ = _executor(tmp_path / "b", monkeypatch)
    separate.execute("write_model", {"content": content})
    checkpoint = separate.execute("validate_model", {}).payload
    assert separate_calls == fused_calls
    assert result.payload["validation_state"] == checkpoint["validation_state"]
    assert all(
        value["status"] == "current"
        for value in result.payload["validation_state"]["operations"].values()
    )
    for executor in (fused, separate):
        finished = executor.execute(
            "finish_reconstruction", {"status": "complete", "summary": "Built."}
        )
        assert finished.completion_status == "complete"
        assert "axial=current (rev 1)" in str(finished.completion_summary)


def test_failed_fused_patch_skips_the_checkpoint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    executor, calls, _ = _executor(tmp_path, monkeypatch)
    failed = executor.execute(
        "apply_patch",
        {
            "patch": "*** Begin Patch\n*** Update File: model.py\n@@\n-absent line\n+x = 1\n"
            "*** End Patch",
            "validate": True,
        },
    )
    assert calls == [] and not failed.payload["ok"] and failed.image_paths == ()
    assert failed.payload["validation"] == {
        "ran": False,
        "reason": "The edit was not committed, so no checkpoint ran.",
    }
    operations = failed.payload["validation_state"]["operations"]
    assert all(value["status"] == "not_run" for value in operations.values())
    assert executor.execute(
        "finish_reconstruction", {"status": "complete", "summary": "Built."}
    ).payload["ok"] is (False)


def test_fused_patch_checkpoint_covers_the_patched_revision(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    executor, calls, _ = _executor(tmp_path, monkeypatch)
    executor.execute("validate_model", {})
    patch = (
        "*** Begin Patch\n*** Update File: model.py\n@@\n-object_model = build_object_model()\n"
        "+object_model = build_object_model()  # patched\n*** End Patch\n"
    )
    calls.clear()
    patched = executor.execute("apply_patch", {"patch": patch, "validate": True}).payload
    assert patched["revision"] == 1 and calls == ["check", "compile", "axial", "render_candidate"]
    assert {
        stage: value["revision"]
        for stage, value in patched["validation_state"]["operations"].items()
    } == {"check": 1, "compile": 1, "axial": 1, "render": 1}


def test_oversized_reconstruction_checkpoint_is_reduced_and_readable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    signals = [{"severity": "note", "details": "n" * 400} for _ in range(300)]
    signals.append({"severity": "failure", "blocking": True, "details": "real overlap"})
    executor, _calls, image = _executor(
        tmp_path, monkeypatch, check_output={"status": "failure", "signals": signals}
    )
    content = _content(executor.workspace.model_path, "big")
    result = executor.execute("write_model", {"content": content, "validate": True})
    payload = result.payload
    assert payload["ok"] and result.image_paths == (image,)
    reduced = payload["result_reduced"]
    assert reduced["full_bytes"] > DIAGNOSTIC_RESULT_LIMIT_BYTES
    assert reduced["priority_findings"][0]["details"] == "real overlap"
    assert reduced["detail_path"] == "author_feedback/diagnostics/write_model_r1_0001.json"
    assert payload["validation"]["ran"] is True
    assert payload["validation_state"]["operations"]["axial"]["status"] == "current"
    read = executor.execute("read_file", {"path": reduced["detail_path"]}).payload
    assert read["ok"] and read["output"]["path"] == reduced["detail_path"]
