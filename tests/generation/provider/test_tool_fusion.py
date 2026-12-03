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

"""Fused edit+checkpoint calls and oversized-result reduction on the Generation Provider arm."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from tests.generation.provider.test_harness import _call, _ScriptedClient, _workspace
from tests.generation.provider.test_tools import _patch
from usdcraft.generation.provider_tools import GenerationToolExecutor, build_generation_tool_schemas
from usdcraft.pipeline.provider import ProviderHarness, ProviderToolResult
from usdcraft.pipeline.tools import (
    DIAGNOSTIC_RESULT_LIMIT_BYTES,
    reduce_diagnostic_payload,
)


def _executor(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    with_image: bool = False,
    check_output: Any = None,
    root: str = "a",
) -> tuple[GenerationToolExecutor, list[str], Path]:
    workspace = _workspace(tmp_path / root, with_image=with_image)
    calls: list[str] = []
    candidate = tmp_path / "candidate.png"

    def check(_model: Path) -> ProviderToolResult:
        calls.append("check")
        return ProviderToolResult.ok(check_output)

    def compile(*_args: Any, **_kwargs: Any) -> ProviderToolResult:
        calls.append("compile")
        return ProviderToolResult.ok()

    def render(*_args: Any, **_kwargs: Any) -> dict[str, Any]:
        calls.append("render")
        return {"ok": True, "images": [str(candidate)]}

    monkeypatch.setattr("usdcraft.generation.provider_tools.render_candidate", render)
    executor = GenerationToolExecutor(workspace, check_runner=check, compile_runner=compile)
    return executor, calls, candidate


@pytest.mark.parametrize("with_image", [False, True])
def test_fused_write_runs_the_checkpoint_and_records_coverage_like_validate_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, with_image: bool
) -> None:
    fused, fused_calls, candidate = _executor(tmp_path, monkeypatch, with_image=with_image)
    result = fused.execute("write_model", {"content": "value = 2\n", "validate": True})
    assert fused_calls == ["check", "compile", "render"]
    payload = result.payload
    assert payload["ok"] and payload["output"]["changed"] and payload["revision"] == 1
    assert payload["validation"]["ran"] is True
    assert payload["validation"]["ok"] and payload["validation"]["diagnostics_complete"]
    reference = fused.workspace.input_image_path
    assert result.image_paths == ((reference, candidate) if with_image else (candidate,))

    separate, separate_calls, _ = _executor(tmp_path, monkeypatch, with_image=with_image, root="b")
    separate.execute("write_model", {"content": "value = 2\n"})
    checkpoint = separate.execute("validate_model", {})
    assert separate_calls == fused_calls
    assert payload["validation_state"] == checkpoint.payload["validation_state"]
    assert all(
        value["status"] == "current" for value in payload["validation_state"]["operations"].values()
    )
    without_state = {k: v for k, v in checkpoint.payload.items() if k != "validation_state"}
    assert {k: v for k, v in payload["validation"].items() if k != "ran"} == without_state
    # The finish gate accepts the fused checkpoint exactly as the separate call.
    for executor in (fused, separate):
        assert executor.execute(
            "finish_generation", {"status": "complete", "summary": "done"}
        ).completion_status == ("complete")


def test_fused_patch_failure_and_syntax_error_skip_the_checkpoint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    executor, calls, _ = _executor(tmp_path, monkeypatch)
    failed = executor.execute(
        "apply_patch", {"patch": _patch("missing = 1", "value = 9"), "validate": True}
    )
    assert calls == [] and not failed.payload["ok"] and failed.image_paths == ()
    assert failed.payload["validation"]["ran"] is False
    assert "repair_hint" in failed.payload and failed.payload["revision"] == 0
    assert failed.payload["validation_state"]["operations"]["check"]["status"] == "not_run"

    broken = executor.execute("write_model", {"content": "def broken(:\n", "validate": True})
    assert calls == [] and broken.payload["ok"] and broken.payload["revision"] == 1
    assert broken.payload["validation"]["ran"] is False
    assert "syntax" in broken.payload["validation"]["reason"]


def test_fused_patch_and_noop_rewrite_validate_the_current_revision(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    executor, calls, _ = _executor(tmp_path, monkeypatch)
    executor.execute("write_model", {"content": "value = 2\n", "validate": None})
    assert calls == []
    patched = executor.execute(
        "apply_patch", {"patch": _patch("value = 2", "value = 3"), "validate": True}
    ).payload
    assert patched["revision"] == 2 and patched["validation"]["check"]["revision"] == 2
    executor.execute("write_model", {"content": "value = 4\n", "validate": False})
    stale = executor.validation_state()["operations"]
    assert all(value["status"] == "stale" for value in stale.values())
    calls.clear()
    # A no-op rewrite keeps the revision and can still (re)validate it.
    noop = executor.execute("write_model", {"content": "value = 4\n", "validate": True}).payload
    assert noop["output"]["changed"] is False and calls == ["check", "compile", "render"]
    assert all(
        value["status"] == "current" for value in noop["validation_state"]["operations"].values()
    )
    invalid = executor.execute("write_model", {"content": "value = 5\n", "validate": "yes"})
    assert not invalid.payload["ok"] and executor.revision == 3


def _large_check_output() -> dict[str, Any]:
    notes = [
        {
            "severity": "note",
            "code": "NOTE_ALLOWED_OVERLAP",
            "details": f"allow_overlap('segment_{index:03d}', 'segment_{index + 1:03d}') " * 4,
            "blocking": False,
            "dedupe_key": f"note{index}",
        }
        for index in range(400)
    ]
    failure = {
        "severity": "failure",
        "code": "QC_REAL_OVERLAP",
        "details": "pair=('segment_063','plug') min_depth=0.0076",
        "blocking": True,
        "dedupe_key": "fail",
    }
    warning = {"severity": "warning", "code": "PHYSICS_MASS", "details": "light", "dedupe_key": "w"}
    return {
        "status": "failure",
        "summary": "status=failure failures=1 warnings=1 notes=400",
        "signals": [*notes, warning, failure, failure],
        "warnings": ["mesh shipped without corner normals"] * 50,
    }


def test_oversized_check_result_is_reduced_with_a_readable_full_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    executor, _calls, _ = _executor(tmp_path, monkeypatch, check_output=_large_check_output())
    executor.execute("write_model", {"content": "value = 2\n"})
    result = executor.execute("check_model", {})
    payload = result.payload
    reduced = payload["result_reduced"]
    assert payload["ok"] is True and payload["revision"] == 1
    assert reduced["full_bytes"] > DIAGNOSTIC_RESULT_LIMIT_BYTES
    assert len(json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode()) < (
        DIAGNOSTIC_RESULT_LIMIT_BYTES // 2
    )
    findings = reduced["priority_findings"]
    assert [finding.get("code") for finding in findings[:2]] == ["QC_REAL_OVERLAP", "PHYSICS_MASS"]
    assert findings[0]["count"] == 2 and findings[0]["location"] == "output.signals[401]"
    assert findings[2]["message"] == "mesh shipped without corner normals"
    assert findings[2]["count"] == 50
    assert payload["validation_state"]["operations"]["check"]["status"] == "current"
    assert reduced["detail_path"] == "author_feedback/diagnostics/check_model_r1_0001.json"
    # The trace keeps the complete payload and records the reduction sizes.
    assert result.trace_payload is not None and "result_reduced" not in result.trace_payload
    assert result.reduction == {
        "full_bytes": reduced["full_bytes"],
        "reduced_bytes": len(json.dumps(payload, ensure_ascii=False, separators=(",", ":"))),
        "limit_bytes": DIAGNOSTIC_RESULT_LIMIT_BYTES,
        "detail_path": reduced["detail_path"],
    }
    read = executor.execute("read_file", {"path": reduced["detail_path"], "limit": 1200}).payload
    assert read["ok"] and read["output"]["path"] == reduced["detail_path"]
    pages = [read["output"]["content"]]
    while read["output"]["next_offset"]:
        read = executor.execute(
            "read_file", {"path": reduced["detail_path"], "offset": read["output"]["next_offset"]}
        ).payload
        pages.append(read["output"]["content"])
    assert json.loads("\n".join(pages)) == dict(result.trace_payload)

    # Same input, same reduction; only the detail file number advances.
    again = executor.execute("check_model", {}).payload
    assert again["result_reduced"]["detail_path"].endswith("_r1_0002.json")
    first = {**payload, "result_reduced": {**reduced, "detail_path": ""}}
    second = {**again, "result_reduced": {**again["result_reduced"], "detail_path": ""}}
    assert first == second
    # A restarted executor keeps numbering and read access for saved detail files.
    restarted = GenerationToolExecutor(
        executor.workspace,
        check_runner=executor.check_runner,
        compile_runner=executor.compile_runner,
    )
    assert restarted.diagnostic_detail_count == 2
    assert restarted.execute("read_file", {"path": reduced["detail_path"]}).payload["ok"]


def test_small_results_and_reference_reads_are_unchanged(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    executor, _calls, _ = _executor(tmp_path, monkeypatch, check_output={"status": "success"})
    executor.execute("write_model", {"content": "value = 2\n"})
    result = executor.execute("check_model", {})
    assert "result_reduced" not in result.payload and result.reduction is None
    assert result.payload["output"] == {"status": "success"}
    assert not (executor.workspace.root / "author_feedback" / "diagnostics").exists()


def test_reduction_is_deterministic_and_keeps_head_and_tail() -> None:
    payload = {
        "ok": False,
        "revision": 3,
        "check": {"ok": False, "output": {"items": list(range(5000)), "text": "x" * 90_000}},
    }
    first = reduce_diagnostic_payload(payload, detail_path="d.json", full_bytes=1)
    assert first == reduce_diagnostic_payload(payload, detail_path="d.json", full_bytes=1)
    assert list(first)[:3] == ["ok", "revision", "result_reduced"]
    items = first["check"]["output"]["items"]
    assert items[0] == 0 and items[-1] == 4999 and "items omitted" in items[len(items) // 2]
    text = first["check"]["output"]["text"]
    assert text.startswith("x") and "characters omitted" in text and text.endswith("x")


def test_harness_sends_the_reduced_result_and_traces_its_sizes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    executor, _calls, candidate = _executor(
        tmp_path, monkeypatch, check_output=_large_check_output()
    )
    from PIL import Image

    Image.new("RGB", (8, 8), "red").save(candidate)
    client = _ScriptedClient(
        [
            [_call("edit", "write_model", {"content": "value = 2\n", "validate": True})],
            [_call("done", "finish_generation", {"status": "complete", "summary": "done"})],
        ]
    )
    result = ProviderHarness(
        progress_label="Provider Generation",
        workspace=executor.workspace,
        client=client,
        tool_executor=executor,
        tool_schemas=build_generation_tool_schemas(),
        max_turns=4,
    ).run(prompt="Build")
    assert result.status == "complete"
    history = client.inputs[1]
    output = json.loads(history[-2]["output"])
    assert output["validation"]["ran"] is True and "result_reduced" in output
    assert len(history[-2]["output"].encode()) < DIAGNOSTIC_RESULT_LIMIT_BYTES
    assert history[-1]["role"] == "user" and len(history[-1]["content"]) == 2
    events = [
        json.loads(line)
        for line in (executor.workspace.root / ".provider-run/events.jsonl")
        .read_text()
        .splitlines()
    ]
    write = next(event for event in events if event.get("tool_name") == "write_model")
    assert write["output_reduction"]["full_bytes"] > DIAGNOSTIC_RESULT_LIMIT_BYTES
    assert write["output_reduction"]["detail_path"].startswith("author_feedback/diagnostics/")
    assert "result_reduced" not in write["output"]
    assert write["output"]["validation"]["check"]["output"]["signals"][-1]["code"] == (
        "QC_REAL_OVERLAP"
    )
