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

import json
from pathlib import Path

import pytest

from storage.repo import StorageRepo
from usdcraft import cli as usdcraft_cli


def _capture(monkeypatch: pytest.MonkeyPatch) -> list[list[str]]:
    calls: list[list[str]] = []

    def fake_main(argv: list[str]) -> int:
        calls.append(argv)
        return 0

    monkeypatch.setattr("usdcraft.simulation.eval.run.main", fake_main)
    return calls


def _option(argv: list[str], name: str) -> list[str]:
    return [argv[i + 1] for i, value in enumerate(argv) if value == name]


def test_eval_runs_a_record_with_its_declared_test_plan(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = _capture(monkeypatch)
    record = "rec_lamp_20261129_000000_aaaaaaaa"
    layout = StorageRepo(tmp_path).layout
    usd = layout.record_materialization_dir(record) / "isaac" / "asset.usda"
    usd.parent.mkdir(parents=True)
    usd.write_text("#usda 1.0\n")
    engine = tmp_path / "isaac-env" / "bin" / "python"
    monkeypatch.setenv("USDCRAFT_ENGINE_PYTHON", str(engine))

    assert usdcraft_cli.main(["eval", "--repo-root", str(tmp_path), "--record", record]) == 0
    (argv,) = calls
    assert _option(argv, "--engine-python") == [str(engine)]
    assert _option(argv, "--backend") == ["physx"]
    assert _option(argv, "--usd") == [str(usd)]
    assert _option(argv, "--gt") == ["declared"]
    # No --probe: the run takes the asset's declared plan (drop, pick and its listed tests).
    assert _option(argv, "--probe") == []
    output = Path(_option(argv, "--output")[0])
    assert output.parent == layout.cache_root / "record_evals" / record


def test_eval_takes_a_usd_and_named_tests(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls = _capture(monkeypatch)
    usd = tmp_path / "build" / "isaac" / "asset.usda"
    usd.parent.mkdir(parents=True)
    usd.write_text("#usda 1.0\n")
    argv = ["eval", "--usd", str(usd), "--probe", "pick", "--probe", "drop", "--engine-python"]
    argv += [str(tmp_path / "python"), "--output", str(tmp_path / "out")]

    assert usdcraft_cli.main(argv) == 0
    (forwarded,) = calls
    assert _option(forwarded, "--probe") == ["pick", "drop"]
    assert _option(forwarded, "--name") == ["build"]
    assert _option(forwarded, "--output") == [str(tmp_path / "out")]


def test_eval_still_takes_the_type_based_set_when_asked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = _capture(monkeypatch)
    usd = tmp_path / "asset.usda"
    usd.write_text("#usda 1.0\n")
    argv = ["eval", "--usd", str(usd), "--probe", "applicable", "--skip-probe", "drop"]
    argv += ["--engine-python", str(tmp_path / "python"), "--output", str(tmp_path / "out")]

    assert usdcraft_cli.main(argv) == 0
    (forwarded,) = calls
    assert _option(forwarded, "--gt") == ["declared"]
    assert _option(forwarded, "--probe") == ["applicable"]
    assert _option(forwarded, "--skip-probe") == ["drop"]


def test_eval_needs_an_engine_and_a_materialized_asset(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    calls = _capture(monkeypatch)
    monkeypatch.delenv("USDCRAFT_ENGINE_PYTHON", raising=False)
    usd = tmp_path / "asset.usda"
    usd.write_text("#usda 1.0\n")

    assert usdcraft_cli.main(["eval", "--usd", str(usd)]) == 2
    assert "USDCRAFT_ENGINE_PYTHON" in capsys.readouterr().err
    record = "rec_lamp_20261129_000000_aaaaaaaa"
    argv = ["eval", "--repo-root", str(tmp_path), "--record", record, "--engine-python", "python"]
    assert usdcraft_cli.main(argv) == 2
    assert "compile or rematerialize" in capsys.readouterr().err
    assert calls == []


def test_an_eval_run_writes_its_viewer_playback(tmp_path: Path) -> None:
    from tests.test_simulation_playback import _write_render_usd, _write_run
    from usdcraft.pipeline.hashing import sha256_file
    from usdcraft.simulation.eval import run as run_module

    # A compile output: model.usdz beside isaac/, whose asset.usda the eval ran.
    out = tmp_path / "out"
    (out / "isaac").mkdir(parents=True)
    (out / "isaac" / "model.usdc").write_bytes(b"physx")
    (out / "isaac" / "asset.usda").write_text("#usda 1.0\n")
    from pxr import Sdf, UsdUtils

    _write_render_usd(tmp_path / "render" / "model.usda")
    assert UsdUtils.CreateNewUsdzPackage(
        Sdf.AssetPath(str(tmp_path / "render" / "model.usda")), str(out / "model.usdz")
    )
    run_dir = tmp_path / "eval" / "physx_pick_r0"
    _write_run(run_dir, frames=31, hz=30.0)

    run_module._write_playback(run_dir, out / "isaac" / "asset.usda")
    document = json.loads((run_dir / "playback.json").read_text())
    assert document["scenario"] == "pick" and (run_dir / "playback.bin").is_file()
    assert document["materialization_sha256"] == sha256_file(out / "isaac" / "model.usdc")

    # Without a model.usdz there is nothing to draw on: no playback, no error.
    bare = tmp_path / "bare" / "physx_pick_r0"
    _write_run(bare, frames=31, hz=30.0)
    run_module._write_playback(bare, tmp_path / "missing" / "isaac" / "asset.usda")
    assert not (bare / "playback.json").exists()
