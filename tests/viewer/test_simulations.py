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
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from pxr import Sdf, UsdUtils

from storage.repo import StorageRepo
from tests.test_simulation_playback import _write_render_usd, _write_run
from tests.viewer.test_api import _asgi_json_request, _write_generation_record
from viewer.api.app import create_app
from viewer.api.simulations import Job, SimulationService, SubprocessEvalRunner

RECORD_ID = "rec_generation_001"
BASE = f"/api/records/{RECORD_ID}/simulations"


class FakeRunner:
    """Writes a synthetic eval run instead of starting Isaac Sim."""

    def __init__(self, fail: bool = False, gate: threading.Event | None = None) -> None:
        self.fail = fail
        self.gate = gate
        self.jobs: list[Job] = []

    def __call__(
        self,
        job: Job,
        output: Path,
        log_path: Path,
        on_state: Callable[[str], None],
        register: Callable[[Any], None],
    ) -> Path | None:
        self.jobs.append(job)
        on_state("starting_engine")
        log_path.write_text("engine starting\n")
        if self.gate is not None:
            self.gate.wait(10)
        if job.cancel.is_set():
            return None
        on_state("simulating")
        if self.fail:
            return None
        run_dir = output / f"physx_{job.scenario}_r0"
        _write_run(run_dir, frames=31, hz=30.0)
        (output / "grip_target.json").write_text(json.dumps({"target": "Links/box"}))
        return run_dir


def _materialize(repo: StorageRepo, tmp_path: Path, content: bytes = b"usd-v1") -> None:
    materialization = repo.layout.record_materialization_dir(RECORD_ID)
    (materialization / "isaac").mkdir(parents=True, exist_ok=True)
    (materialization / "isaac" / "model.usdc").write_bytes(content)
    (materialization / "isaac" / "asset.usda").write_text("#usda 1.0\n")
    source = tmp_path / "render" / "model.usda"
    source.parent.mkdir(exist_ok=True)
    if not source.exists():
        _write_render_usd(source)
    assert UsdUtils.CreateNewUsdzPackage(
        Sdf.AssetPath(str(source)), str(materialization / "model.usdz")
    )


def _app(
    tmp_path: Path,
    runner: Any,
    *,
    read_only: bool = False,
    engine: bool = True,
    tests: tuple[str, ...] = ("drop", "pick", "joint_sweep"),
) -> tuple[Any, StorageRepo]:
    repo = StorageRepo(tmp_path)
    repo.ensure_layout()
    _write_generation_record(repo)
    _materialize(repo, tmp_path)
    engine_python = tmp_path / "engine" / "python"
    engine_python.parent.mkdir(exist_ok=True)
    engine_python.write_text("#!/bin/sh\n")
    engine_python.chmod(0o755)
    app = create_app(
        repo_root=tmp_path,
        read_only=read_only,
        engine_python=engine_python if engine else None,
        simulation_runner=runner,
    )
    service: SimulationService = app.state.simulation_service
    service._gpu_setting = "Test GPU, 1 MiB"
    # The placeholder asset has no bodies: the tests it is meant to run are given here.
    service.offered = lambda record_id: list(tests)  # type: ignore[method-assign]
    service._versions = {"isaacsim": "6.0.1.0"}
    return app, repo


def test_a_started_simulation_is_stored_as_playback(tmp_path: Path) -> None:
    runner = FakeRunner()
    app, repo = _app(tmp_path, runner)
    status, body = _asgi_json_request(app, "GET", "/api/status")
    assert status == 200
    assert body["simulation"] == {
        "enabled": True,
        "reason": None,
        "engine_versions": {"isaacsim": "6.0.1.0"},
        "gpu": "Test GPU, 1 MiB",
    }

    status, started = _asgi_json_request(app, "POST", BASE, {"scenario": "pick", "target": "auto"})
    assert status == 200, started
    sim_id = started["sim_id"]
    assert started["state"] == "queued" and started["target"] == "auto"
    assert app.state.simulation_service.wait_idle()
    assert runner.jobs[0].usd.name == "asset.usda"

    status, listing = _asgi_json_request(app, "GET", BASE)
    assert status == 200
    (run,) = listing["runs"]
    assert run["sim_id"] == sim_id and run["state"] == "done"
    assert run["playback_available"] is True and run["stale"] is False
    assert run["grip_target"] == "Links/box"
    assert set(run["timings"]) >= {"simulation_s", "conversion_s", "total_s"}
    assert listing["active"] == [] and listing["queue"] == []
    assert [s["id"] for s in listing["scenarios"]] == ["drop", "pick", "joint_sweep"]

    status, detail = _asgi_json_request(app, "GET", f"{BASE}/{sim_id}")
    assert status == 200
    document = detail["playback_document"]
    assert document["scenario"] == "pick" and document["sim_id"] == sim_id
    status, data = _asgi_json_request(app, "GET", f"{BASE}/{sim_id}/playback.bin")
    assert status == 200
    sim_dir = repo.layout.cache_root / "record_simulations" / RECORD_ID / sim_id
    assert (sim_dir / "playback.bin").stat().st_size == document["bin_bytes"]
    # The raw eval output is not kept; its run.json is.
    assert not (sim_dir / "eval").exists() and (sim_dir / "run.json").is_file()

    # A rematerialized record shows the result as stale.
    (repo.layout.record_materialization_dir(RECORD_ID) / "isaac" / "model.usdc").write_bytes(
        b"usd-v2"
    )
    _, listing = _asgi_json_request(app, "GET", BASE)
    assert listing["runs"][0]["stale"] is True

    # The same record through the other product's route is not found.
    status, _ = _asgi_json_request(
        app, "GET", f"/api/reconstruction-records/{RECORD_ID}/simulations"
    )
    assert status == 404

    status, deleted = _asgi_json_request(app, "DELETE", f"{BASE}/{sim_id}")
    assert status == 200 and deleted == {"sim_id": sim_id, "cancelled": False, "deleted": True}
    assert not sim_dir.exists()


def test_every_offered_scenario_starts(tmp_path: Path) -> None:
    # A scenario the Viewer lists must pass request validation (joint_sweep once hit a length cap).
    from viewer.api.simulations import SCENARIOS

    runner = FakeRunner()
    app, _ = _app(tmp_path, runner, tests=tuple(SCENARIOS))
    _, listing = _asgi_json_request(app, "GET", BASE)
    offered = [s["id"] for s in listing["scenarios"]]
    assert offered == list(SCENARIOS)
    for scenario in offered:
        status, started = _asgi_json_request(app, "POST", BASE, {"scenario": scenario})
        assert status == 200, (scenario, started)
    assert app.state.simulation_service.wait_idle()
    assert [job.scenario for job in runner.jobs] == offered


def test_only_the_assets_own_tests_start(tmp_path: Path) -> None:
    app, _ = _app(tmp_path, FakeRunner(), tests=("drop", "pick"))
    _, listing = _asgi_json_request(app, "GET", BASE)
    assert [s["id"] for s in listing["scenarios"]] == ["drop", "pick"]
    status, body = _asgi_json_request(app, "POST", BASE, {"scenario": "liquid_carry_pour"})
    assert status == 400 and "not a test of this asset" in body["detail"]


def test_the_offer_follows_the_asset_and_falls_back_to_drop_and_pick(tmp_path: Path) -> None:
    from viewer.api.simulations import SimulationService

    repo = StorageRepo(tmp_path)
    repo.ensure_layout()
    _write_generation_record(repo)
    _materialize(repo, tmp_path)
    service = SimulationService(repo, engine_python=None, read_only=False)
    # The placeholder asset.usda has no default prim: only the basic tests are offered.
    assert service.offered(RECORD_ID) == ["drop", "pick"]


def test_failed_eval_keeps_its_log(tmp_path: Path) -> None:
    app, _ = _app(tmp_path, FakeRunner(fail=True))
    status, started = _asgi_json_request(app, "POST", BASE, {"scenario": "drop"})
    assert status == 200 and started["target"] is None
    assert app.state.simulation_service.wait_idle()
    _, detail = _asgi_json_request(app, "GET", f"{BASE}/{started['sim_id']}")
    assert detail["state"] == "failed" and detail["playback_available"] is False
    assert "no trajectory" in detail["error"]
    assert detail["log_tail"] == ["engine starting"]
    status, _ = _asgi_json_request(app, "GET", f"{BASE}/{started['sim_id']}/playback.bin")
    assert status == 404


def test_read_only_and_engineless_viewers_refuse_to_start(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # An engineless viewer must not pick up the engine from the host environment.
    monkeypatch.delenv("USDCRAFT_ENGINE_PYTHON", raising=False)
    app, _ = _app(tmp_path / "ro", FakeRunner(), read_only=True)
    status, body = _asgi_json_request(app, "GET", "/api/status")
    assert body["simulation"]["enabled"] is False and "read-only" in body["simulation"]["reason"]
    status, _ = _asgi_json_request(app, "POST", BASE, {"scenario": "drop"})
    assert status == 403
    status, listing = _asgi_json_request(app, "GET", BASE)
    assert status == 200 and listing["runs"] == []

    app, _ = _app(tmp_path / "off", FakeRunner(), engine=False)
    status, body = _asgi_json_request(app, "GET", "/api/status")
    assert body["simulation"]["enabled"] is False
    assert "--engine-python" in body["simulation"]["reason"]
    status, _ = _asgi_json_request(app, "POST", BASE, {"scenario": "drop"})
    assert status == 503


@pytest.mark.parametrize(
    ("payload", "code"),
    [
        ({"scenario": "X9"}, 400),
        ({"scenario": "pick", "target": "../etc"}, 400),
        ({"scenario": "pick", "target": "Links/a b"}, 400),
    ],
)
def test_bad_requests_are_refused(tmp_path: Path, payload: dict[str, Any], code: int) -> None:
    app, _ = _app(tmp_path, FakeRunner())
    status, _ = _asgi_json_request(app, "POST", BASE, payload)
    assert status == code
    status, _ = _asgi_json_request(app, "GET", f"{BASE}/..%2Fx")
    assert status == 404
    status, _ = _asgi_json_request(app, "GET", "/api/records/rec_missing_001/simulations")
    assert status == 404


def test_jobs_run_one_at_a_time_and_a_queued_job_can_be_cancelled(tmp_path: Path) -> None:
    gate = threading.Event()
    runner = FakeRunner(gate=gate)
    app, _ = _app(tmp_path, runner)
    _, first = _asgi_json_request(app, "POST", BASE, {"scenario": "drop"})
    _, second = _asgi_json_request(app, "POST", BASE, {"scenario": "drop"})
    _, listing = _asgi_json_request(app, "GET", BASE)
    assert listing["queue"] == [first["sim_id"], second["sim_id"]]
    status, cancelled = _asgi_json_request(app, "DELETE", f"{BASE}/{second['sim_id']}")
    assert status == 200 and cancelled["cancelled"] is True
    gate.set()
    assert app.state.simulation_service.wait_idle()
    _, listing = _asgi_json_request(app, "GET", BASE)
    states = {r["sim_id"]: r["state"] for r in listing["runs"]}
    assert states == {first["sim_id"]: "done", second["sim_id"]: "cancelled"}
    assert [job.sim_id for job in runner.jobs] == [first["sim_id"]]


def test_a_running_job_is_cancelled(tmp_path: Path) -> None:
    gate = threading.Event()
    app, _ = _app(tmp_path, FakeRunner(gate=gate))
    _, job = _asgi_json_request(app, "POST", BASE, {"scenario": "drop"})
    service = app.state.simulation_service
    for _ in range(200):
        if service._current is not None:
            break
        threading.Event().wait(0.01)
    status, cancelled = _asgi_json_request(app, "DELETE", f"{BASE}/{job['sim_id']}")
    assert status == 200 and cancelled["cancelled"] is True
    gate.set()
    assert service.wait_idle()
    _, detail = _asgi_json_request(app, "GET", f"{BASE}/{job['sim_id']}")
    assert detail["state"] == "cancelled"


def test_a_restart_marks_unfinished_jobs_failed(tmp_path: Path) -> None:
    app, repo = _app(tmp_path, FakeRunner())
    sim_dir = (
        repo.layout.cache_root / "record_simulations" / RECORD_ID / "rest-20261119T000000-abcdef"
    )
    sim_dir.mkdir(parents=True)
    (sim_dir / "eval").mkdir()
    meta = {
        "sim_id": sim_dir.name,
        "record_id": RECORD_ID,
        "pipeline": "generation",
        "scenario": "rest",
        "state": "simulating",
        "created_at": "2026-11-19T00:00:00Z",
    }
    (sim_dir / "meta.json").write_text(json.dumps(meta))
    app = create_app(repo_root=tmp_path)
    _, detail = _asgi_json_request(app, "GET", f"{BASE}/{sim_dir.name}")
    assert detail["state"] == "failed" and "stopped" in detail["error"]
    assert not (sim_dir / "eval").exists()


def test_the_eval_command_matches_the_batch_flags(tmp_path: Path) -> None:
    job = Job(
        record_id=RECORD_ID,
        pipeline="generation",
        sim_id="pick-20261119T000000-abcdef",
        directory=tmp_path,
        scenario="pick",
        target="Links/handle",
        usd=tmp_path / "asset.usda",
        render_usd=tmp_path / "model.usdz",
        materialization_sha256="0",
        cancel=threading.Event(),
    )
    command = SubprocessEvalRunner(Path("/engine/python")).command(job, tmp_path / "eval")
    assert command[1:3] == ["-m", "usdcraft.simulation.eval"]
    flags = " ".join(command[3:])
    for expected in (
        "--engine-python /engine/python",
        "--backend physx",
        "--gt declared",
        "--probe pick",
        "--max-repeats 1",
        "--keep-trajectory all",
        "--video none",
        "--target Links/handle",
    ):
        assert expected in flags


def test_usdcraft_eval_playbacks_are_listed_and_played_but_not_deleted(tmp_path: Path) -> None:
    from usdcraft.simulation.playback import convert_run

    app, repo = _app(tmp_path, FakeRunner())
    materialization = repo.layout.record_materialization_dir(RECORD_ID)
    run_dir = (
        repo.layout.cache_root / "record_evals" / RECORD_ID / "20261202T120000" / "physx_pick_r0"
    )
    _write_run(run_dir, frames=31, hz=30.0)
    sha = app.state.simulation_service.materialization_sha256(RECORD_ID)
    convert_run(
        run_dir, materialization / "model.usdz", run_dir, extra={"materialization_sha256": sha}
    )

    status, listing = _asgi_json_request(app, "GET", BASE)
    assert status == 200
    (run,) = listing["runs"]
    assert run["sim_id"] == "eval-20261202T120000-physx_pick_r0" and run["source"] == "eval"
    assert run["scenario"] == "pick" and run["playback_available"] and not run["stale"]
    assert run["verdict"] == {"problem": None, "flag": None}

    status, detail = _asgi_json_request(app, "GET", f"{BASE}/{run['sim_id']}")
    assert status == 200 and detail["playback_document"]["scenario"] == "pick"
    status, _ = _asgi_json_request(app, "GET", f"{BASE}/{run['sim_id']}/playback.bin")
    assert status == 200
    status, body = _asgi_json_request(app, "DELETE", f"{BASE}/{run['sim_id']}")
    assert status == 400 and "record_evals" in body["detail"]
    assert (run_dir / "playback.bin").is_file()


def test_eval_repeats_are_named(tmp_path: Path) -> None:
    import json
    import shutil

    from usdcraft.simulation.playback import convert_run

    app, repo = _app(tmp_path, FakeRunner())
    materialization = repo.layout.record_materialization_dir(RECORD_ID)
    stamp_dir = repo.layout.cache_root / "record_evals" / RECORD_ID / "20261202T120000"
    first = stamp_dir / "physx_pick_r0"
    _write_run(first, frames=31, hz=30.0)
    sha = app.state.simulation_service.materialization_sha256(RECORD_ID)
    convert_run(first, materialization / "model.usdz", first, extra={"materialization_sha256": sha})
    for repeat, perturbation in ((1, None), (2, {"repeat": 2, "yaw_deg": -15.0})):
        run_dir = stamp_dir / f"physx_pick_r{repeat}"
        shutil.copytree(first, run_dir)
        record = json.loads((run_dir / "run.json").read_text())
        record.update(repeat=repeat, perturbation=perturbation)
        (run_dir / "run.json").write_text(json.dumps(record))

    status, listing = _asgi_json_request(app, "GET", BASE)
    assert status == 200
    titles = {run["sim_id"].rsplit("_", 1)[1]: run["title"] for run in listing["runs"]}
    assert titles["r1"] == "Pick · 2/3"
    assert titles["r2"] == "Pick · 3/3 · turned -15°"
