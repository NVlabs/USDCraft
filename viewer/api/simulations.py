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

"""Stored simulation playbacks and the one-at-a-time simulation queue of the Viewer.

This is the Viewer's one deliberate write outside the two record mutations: derived, deletable
simulation results under ``data/cache/record_simulations/<record-id>/<sim-id>/``. Each holds
``meta.json`` (scenario, state, timings, log tail and the materialization it was simulated from),
and once done the playback files of ``usdcraft.simulation.playback`` (``playback.json``,
``playback.bin``) plus the eval's ``run.json``. A result is bound to the SHA-256 of the record's
materialized ``isaac/model.usdc``; after ``usdcraft rematerialize`` older results are ``stale``.

Starting a simulation needs an engine (``usdcraft viewer --engine-python``) and a writable Viewer;
playback of stored results needs neither. One job runs at a time (FIFO): it runs
``python -m usdcraft.simulation.eval`` on the materialization's ``isaac/asset.usda`` in a
subprocess, converts the trajectory and deletes the raw eval output. Job state lives in
``meta.json``, so a reloaded page sees it; jobs a stopped Viewer left unfinished are marked failed
when the next Viewer starts. The Viewer still never compiles or rematerializes a record.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import secrets
import shutil
import signal
import subprocess
import sys
import threading
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal, Protocol

from storage.identifiers import validate_record_id
from storage.repo import StorageRepo
from viewer.api.training_annotations import _record_pipeline

logger = logging.getLogger(__name__)

SIMULATIONS_DIR = "record_simulations"
META = "meta.json"
EVAL_DIR = "eval"
EVAL_LOG = "eval.log"
RUN_JSON = "run.json"
PHYSX_ENTRY = Path("isaac") / "model.usdc"
EVAL_ENTRY = Path("isaac") / "asset.usda"
RENDER_ENTRY = Path("model.usdz")
# Isaac Lab prints this once Kit is up (usdcraft.simulation.eval.run.KIT_STARTED).
KIT_STARTED = "AppLauncher initialization complete"
LOG_TAIL_LINES = 40
STARTUP_TIMEOUT_S = 300.0
PROCESS_TIMEOUT_S = 2400.0
CANCEL_GRACE_S = 10.0

Pipeline = Literal["generation", "reconstruction"]
State = Literal[
    "queued", "starting_engine", "simulating", "converting", "done", "failed", "cancelled"
]
ACTIVE_STATES = ("queued", "starting_engine", "simulating", "converting")
TERMINAL_STATES = ("done", "failed", "cancelled")

# The action tests of the eval catalog (``usdcraft.simulation.eval.protocol.CATALOG``), titled as
# the Viewer shows them; a record is offered the ones it is meant to run (``declared.asset_tests``).
SCENARIOS: dict[str, dict[str, str]] = {
    "drop": {"title": "Drop", "description": "Dropped from 25 cm onto the table"},
    "pick": {"title": "Pick", "description": "Lifted 10 cm by one part and held"},
    "gravity_hold": {
        "title": "Gravity hold",
        "description": "Root held; the movable joints hold their pose under gravity",
    },
    "joint_sweep": {
        "title": "Joint sweep",
        "description": "Every free joint driven to its limits and back",
    },
    "rod_root_hold": {
        "title": "Rod hold",
        "description": "A rod held by its root, lifted level, then turned to hang down",
    },
    "cloth_drape": {"title": "Cloth drape", "description": "Dropped over a sphere to drape"},
    "liquid_carry_pour": {
        "title": "Pour",
        "description": "Carried and swirled, then poured into a tray",
    },
    "squeeze": {"title": "Squeeze", "description": "Pressed 30 % between plates and let go"},
    "open_close": {
        "title": "Open / close",
        "description": "A declared joint operation carried out and brought back",
    },
    "stretch": {"title": "Stretch", "description": "Pulled long by its ends and let go"},
    "hang": {"title": "Hang", "description": "Hung on a bar by its declared hang"},
    "place_in": {
        "title": "Place in",
        "description": "Set on a plate, or a block dropped into its opening",
    },
    "turn_page": {"title": "Turn page", "description": "A bound leaf turned over"},
    "fold": {"title": "Fold", "description": "Taken by one edge, folded over and laid down"},
}
# rest, P1/P2/P3/A2: the ids of simulations saved before rest was dropped (pick starts with the
# same rest) and before the probes got their full names.
SIM_ID_PATTERN = re.compile(
    r"^(rest|P1|P2|P3|A2|" + "|".join(SCENARIOS) + r")-\d{8}T\d{6}-[0-9a-f]{6}$"
)
# A playback that ``usdcraft eval`` wrote beside one of its runs
# (data/cache/record_evals/<record>/<time>/<run>/playback.*), listed with the Viewer's own.
EVAL_ID_PATTERN = re.compile(r"^eval-(\d{8}T\d{6})-([A-Za-z0-9_]+)$")
EVALS_DIR = "record_evals"
TARGET_PATTERN = re.compile(r"^(auto|Links/[A-Za-z_][A-Za-z0-9_]*)$")


class SimulationError(Exception):
    """A refused request; ``status`` is the HTTP status the route answers."""

    def __init__(self, status: int, detail: str) -> None:
        super().__init__(detail)
        self.status = status
        self.detail = detail


def _now() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    tmp = path.with_name(f".{path.name}.{secrets.token_hex(4)}.tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _read_json(path: Path) -> dict[str, Any] | None:
    try:
        payload = json.loads(path.read_text("utf-8"))
    except (OSError, ValueError):
        return None
    return payload if isinstance(payload, dict) else None


def _tail(path: Path, lines: int = LOG_TAIL_LINES) -> list[str]:
    try:
        with path.open("rb") as handle:
            handle.seek(0, os.SEEK_END)
            size = handle.tell()
            handle.seek(max(0, size - 64_000))
            text = handle.read().decode("utf-8", "replace")
    except OSError:
        return []
    return [line[:400] for line in text.splitlines()[-lines:]]


def file_sha256(path: Path) -> str | None:
    try:
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1 << 20), b""):
                digest.update(chunk)
        return digest.hexdigest()
    except OSError:
        return None


@dataclass
class EngineInfo:
    """What ``GET /api/status`` reports about simulation."""

    enabled: bool
    reason: str | None
    engine_python: str | None
    versions: dict[str, str]
    gpu: str | None


@dataclass
class Job:
    record_id: str
    pipeline: Pipeline
    sim_id: str
    directory: Path
    scenario: str
    target: str | None
    usd: Path
    render_usd: Path
    materialization_sha256: str
    cancel: threading.Event


class EvalRunner(Protocol):
    """Runs one eval into ``output`` and returns the run directory holding ``traj.npz``.

    ``on_state`` reports ``starting_engine`` and ``simulating``; ``register`` receives the child
    process so a cancel can stop it. The default runs ``usdcraft.simulation.eval``; tests pass a
    fake that never starts Isaac Sim."""

    def __call__(
        self,
        job: Job,
        output: Path,
        log_path: Path,
        on_state: Callable[[State], None],
        register: Callable[[subprocess.Popen[bytes] | None], None],
    ) -> Path | None: ...


class SubprocessEvalRunner:
    def __init__(self, engine_python: Path) -> None:
        self.engine_python = engine_python

    def command(self, job: Job, output: Path) -> list[str]:
        command = [
            sys.executable,
            "-m",
            "usdcraft.simulation.eval",
            "--engine-python",
            str(self.engine_python),
            "--backend",
            "physx",
            "--usd",
            str(job.usd),
            "--output",
            str(output),
            "--name",
            job.record_id,
            "--gt",
            "declared",
            "--probe",
            job.scenario,
            "--max-repeats",
            "1",
            "--keep-trajectory",
            "all",
            "--video",
            "none",
            "--no-playback",
            "--startup-timeout",
            str(STARTUP_TIMEOUT_S),
            "--process-timeout",
            str(PROCESS_TIMEOUT_S),
        ]
        if job.scenario == "pick":
            command += ["--target", job.target or "auto"]
        return command

    def __call__(
        self,
        job: Job,
        output: Path,
        log_path: Path,
        on_state: Callable[[State], None],
        register: Callable[[subprocess.Popen[bytes] | None], None],
    ) -> Path | None:
        on_state("starting_engine")
        with log_path.open("ab") as log:
            process = subprocess.Popen(
                self.command(job, output),
                stdout=log,
                stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL,
                cwd=str(Path(__file__).resolve().parents[2]),
                start_new_session=True,
            )
            register(process)
            started = False
            try:
                while process.poll() is None:
                    if not started and _engine_started(output):
                        started = True
                        on_state("simulating")
                    if job.cancel.wait(1.0):
                        _stop(process)
                        return None
            finally:
                register(None)
        # A daily action's run is named after its target too (``physx_open_close_<name>_r0``).
        runs = sorted(output.glob(f"*_{job.scenario}_r0")) or sorted(
            output.glob(f"*_{job.scenario}_*r0")
        )
        return runs[0] if runs and (runs[0] / "traj.npz").is_file() else None


def _engine_started(output: Path) -> bool:
    for log in output.glob("*/engine.log"):
        try:
            if KIT_STARTED in log.read_text("utf-8", "replace"):
                return True
        except OSError:
            continue
    return False


def _stop(process: subprocess.Popen[bytes]) -> None:
    """Stop the eval and the Kit worker it started (their own process group)."""
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except OSError:
        pass
    try:
        process.wait(CANCEL_GRACE_S)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except OSError:
            pass
        process.wait()


def detect_gpu() -> str | None:
    """The first NVIDIA GPU's name and memory, from ``nvidia-smi``; None without one."""
    executable = shutil.which("nvidia-smi")
    if executable is None:
        return None
    try:
        result = subprocess.run(
            [executable, "--query-gpu=name,memory.total", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    line = result.stdout.strip().splitlines()[0] if result.stdout.strip() else ""
    return line.strip() or None


_VERSION_PROBE = (
    "import importlib.metadata as m, json\n"
    "out = {}\n"
    "for name in ('isaacsim', 'isaaclab', 'isaaclab_physx', 'warp-lang', 'torch'):\n"
    "    try:\n"
    "        out[name] = m.version(name)\n"
    "    except Exception:\n"
    "        pass\n"
    "print(json.dumps(out))\n"
)


def engine_versions(engine_python: Path) -> dict[str, str]:
    """Engine package versions read from the engine's own metadata (no Kit start)."""
    try:
        result = subprocess.run(
            [str(engine_python), "-c", _VERSION_PROBE],
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        payload = json.loads(result.stdout.strip().splitlines()[-1])
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        return {}
    return {str(k): str(v) for k, v in payload.items()} if isinstance(payload, dict) else {}


class SimulationService:
    """The record simulations store and its FIFO job queue (one worker thread)."""

    def __init__(
        self,
        repo: StorageRepo,
        *,
        engine_python: Path | None,
        read_only: bool,
        runner: EvalRunner | None = None,
        gpu: str | None | Literal["detect"] = "detect",
        versions: dict[str, str] | None = None,
    ) -> None:
        self.repo = repo
        self.root = repo.layout.cache_root / SIMULATIONS_DIR
        self.engine_python = engine_python
        self.read_only = read_only
        self._runner = runner
        self._gpu_setting = gpu
        self._gpu: str | None = None
        self._versions = versions
        self._lock = threading.Lock()
        self._queue: deque[Job] = deque()
        self._current: Job | None = None
        self._process: subprocess.Popen[bytes] | None = None
        self._wake = threading.Condition(self._lock)
        self._worker: threading.Thread | None = None
        self._hash_cache: dict[str, tuple[tuple[int, int, int], str | None]] = {}
        self._offer_cache: dict[str, tuple[str | None, list[str]]] = {}
        self.recover()

    # -- engine status -------------------------------------------------------------------------

    def gpu(self) -> str | None:
        """The GPU, detected once on first use (``nvidia-smi``)."""
        if self._gpu_setting == "detect":
            self._gpu_setting = detect_gpu()
        self._gpu = self._gpu_setting
        return self._gpu

    def info(self) -> EngineInfo:
        reason = None
        gpu = self.gpu() if self.engine_python is not None else None
        if self.read_only:
            reason = "The Viewer is read-only: stored simulations play back, none can be started."
        elif self.engine_python is None:
            reason = (
                "Simulation is off: start the Viewer with --engine-python <python of an Isaac Sim "
                "6.2.0 / Isaac Lab environment>. Stored simulations still play back."
            )
        elif not (self.engine_python.is_file() and os.access(self.engine_python, os.X_OK)):
            reason = f"The engine python is not an executable file: {self.engine_python}"
        elif gpu is None:
            reason = "No NVIDIA GPU was found (nvidia-smi); stored simulations still play back."
        if self._versions is None and reason is None and self.engine_python is not None:
            self._versions = engine_versions(self.engine_python)
        return EngineInfo(
            enabled=reason is None,
            reason=reason,
            engine_python=str(self.engine_python) if self.engine_python else None,
            versions=dict(self._versions or {}),
            gpu=gpu,
        )

    # -- records -------------------------------------------------------------------------------

    def _check_record(self, record_id: str, pipeline: Pipeline) -> Path:
        try:
            validate_record_id(record_id)
        except ValueError as exc:
            raise SimulationError(400, str(exc)) from exc
        if _record_pipeline(self.repo, record_id) != pipeline:
            raise SimulationError(404, f"Record not found: {record_id}")
        return self.repo.layout.record_materialization_dir(record_id)

    def materialization_sha256(self, record_id: str) -> str | None:
        """The binding: SHA-256 of ``isaac/model.usdc``, cached on its stat signature."""
        path = self.repo.layout.record_materialization_dir(record_id) / PHYSX_ENTRY
        try:
            stat = path.stat()
        except OSError:
            return None
        signature = (stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
        cached = self._hash_cache.get(str(path))
        if cached and cached[0] == signature:
            return cached[1]
        digest = file_sha256(path)
        self._hash_cache[str(path)] = (signature, digest)
        return digest

    def offered(self, record_id: str) -> list[str]:
        """The scenarios this record is meant to run (``declared.asset_tests``), cached on the
        materialization's hash; drop and pick when its asset cannot be read."""
        digest = self.materialization_sha256(record_id)
        cached = self._offer_cache.get(record_id)
        if cached and cached[0] == digest:
            return cached[1]
        usd = self.repo.layout.record_materialization_dir(record_id) / EVAL_ENTRY
        try:
            from usdcraft.simulation.eval.declared import asset_tests

            tests = [t for t in asset_tests(usd) if t in SCENARIOS]
        except Exception:  # noqa: BLE001 - an unreadable asset still offers the basic tests
            tests = ["drop", "pick"]
        self._offer_cache[record_id] = (digest, tests)
        return tests

    def record_dir(self, record_id: str) -> Path:
        return self.root / record_id

    def _sim_dir(self, record_id: str, sim_id: str) -> Path:
        if not SIM_ID_PATTERN.match(sim_id):
            raise SimulationError(404, f"Simulation not found: {sim_id}")
        return self.record_dir(record_id) / sim_id

    def _eval_dir(self, record_id: str, sim_id: str) -> Path | None:
        match = EVAL_ID_PATTERN.match(sim_id)
        if not match:
            return None
        return self.repo.layout.cache_root / EVALS_DIR / record_id / match[1] / match[2]

    def _eval_entry(
        self, record_id: str, pipeline: Pipeline, run_dir: Path, current_sha: str | None
    ) -> dict[str, Any] | None:
        """One ``usdcraft eval`` run with a playback, in the shape of a stored simulation."""
        document = _read_json(run_dir / "playback.json")
        if document is None or not (run_dir / "playback.bin").is_file():
            return None
        record = _read_json(run_dir / RUN_JSON) or {}
        from usdcraft.simulation.eval.run import run_flag, run_problem, run_unmeasured

        stamp = run_dir.parent.name
        created = datetime.strptime(stamp, "%Y%m%dT%H%M%S").replace(tzinfo=UTC)
        scenario = str(document.get("scenario") or (record.get("probe") or {}).get("id") or "")
        bound = document.get("materialization_sha256")
        title = SCENARIOS.get(scenario, {}).get("title", scenario)
        # A test with several repeats (pick runs 3) leaves one run each: name which one it is, and
        # the turn a perturbed repeat (eval --perturb) was given.
        stem = run_dir.name.rsplit("_r", 1)[0]
        repeats = len(list(run_dir.parent.glob(f"{stem}_r*")))
        repeat = record.get("repeat")
        if repeats > 1 and isinstance(repeat, int):
            title = f"{title} · {repeat + 1}/{repeats}"
        yaw = (record.get("perturbation") or {}).get("yaw_deg")
        if yaw:
            title = f"{title} · turned {yaw:+.0f}°"
        return {
            "sim_id": f"eval-{stamp}-{run_dir.name}",
            "source": "eval",
            "record_id": record_id,
            "pipeline": pipeline,
            "scenario": scenario,
            "title": title,
            "target": None,
            "grip_target": document.get("grip_target"),
            "state": "done",
            "created_at": created.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "materialization_sha256": bound,
            "engine_versions": document.get("versions") or {},
            "timings": {},
            "log_tail": [],
            "error": None,
            "run_status": record.get("status") or document.get("status"),
            "run_failure": record.get("failure"),
            "verdict": {
                "problem": run_problem(record) or run_unmeasured(record),
                "flag": run_flag(record),
            },
            "playback": {
                "json": "playback.json",
                "bin": "playback.bin",
                "playback_bytes": int(document.get("bin_bytes") or 0),
            },
            "stale": bool(bound and current_sha and bound != current_sha),
            "playback_available": True,
        }

    def _eval_runs(
        self, record_id: str, pipeline: Pipeline, current_sha: str | None
    ) -> list[dict[str, Any]]:
        root = self.repo.layout.cache_root / EVALS_DIR / record_id
        entries = []
        for playback in sorted(root.glob("*/*/playback.json")) if root.is_dir() else []:
            run_dir = playback.parent
            if not EVAL_ID_PATTERN.match(f"eval-{run_dir.parent.name}-{run_dir.name}"):
                continue
            entry = self._eval_entry(record_id, pipeline, run_dir, current_sha)
            if entry is not None:
                entries.append(entry)
        return entries

    def _entry(self, meta: dict[str, Any], current_sha: str | None) -> dict[str, Any]:
        bound = meta.get("materialization_sha256")
        entry = dict(meta)
        entry["stale"] = bool(bound and current_sha and bound != current_sha)
        entry["playback_available"] = meta.get("state") == "done" and bool(meta.get("playback"))
        return entry

    def runs(self, record_id: str, pipeline: Pipeline) -> dict[str, Any]:
        self._check_record(record_id, pipeline)
        current_sha = self.materialization_sha256(record_id)
        runs = []
        directory = self.record_dir(record_id)
        if directory.is_dir():
            for child in directory.iterdir():
                if not SIM_ID_PATTERN.match(child.name):
                    continue
                meta = _read_json(child / META)
                if meta is not None and meta.get("pipeline") == pipeline:
                    runs.append(self._entry(meta, current_sha))
        runs.extend(self._eval_runs(record_id, pipeline, current_sha))
        runs.sort(key=lambda m: str(m.get("created_at", "")), reverse=True)
        with self._lock:
            queued = [job.sim_id for job in self._queue]
            current = self._current.sim_id if self._current else None
        return {
            "record_id": record_id,
            "materialization_sha256": current_sha,
            "runs": runs,
            "active": [r for r in runs if r.get("state") in ACTIVE_STATES],
            "queue": ([current] if current else []) + queued,
            "scenarios": [{"id": k, **SCENARIOS[k]} for k in self.offered(record_id)],
        }

    def get(self, record_id: str, pipeline: Pipeline, sim_id: str) -> dict[str, Any]:
        self._check_record(record_id, pipeline)
        run_dir = self._eval_dir(record_id, sim_id)
        if run_dir is not None:
            evaluated = self._eval_entry(
                record_id, pipeline, run_dir, self.materialization_sha256(record_id)
            )
            if evaluated is None:
                raise SimulationError(404, f"Simulation not found: {sim_id}")
            evaluated["playback_document"] = _read_json(run_dir / "playback.json")
            return evaluated
        directory = self._sim_dir(record_id, sim_id)
        meta = _read_json(directory / META)
        if meta is None or meta.get("pipeline") != pipeline:
            raise SimulationError(404, f"Simulation not found: {sim_id}")
        entry = self._entry(meta, self.materialization_sha256(record_id))
        if entry["playback_available"]:
            entry["playback_document"] = _read_json(directory / meta["playback"]["json"])
        return entry

    def playback_bin(self, record_id: str, pipeline: Pipeline, sim_id: str) -> Path:
        meta = self.get(record_id, pipeline, sim_id)
        if not meta.get("playback_available"):
            raise SimulationError(404, f"Simulation {sim_id} has no playback")
        folder = self._eval_dir(record_id, sim_id) or self._sim_dir(record_id, sim_id)
        path = folder / str(meta["playback"]["bin"])
        if not path.is_file():
            raise SimulationError(404, f"Simulation {sim_id} has no playback")
        return path

    # -- mutations -----------------------------------------------------------------------------

    def start(
        self, record_id: str, pipeline: Pipeline, scenario: str, target: str | None
    ) -> dict[str, Any]:
        if self.read_only:
            raise SimulationError(403, "Viewer is read-only: simulations cannot be started.")
        info = self.info()
        if not info.enabled:
            raise SimulationError(503, info.reason or "Simulation is not available.")
        materialization = self._check_record(record_id, pipeline)
        if scenario not in SCENARIOS:
            raise SimulationError(400, f"Unknown scenario {scenario!r}")
        if scenario not in self.offered(record_id):
            raise SimulationError(
                400, f"{SCENARIOS[scenario]['title']} is not a test of this asset"
            )
        if scenario == "pick":
            target = target or "auto"
            if not TARGET_PATTERN.match(target):
                raise SimulationError(400, f"Invalid lift target {target!r}")
        else:
            target = None
        usd = materialization / EVAL_ENTRY
        if not usd.is_file():
            usd = materialization / PHYSX_ENTRY
        render = materialization / RENDER_ENTRY
        digest = self.materialization_sha256(record_id)
        if not usd.is_file() or not render.is_file() or digest is None:
            raise SimulationError(
                409, "The record has no materialized isaac/model.usdc and model.usdz."
            )
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S")
        sim_id = f"{scenario}-{stamp}-{secrets.token_hex(3)}"
        directory = self.record_dir(record_id) / sim_id
        directory.mkdir(parents=True)
        meta: dict[str, Any] = {
            "sim_id": sim_id,
            "record_id": record_id,
            "pipeline": pipeline,
            "scenario": scenario,
            "title": SCENARIOS[scenario]["title"],
            "target": target,
            "state": "queued",
            "created_at": _now(),
            "materialization_sha256": digest,
            "engine_versions": info.versions,
            "gpu": info.gpu,
            "timings": {},
            "log_tail": [],
            "error": None,
            "playback": None,
        }
        _write_json(directory / META, meta)
        job = Job(
            record_id=record_id,
            pipeline=pipeline,
            sim_id=sim_id,
            directory=directory,
            scenario=scenario,
            target=target,
            usd=usd,
            render_usd=render,
            materialization_sha256=digest,
            cancel=threading.Event(),
        )
        with self._lock:
            self._queue.append(job)
            self._ensure_worker()
            self._wake.notify_all()
        return self._entry(meta, digest)

    def delete(self, record_id: str, pipeline: Pipeline, sim_id: str) -> dict[str, Any]:
        """Cancel an active job, or delete a finished result's directory."""
        if self.read_only:
            raise SimulationError(403, "Viewer is read-only: simulations cannot be changed.")
        meta = self.get(record_id, pipeline, sim_id)
        if meta.get("source") == "eval":
            raise SimulationError(
                400,
                "This is a usdcraft eval result: delete its folder under data/cache/record_evals.",
            )
        directory = self._sim_dir(record_id, sim_id)
        if meta.get("state") in ACTIVE_STATES:
            with self._lock:
                for job in list(self._queue):
                    if job.sim_id == sim_id:
                        self._queue.remove(job)
                        self._update(job.directory, state="cancelled", finished_at=_now())
                        return {"sim_id": sim_id, "cancelled": True, "deleted": False}
                if self._current is not None and self._current.sim_id == sim_id:
                    self._current.cancel.set()
                    return {"sim_id": sim_id, "cancelled": True, "deleted": False}
            # Active on disk but owned by no worker (cannot normally happen after recover()).
            self._update(directory, state="cancelled", finished_at=_now())
            return {"sim_id": sim_id, "cancelled": True, "deleted": False}
        shutil.rmtree(directory, ignore_errors=True)
        return {"sim_id": sim_id, "cancelled": False, "deleted": True}

    def recover(self) -> list[str]:
        """Mark jobs a stopped Viewer left unfinished as failed; returns their ids."""
        failed: list[str] = []
        if not self.root.is_dir():
            return failed
        for meta_path in self.root.glob(f"*/*/{META}"):
            meta = _read_json(meta_path)
            if meta is None or meta.get("state") not in ACTIVE_STATES:
                continue
            self._update(
                meta_path.parent,
                state="failed",
                error="The Viewer stopped before this simulation finished.",
                finished_at=_now(),
            )
            shutil.rmtree(meta_path.parent / EVAL_DIR, ignore_errors=True)
            failed.append(str(meta.get("sim_id")))
        return failed

    # -- worker --------------------------------------------------------------------------------

    def _update(self, directory: Path, **changes: Any) -> dict[str, Any]:
        meta = _read_json(directory / META) or {}
        timings = dict(meta.get("timings") or {})
        timings.update(changes.pop("timings", {}) or {})
        meta.update(changes)
        meta["timings"] = timings
        _write_json(directory / META, meta)
        return meta

    def _ensure_worker(self) -> None:
        if self._worker is None or not self._worker.is_alive():
            self._worker = threading.Thread(
                target=self._work, name="usdcraft-simulations", daemon=True
            )
            self._worker.start()

    def _work(self) -> None:
        while True:
            with self._lock:
                while not self._queue:
                    if not self._wake.wait(timeout=60.0):
                        self._worker = None
                        return
                job = self._queue.popleft()
                self._current = job
            try:
                self._execute(job)
            except Exception as exc:  # a job never takes the worker down
                logger.exception("Simulation %s failed", job.sim_id)
                self._update(
                    job.directory,
                    state="failed",
                    error=f"{type(exc).__name__}: {exc}",
                    finished_at=_now(),
                )
            finally:
                with self._lock:
                    self._current = None
                    self._process = None

    def _register(self, process: subprocess.Popen[bytes] | None) -> None:
        with self._lock:
            self._process = process

    def wait_idle(self, timeout: float = 30.0) -> bool:
        """Block until no job is queued or running (tests)."""
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            with self._lock:
                if not self._queue and self._current is None:
                    return True
            time.sleep(0.02)
        return False

    def _execute(self, job: Job) -> None:
        from usdcraft.simulation.playback import PLAYBACK_BIN, PLAYBACK_JSON, convert_run

        started = time.monotonic()
        marks: dict[str, float] = {}
        log_path = job.directory / EVAL_LOG
        output = job.directory / EVAL_DIR
        self._update(job.directory, state="starting_engine", started_at=_now())

        def on_state(state: State) -> None:
            marks[state] = time.monotonic()
            changes: dict[str, Any] = {"state": state, "log_tail": _tail(log_path)}
            if state == "simulating":
                changes["timings"] = {"engine_startup_s": round(marks[state] - started, 2)}
            self._update(job.directory, **changes)

        runner = self._runner or SubprocessEvalRunner(self.engine_python or Path("python"))
        run_dir = runner(job, output, log_path, on_state, self._register)
        simulated = time.monotonic()
        if job.cancel.is_set():
            shutil.rmtree(output, ignore_errors=True)
            self._update(
                job.directory, state="cancelled", finished_at=_now(), log_tail=_tail(log_path)
            )
            return
        engine_log = next(iter(sorted(output.glob("*/engine.log"))), None)
        log_tail = _tail(log_path) + (
            ["--- engine.log ---", *_tail(engine_log)] if engine_log else []
        )
        if run_dir is None:
            failure = None
            for run_json in output.glob(f"*/{RUN_JSON}"):
                failure = (_read_json(run_json) or {}).get("failure")
            shutil.rmtree(output, ignore_errors=True)
            self._update(
                job.directory,
                state="failed",
                error=str(failure or "The simulation wrote no trajectory; see the log."),
                log_tail=log_tail,
                finished_at=_now(),
                timings={"simulation_s": round(simulated - started, 2)},
            )
            return
        self._update(job.directory, state="converting", log_tail=log_tail)
        record = _read_json(run_dir / RUN_JSON) or {}
        convert_run(run_dir, job.render_usd, job.directory, extra={"sim_id": job.sim_id})
        if (run_dir / RUN_JSON).is_file():
            shutil.copyfile(run_dir / RUN_JSON, job.directory / RUN_JSON)
        grip = _read_json(output / "grip_target.json")
        shutil.rmtree(output, ignore_errors=True)
        finished = time.monotonic()
        engine_ready = marks.get("simulating")
        sizes = {
            "playback_bytes": sum(
                (job.directory / name).stat().st_size for name in (PLAYBACK_JSON, PLAYBACK_BIN)
            )
        }
        failure = record.get("failure")
        self._update(
            job.directory,
            state="done",
            finished_at=_now(),
            run_status=record.get("status"),
            run_failure=failure if isinstance(failure, str | dict) else None,
            grip_target=(grip or {}).get("target") or (record.get("grip") or {}).get("part"),
            playback={"json": PLAYBACK_JSON, "bin": PLAYBACK_BIN, **sizes},
            log_tail=log_tail,
            timings={
                "simulation_s": round(simulated - (engine_ready or started), 2),
                "conversion_s": round(finished - simulated, 2),
                "total_s": round(finished - started, 2),
            },
        )
