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

"""Engine-independent helpers shared by the engine worker and the replay.

A worker reads its engine into ``Snapshot``s; ``Recorder`` checks every step for finite values,
keeps the per-step maximum speed, samples the trajectory and saves it in the shared format.
"""

from __future__ import annotations

import importlib.metadata
import os
import subprocess
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .trajectory import DeformableTrack, LiquidTrack, Trajectory

# The step cost excludes the first steps, which include GPU warm-up and kernel compilation.
WARMUP_STEPS = 10


def versions(names: tuple[str, ...]) -> dict[str, str | None]:
    out: dict[str, str | None] = {}
    for name in names:
        try:
            out[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            out[name] = None
    return out


def gpu_memory_mib() -> float | None:
    """GPU memory this process holds, from nvidia-smi; None when unavailable."""
    try:
        text = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=10,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    for line in text.splitlines():
        pid, _, used = line.partition(",")
        if pid.strip() == str(os.getpid()):
            return float(used)
    return None


@dataclass
class Snapshot:
    """Engine state after one step. ``pose`` rows are x, y, z, qx, qy, qz, qw; ``vel`` rows
    start with the linear velocity. Deformable lists follow the worker's deformable order;
    ``collision`` holds the collision-mesh nodes (or None to reuse the simulation nodes)."""

    pose: np.ndarray
    vel: np.ndarray
    nodes: list[np.ndarray] = field(default_factory=list)
    node_vel: list[np.ndarray] = field(default_factory=list)
    collision: list[np.ndarray | None] = field(default_factory=list)
    grip: np.ndarray | None = None
    anchor: np.ndarray | None = None  # stretch's second hand
    dof: np.ndarray | None = None
    dof_target: np.ndarray | None = None
    force: float | None = None

    def finite(self) -> bool:
        arrays = [self.pose, self.vel, *self.nodes, *self.node_vel]
        arrays += [c for c in self.collision if c is not None]
        arrays += [a for a in (self.dof,) if a is not None]
        return all(np.isfinite(a).all() for a in arrays)

    def max_speed(self) -> float:
        speeds = [float(np.linalg.norm(self.vel[:, :3], axis=1).max(initial=0.0))]
        speeds += [float(np.linalg.norm(v, axis=1).max(initial=0.0)) for v in self.node_vel]
        return max(speeds)


@dataclass
class DeformableMeta:
    name: str
    elements: np.ndarray  # (M, 4) tetrahedra or (M, 3) triangles over the simulation nodes
    mass_kg: float = float("nan")


class RestStop:
    """Ends a rest probe once the asset is at rest: from ``after_s`` on, at the first sample
    after which every rigid body and every deformable's centroid stayed within
    ``com_drift_mm`` of where it was ``window_s`` earlier, at every sample in between.
    Rest and drop only need to see the asset come to rest, and simulating the rest of the
    5 s was most of their cost. Each part counts on its own and the whole window counts, because
    a 9 kg trampoline frame at rest hid its mat still bouncing 1-7 cm in the asset's centre of
    mass, and a swing that returns after the window looked still at its two ends."""

    def __init__(
        self, params: dict[str, Any], body_mass: np.ndarray, deformable_mass: list[float]
    ) -> None:
        self.after_s = float(params["after_s"])
        self.window_s = float(params["window_s"])
        self.drift_m = float(params["com_drift_mm"]) / 1000
        self.track: list[tuple[float, np.ndarray]] = []

    @staticmethod
    def positions(snapshot: Snapshot) -> np.ndarray:
        """Each rigid body's position and each deformable's centroid, (N, 3)."""
        parts = [snapshot.pose[:, :3]] + [nodes.mean(0)[None] for nodes in snapshot.nodes]
        return np.concatenate(parts) if parts else np.zeros((0, 3))

    def at_rest(self, t: float, snapshot: Snapshot) -> bool:
        """Record one sample; True once every part has rested for the whole window."""
        self.track.append((t, self.positions(snapshot)))
        if t < self.after_s - 1e-9:
            return False
        window = [p for s, p in self.track if s >= t - self.window_s - 1e-9]
        start = window[0]
        if not len(start):
            return True
        excursion = max(float(np.linalg.norm(p - start, axis=1).max()) for p in window)
        return excursion < self.drift_m


def grip_offset_z(probe: dict[str, Any], t: float) -> float:
    """Height of the scripted pick grip above where it engaged: nothing while the asset settles,
    then a lift at constant speed, then a hold."""
    params = probe["params"]
    moving = max(t - float(params.get("settle_s", 0.0)), 0.0)
    return min(moving * float(params["lift_speed_m_s"]), float(params["lift_m"]))


def path_offset(path: list[list[float]], t: float) -> np.ndarray:
    """The daily-action grip's offset from where it engaged: piecewise linear through the
    waypoints ``[t, dx, dy, dz]``, zero before the first and the last one after it."""
    times = np.array([w[0] for w in path], dtype=float)
    offsets = np.array([w[1:] for w in path], dtype=float)
    if t <= times[0]:
        return np.zeros(3)
    return np.array([np.interp(t, times, offsets[:, k]) for k in range(3)])


class Recorder:
    def __init__(self, dt: float, sample_hz: float, steps: int) -> None:
        self.dt, self.steps = dt, steps
        self.stride = max(1, round(1 / (sample_hz * dt)))
        self.samples: list[tuple[float, Snapshot]] = []
        self.step_t: list[float] = []
        self.step_speed: list[float] = []
        self.failure: dict[str, Any] | None = None
        self._last: tuple[float, Snapshot] | None = None

    def start(self, snapshot: Snapshot) -> None:
        if not snapshot.finite():
            self.failure = {"step": 0, "time_s": 0.0, "reason": "non-finite initial state"}
            return
        self.samples.append((0.0, snapshot))

    def record(self, index: int, snapshot: Snapshot) -> bool:
        """Check one step; False (with ``failure`` set) at the first non-finite state."""
        t = index * self.dt
        if not snapshot.finite():
            self.failure = {"step": index, "time_s": t, "reason": "non-finite state"}
            if self._last is not None and self.samples[-1][0] != self._last[0]:
                self.samples.append(self._last)  # keep the last finite step, even off-stride
            return False
        self.step_t.append(t)
        self.step_speed.append(snapshot.max_speed())
        self._last = (t, snapshot)
        if index % self.stride == 0 or index == self.steps:
            self.samples.append((t, snapshot))
        return True

    def save(
        self,
        spec: dict[str, Any],
        body_names: list[str],
        body_mass: np.ndarray,
        deformables: list[DeformableMeta],
        grip_body: str | None = None,
        grip_offset: list[float] | None = None,
        dofs: tuple[list[str], list[str], np.ndarray] | None = None,
        liquids: tuple[np.ndarray, list[LiquidTrack]] | None = None,
    ) -> None:
        """Write the trajectory; ``liquids`` is (liquid_time_s, tracks) of a liquid probe."""
        if not self.samples:
            return
        points = np.load(spec["points"])
        order = {name: i for i, name in enumerate(body_names)}
        remap = np.array([order.get(n, -1) for n in points["body_names"].tolist()], dtype=int)
        index = remap[points["body_point_index"]] if len(remap) else np.zeros(0, dtype=int)
        keep = index >= 0
        joints = [
            j
            for j in spec["inventory"]["joints"]
            if all(j[b] is None or j[b] in order for b in ("body0", "body1"))
        ]
        snaps = [s for _, s in self.samples]
        pose = np.stack([s.pose for s in snaps]).astype(float)
        tracks = []
        for k, meta in enumerate(deformables):
            collision = [s.collision[k] if s.collision else None for s in snaps]
            collision_arrays = [c for c in collision if c is not None]
            tracks.append(
                DeformableTrack(
                    name=meta.name,
                    points=np.stack([s.nodes[k] for s in snaps]).astype(float),
                    tetrahedra=meta.elements if meta.elements.shape[1] == 4 else None,
                    triangles=meta.elements if meta.elements.shape[1] == 3 else None,
                    mass_kg=meta.mass_kg,
                    collision_points=np.stack(collision_arrays).astype(float)
                    if len(collision_arrays) == len(snaps)
                    else None,
                )
            )
        grips = [s.grip for s in snaps if s.grip is not None]
        anchors = [s.anchor for s in snaps if s.anchor is not None]
        forces = [s.force for s in snaps if s.force is not None]
        dof_names, dof_kind, dof_limits = dofs or ([], [], np.zeros((0, 2)))
        dof_values = [s.dof for s in snaps if s.dof is not None]
        dof_pos = (
            np.stack(dof_values).astype(float)
            if dof_names and len(dof_values) == len(snaps)
            else np.zeros((0, 0))
        )
        targets = [s.dof_target for s in snaps if s.dof_target is not None]
        dof_target = (
            np.stack(targets).astype(float)
            if dof_names and len(targets) == len(snaps)
            else np.zeros((0, 0))
        )
        Trajectory(
            time_s=np.array([t for t, _ in self.samples]),
            body_names=body_names,
            body_mass_kg=np.asarray(body_mass, dtype=float),
            body_pos=pose[..., :3],
            body_quat_xyzw=pose[..., 3:7],
            body_lin_vel=np.stack([s.vel for s in snaps]).astype(float)[..., :3],
            body_point_local=points["body_point_local"][keep],
            body_point_index=index[keep],
            joint_names=[j["path"] for j in joints],
            joint_body_index=np.array(
                [[order.get(j["body0"], -1), order.get(j["body1"], -1)] for j in joints],
                dtype=int,
            ).reshape(-1, 2),
            joint_local_pos=np.array(
                [[j["local_pos0"], j["local_pos1"]] for j in joints], dtype=float
            ).reshape(-1, 2, 3),
            deformables=tracks,
            dof_names=list(dof_names) if dof_pos.size else [],
            dof_kind=list(dof_kind) if dof_pos.size else [],
            dof_limits=np.asarray(dof_limits, dtype=float) if dof_pos.size else np.zeros((0, 2)),
            dof_pos=dof_pos,
            dof_target=dof_target,
            probe_force_n=np.asarray(forces, dtype=float)
            if len(forces) == len(snaps)
            else np.zeros(0),
            grip_pos=np.stack(grips).astype(float)
            if len(grips) == len(snaps)
            else np.zeros((0, 3)),
            anchor_pos=np.stack(anchors).astype(float)
            if len(anchors) == len(snaps)
            else np.zeros((0, 3)),
            grip_body_index=order.get(grip_body, -1) if grip_body else -1,
            grip_local_offset=np.asarray(grip_offset or (0.0, 0.0, 0.0), dtype=float),
            step_time_s=np.asarray(self.step_t),
            step_max_speed_m_s=np.asarray(self.step_speed),
            liquid_time_s=liquids[0] if liquids else np.zeros(0),
            liquids=liquids[1] if liquids else [],
        ).save(Path(spec["trajectory"]))


def snapshot_points(
    spec: dict[str, Any], body_names: list[str], deformable_names: list[str]
) -> Callable[..., np.ndarray]:
    """World points of the asset (or one part) in a snapshot: rigid collider samples moved by
    their body's pose and deformable simulation nodes."""
    from .metrics import matches_part, rotate

    data = np.load(spec["points"])
    names = data["body_names"].tolist()
    local, index = data["body_point_local"], data["body_point_index"]

    def points(snapshot: Snapshot, part: str | None = None) -> np.ndarray:
        chunks = []
        for i, name in enumerate(names):
            if name not in body_names or (part and not matches_part(name, part)):
                continue
            pose = snapshot.pose[body_names.index(name)]
            chunks.append(pose[:3] + rotate(pose[None, 3:7], local[index == i]))
        for k, name in enumerate(deformable_names):
            if not part or matches_part(name, part):
                chunks.append(np.asarray(snapshot.nodes[k], dtype=float))
        return np.concatenate(chunks) if chunks else np.zeros((0, 3))

    return points
