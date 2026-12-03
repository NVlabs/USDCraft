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

"""joint_sweep and joint_velocity_drive in PhysX: sweep each free joint of a root-fixed articulation to its limits and back
(joint_sweep), or drive it at a velocity target both ways as SimReady Bench does (joint_velocity_drive, ``JointDrive``).

In joint_sweep one joint at a time gets a stiff temporary position drive (the asset's own drive values come
back afterwards); every other joint keeps the targets the asset authored. A joint is swept when
it is a revolute or prismatic joint that follows no other (mimic followers are observed, not
driven) and is not a rod or cable bending joint. An unlimited joint sweeps a quarter turn or 0.1 m each way.
An asset with more such joints than the probe's ``max_swept_joints`` sweeps that many of them.

A closed mechanism is swept through one joint: of the tree joints on the
cycles its loop joints close, only the first sweepable one is driven, and while it is, the other
members' drives go slack so they follow. Its target leads the joint by at most ``LOOP_LEAD``, and
once it lags that far while barely moving (``LOOP_STALL_SPEED``) for ``LOOP_STALL_S`` the joint
is held where it stopped until the next waypoint: the hand stops when the mechanism will not move further instead of tearing a loop
joint apart (driving each member to its own limits pulled scissor and toggle linkages apart).
"""

# mypy: disable-error-code="import-not-found,import-untyped"
from __future__ import annotations

from typing import Any

import numpy as np

# Per swept joint, as (time s, where): hold at the start, to the upper limit, hold, to the lower
# limit, hold, back to the start.
WAYPOINTS = (
    (0.0, "start"),
    (0.5, "start"),
    (1.5, "upper"),
    (1.75, "upper"),
    (3.75, "lower"),
    (4.0, "lower"),
    (5.0, "start"),
)
PER_DOF_S = WAYPOINTS[-1][0]
# Temporary drive of the swept joint: stiff against a few kg on a 0.3 m lever.
SWEEP_DRIVE = {"rotation": (2000.0, 100.0), "translation": (20000.0, 1000.0)}
UNLIMITED = {"rotation": np.pi / 2, "translation": 0.1}
# A closed mechanism's driven joint: how far its target may lead it (so the drive pushes the
# mechanism with at most stiffness x lead), its damping as a share of the sweep drive's (so that
# push still moves it at the sweep's pace), and how slowly it may move while lagging that far,
# for how long, before the sweep holds it where it stopped (the mechanism will go no further).
LOOP_LEAD = {"rotation": np.radians(0.5), "translation": 0.0005}
LOOP_DAMPING_SHARE = 0.025
LOOP_STALL_SPEED = {"rotation": 0.05, "translation": 0.005}
LOOP_STALL_S = 0.1


def loop_members(spec: dict[str, Any]) -> list[list[str]]:
    """The tree joints of each closed mechanism: for every loop joint (excluded from the
    articulation), the articulation joints on the tree path between its two bodies; mechanisms
    that share a joint are one."""
    joints = spec["inventory"]["joints"]
    edges: dict[str, list[tuple[str, str]]] = {}
    for j in joints:
        if j.get("excluded_from_articulation") or not j.get("body0") or not j.get("body1"):
            continue
        edges.setdefault(j["body0"], []).append((j["body1"], j["path"]))
        edges.setdefault(j["body1"], []).append((j["body0"], j["path"]))
    groups: list[set[str]] = []
    for loop in joints:
        if not loop.get("excluded_from_articulation"):
            continue
        start, goal = loop.get("body0"), loop.get("body1")
        if not start or not goal:
            continue
        came: dict[str, tuple[str, str] | None] = {start: None}
        queue = [start]
        while queue and goal not in came:
            body = queue.pop(0)
            for nxt, path in edges.get(body, []):
                if nxt not in came:
                    came[nxt] = (body, path)
                    queue.append(nxt)
        if goal not in came:
            continue
        cycle, body = set(), goal
        while came[body] is not None:
            body, path = came[body]  # type: ignore[misc]
            cycle.add(path)
        merged = [g for g in groups if g & cycle]
        for g in merged:
            groups.remove(g)
            cycle |= g
        if cycle:
            groups.append(cycle)
    return [sorted(g) for g in groups]


def swept_dofs(spec: dict[str, Any], dof_names: list[str]) -> list[int]:
    """The DOFs joint_sweep sweeps: the sweepable ones, or the probe's ``max_swept_joints`` of them spread
    evenly through the list, first and last included (a blind's slats are alike)."""
    chosen = sweepable_dofs(spec, dof_names)
    cap = (spec.get("probe") or {}).get("params", {}).get("max_swept_joints")
    if cap and len(chosen) > cap:
        picks = np.linspace(0, len(chosen) - 1, int(cap)).round().astype(int)
        chosen = [chosen[i] for i in picks]
    return chosen


def sweepable_dofs(spec: dict[str, Any], dof_names: list[str]) -> list[int]:
    joints = {j["path"]: j for j in spec["inventory"]["joints"]}
    chains = [set(c) for c in spec["inventory"].get("rod_chains", [])]
    member_of = {p: k for k, g in enumerate(loop_members(spec)) for p in g}
    chosen, driven = [], set()
    for i, name in enumerate(dof_names):
        joint = joints.get(name)
        if joint and joint["type"] in ("PhysicsRevoluteJoint", "PhysicsPrismaticJoint"):
            # Joints inside a rod or cable chain bend under load by design.
            in_rod = any({joint["body0"], joint["body1"]} <= c for c in chains)
            if joint.get("mimic") or in_rod:
                continue
            group = member_of.get(name)
            if group is not None:
                # A closed mechanism moves as one: sweep it through its first joint only.
                if group in driven:
                    continue
                driven.add(group)
            chosen.append(i)
    return chosen


class JointSweep:
    def __init__(self, state: Any, spec: dict[str, Any]) -> None:
        import warp as wp

        self.wp = wp
        self.views = [v for kind, v in state.views if kind == "articulation" and v.max_dofs]
        self.offsets = np.cumsum([0] + [v.max_dofs for v in self.views])
        self.kind = state.dof_kind
        self.limits = state.dof_limits
        self.swept = swept_dofs(spec, state.dof_names)
        # Each swept closed-mechanism joint, with the other members of its mechanism.
        index = {n: i for i, n in enumerate(state.dof_names)}
        self.followers: dict[int, list[int]] = {}
        for group in loop_members(spec):
            dofs = [index[p] for p in group if p in index]
            for d in dofs:
                if d in self.swept:
                    self.followers[d] = [f for f in dofs if f != d]
        self.lag_since: float | None = None
        self.last_q: tuple[float, float] | None = None
        self.held: tuple[int, float] | None = None
        self.stalls: list[dict[str, Any]] = []
        self.start = state.read().dof.copy()
        self.authored = [self._get(v.get_dof_position_targets, v) for v in self.views]
        self.stiffness = [self._get(v.get_dof_stiffnesses, v) for v in self.views]
        self.damping = [self._get(v.get_dof_dampings, v) for v in self.views]
        self.max_force = [self._get(v.get_dof_max_forces, v) for v in self.views]
        self.duration = max(len(self.swept), 1) * PER_DOF_S
        self.active: int | None = None
        self.target = np.concatenate(self.authored) if self.authored else np.zeros(0)

    @staticmethod
    def _get(getter: Any, view: Any) -> np.ndarray:
        return getter().numpy().reshape(-1, view.max_dofs)[0].astype(float).copy()

    def _put(self, setter: Any, getter: Any, values: np.ndarray, view: Any) -> None:
        device = str(getter().device)
        setter(
            self.wp.array(values[None].astype(np.float32), dtype=self.wp.float32, device=device),
            self.wp.array([0], dtype=self.wp.int32, device=device),
        )

    def _locate(self, dof: int) -> tuple[int, int]:
        view = int(np.searchsorted(self.offsets, dof, side="right") - 1)
        return view, dof - int(self.offsets[view])

    def _range(self, dof: int) -> tuple[float, float]:
        low, high = self.limits[dof]
        span = UNLIMITED[self.kind[dof]]
        if not np.isfinite(low) or abs(low) > 1e6:
            low = self.start[dof] - span
        if not np.isfinite(high) or abs(high) > 1e6:
            high = self.start[dof] + span
        return float(low), float(high)

    def _engage(self, dof: int | None) -> None:
        """Restore the authored drives, then give ``dof`` the sweep drive and make the other
        members of its closed mechanism slack."""
        for v, view in enumerate(self.views):
            k = self.stiffness[v].copy()
            c = self.damping[v].copy()
            f = self.max_force[v].copy()
            for d in [dof] + self.followers.get(dof, []) if dof is not None else []:
                w, i = self._locate(d)
                if w != v:
                    continue
                if d == dof:
                    k[i], c[i] = SWEEP_DRIVE[self.kind[d]]
                    if self.followers.get(dof):
                        c[i] *= LOOP_DAMPING_SHARE
                    f[i] = 1e9
                else:
                    k[i] = c[i] = 0.0
            self._put(view.set_dof_stiffnesses, view.get_dof_stiffnesses, k, view)
            self._put(view.set_dof_dampings, view.get_dof_stiffnesses, c, view)
            self._put(view.set_dof_max_forces, view.get_dof_max_forces, f, view)
        self.active = dof
        self.lag_since, self.held, self.last_q = None, None, None

    def target_at(self, t: float) -> np.ndarray:
        """Targets for every DOF at time ``t``; also switches the swept joint's drive."""
        target = np.concatenate(self.authored).copy() if self.authored else np.zeros(0)
        if not self.swept:
            return target
        slot = min(int(t // PER_DOF_S), len(self.swept) - 1)
        dof = self.swept[slot]
        if dof != self.active:
            self._engage(dof)
        low, high = self._range(dof)
        where = {"start": self.start[dof], "upper": high, "lower": low}
        times = [w[0] for w in WAYPOINTS]
        value = float(np.interp(t - slot * PER_DOF_S, times, [where[w[1]] for w in WAYPOINTS]))
        target[dof] = value
        return target

    def _leg(self, t: float) -> int:
        """The waypoint segment the swept joint is in."""
        local = t % PER_DOF_S if self.swept else 0.0
        return int(np.searchsorted([w[0] for w in WAYPOINTS], local, side="right"))

    def _loop_command(self, t: float, dof: int, desired: float, q: np.ndarray) -> float:
        """A closed mechanism's driven joint: lead it by at most LOOP_LEAD and hold it where it
        stopped once it lagged that far for LOOP_STALL_S, until the next waypoint."""
        leg = self._leg(t)
        if self.held is not None and self.held[0] != leg:
            self.held = None
        if self.held is not None:
            return self.held[1]
        lead = LOOP_LEAD[self.kind[dof]]
        gap = desired - q[dof]
        speed = None
        if self.last_q is not None and t > self.last_q[0]:
            speed = abs(float(q[dof]) - self.last_q[1]) / (t - self.last_q[0])
        self.last_q = (t, float(q[dof]))
        if abs(gap) < lead or speed is None or speed >= LOOP_STALL_SPEED[self.kind[dof]]:
            self.lag_since = None
            return desired if abs(gap) < lead else float(q[dof] + np.sign(gap) * lead)
        self.lag_since = t if self.lag_since is None else self.lag_since
        if t - self.lag_since >= LOOP_STALL_S:
            self.held = (leg, float(q[dof]))
            self.stalls.append({"dof": dof, "time_s": round(t, 4), "at": float(q[dof])})
            return float(q[dof])
        return float(q[dof] + np.sign(gap) * lead)

    def before_step(self, t: float, q: np.ndarray | None = None) -> np.ndarray:
        """Targets for the step that ends at ``t``; ``q`` is the joints' current position, which a
        closed mechanism's driven joint needs. Returns the scheduled targets (what the sweep asks
        for), which the trajectory records."""
        self.target = self.target_at(t)
        sent = self.target.copy()
        if self.active in self.followers and q is not None:
            sent[self.active] = self._loop_command(t, self.active, self.target[self.active], q)
        for v, view in enumerate(self.views):
            part = sent[self.offsets[v] : self.offsets[v + 1]]
            self._put(view.set_dof_position_targets, view.get_dof_position_targets, part, view)
        return self.target


class JointDrive(JointSweep):
    """joint_velocity_drive: SimReady Bench's joint_movement drive, one swept joint at a time. The joint gets a
    velocity target (velocity_deg_s or velocity_m_s), first positive for per_phase_s, then
    negative, no stiffness, the probe's max force, and a damping that rises geometrically from
    damping_start to damping_max over each phase; its own friction and velocity limit stay. Its
    drive returns to the authored values when the next joint starts. ``target`` holds the joint_velocity_drive
    velocity targets (zero for every other joint, whose authored drive keeps running)."""

    def __init__(self, state: Any, spec: dict[str, Any]) -> None:
        super().__init__(state, spec)
        params = spec["probe"]["params"]
        self.phase_s = float(params["per_phase_s"])
        self.speed = {
            "rotation": np.radians(float(params["velocity_deg_s"])),
            "translation": float(params["velocity_m_s"]),
        }
        self.damping_range = (float(params["damping_start"]), float(params["damping_max"]))
        self.force = float(params["max_force"])
        self.authored_velocity = [self._get(v.get_dof_velocity_targets, v) for v in self.views]
        self.duration = max(len(self.swept), 1) * 2 * self.phase_s
        self.target = np.zeros(len(self.kind))

    def _gains(self, dof: int, damping: float | None) -> None:
        """Give ``dof`` the drive (``damping`` set) or its authored values back (None)."""
        v, i = self._locate(dof)
        view = self.views[v]
        k, c = self.stiffness[v].copy(), self.damping[v].copy()
        f = self.max_force[v].copy()
        if damping is not None:
            k[i], c[i], f[i] = 0.0, damping, self.force
        self._put(view.set_dof_stiffnesses, view.get_dof_stiffnesses, k, view)
        self._put(view.set_dof_dampings, view.get_dof_stiffnesses, c, view)
        self._put(view.set_dof_max_forces, view.get_dof_max_forces, f, view)

    def before_step(self, t: float, q: np.ndarray | None = None) -> np.ndarray:
        target = np.concatenate(self.authored_velocity) if self.views else np.zeros(0)
        commanded = np.zeros(len(self.kind))
        if self.swept:
            slot = min(int(t // (2 * self.phase_s)), len(self.swept) - 1)
            dof = self.swept[slot]
            if dof != self.active and self.active is not None:
                self._gains(self.active, None)
            self.active = dof
            local = t - slot * 2 * self.phase_s
            sign = 1.0 if local < self.phase_s else -1.0
            share = min(local % self.phase_s / self.phase_s, 1.0)
            low, high = self.damping_range
            self._gains(dof, low * (high / low) ** share)
            target[dof] = commanded[dof] = sign * self.speed[self.kind[dof]]
        for v, view in enumerate(self.views):
            part = target[self.offsets[v] : self.offsets[v + 1]]
            self._put(view.set_dof_velocity_targets, view.get_dof_velocity_targets, part, view)
        self.target = commanded
        return commanded
