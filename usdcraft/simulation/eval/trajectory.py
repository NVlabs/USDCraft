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

"""The one trajectory format every backend runner writes and every metric reads.

Arrays (meters, seconds, SI):
- ``time_s`` (T,): sample times, starting at 0 for the state before the first step.
- ``body_names`` (B,), ``body_mass_kg`` (B,), ``body_pos`` (T, B, 3), ``body_quat_xyzw``
  (T, B, 4), ``body_lin_vel`` (T, B, 3) for every rigid body, articulated or free.
- ``body_point_local`` (P, 3) and ``body_point_index`` (P,): collider samples in body frames
  (``inventory.body_points``), shared so both backends measure the same geometry.
- ``joint_names`` (J,), ``joint_body_index`` (J, 2, -1 for world), ``joint_local_pos`` (J, 2, 3):
  anchors for joint separation.
- Per deformable ``k`` listed in ``deformable_names``: ``deformable_{k}_points`` (T, N, 3), and
  optional ``deformable_{k}_tetrahedra`` (M, 4) or ``deformable_{k}_triangles`` (M, 3) over the
  same nodes, ``deformable_{k}_mass_kg`` (scalar, NaN when unknown), and optional
  ``deformable_{k}_collision_points`` (T, Nc, 3): the collision-mesh nodes. Geometric
  observations (ground penetration, lowest point) use them when present, because the
  simulation nodes of an embedded volume (a PhysX hexahedral grid) lie outside the surface.
- ``dof_names`` (D,), ``dof_kind`` (D,: "rotation" | "translation"), ``dof_limits`` (D, 2) and
  ``dof_pos`` (T, D) for every articulation joint DOF (radians or meters), with an optional
  ``dof_target`` (T, D) where a probe commands them (joint_sweep).
  A collision track identical to the simulation nodes (a surface) is not stored again. A kept
  run's tracks may be packed (``save(pack=True)``): ``deformable_{k}_points_packed`` holds the
  float32 track XOR-ed with its previous sample and grouped by byte, compressed, with its shape
  in ``deformable_{k}_points_shape``; it unpacks to the same values.
- ``probe_force_n`` (T,), optional: the force a probe applies (squeeze: the plate's push).
- ``grip_pos`` (T, 3), optional: the grip point (squeeze: the first plate's centre) of a probe that holds a part (pick), and
  ``grip_body_index`` (scalar): the held rigid body, or -1 for a deformable region, and
  ``grip_local_offset`` (3,): where on that body the grip holds it, in the body's frame.
- ``anchor_pos`` (T, 3), optional: stretch's second hand, which pulls the other end.
- ``step_time_s`` (S,) and ``step_max_speed_m_s`` (S,): the largest body or node speed reported
  by the engine after every physics step, so speed spikes between samples are not missed.
- Liquids (liquid_carry_pour), optional, on their own sample times ``liquid_time_s`` (TL,): per particle set
  ``k`` listed in ``liquid_names`` (with ``liquid_copies``, "A" resting or "B" held, and
  ``liquid_containers``, the container body's asset path), ``liquid_{k}_points`` (TL, N, 3),
  ``liquid_{k}_container_pose`` (TL, 7: x, y, z, qx, qy, qz, qw) and
  ``liquid_{k}_container_box`` (2, 3): the container's rest collider bounds in its body frame.
  The particle tracks are packed like a deformable's when kept.

Samples may be strided (at least 30 Hz); the step arrays are not. A runner that fails mid-run
saves the samples and steps up to its last finite step.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .protocol import SCHEMA_TRAJECTORY


@dataclass
class DeformableTrack:
    name: str
    points: np.ndarray
    tetrahedra: np.ndarray | None = None
    triangles: np.ndarray | None = None
    mass_kg: float = float("nan")
    collision_points: np.ndarray | None = None

    @property
    def surface_points(self) -> np.ndarray:
        return self.points if self.collision_points is None else self.collision_points


@dataclass
class LiquidTrack:
    name: str  # the particle set's asset path
    copy: str  # "A" (rests) or "B" (held)
    container: str  # the container body's asset path
    points: np.ndarray  # (TL, N, 3)
    container_pose: np.ndarray  # (TL, 7), x y z qx qy qz qw
    container_box: np.ndarray  # (2, 3), rest collider bounds in the container's body frame


@dataclass
class Trajectory:
    time_s: np.ndarray
    body_names: list[str] = field(default_factory=list)
    body_mass_kg: np.ndarray = field(default_factory=lambda: np.zeros(0))
    body_pos: np.ndarray = field(default_factory=lambda: np.zeros((0, 0, 3)))
    body_quat_xyzw: np.ndarray = field(default_factory=lambda: np.zeros((0, 0, 4)))
    body_lin_vel: np.ndarray = field(default_factory=lambda: np.zeros((0, 0, 3)))
    body_point_local: np.ndarray = field(default_factory=lambda: np.zeros((0, 3)))
    body_point_index: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=int))
    joint_names: list[str] = field(default_factory=list)
    joint_body_index: np.ndarray = field(default_factory=lambda: np.zeros((0, 2), dtype=int))
    joint_local_pos: np.ndarray = field(default_factory=lambda: np.zeros((0, 2, 3)))
    deformables: list[DeformableTrack] = field(default_factory=list)
    dof_names: list[str] = field(default_factory=list)
    dof_kind: list[str] = field(default_factory=list)
    dof_limits: np.ndarray = field(default_factory=lambda: np.zeros((0, 2)))
    dof_pos: np.ndarray = field(default_factory=lambda: np.zeros((0, 0)))
    dof_target: np.ndarray = field(default_factory=lambda: np.zeros((0, 0)))
    probe_force_n: np.ndarray = field(default_factory=lambda: np.zeros(0))
    grip_pos: np.ndarray = field(default_factory=lambda: np.zeros((0, 3)))
    anchor_pos: np.ndarray = field(default_factory=lambda: np.zeros((0, 3)))
    grip_body_index: int = -1
    grip_local_offset: np.ndarray = field(default_factory=lambda: np.zeros(3))
    step_time_s: np.ndarray = field(default_factory=lambda: np.zeros(0))
    step_max_speed_m_s: np.ndarray = field(default_factory=lambda: np.zeros(0))
    liquid_time_s: np.ndarray = field(default_factory=lambda: np.zeros(0))
    liquids: list[LiquidTrack] = field(default_factory=list)

    def validate(self) -> None:
        t, b = len(self.time_s), len(self.body_names)
        if t < 1 or not np.all(np.diff(self.time_s) > 0):
            raise ValueError("time_s must be nonempty and strictly increasing")
        for name, array, tail in (
            ("body_pos", self.body_pos, (3,)),
            ("body_quat_xyzw", self.body_quat_xyzw, (4,)),
            ("body_lin_vel", self.body_lin_vel, (3,)),
        ):
            if b and array.shape != (t, b, *tail):
                raise ValueError(f"{name} has shape {array.shape}, expected {(t, b, *tail)}")
        if b and self.body_mass_kg.shape != (b,):
            raise ValueError("body_mass_kg must have one entry per body")
        if len(self.body_point_local) != len(self.body_point_index):
            raise ValueError("body_point_local and body_point_index lengths differ")
        if len(self.joint_names) != len(self.joint_body_index) or len(self.joint_names) != len(
            self.joint_local_pos
        ):
            raise ValueError("joint arrays must have one entry per joint")
        ndof = len(self.dof_names)
        if ndof and (self.dof_pos.shape != (t, ndof) or self.dof_limits.shape != (ndof, 2)):
            raise ValueError("dof_pos must be (T, D) and dof_limits (D, 2)")
        if ndof and self.dof_target.size and self.dof_target.shape != (t, ndof):
            raise ValueError("dof_target must be (T, D) when present")
        if len(self.grip_pos) and self.grip_pos.shape != (t, 3):
            raise ValueError("grip_pos must be (T, 3) when present")
        if len(self.anchor_pos) and self.anchor_pos.shape != (t, 3):
            raise ValueError("anchor_pos must be (T, 3) when present")
        if self.step_time_s.shape != self.step_max_speed_m_s.shape:
            raise ValueError("step_time_s and step_max_speed_m_s lengths differ")
        for d in self.deformables:
            for array in (d.points, d.surface_points):
                if array.ndim != 3 or array.shape[0] != t or array.shape[2] != 3:
                    raise ValueError(f"deformable {d.name} points must be (T, N, 3)")
        tl = len(self.liquid_time_s)
        if self.liquids and (tl < 1 or not np.all(np.diff(self.liquid_time_s) > 0)):
            raise ValueError("liquid_time_s must be nonempty and strictly increasing")
        for liquid in self.liquids:
            if liquid.points.ndim != 3 or liquid.points.shape[0] != tl:
                raise ValueError(f"liquid {liquid.copy}:{liquid.name} points must be (TL, N, 3)")
            if liquid.container_pose.shape != (tl, 7) or liquid.container_box.shape != (2, 3):
                raise ValueError(f"liquid {liquid.copy}:{liquid.name} container arrays malformed")

    def save(self, path: Path, pack: bool = False) -> None:
        """Write the arrays: uncompressed for a run's own write (compressing a deformable's
        node track took longer than simulating it), packed and compressed for one kept."""
        self.validate()
        arrays: dict[str, np.ndarray] = {
            "schema": np.array(SCHEMA_TRAJECTORY),
            "time_s": self.time_s,
            "body_names": np.array(self.body_names, dtype=str),
            "body_mass_kg": self.body_mass_kg,
            "body_pos": self.body_pos,
            "body_quat_xyzw": self.body_quat_xyzw,
            "body_lin_vel": self.body_lin_vel,
            "body_point_local": self.body_point_local,
            "body_point_index": self.body_point_index,
            "joint_names": np.array(self.joint_names, dtype=str),
            "joint_body_index": self.joint_body_index,
            "joint_local_pos": self.joint_local_pos,
            "deformable_names": np.array([d.name for d in self.deformables], dtype=str),
            "dof_names": np.array(self.dof_names, dtype=str),
            "dof_kind": np.array(self.dof_kind, dtype=str),
            "dof_limits": self.dof_limits,
            "dof_pos": self.dof_pos,
            "dof_target": self.dof_target,
            "probe_force_n": self.probe_force_n,
            "grip_pos": self.grip_pos,
            "anchor_pos": self.anchor_pos,
            "grip_body_index": np.array(self.grip_body_index),
            "grip_local_offset": np.asarray(self.grip_local_offset, dtype=float),
            "step_time_s": self.step_time_s,
            "step_max_speed_m_s": self.step_max_speed_m_s,
        }
        tracks: dict[str, np.ndarray] = {}
        for k, d in enumerate(self.deformables):
            tracks[f"deformable_{k}_points"] = _narrow(d.points)
            arrays[f"deformable_{k}_mass_kg"] = np.array(d.mass_kg)
            if d.tetrahedra is not None:
                arrays[f"deformable_{k}_tetrahedra"] = d.tetrahedra
            if d.triangles is not None:
                arrays[f"deformable_{k}_triangles"] = d.triangles
            if d.collision_points is not None and not np.array_equal(d.collision_points, d.points):
                tracks[f"deformable_{k}_collision_points"] = _narrow(d.collision_points)
        if self.liquids:
            arrays["liquid_time_s"] = self.liquid_time_s
            arrays["liquid_names"] = np.array([q.name for q in self.liquids], dtype=str)
            arrays["liquid_copies"] = np.array([q.copy for q in self.liquids], dtype=str)
            arrays["liquid_containers"] = np.array([q.container for q in self.liquids], dtype=str)
        for k, liquid in enumerate(self.liquids):
            tracks[f"liquid_{k}_points"] = _narrow(liquid.points)
            arrays[f"liquid_{k}_container_pose"] = liquid.container_pose
            arrays[f"liquid_{k}_container_box"] = liquid.container_box
        for key, track in tracks.items():
            if pack and track.dtype == np.float32:
                arrays[f"{key}_packed"], arrays[f"{key}_shape"] = (
                    _pack(track),
                    np.array(track.shape),
                )
            else:
                arrays[key] = track
        save: Any = np.savez_compressed if pack else np.savez
        save(path, **arrays)

    @classmethod
    def load(cls, path: Path) -> Trajectory:
        with np.load(path, allow_pickle=False) as z:
            if str(z["schema"]) != SCHEMA_TRAJECTORY:
                raise ValueError(f"{path} is not a {SCHEMA_TRAJECTORY} file")
            deformables = []
            for k, name in enumerate(z["deformable_names"].tolist()):
                deformables.append(
                    DeformableTrack(
                        name=name,
                        points=np.asarray(_track(z, f"deformable_{k}_points"), dtype=float),
                        tetrahedra=z.get(f"deformable_{k}_tetrahedra"),
                        triangles=z.get(f"deformable_{k}_triangles"),
                        mass_kg=float(z[f"deformable_{k}_mass_kg"]),
                        collision_points=_widen(_track(z, f"deformable_{k}_collision_points")),
                    )
                )
            trajectory = cls(
                time_s=z["time_s"],
                body_names=z["body_names"].tolist(),
                body_mass_kg=z["body_mass_kg"],
                body_pos=z["body_pos"],
                body_quat_xyzw=z["body_quat_xyzw"],
                body_lin_vel=z["body_lin_vel"],
                body_point_local=z["body_point_local"],
                body_point_index=z["body_point_index"],
                joint_names=z["joint_names"].tolist(),
                joint_body_index=z["joint_body_index"],
                joint_local_pos=z["joint_local_pos"],
                deformables=deformables,
                dof_names=z["dof_names"].tolist() if "dof_names" in z else [],
                dof_kind=z["dof_kind"].tolist() if "dof_kind" in z else [],
                dof_limits=z["dof_limits"] if "dof_limits" in z else np.zeros((0, 2)),
                dof_pos=z["dof_pos"] if "dof_pos" in z else np.zeros((0, 0)),
                dof_target=z["dof_target"] if "dof_target" in z else np.zeros((0, 0)),
                probe_force_n=z["probe_force_n"] if "probe_force_n" in z else np.zeros(0),
                grip_pos=z["grip_pos"] if "grip_pos" in z else np.zeros((0, 3)),
                anchor_pos=z["anchor_pos"] if "anchor_pos" in z else np.zeros((0, 3)),
                grip_body_index=int(z["grip_body_index"]) if "grip_body_index" in z else -1,
                grip_local_offset=z["grip_local_offset"]
                if "grip_local_offset" in z
                else np.zeros(3),
                step_time_s=z["step_time_s"],
                step_max_speed_m_s=z["step_max_speed_m_s"],
            )
            if "liquid_names" in z:
                trajectory.liquid_time_s = z["liquid_time_s"]
                trajectory.liquids = [
                    LiquidTrack(
                        name=name,
                        copy=str(z["liquid_copies"][k]),
                        container=str(z["liquid_containers"][k]),
                        points=np.asarray(_track(z, f"liquid_{k}_points"), dtype=float),
                        container_pose=z[f"liquid_{k}_container_pose"],
                        container_box=z[f"liquid_{k}_container_box"],
                    )
                    for k, name in enumerate(z["liquid_names"].tolist())
                ]
        trajectory.validate()
        return trajectory


def _narrow(array: np.ndarray) -> np.ndarray:
    """Node positions as float32 when that is exact (PhysX reads them as float32), else as given."""
    narrow = array.astype(np.float32)
    return narrow if np.array_equal(narrow, array, equal_nan=True) else array


def _widen(array: np.ndarray | None) -> np.ndarray | None:
    return None if array is None else array.astype(float)


def _pack(track: np.ndarray) -> np.ndarray:
    """A float32 (T, N, 3) track as bytes that compress well: each sample's bits XOR-ed with
    the previous sample's (a resting node gives zeros), then grouped by byte significance."""
    bits = track.view(np.uint32).reshape(len(track), -1)
    delta = bits.copy()
    delta[1:] ^= bits[:-1]
    return np.ascontiguousarray(delta.reshape(-1).view(np.uint8).reshape(-1, 4).T)


def _unpack(packed: np.ndarray, shape: tuple[int, ...]) -> np.ndarray:
    delta = np.ascontiguousarray(packed.T).view(np.uint32).reshape(shape[0], -1)
    return np.bitwise_xor.accumulate(delta, axis=0).view(np.float32).reshape(shape)


def _track(z: Any, key: str) -> np.ndarray | None:
    if f"{key}_packed" in z:
        return _unpack(z[f"{key}_packed"], tuple(z[f"{key}_shape"].tolist()))
    return z.get(key)
