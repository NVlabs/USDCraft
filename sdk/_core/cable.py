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

"""Dynamic short cables as one articulated chain of rigid segments with bending springs."""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass, fields
from typing import Any, Literal, Sequence, cast

import numpy as np
from scipy.spatial.transform import Rotation

from ._mesh.common import sample_catmull_rom_spline_3d
from .articulated_object import ArticulatedObject
from .errors import ValidationError
from .types import (
    Articulation,
    ArticulationType,
    BodyModel,
    Cylinder,
    Inertial,
    Material,
    MotionLimits,
    MotionProperties,
    Origin,
    Part,
    PassiveJointSpring,
    PhysxJointFrictionCoefficient,
    RigidBodyProperties,
    Sphere,
    Vec3,
)

__all__ = [
    "Cable",
    "CableProperties",
    "add_cable",
    "cable_diagnostics",
    "cable_segments",
    "cable_warnings",
    "resolve_cable_hold",
]

# Reference physics step of the target simulation (120 Hz).
_REFERENCE_DT = 1 / 120
# Cables whose tip bending mode, including armature, reached omega*dt of about 1.2 at the
# reference step gained energy without bound in PhysX; 0.4-0.6 settled.
_STABLE_OMEGA_DT = 0.5
_MAX_SEGMENTS = 64


@dataclass(frozen=True, kw_only=True)
class CableProperties:
    """Physical intent for one free cable; SI units throughout.

    ``bending_stiffness`` is the flexural rigidity EI [N·m²] of the whole jacketed cable.
    ``bending_damping_time`` [s] scales each joint spring into viscous damping (c = time × k).
    ``linear_density`` [kg/m] is the mass per metre of cable, without end fittings.
    ``max_bend`` [rad] limits each joint; ``segment_count`` sets the simulation resolution.
    ``joint_armature`` [kg·m²] adds PhysX joint-space inertia that steadies light segments.
    """

    radius: float
    linear_density: float
    bending_stiffness: float
    bending_damping_time: float
    segment_count: int
    max_bend: float = 1.2
    joint_armature: float = 0.0
    provenance: Literal["assumed", "measured", "user_provided"]

    def __post_init__(self) -> None:
        for item in fields(self):
            if item.name in {"segment_count", "provenance"}:
                continue
            value = float(getattr(self, item.name))
            if not math.isfinite(value) or value < 0:
                raise ValidationError(f"cable {item.name} must be finite and nonnegative")
            object.__setattr__(self, item.name, value)
        if min(self.radius, self.linear_density, self.bending_stiffness) <= 0:
            raise ValidationError("cable radius, linear_density and bending_stiffness must be > 0")
        if not 0 < self.max_bend < math.pi / 2:
            raise ValidationError("cable max_bend must be in (0, pi/2)")
        if type(self.segment_count) is not int or not 2 <= self.segment_count <= _MAX_SEGMENTS:
            raise ValidationError(f"cable segment_count must be an integer in [2, {_MAX_SEGMENTS}]")
        if self.provenance not in {"assumed", "measured", "user_provided"}:
            raise ValidationError("cable provenance must be assumed, measured or user_provided")


@dataclass(frozen=True)
class Cable:
    """Parts and joints created by :func:`add_cable`.

    ``tail_attachment_origin`` is expressed in the ``tail`` frame at the cable's far end, with
    +Z continuing the cable direction; attach the far end fitting there with a FIXED joint.
    """

    name: str
    props: CableProperties
    parts: tuple[Part, ...]
    joints: tuple[Articulation, ...]
    tail: Part
    tail_attachment_origin: Origin
    segment_length: float


def _frames(points: np.ndarray, count: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Equal-arc nodes along the polyline, chord lengths and parallel-transported rotations."""
    lengths = np.linalg.norm(np.diff(points, axis=0), axis=1)
    arc = np.concatenate(([0.0], np.cumsum(lengths)))
    total = float(arc[-1])
    if total <= 1e-6:
        raise ValidationError("cable centerline must have positive length")
    nodes = np.stack(
        [np.interp(np.linspace(0, total, count + 1), arc, points[:, k]) for k in range(3)], axis=1
    )
    chords = np.diff(nodes, axis=0)
    chord_lengths = np.linalg.norm(chords, axis=1)
    if np.any(chord_lengths <= 1e-9):
        raise ValidationError("cable centerline has a degenerate segment")
    directions = chords / chord_lengths[:, None]
    rotations = np.zeros((count, 3, 3))
    # Segment +Z follows its chord; X is parallel-transported so the chain carries no rest twist.
    z = directions[0]
    helper = np.array([1.0, 0.0, 0.0]) if abs(z[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    x = np.cross(helper, z)
    x /= np.linalg.norm(x)
    for index, z in enumerate(directions):
        x = x - np.dot(x, z) * z
        x /= np.linalg.norm(x)
        rotations[index] = np.column_stack((x, np.cross(z, x), z))
    return nodes, rotations, chord_lengths


def _origin(rotation: np.ndarray, translation: Sequence[float]) -> Origin:
    with warnings.catch_warnings():
        # At pitch +-90 deg SciPy picks one of the equivalent angle sets; the rotation is exact.
        warnings.simplefilter("ignore", UserWarning)
        angles = Rotation.from_matrix(rotation).as_euler("xyz")
    roll, pitch, yaw = (float(v) for v in angles)
    x, y, z = (float(v) for v in translation)
    return Origin(xyz=(x, y, z), rpy=(roll, pitch, yaw))


def add_cable(
    model: ArticulatedObject,
    name: str,
    start: str | Part,
    *,
    centerline: Sequence[Vec3],
    props: CableProperties,
    material: Material | str | None = None,
    physics_material: str | None = None,
) -> Cable:
    """Add a dynamic cable leaving the rigid ``start`` Part along ``centerline``.

    ``centerline`` points are in the ``start`` Part frame; the first point is where the cable
    leaves its fitting. The curve through them is the cable's rest shape. The cable becomes
    ``props.segment_count`` rigid cylinder segments joined by revolute joints that alternate
    between the two bending axes; each joint carries a spring derived from EI so the chain
    returns towards the authored rest shape. Twist is not represented.
    """
    cable_name = str(name).strip()
    if not cable_name:
        raise ValidationError("cable name must be non-empty")
    if not isinstance(props, CableProperties):
        raise ValidationError("props must be CableProperties")
    start_part = model.get_part(start)
    if start_part.body_model != BodyModel.RIGID:
        raise ValidationError("cable start must be a BodyModel.RIGID Part")
    raw = np.asarray(centerline, dtype=float)
    if raw.ndim != 2 or raw.shape[1] != 3 or len(raw) < 2 or not np.isfinite(raw).all():
        raise ValidationError("cable centerline must contain at least two finite xyz points")
    dense = (
        raw
        if len(raw) == 2
        else np.asarray(
            sample_catmull_rom_spline_3d([tuple(p) for p in raw], samples_per_segment=32)
        )
    )
    nodes, rotations, chords = _frames(dense, props.segment_count)
    pitch = float(chords.mean())
    if chords.min() < 2.5 * props.radius:
        raise ValidationError(
            f"cable segments ({pitch:.4f} m) must be at least 2.5 radii long; use fewer segments"
        )
    turns = [
        math.acos(float(np.clip(rotations[i - 1][:, 2] @ rotations[i][:, 2], -1, 1)))
        for i in range(1, len(rotations))
    ]
    if turns and max(turns) > props.max_bend:
        raise ValidationError(
            "cable rest shape bends more than max_bend per segment; smooth the centerline or "
            "add segments"
        )
    if isinstance(material, str) and material not in {item.name for item in model.materials}:
        raise ValidationError(f"Unknown visual material: {material!r}")
    if physics_material is not None and physics_material not in {
        item.name for item in model.physics_materials
    }:
        raise ValidationError(f"Unknown physics material: {physics_material!r}")

    # Each bending axis has a joint every second node, so its springs act over two pitches.
    stiffness = props.bending_stiffness / (2 * pitch)
    damping = props.bending_damping_time * stiffness
    limits = MotionLimits(
        lower=-props.max_bend,
        upper=props.max_bend,
        effort=4 * stiffness * props.max_bend,
        velocity=100.0,
    )
    meta = {
        "usdcraft:flexibleMember": cable_name,
        "usdcraft:simulationRepresentation": "articulated_rigid_segments",
        "usdcraft:cable": {
            "segment_count": props.segment_count,
            "segment_length_m": pitch,
            "radius_m": props.radius,
            "linear_density_kg_m": props.linear_density,
            "bending_stiffness_n_m2": props.bending_stiffness,
            "bending_damping_time_s": props.bending_damping_time,
            "joint_stiffness_n_m_rad": stiffness,
            "joint_damping_n_m_s_rad": damping,
            "max_bend_rad": props.max_bend,
            "joint_armature_kg_m2": props.joint_armature,
            "provenance": props.provenance,
        },
    }
    rigid = RigidBodyProperties(enabled=True, kinematic=False, physics_material=physics_material)
    parts: list[Part] = []
    joints: list[Articulation] = []
    parent = start_part
    for index, chord in enumerate(chords):
        # Each segment spans its own chord so neighbours meet exactly at the shared node.
        geometry = Cylinder(radius=props.radius, length=float(chord))
        center = Origin(xyz=(0.0, 0.0, float(chord) / 2))
        part = model.part(
            f"{cable_name}_segment_{index:03d}",
            inertial=Inertial.from_geometry(
                geometry, mass=props.linear_density * float(chord), origin=center
            ),
            rigid_body=rigid,
            body_model=BodyModel.RIGID,
            meta={**meta, "usdcraft:segmentIndex": index},
        )
        part.visual(geometry, origin=center, material=material, name=f"{part.name}_body")
        # A non-colliding ball hides the gap that opens on the outside of a bend.
        part.visual(
            Sphere(radius=props.radius),
            material=material,
            name=f"{part.name}_node",
            collidable=False,
        )
        if index == 0:
            origin = _origin(rotations[0], nodes[0])
        else:
            # Child frame relative to the previous segment: its chord end and the bend between.
            previous = rotations[index - 1]
            origin = _origin(
                previous.T @ rotations[index], previous.T @ (nodes[index] - nodes[index - 1])
            )
        joints.append(
            model.articulation(
                f"{cable_name}_bend_{index:03d}",
                ArticulationType.REVOLUTE,
                parent=parent,
                child=part,
                origin=origin,
                axis=(1.0, 0.0, 0.0) if index % 2 == 0 else (0.0, 1.0, 0.0),
                motion_limits=limits,
                motion_properties=MotionProperties(damping=damping, friction=0.0),
                passive_spring=PassiveJointSpring(stiffness=stiffness),
                physx_joint_resistance=PhysxJointFrictionCoefficient(0.0),
                physx_armature=props.joint_armature or None,
                meta={"usdcraft:flexibleMember": cable_name, "gravity_hold": False},
            )
        )
        parts.append(part)
        parent = part
    return Cable(
        name=cable_name,
        props=props,
        parts=tuple(parts),
        joints=tuple(joints),
        tail=parts[-1],
        tail_attachment_origin=Origin(xyz=(0.0, 0.0, float(np.linalg.norm(nodes[-1] - nodes[-2])))),
        segment_length=pitch,
    )


def cable_segments(model: Any, name: str) -> list[tuple[Part, float, float]]:
    """The segments of cable ``name`` in order, each with its start and end arc length [m]."""
    parts = [
        part
        for part in model.parts
        if part.meta.get("usdcraft:flexibleMember") == name
        and isinstance(part.meta.get("usdcraft:cable"), dict)
    ]
    parts.sort(key=lambda part: int(part.meta.get("usdcraft:segmentIndex", 0)))
    segments = []
    arc = 0.0
    for part in parts:
        if "usdcraft:segmentLength" in part.meta:
            length = float(cast(float, part.meta["usdcraft:segmentLength"]))
        else:
            body = next(
                (v.geometry for v in part.visuals if isinstance(v.geometry, Cylinder)), None
            )
            length = float(body.length) if body is not None else 0.0
        segments.append((part, arc, arc + length))
        arc += length
    return segments


@dataclass(frozen=True)
class CableHold:
    """A hold on a cable resolved onto the segment that carries it, in that segment's frame."""

    segment: str
    point: Vec3
    approach: Vec3
    closing: Vec3
    radius: float


def resolve_cable_hold(
    model: Any,
    name: str,
    at: float,
    approach: Sequence[float],
    closing: Sequence[float] | None,
) -> CableHold:
    """Place a hold ``at`` meters along cable ``name`` onto its segment.

    ``approach`` and ``closing`` are in the frame of the cable's start Part (the asset frame for a
    rod without one), the frame of its centerline; ``closing`` defaults to the axis across the cable perpendicular to the approach.
    """
    from .geometry_qc import compute_part_world_transforms

    segments = cable_segments(model, name)
    if not segments:
        raise ValidationError(f"{name!r} is not a cable added with add_cable")
    length = segments[-1][2]
    value = float(at)
    if not math.isfinite(value) or not 0.0 <= value <= length:
        raise ValidationError(f"cable {name!r} at= must lie in [0, {length:.4f}] m")
    part, start, _ = next((item for item in segments if item[1] <= value <= item[2]), segments[-1])
    first_joint = next(
        (joint for joint in model.articulations if joint.child == segments[0][0].name), None
    )
    transforms = compute_part_world_transforms(model, {})
    # A rod without a start fitting has its centerline in the asset frame.
    origin = (
        np.asarray(transforms[first_joint.parent], dtype=float)
        if first_joint is not None
        else np.eye(4)
    )
    segment = np.asarray(transforms[part.name], dtype=float)
    rotation = (np.linalg.inv(origin) @ segment)[:3, :3]
    tangent = rotation[:, 2]
    raw_approach = np.asarray(approach, dtype=float)
    if raw_approach.shape != (3,) or not np.isfinite(raw_approach).all():
        raise ValidationError("cable hold approach must be a finite xyz vector")
    norm = float(np.linalg.norm(raw_approach))
    if norm <= 1e-9:
        raise ValidationError("cable hold approach must be nonzero")
    direction = raw_approach / norm
    if abs(float(direction @ tangent)) > math.cos(math.radians(30.0)):
        raise ValidationError(
            f"cable {name!r} runs within 30 degrees of the approach at {value:.4f} m; "
            "approach the cable from its side"
        )
    if closing is None:
        across = np.cross(tangent, direction)
    else:
        across = np.asarray(closing, dtype=float)
    radius = float(cast(dict[str, Any], part.meta["usdcraft:cable"])["radius_m"])

    def local(vector: np.ndarray) -> Vec3:
        x, y, z = (float(v) for v in rotation.T @ vector)
        return (x, y, z)

    return CableHold(
        segment=part.name,
        point=(0.0, 0.0, value - start),
        approach=local(direction),
        closing=local(across / max(float(np.linalg.norm(across)), 1e-12)),
        radius=radius,
    )


def cable_diagnostics(model: Any) -> list[dict[str, Any]]:
    """Advisory per-cable resolution and stiffness measurements at the reference step."""
    cables: dict[str, list[Part]] = {}
    for part in model.parts:
        # Rods share the cable layout but report through rod_diagnostics.
        if isinstance(part.meta.get("usdcraft:cable"), dict) and not part.meta.get("usdcraft:rod"):
            cables.setdefault(str(part.meta["usdcraft:flexibleMember"]), []).append(part)
    report = []
    for name, parts in cables.items():
        info = dict(cast(dict[str, Any], parts[0].meta["usdcraft:cable"]))
        pitch = info["segment_length_m"]
        cable_mass = sum(part.inertial.mass for part in parts if part.inertial is not None)
        # Free tip segment rotating about its joint: the stiffest, lightest oscillator.
        tip_inertia = info["linear_density_kg_m"] * pitch**3 / 3
        omega = math.sqrt(info["joint_stiffness_n_m_rad"] / tip_inertia)
        loaded = math.sqrt(
            info["joint_stiffness_n_m_rad"] / (tip_inertia + info["joint_armature_kg_m2"])
        )
        report.append(
            {
                "cable": name,
                **info,
                "length_m": cable_mass / info["linear_density_kg_m"],
                "cable_mass_kg": cable_mass,
                "segment_length_to_radius": pitch / info["radius_m"],
                "reference_dt_s": _REFERENCE_DT,
                "tip_joint_omega_dt": omega * _REFERENCE_DT,
                "tip_joint_omega_dt_with_armature": loaded * _REFERENCE_DT,
                "stable_omega_dt_guidance": _STABLE_OMEGA_DT,
                "joint_armature_to_tip_inertia": info["joint_armature_kg_m2"] / tip_inertia,
                "tip_joint_damping_ratio": info["joint_damping_n_m_s_rad"]
                / (2 * math.sqrt(info["joint_stiffness_n_m_rad"] * tip_inertia)),
                "interpretation": "Advisory. Keep tip_joint_omega_dt_with_armature at or below "
                "stable_omega_dt_guidance: stiffer, lighter joints can gain energy at this step.",
            }
        )
    return report


def cable_warnings(model: Any) -> list[str]:
    """Authoring feedback for cables too stiff for their joint inertia at the reference step."""
    messages = []
    for info in cable_diagnostics(model):
        value = info["tip_joint_omega_dt_with_armature"]
        if value > _STABLE_OMEGA_DT:
            messages.append(
                f"Cable {info['cable']!r}: tip bending omega*dt with armature is {value:.2f} at "
                f"dt={_REFERENCE_DT:.5f} s (guidance <= {_STABLE_OMEGA_DT}); such cables can gain "
                "energy in simulation. Raise joint_armature, raise bending_damping_time or use "
                "fewer segments."
            )
    return messages
