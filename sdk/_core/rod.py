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

"""Dynamic rods: cables, cords, hoses and ropes as a chain of capsule segments.

A rod is described by its physics (radius, mass per metre, bending and twisting rigidity) and
its rest centerline; the SDK chooses the segment count. Adjacent segments are joined by one
spherical joint whose bending and twisting springs export to PhysX as a D6 joint with drives.

Stiffness, armature and resolution follow the Isaac Sim measurements:
- interior joints carry ``EI / l`` bending and ``GJ / l`` twisting stiffness;
- a joint at a rigid end fitting represents only half a segment of rod and carries ``2 EI / l``;
- every joint carries armature ``k / (0.5 / dt)**2`` so its tip mode stays at omega*dt <= 0.5,
  without which PhysX drive statics depend on the solver iteration count;
- the segment length is half the gravity bending length ``(EI / (lambda g))**(1/3)``, at most 25
  radii and a sixth of the rod so a stiff rod still bends through several joints, at least four
  radii and at most half the rod, with at most 64 segments.

The capsule chain is also refined until its chords stay within half a radius of the rest centerline,
so a tight authored bend keeps its shape; refinement stops at four radii per segment.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, fields
from typing import Any, Literal, Sequence, cast

import numpy as np

from ._mesh.booleans import mesh_from_geometry
from ._mesh.common import sample_catmull_rom_spline_3d
from ._mesh.primitives import MeshGeometry
from .articulated_object import ArticulatedObject
from .assets import require_mesh_filename, resolve_mesh_path
from .cable import _frames, _origin
from .errors import ValidationError
from .geometry_qc import _load_trimesh_mesh_cached, compute_part_world_transforms
from .types import (
    Articulation,
    ArticulationType,
    BodyModel,
    Cylinder,
    Inertial,
    Material,
    Mesh,
    Origin,
    Part,
    RigidBodyProperties,
    Sphere,
    Vec3,
)

__all__ = [
    "Rod",
    "RodEnd",
    "RodLinks",
    "RodProperties",
    "add_rod",
    "rod_resolution",
    "rod_tube_rings",
]

GRAVITY = 9.81
# Reference physics step of the target simulation (120 Hz).
REFERENCE_DT = 1 / 120
# Target tip bending mode of every joint, armature included.
TARGET_OMEGA_DT = 0.5
MAX_SEGMENTS = 64
MIN_SEGMENT_RADII = 4.0
# A stiff rod's gravity length spans most of it; these keep it bending through several joints
# rather than kinking at one or two (a 25 cm hub cable at 500 MPa otherwise gets 2 segments).
MAX_SEGMENT_RADII = 25.0
MIN_SEGMENTS = 6
MAX_BEND = 1.2  # rad per joint, also the rest-shape bend limit
# The springs rest at the authored shape (q = 0 there), so a rest bend does not consume the joint
# limit; only a centerline that doubles back on itself is rejected.
MAX_REST_TURN = 2.5
# The first segment leaves the start fitting along its exit axis within this angle.
START_TURN = 0.35
# Chords may stray this many radii from the rest centerline before the chain is refined.
REST_SAG_RADII = 0.5
# An authored point farther than this many radii from the rest chain is reported to the Author.
REST_DEVIATION_RADII = 1.0
POISSON = 0.4  # default for GJ = EI / (1 + nu) of a solid jacket
# Rest-shape tube that renders the rod: sides around and rings along each segment.
TUBE_SIDES = 16
TUBE_RINGS = 6
# Chain links of a RodLinks rod: steps around a link's oval and sides around its wire.
LINK_ARC_STEPS = 20
LINK_WIRE_SIDES = 8


@dataclass(frozen=True, kw_only=True)
class RodProperties:
    """Physical intent for one rod; SI units throughout.

    ``bending_stiffness`` is the flexural rigidity EI [N*m^2] of the whole rod (jacket and core).
    ``twist_stiffness`` is the torsional rigidity GJ [N*m^2]; ``None`` uses EI / (1 + 0.4).
    ``linear_density`` [kg/m] is the mass per metre without end fittings.
    ``damping_time`` [s] scales each joint spring into viscous damping (c = time * k).
    ``self_contact`` lets the rod's segments collide with each other, so a chain or a noodle
    piles up instead of passing through itself; every rod of one articulation must set it alike.
    """

    radius: float
    linear_density: float
    bending_stiffness: float
    twist_stiffness: float | None = None
    # PhysX: at 0.05 s a 500 MPa hub lead lying on the table chattered without
    # settling; 0.2 s settles it and leaves the droop of stiff and soft cables as fast.
    damping_time: float = 0.2
    provenance: Literal["assumed", "measured", "user_provided"]
    self_contact: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.self_contact, bool):
            raise ValidationError("rod self_contact must be True or False")
        for item in fields(self):
            if item.name in ("provenance", "self_contact"):
                continue
            value = getattr(self, item.name)
            if value is None:
                continue
            value = float(value)
            if not math.isfinite(value) or value <= 0:
                raise ValidationError(f"rod {item.name} must be finite and positive")
            object.__setattr__(self, item.name, value)
        if self.provenance not in {"assumed", "measured", "user_provided"}:
            raise ValidationError("rod provenance must be assumed, measured or user_provided")

    @property
    def torsional_rigidity(self) -> float:
        if self.twist_stiffness is not None:
            return float(self.twist_stiffness)
        return self.bending_stiffness / (1 + POISSON)


@dataclass(frozen=True)
class RodLinks:
    """Render a rod as interlocking oval chain links instead of a smooth tube.

    ``pitch`` [m] is the centre-to-centre spacing of the links along the rod and ``wire_radius``
    [m] the radius of the link wire; a link's outer width is the rod's diameter. Neighbouring
    links stand at right angles and run through each other. Each link moves rigidly with the rod
    segment under its centre; the physics is the rod's either way.
    """

    pitch: float
    wire_radius: float

    def __post_init__(self) -> None:
        for name in ("pitch", "wire_radius"):
            value = float(getattr(self, name))
            if not math.isfinite(value) or value <= 0:
                raise ValidationError(f"RodLinks.{name} must be finite and positive")
            object.__setattr__(self, name, value)
        if self.pitch < 4 * self.wire_radius:
            raise ValidationError("RodLinks.pitch must be at least four wire radii")


@dataclass(frozen=True)
class RodEnd:
    """A rigid fitting at one end of a rod: the Part and where the rod leaves it.

    ``exit`` is in the Part frame: its origin is where the rod's centerline leaves the fitting and
    its +Z axis points out of the fitting along the rod. The rod bends about that point. The end
    fitting's exit is its own frame: author it with the origin where the rod enters it and +Z
    pointing out along the rod.
    """

    part: str | Part
    exit: Origin = Origin()


@dataclass(frozen=True)
class Rod:
    """Parts and joints created by :func:`add_rod`.

    A closed rod's loop-closing joint, from its last segment back into the start Part, is not in
    ``joints``: the Part tree stays a tree and the exporter authors that joint.
    """

    name: str
    props: RodProperties
    parts: tuple[Part, ...]
    joints: tuple[Articulation, ...]
    segment_length: float
    length: float
    closed: bool = False


def _resolution(
    bending_stiffness: float, linear_density: float, radius: float, length: float
) -> tuple[int, float]:
    """Segments the rod's physics needs, before the 64-segment cap, and its gravity length."""
    gravity_length = (bending_stiffness / (linear_density * GRAVITY)) ** (1 / 3)
    coarse = min(gravity_length / 2, MAX_SEGMENT_RADII * radius, length / MIN_SEGMENTS)
    target = min(max(coarse, MIN_SEGMENT_RADII * radius), length / 2)
    return max(2, math.ceil(length / target - 1e-9)), gravity_length


def rod_resolution(props: RodProperties, length: float) -> tuple[int, float]:
    """Segment count and the gravity bending length for a rod of ``length`` metres."""
    count, gravity_length = _resolution(
        props.bending_stiffness, props.linear_density, props.radius, length
    )
    return min(MAX_SEGMENTS, count), gravity_length


def _matrix(origin: Origin) -> np.ndarray:
    from scipy.spatial.transform import Rotation

    matrix = np.eye(4)
    matrix[:3, :3] = Rotation.from_euler("xyz", origin.rpy).as_matrix()
    matrix[:3, 3] = origin.xyz
    return matrix


def _polyline_distances(points: np.ndarray, polyline: np.ndarray) -> np.ndarray:
    """Distance of each of ``points`` to the nearest piece of ``polyline``."""
    a, b = polyline[:-1], polyline[1:]
    ab = b - a
    t = np.einsum("pkj,kj->pk", points[:, None, :] - a[None], ab) / np.maximum(
        np.einsum("kj,kj->k", ab, ab), 1e-18
    )
    nearest = a[None] + np.clip(t, 0.0, 1.0)[..., None] * ab[None]
    return np.min(np.linalg.norm(points[:, None, :] - nearest, axis=2), axis=1)


def _segment_count(dense: np.ndarray, props: RodProperties, length: float) -> tuple[int, float]:
    """Physics resolution, refined until the chords follow ``dense`` within the rest sag."""
    count, gravity_length = rod_resolution(props, length)
    sag = REST_SAG_RADII * props.radius
    while count < MAX_SEGMENTS and length / (count + 1) >= MIN_SEGMENT_RADII * props.radius:
        nodes, _, _ = _frames(dense, count)
        if float(_polyline_distances(dense, nodes).max()) <= sag:
            break
        count += 1
    return count, gravity_length


def _centerline(raw: np.ndarray, start_axis: np.ndarray | None, lead: float) -> np.ndarray:
    """Dense rest centerline through ``raw``; a clamped start leaves along ``start_axis``."""
    points = raw
    if start_axis is not None:
        # A guide point one segment out makes the first segment leave the fitting along its
        # axis; authored points within that segment would bend it away from the axis.
        guide = raw[0] + lead * start_axis
        rest = [point for point in raw[1:-1] if np.linalg.norm(point - raw[0]) > lead]
        points = np.vstack([raw[:1], guide[None], *(p[None] for p in rest), raw[-1:]])
    if len(points) == 2:
        return points
    return np.asarray(
        sample_catmull_rom_spline_3d([tuple(p) for p in points], samples_per_segment=48)
    )


def rod_tube_rings(
    nodes: np.ndarray, directions: np.ndarray, rings: int = TUBE_RINGS
) -> list[list[tuple[float, np.ndarray, np.ndarray, np.ndarray]]]:
    """Rings ``(s, centre, tangent, normal)`` of the smooth rest tube, per segment, s in [0, 1].

    The centreline is a cubic Hermite through the joint ``nodes`` whose tangent bisects the two
    segments at an interior node and follows the segment at an end, so the tube is smooth where
    the segment chords meet at an angle. Normals are parallel-transported from the start, and
    each segment's last ring equals the next segment's first.
    """
    count = len(directions)
    tangents = [directions[0]]
    for index in range(1, count):
        bisector = directions[index - 1] + directions[index]
        tangents.append(bisector / np.linalg.norm(bisector))
    tangents.append(directions[-1])
    helper = np.array([1.0, 0.0, 0.0]) if abs(tangents[0][0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    normal = np.cross(tangents[0], helper)
    normal /= np.linalg.norm(normal)
    result = []
    for index in range(count):
        p0, p1 = nodes[index], nodes[index + 1]
        chord = float(np.linalg.norm(p1 - p0))
        m0, m1 = tangents[index] * chord, tangents[index + 1] * chord
        segment = []
        for k in range(rings + 1):
            s = k / rings
            centre = (
                (2 * s**3 - 3 * s**2 + 1) * p0
                + (s**3 - 2 * s**2 + s) * m0
                + (-2 * s**3 + 3 * s**2) * p1
                + (s**3 - s**2) * m1
            )
            derivative = (
                (6 * s**2 - 6 * s) * p0
                + (3 * s**2 - 4 * s + 1) * m0
                + (-6 * s**2 + 6 * s) * p1
                + (3 * s**2 - 2 * s) * m1
            )
            tangent = derivative / np.linalg.norm(derivative)
            normal = normal - (normal @ tangent) * tangent
            normal /= np.linalg.norm(normal)
            segment.append((s, centre, tangent, normal.copy()))
        result.append(segment)
    return result


def ring_points(centre: np.ndarray, tangent: np.ndarray, normal: np.ndarray, radius: float):
    """The ``TUBE_SIDES`` points of one tube ring."""
    binormal = np.cross(tangent, normal)
    angles = 2 * np.pi * np.arange(TUBE_SIDES) / TUBE_SIDES
    return centre + radius * (np.cos(angles)[:, None] * normal + np.sin(angles)[:, None] * binormal)


def tube_faces(ring_count: int) -> list[tuple[int, int, int, int]]:
    """Quads joining consecutive rings of ``TUBE_SIDES`` points."""
    faces = []
    for ring in range(ring_count - 1):
        for side in range(TUBE_SIDES):
            a, b = ring * TUBE_SIDES + side, ring * TUBE_SIDES + (side + 1) % TUBE_SIDES
            faces.append((a, b, b + TUBE_SIDES, a + TUBE_SIDES))
    return faces


def _rest_curve(
    tube: list[list[tuple[float, np.ndarray, np.ndarray, np.ndarray]]],
) -> list[tuple[float, np.ndarray, np.ndarray, np.ndarray, int]]:
    """Arc length, centre, tangent, normal and segment of every tube ring, in order."""
    rows: list[tuple[float, np.ndarray, np.ndarray, np.ndarray, int]] = []
    arc = 0.0
    for index, rings in enumerate(tube):
        for k, (_, centre, tangent, normal) in enumerate(rings):
            if rows and k == 0:
                continue  # each segment's first ring repeats the previous one's last
            if rows:
                arc += float(np.linalg.norm(centre - rows[-1][1]))
            rows.append((arc, centre, tangent, normal, index))
    return rows


def _link_meshes(
    tube: list[list[tuple[float, np.ndarray, np.ndarray, np.ndarray]]],
    rotations: np.ndarray,
    nodes: np.ndarray,
    radius: float,
    links: RodLinks,
) -> list[MeshGeometry | None]:
    """Each segment's chain links along the rest centerline, in the segment frame."""
    rows = _rest_curve(tube)
    arcs = np.array([row[0] for row in rows])
    length = float(arcs[-1])
    count = max(1, round(length / links.pitch))
    pitch = length / count
    wire = links.wire_radius
    # Interlocking: the oval's inner half-length is half a pitch, so a neighbour's end wire sits
    # inside its opening; the outer half-width is the rod radius.
    half_length, half_width = pitch / 2 + wire, max(radius - wire, 1.5 * wire)
    meshes: list[MeshGeometry | None] = [None] * len(tube)
    for k in range(count):
        target = (k + 0.5) * pitch
        j = int(np.clip(np.searchsorted(arcs, target), 1, len(rows) - 1))
        a, b = rows[j - 1], rows[j]
        t = (target - a[0]) / max(b[0] - a[0], 1e-12)
        centre = (1 - t) * a[1] + t * b[1]
        tangent = (1 - t) * a[2] + t * b[2]
        tangent /= np.linalg.norm(tangent)
        normal = a[3] - (a[3] @ tangent) * tangent
        normal /= np.linalg.norm(normal)
        side = normal if k % 2 == 0 else np.cross(tangent, normal)
        up = np.cross(tangent, side)
        segment = a[4] if t < 0.5 else b[4]
        rotation, node = rotations[segment], nodes[segment]
        mesh = meshes[segment] or MeshGeometry()
        meshes[segment] = mesh
        base = len(mesh.vertices)
        for i in range(LINK_ARC_STEPS):
            u = 2 * math.pi * i / LINK_ARC_STEPS
            path = half_length * math.cos(u) * tangent + half_width * math.sin(u) * side
            along = -half_length * math.sin(u) * tangent + half_width * math.cos(u) * side
            outward = np.cross(along, up)
            outward /= np.linalg.norm(outward)
            for v in range(LINK_WIRE_SIDES):
                w = 2 * math.pi * v / LINK_WIRE_SIDES
                point = centre + path + wire * (math.cos(w) * outward + math.sin(w) * up)
                mesh.add_vertex(*(float(x) for x in rotation.T @ (point - node)))
        for i in range(LINK_ARC_STEPS):
            for v in range(LINK_WIRE_SIDES):
                p00 = base + i * LINK_WIRE_SIDES + v
                p01 = base + i * LINK_WIRE_SIDES + (v + 1) % LINK_WIRE_SIDES
                p10 = base + ((i + 1) % LINK_ARC_STEPS) * LINK_WIRE_SIDES + v
                p11 = (
                    base + ((i + 1) % LINK_ARC_STEPS) * LINK_WIRE_SIDES + (v + 1) % LINK_WIRE_SIDES
                )
                mesh.add_face(p00, p10, p11)
                mesh.add_face(p00, p11, p01)
    return [mesh.use_smooth_normals() if mesh is not None else None for mesh in meshes]


def _segment_tube(
    rings: list[tuple[float, np.ndarray, np.ndarray, np.ndarray]],
    rotation: np.ndarray,
    node: np.ndarray,
    radius: float,
    *,
    cap_start: bool,
    cap_end: bool,
) -> MeshGeometry:
    """One segment's piece of the rest tube, in the segment frame."""
    mesh = MeshGeometry()
    for _, centre, tangent, normal in rings:
        for point in ring_points(centre, tangent, normal, radius):
            mesh.add_vertex(*(float(v) for v in rotation.T @ (point - node)))
    for a, b, c, d in tube_faces(len(rings)):
        mesh.add_face(a, b, c)
        mesh.add_face(a, c, d)
    for cap, ring in ((cap_start, 0), (cap_end, len(rings) - 1)):
        if not cap:
            continue
        # The cap has its own rim vertices so the tube's smooth normals stay radial at the rim.
        _, centre, tangent, normal = rings[ring]
        apex = mesh.add_vertex(*(float(v) for v in rotation.T @ (centre - node)))
        rim = [
            mesh.add_vertex(*(float(v) for v in rotation.T @ (point - node)))
            for point in ring_points(centre, tangent, normal, radius)
        ]
        for side in range(TUBE_SIDES):
            a, b = rim[side], rim[(side + 1) % TUBE_SIDES]
            # Outward: against the tangent at the start, along it at the end.
            if ring == 0:
                mesh.add_face(apex, b, a)
            else:
                mesh.add_face(apex, a, b)
    return mesh.use_smooth_normals()


def _turns(rotations: np.ndarray) -> list[float]:
    return [
        math.acos(float(np.clip(rotations[i - 1][:, 2] @ rotations[i][:, 2], -1, 1)))
        for i in range(1, len(rotations))
    ]


def add_rod(
    model: ArticulatedObject,
    name: str,
    *,
    centerline: Sequence[Vec3],
    props: RodProperties,
    start: RodEnd,
    end: RodEnd | None = None,
    material: Material | str | None = None,
    physics_material: str | None = None,
    links: RodLinks | None = None,
) -> Rod:
    """Add a dynamic rod along ``centerline`` (its rest shape).

    ``centerline`` is in the ``start`` Part frame and begins at ``start.exit``; the rod leaves the
    fitting along the exit's +Z axis. ``links`` renders it as a chain instead of a tube. With
    ``end``, the SDK places the end Part so that its exit sits on the rod's last node facing back
    along the rod: author the end Part's geometry in its own frame and do not attach it otherwise.
    An ``end`` naming the start Part closes the rod into a loop (a necklace through its clasp):
    ``end.exit`` is then where the rod returns into that Part, in its frame, with +Z pointing out
    of it back along the rod, and the centerline ends there. An ``end`` naming a Part already
    joined into the tree (a marionette's hand, a swing's second hook) anchors the rod there the
    same way: ``end.exit`` is in that Part's frame, and the centerline, in the start Part's frame,
    ends where that exit lies at rest.
    """
    rod_name = str(name).strip()
    if not rod_name:
        raise ValidationError("rod name must be non-empty")
    if not isinstance(props, RodProperties):
        raise ValidationError("props must be RodProperties")
    if links is not None and not isinstance(links, RodLinks):
        raise ValidationError("links must be RodLinks")
    raw = np.asarray(centerline, dtype=float)
    if raw.ndim != 2 or raw.shape[1] != 3 or len(raw) < 2 or not np.isfinite(raw).all():
        raise ValidationError("rod centerline must contain at least two finite xyz points")
    start_part = model.get_part(start.part) if start is not None else None
    end_part = model.get_part(end.part) if end is not None else None
    for role, part in (("start", start_part), ("end", end_part)):
        if part is not None and part.body_model != BodyModel.RIGID:
            raise ValidationError(f"rod {role} must be a BodyModel.RIGID Part")
    # A rod that ends in the Part it leaves is a closed loop.
    closed = end_part is not None and start_part is not None and end_part.name == start_part.name
    # A rod that ends in a Part already joined into the tree (a marionette string from the control
    # bar to a hand, a swing's second rope back to its hook) closes onto that Part the same way.
    # Those are the Parts that already have a parent, or are an ancestor of the start Part; any
    # other end Part (with or without fittings of its own) is placed at the rod's tip.
    anchored = False
    if end_part is not None and start_part is not None and not closed:
        parents = {joint.child: joint.parent for joint in model.articulations}
        ancestors, current = set(), start_part.name
        while current in parents:
            current = parents[current]
            ancestors.add(current)
        anchored = end_part.name in parents or end_part.name in ancestors
    if not isinstance(start, RodEnd):
        raise ValidationError("rod start must be a RodEnd naming the rigid fitting it leaves")
    if (
        end is not None
        and not closed
        and not anchored
        and (np.linalg.norm(end.exit.xyz) > 1e-9 or np.linalg.norm(end.exit.rpy) > 1e-9)
    ):
        raise ValidationError(
            "rod end.exit must be the end Part's own frame: author the end fitting with its "
            "origin where the rod enters it and +Z pointing out of it along the rod"
        )
    if isinstance(material, str) and material not in {item.name for item in model.materials}:
        raise ValidationError(f"Unknown visual material: {material!r}")
    if physics_material is not None and physics_material not in {
        item.name for item in model.physics_materials
    }:
        raise ValidationError(f"Unknown physics material: {physics_material!r}")

    exit_matrix = _matrix(start.exit) if start is not None else np.eye(4)
    if start is not None and np.linalg.norm(raw[0] - exit_matrix[:3, 3]) > max(1e-4, props.radius):
        raise ValidationError(
            "rod centerline must begin at start.exit (the point where the rod leaves the fitting)"
        )
    if start is not None:
        raw = raw.copy()
        raw[0] = exit_matrix[:3, 3]
    # The end Part's frame in the start Part's frame, for a rod anchored on a Part in the tree.
    start_to_end = np.eye(4)
    if anchored:
        assert start_part is not None and end_part is not None
        try:
            world = compute_part_world_transforms(model, {})
        except ValidationError as exc:
            raise ValidationError(
                f"rod {rod_name!r} ends in {end_part.name!r}, which is not yet joined to "
                f"{start_part.name!r}'s tree: attach both Parts before adding the rod ({exc})"
            ) from exc
        start_to_end = np.linalg.inv(np.asarray(world[start_part.name], dtype=float)) @ np.asarray(
            world[end_part.name], dtype=float
        )
    return_matrix = (
        start_to_end @ _matrix(end.exit) if (closed or anchored) and end is not None else None
    )
    if return_matrix is not None:
        assert end_part is not None
        if np.linalg.norm(raw[-1] - return_matrix[:3, 3]) > max(1e-4, props.radius):
            raise ValidationError(
                f"rod {rod_name!r} ends in {end_part.name!r}: its centerline must end at end.exit "
                "(the point where the rod enters that Part, in the Part's frame)"
            )
        raw[-1] = return_matrix[:3, 3]
    rough_length = float(np.sum(np.linalg.norm(np.diff(raw, axis=0), axis=1)))
    # The straight lead out of the start fitting is one segment long; the segment count depends
    # on the curve the lead shapes, so settle the two together.
    lead = min(MIN_SEGMENT_RADII * props.radius, rough_length / 4)
    for _ in range(4):
        dense = _centerline(raw, exit_matrix[:3, 2] if start is not None else None, lead)
        length = float(np.sum(np.linalg.norm(np.diff(dense, axis=0), axis=1)))
        count, gravity_length = _segment_count(dense, props, length)
        if start is None or abs(length / count - lead) <= 0.01 * lead:
            break
        lead = length / count
    nodes, rotations, chords = _frames(dense, count)
    rest_deviation = _polyline_distances(raw, nodes)
    pitch = float(chords.mean())
    if pitch < 2.5 * props.radius:
        raise ValidationError(
            f"rod {rod_name!r} is too short for its radius: {length:.4f} m at radius "
            f"{props.radius:.4f} m"
        )
    turns = _turns(rotations)
    if start is not None:
        turns.insert(0, math.acos(float(np.clip(exit_matrix[:3, 2] @ rotations[0][:, 2], -1, 1))))
    if start is not None and turns[0] > START_TURN:
        raise ValidationError(
            f"rod {rod_name!r} leaves its start fitting {turns[0]:.2f} rad off start.exit +Z; "
            "point the centerline out of the fitting along that axis"
        )
    if turns and max(turns) > MAX_REST_TURN:
        raise ValidationError(
            f"rod {rod_name!r} centerline doubles back on itself (a {max(turns):.2f} rad turn "
            "between segments); smooth it"
        )
    if return_matrix is not None:
        assert end_part is not None
        arrival = math.acos(float(np.clip(-return_matrix[:3, 2] @ rotations[-1][:, 2], -1, 1)))
        if arrival > START_TURN:
            raise ValidationError(
                f"rod {rod_name!r} enters {end_part.name!r} {arrival:.2f} rad off end.exit -Z; point "
                "end.exit +Z back along the rod where the centerline arrives"
            )

    bend = props.bending_stiffness / pitch
    twist = props.torsional_rigidity / pitch
    omega = TARGET_OMEGA_DT / REFERENCE_DT
    meta: dict[str, Any] = {
        "usdcraft:flexibleMember": rod_name,
        "usdcraft:simulationRepresentation": "rod_capsule_segments",
        "usdcraft:rod": True,
        # Kept in the cable layout so holds, features and training annotations address rods
        # the same way as cables.
        "usdcraft:cable": {
            "segment_count": count,
            "segment_length_m": pitch,
            "radius_m": props.radius,
            "linear_density_kg_m": props.linear_density,
            "bending_stiffness_n_m2": props.bending_stiffness,
            "twist_stiffness_n_m2": props.torsional_rigidity,
            "bending_damping_time_s": props.damping_time,
            "joint_stiffness_n_m_rad": bend,
            "joint_damping_n_m_s_rad": props.damping_time * bend,
            "max_bend_rad": MAX_BEND,
            "joint_armature_kg_m2": bend / omega**2,
            "gravity_length_m": gravity_length,
            "provenance": props.provenance,
            # Written only when set, so rods without it export as before.
            **({"self_contact": True} if props.self_contact else {}),
        },
    }
    rigid = RigidBodyProperties(enabled=True, kinematic=False, physics_material=physics_material)

    def spring(end_joint: bool) -> dict[str, Any]:
        factor = 2.0 if end_joint else 1.0
        # A joint at a fitting represents half a segment in bending and in twisting alike.
        k_bend, k_twist = factor * bend, factor * twist
        return {
            "bend_stiffness_n_m_rad": k_bend,
            "twist_stiffness_n_m_rad": k_twist,
            "bend_damping_n_m_s_rad": props.damping_time * k_bend,
            "twist_damping_n_m_s_rad": props.damping_time * k_twist,
            "armature_kg_m2": k_bend / omega**2,
            "end_joint": end_joint,
        }

    def rod_joint(joint_name: str, parent: Part, child: Part, origin: Origin, end_joint: bool):
        return model.articulation(
            joint_name,
            ArticulationType.SPHERICAL,
            parent=parent,
            child=child,
            origin=origin,
            axis=(0.0, 0.0, 1.0),
            cone_deg=math.degrees(MAX_BEND),
            # Spherical articulations carry no scalar physics fields; the exporter reads the rod
            # springs, damping and armature from usdcraft:rodJoint.
            meta={
                "usdcraft:flexibleMember": rod_name,
                "gravity_hold": False,
                # Passive bending joints: sampled-pose QC keeps them at the rest shape.
                "qc_samples": [0.0],
                "usdcraft:rodJoint": spring(end_joint),
            },
        )

    # The joint frame at the rod's tip: on the last node, +Z pointing back along the rod.
    tip_frame = np.eye(4)
    tip_frame[:3, 3] = (0.0, 0.0, float(chords[-1]))
    tip_frame = tip_frame @ np.diag([1.0, -1.0, -1.0, 1.0])  # right-handed
    closure: dict[str, Any] = {}
    if closed or anchored:
        assert start_part is not None and end_part is not None
        last_pose = np.eye(4)
        last_pose[:3, :3] = rotations[-1]
        last_pose[:3, 3] = nodes[len(chords) - 1]
        in_end = np.linalg.inv(start_to_end) @ last_pose @ tip_frame
        tip_origin = _origin(tip_frame[:3, :3], tuple(float(v) for v in tip_frame[:3, 3]))
        start_origin = _origin(in_end[:3, :3], tuple(float(v) for v in in_end[:3, 3]))
        # The rod's last joint cannot be a second parent of its end Part in the Part tree: the
        # exporter authors it from the last segment as a loop-closing joint outside the
        # articulation, with the end-joint springs and frames that coincide at rest.
        closure = {
            "usdcraft:rodClosure": {
                "joint": f"{rod_name}_close",
                "part": end_part.name,
                "segment_xyz": tip_origin.xyz,
                "segment_rpy": tip_origin.rpy,
                "part_xyz": start_origin.xyz,
                "part_rpy": start_origin.rpy,
                "cone_deg": math.degrees(MAX_BEND),
                "spring": spring(True),
            }
        }

    parts: list[Part] = []
    joints: list[Articulation] = []
    previous: Part | None = start_part
    directions = np.stack([rotation[:, 2] for rotation in rotations])
    tube = rod_tube_rings(nodes, directions)
    link_meshes = (
        _link_meshes(tube, rotations, nodes, props.radius, links) if links is not None else None
    )
    if links is not None:
        # Rigid links follow their segments; the exporter writes no skinned tube for them.
        meta = {**meta, "usdcraft:rodLinks": True}
    for index, chord in enumerate(chords):
        geometry = Cylinder(radius=props.radius, length=float(chord))
        center = Origin(xyz=(0.0, 0.0, float(chord) / 2))
        part = model.part(
            f"{rod_name}_segment_{index:03d}",
            inertial=Inertial.from_geometry(
                geometry, mass=props.linear_density * float(chord), origin=center
            ),
            rigid_body=rigid,
            body_model=BodyModel.RIGID,
            # The SDK derives the segment's capsule collider from its length and the rod radius.
            meta={
                **meta,
                "usdcraft:segmentIndex": index,
                "usdcraft:segmentLength": float(chord),
                **(
                    {
                        # Authoring feedback only: how far the capsule chain strays from the
                        # authored centerline, in the start Part frame.
                        "usdcraft:rodRestDeviation": {
                            "max_m": float(rest_deviation.max()),
                            "at": tuple(float(v) for v in raw[int(rest_deviation.argmax())]),
                        }
                    }
                    if index == 0
                    else {}
                ),
                **(closure if index == len(chords) - 1 else {}),
            },
        )
        if link_meshes is not None:
            chain_piece = link_meshes[index]
            if chain_piece is not None:
                part.visual(
                    mesh_from_geometry(chain_piece, f"{part.name}_links"),
                    material=material,
                    name=f"{part.name}_links",
                    collidable=False,
                )
        else:
            # The segment shows its piece of the smooth rest tube; pieces meet without a crease
            # at rest, and the exported skinned tube keeps the rod smooth when it bends.
            piece = _segment_tube(
                tube[index],
                rotations[index],
                nodes[index],
                props.radius,
                cap_start=index == 0,
                cap_end=index == len(chords) - 1 and end_part is None,
            )
            part.visual(
                mesh_from_geometry(piece, f"{part.name}_tube"),
                material=material,
                name=f"{part.name}_body",
                collidable=False,
            )
            # A non-colliding ball hides the gap that opens on the outside of a bend.
            part.visual(
                Sphere(radius=props.radius),
                material=material,
                name=f"{part.name}_node",
                collidable=False,
            )
        if index == 0:
            if previous is not None:
                joints.append(
                    rod_joint(
                        f"{rod_name}_bend_{index:03d}",
                        previous,
                        part,
                        _origin(rotations[0], nodes[0]),
                        True,
                    )
                )
        else:
            rotation = rotations[index - 1].T @ rotations[index]
            offset = rotations[index - 1].T @ (nodes[index] - nodes[index - 1])
            joints.append(
                rod_joint(
                    f"{rod_name}_bend_{index:03d}",
                    parts[-1],
                    part,
                    _origin(rotation, offset),
                    False,
                )
            )
        parts.append(part)
    if end_part is not None and not closed and not anchored:
        # The end exit (the end Part's own frame) sits on the rod's tip frame.
        joints.append(
            rod_joint(
                f"{rod_name}_bend_{len(chords):03d}",
                parts[-1],
                end_part,
                _origin(tip_frame[:3, :3], tuple(float(v) for v in tip_frame[:3, 3])),
                True,
            )
        )
    return Rod(
        name=rod_name,
        props=props,
        parts=tuple(parts),
        joints=tuple(joints),
        segment_length=pitch,
        length=float(chords.sum()),
        closed=closed,
    )


# Plausible effective modulus E = EI / (pi r^4 / 4) of a rod [Pa], from a soft cord up to the
# steel wire of a coil spring (200 GPa), and bulk density lambda / (pi r^2) [kg/m^3]; values
# outside are almost always unit mistakes.
_MODULUS_RANGE = (1e5, 2.5e11)
_DENSITY_RANGE = (150.0, 9000.0)
# Isaac Sim: earbud-like rods with 0.3 g segments released from horizontal diverged. Thin
# cables are that light, so this is reported (light_segments) rather than warned about.
_LIGHT_SEGMENT_KG = 5e-4
# The softest member in the Dynamic rods modulus table is a textile cord at 1 MPa; an electrical
# cable is 200 MPa. Chains drawn with RodLinks pivot freely and are exempt. Isaac Sim 6.0 PhysX,
# a 55-segment lanyard hung stably at 1 MPa and diverged at 0.1 MPa.
_SOFT_MODULUS_PA = 7e5  # with margin under 1 MPa


def rod_diagnostics(model: Any) -> list[dict[str, Any]]:
    """Advisory per-rod resolution, material plausibility and stability measurements."""
    rods: dict[str, list[Part]] = {}
    for part in model.parts:
        if part.meta.get("usdcraft:rod"):
            rods.setdefault(str(part.meta["usdcraft:flexibleMember"]), []).append(part)
    report = []
    for name, parts in rods.items():
        info = cast(dict[str, Any], parts[0].meta["usdcraft:cable"])
        rest = cast(dict[str, Any], parts[0].meta.get("usdcraft:rodRestDeviation", {}))
        radius = info["radius_m"]
        segment_mass = info["linear_density_kg_m"] * info["segment_length_m"]
        report.append(
            {
                "rod": name,
                "chain_links": any(
                    visual.name and visual.name.endswith("_links")
                    for part in parts
                    for visual in part.visuals
                ),
                "segment_count": len(parts),
                "closed": any("usdcraft:rodClosure" in part.meta for part in parts),
                "radius_m": radius,
                "segment_length_m": info["segment_length_m"],
                "gravity_length_m": info["gravity_length_m"],
                "segment_mass_kg": segment_mass,
                "effective_modulus_pa": info["bending_stiffness_n_m2"] / (math.pi * radius**4 / 4),
                "bulk_density_kg_m3": info["linear_density_kg_m"] / (math.pi * radius**2),
                "light_segments": segment_mass < _LIGHT_SEGMENT_KG,
                # Only the physics resolution can be capped; extra segments for a tight rest
                # bend stop at the cap and are reported by rest_deviation_m instead.
                "resolution_capped": _resolution(
                    info["bending_stiffness_n_m2"],
                    info["linear_density_kg_m"],
                    radius,
                    info["segment_length_m"] * len(parts),
                )[0]
                > MAX_SEGMENTS,
                "rest_deviation_m": rest.get("max_m"),
                "rest_deviation_at": rest.get("at"),
                "tip_omega_dt_with_armature": TARGET_OMEGA_DT,
                "runtime_backend": "physx",
            }
        )
    return report


def rod_warnings(model: Any) -> list[str]:
    """Authoring feedback for rods whose properties look like unit mistakes or unstable."""
    messages = []
    for info in rod_diagnostics(model):
        name = info["rod"]
        modulus, density = info["effective_modulus_pa"], info["bulk_density_kg_m3"]
        if not _MODULUS_RANGE[0] <= modulus <= _MODULUS_RANGE[1]:
            messages.append(
                f"Rod {name!r}: bending_stiffness implies an effective modulus of {modulus:.3g} Pa "
                f"(expected {_MODULUS_RANGE[0]:.0e}-{_MODULUS_RANGE[1]:.0e}); EI is in N*m^2, "
                "EI = E * pi * r^4 / 4 for a solid round section."
            )
        elif modulus < _SOFT_MODULUS_PA and not info["chain_links"]:
            messages.append(
                f"Rod {name!r}: its effective modulus of {modulus / 1e6:.3g} MPa is softer than a "
                "textile cord (1 MPa) and may not simulate stably; an electrical cable (a USB hub "
                "lead, a mains cord, a charging cable) is about 200 MPa (Dynamic rods in "
                "21_dynamic_rods.md)."
            )
        if not _DENSITY_RANGE[0] <= density <= _DENSITY_RANGE[1]:
            messages.append(
                f"Rod {name!r}: linear_density implies a bulk density of {density:.3g} kg/m^3 "
                f"(expected {_DENSITY_RANGE[0]:.0f}-{_DENSITY_RANGE[1]:.0f}); linear_density is "
                "kg per metre of rod."
            )
        if info["resolution_capped"]:
            messages.append(
                f"Rod {name!r} needs more than {MAX_SEGMENTS} segments for its stiffness and "
                "length; it is simulated stiffer than authored, and rods past the cap diverged when "
                "hung by one end (4 of 6, against 1 of 118 under it). Shorten it, split "
                "it at a fitting, or make it a few g/m heavier and stiffer."
            )
        deviation = info["rest_deviation_m"]
        if deviation is not None and deviation > REST_DEVIATION_RADII * info["radius_m"]:
            at = ", ".join(f"{v:.4f}" for v in info["rest_deviation_at"])
            messages.append(
                f"Rod {name!r}: its rest segments pass {deviation * 1000:.1f} mm from the authored "
                f"centerline point ({at}) in the start Part frame; the bend there is tighter than "
                f"segments of {MIN_SEGMENT_RADII:g} radii can follow, or the point lies on the "
                "first segment, which leaves the start fitting straight along start.exit +Z."
            )
    return messages


def rod_armature_ratios(model: Any) -> list[dict[str, Any]]:
    """Per rod, the smallest joint armature over the inertia it drives in the articulation.

    For each rod joint the rigid Parts on either side of it (through the Part tree, without
    crossing a dynamic surface or volume) are summed as point masses at their centres of mass
    about the joint, ``sum m r^2``; the smaller of the two is the inertia the joint's armature
    has to steady. A straight rod approaches ``lambda L^3 / 3`` (L its length beyond the joint) plus its
    end fittings; the sum also follows a U-shaped or coiled rod and a heavy fitting at either end,
    where that formula does not.
    """
    joints = [
        joint
        for joint in model.articulations
        if isinstance(joint.meta.get("usdcraft:rodJoint"), dict)
    ]
    if not joints:
        return []
    parts = {part.name: part for part in model.parts}
    closed = {
        str(part.meta.get("usdcraft:flexibleMember"))
        for part in model.parts
        if "usdcraft:rodClosure" in part.meta
    }
    world = compute_part_world_transforms(model, {})
    centres: dict[str, np.ndarray] = {}
    masses: dict[str, float] = {}
    for name, part in parts.items():
        frame = np.asarray(world[name], dtype=float)
        if part.inertial is not None and part.rigid_in_simulation:
            masses[name] = float(part.inertial.mass)
            centres[name] = (frame @ _matrix(part.inertial.origin))[:3, 3]
        else:
            masses[name], centres[name] = 0.0, frame[:3, 3]
    rigid = {name for name, part in parts.items() if part.rigid_in_simulation}
    neighbours: dict[str, list[str]] = {name: [] for name in parts}
    for joint in model.articulations:
        if joint.parent in rigid and joint.child in rigid:
            neighbours[joint.parent].append(joint.child)
            neighbours[joint.child].append(joint.parent)

    def side_inertia(start: str, blocked: str, point: np.ndarray) -> float:
        seen, pending, total = {start, blocked}, [start], 0.0
        while pending:
            name = pending.pop()
            total += masses[name] * float(np.sum((centres[name] - point) ** 2))
            for other in neighbours[name]:
                if other not in seen:
                    seen.add(other)
                    pending.append(other)
        return total

    worst: dict[str, dict[str, Any]] = {}
    for joint in joints:
        if joint.parent not in rigid or joint.child not in rigid:
            continue
        armature = float(joint.meta["usdcraft:rodJoint"]["armature_kg_m2"])
        point = (np.asarray(world[joint.parent], dtype=float) @ _matrix(joint.origin))[:3, 3]
        inertia = min(
            side_inertia(joint.child, joint.parent, point),
            side_inertia(joint.parent, joint.child, point),
        )
        if inertia <= 0.0:
            continue
        rod = str(joint.meta.get("usdcraft:flexibleMember", joint.name))
        ratio = armature / inertia
        if rod not in worst or ratio < worst[rod]["ratio"]:
            worst[rod] = {
                "rod": rod,
                "joint": joint.name,
                "armature_kg_m2": armature,
                "inertia_kg_m2": inertia,
                "ratio": ratio,
                "closed": rod in closed,
            }
    return list(worst.values())


# Isaac Sim 6.0.1 PhysX: every rod that simulated had a smallest joint armature of at
# least 1.5e-6 of the inertia it drives; a 2.7 m jump rope with a 1 MPa, 0.6 mm core carrying
# 18 g/m of beads had 1.5e-8 and its whole articulation was NaN at the first step. Raising only
# its armature 1000-fold delayed the divergence to step 48. Open rods at 1.5e-6 and 2.3e-6
# rested, one at 1.3e-8 diverged.
MIN_ARMATURE_INERTIA_RATIO = 1e-6
# A rod closed by a loop joint outside the articulation (``usdcraft:rodClosure``: a necklace, or a
# rod ending in a Part already in the tree) needs more. Isaac Sim 6.0.1 PhysX: a
# closed necklace of 70 pearls of 0.3 g on a 0.18 mm cord went non-finite at a ratio of 2.6e-7
# and again at 2.6e-6 (modulus x10, past the open-rod threshold), and lifted 3/3 and rested 1/1
# at 2.6e-5 (100 MPa); a toy bag's closed rim drawstring at 8.9e-6 rested and lifted. 5e-6 lies
# between the failed and the working closed rods.
MIN_CLOSED_ROD_ARMATURE_INERTIA_RATIO = 5e-6


def rod_armature_threshold(info: dict[str, Any]) -> float:
    """The smallest armature-to-inertia ratio a ``rod_armature_ratios`` entry needs."""
    return MIN_CLOSED_ROD_ARMATURE_INERTIA_RATIO if info["closed"] else MIN_ARMATURE_INERTIA_RATIO


def rod_armature_errors(model: Any) -> list[str]:
    """Rods too limp for the mass they swing (``rod_armature_threshold``)."""
    return [
        f"{'Closed rod' if info['closed'] else 'Rod'} {info['rod']!r} is too limp for the mass "
        f"it swings and the simulation diverges: at joint {info['joint']!r} the armature the SDK "
        f"derives from EI is "
        f"{info['armature_kg_m2']:.2g} kg*m^2 against {info['inertia_kg_m2']:.2g} kg*m^2 of rod "
        f"and fittings beyond it, a ratio of {info['ratio']:.2g} (at least "
        f"{rod_armature_threshold(info):g} needed"
        + (
            ", five times an open rod's, because its loop joint is solved outside the articulation"
            if info["closed"]
            else ""
        )
        + "). Raise bending_stiffness with the radius and "
        "modulus of what actually bends (beads strung on a cord bend as a bead string of their "
        "diameter, not as the bare core), and give linear_density the mass of that same "
        "section: do not hang heavy beads or sleeves on a thin soft core."
        for info in rod_armature_ratios(model)
        if info["ratio"] < rod_armature_threshold(info)
    ]


# Load-bearing soft rods (Isaac Sim 6.0.1 PhysX): a 1 MPa cord held by Parts at
# both ends whose heavier end assembly weighs more than one segment's bending spring holds
# (g * M * l >= EI / l) went non-finite within 0.6 s: a 2.1 g snap on 1 mg segments, a 76 g yo-yo
# on a cotton thread, a hook on a reel tail, a 0.46 kg net hung from four cords, a fishing reel on
# its line. Two tiers, stiffness (and so the rest drape) never changed:
# - ratio >= 1: a 300 deg/s joint velocity cap and five times the joint damping and armature kept
#   the snap, net, reel tail and fishing line finite over three perturbed rest/lift repeats. On a
#   10 cm string hanging off a mounted ball it kept the drape (t90 0.23 s against 0.10 s, mean
#   bend 8.4 deg as undamped) and a 36-link chain its hang (mean bend 9.1 against 10.1 deg).
#   Twenty times the damping and armature also held the snap, net and reel tail but slowed that
#   drape to 0.97 s, straightened the chain (mean bend 3.0 deg) and lost the fishing line.
# - ratio >= HEAVY_LOAD_RATIO: the yo-yo (ratio 2750) still ran away in rest under the cap and five
#   times; twenty times the damping and armature (no cap) held it 3/3, and cat-tree toys (27000).
#   The threshold lies between the heaviest load the first tier held (a reel tail, 109) and the
#   yo-yo. In between, both tiers held a bouncer seat (616), a kite (768) and dental floss (1140)
#   3/3; a pearl necklace (1120) failed under both, a little less under twenty times.
# Damping alone, armature alone (even 1000 times) or ten times both did not hold. Damping a cord
# with a free end only slowed its drape (a drawstring off a waist knot stayed nearly straight for
# 5 s), so free-ended rods keep their own joints.
# Loads hung along a rod: two garlands, a 1 MPa cord carrying 15 stuffed pom-poms of
# 2 g on rigid ties (ratio 8.9) and one carrying 20 firm-foam felt balls of 1.06 g (17.8), each
# with a free tail. Uncounted, the pom-pom garland went non-finite in 1 of 2 lifts by a pom-pom
# (once ending in PhysX CUDA error 700) and the felt-ball one in rest and 1 of 2 lift. The cap with
# five times made the felt-ball garland diverge at 0.2 s in rest (the cap alone too); five times
# without the cap stayed finite but never came to rest; twenty times without the cap held both
# garlands in rest and 2/2 lift. A rod carrying Parts along it therefore takes the heavy tier from
# LOAD_BEARING_RATIO.
# Damping for loads from HEAVY_LOAD_RATIO (31 stored assets with a tier-2 rod, rest and
# lift): a baby mobile whose four cords carry its arms and toys (ratio 14300) ran away in rest and
# failed lift under twenty times; five times more damping (armature unchanged) held both, and a
# theatre curtain (1230) passed rest instead of failing. Rerun with this rule, the 13 assets from
# HEAVY_LOAD_RATIO with a sound armature ratio and three controls kept every other result, and
# the two canonical records it changes (tents, both failing before) kept theirs. The same
# increase on rods heavy only for the Parts along them made an eyeglass chain (ratio 2, 51 Parts
# along) non-finite at its first step (three times did too, twice did not), so it applies to the
# load ratio alone. Twice instead held the mobile only in lift and turned the curtain's lift
# non-finite.
LOAD_BEARING_RATIO = 1.0
LOAD_BEARING_FACTOR = 5.0
LOAD_BEARING_MAX_JOINT_VELOCITY_DEG_S = 300.0
HEAVY_LOAD_RATIO = 1000.0
HEAVY_LOAD_FACTOR = 20.0
HEAVY_LOAD_DAMPING_FACTOR = 100.0


def _deformable_mass(part: Part) -> float:
    """The mass the exporter gives a dynamic surface or volume Part [kg]."""
    if part.volume_deformable is not None:
        return float(part.volume_deformable.mass)
    if part.surface_deformable is None:
        return 0.0
    # The surface's triangle mesh times its area density, as the USD exporter authors it.
    area = 0.0
    for visual in part.visuals:
        if isinstance(visual.geometry, Mesh):
            path = resolve_mesh_path(require_mesh_filename(visual.geometry), assets=part.assets)
            mesh = cast(Any, _load_trimesh_mesh_cached(path)).copy()
            if visual.geometry.scale:
                mesh.apply_scale(visual.geometry.scale)
            area += float(mesh.area)
    return area * float(part.surface_deformable.area_density)


def rod_load_ratios(model: Any) -> list[dict[str, Any]]:
    """Per rod, the weight of its heaviest load assembly against one segment's bending spring.

    A load assembly is everything hung on the rod at one place: a rod end Part, or a Part fixed
    to one of its segments (a bead, tie or felt ball threaded on a garland), with every Part,
    rigid or dynamic surface or volume, reached from it through joints without entering any rod:
    neither a rod joint nor a segment of this or another rod is crossed, so a reel at the end of a
    fishing line does not count the rod blank and handle beyond it. ``ratio = g * M * l / (EI /
    l)`` with ``l`` the segment length. A rod held in two or more places (by Parts at both ends,
    closed into a loop, or carrying Parts along it) bears that assembly when lifted by another:
    from ``LOAD_BEARING_RATIO`` it gets ``LOAD_BEARING_FACTOR`` and the joint velocity cap, from
    ``HEAVY_LOAD_RATIO`` ``HEAVY_LOAD_FACTOR`` on its armature, ``HEAVY_LOAD_DAMPING_FACTOR`` on
    its damping and no cap. A rod carrying Parts along it gets ``HEAVY_LOAD_FACTOR`` on both and no
    cap from ``LOAD_BEARING_RATIO``.
    """
    joints = [j for j in model.articulations if isinstance(j.meta.get("usdcraft:rodJoint"), dict)]
    if not joints:
        return []
    parts = {part.name: part for part in model.parts}
    rigid = {name for name, part in parts.items() if part.rigid_in_simulation}
    all_segments = {name for name, part in parts.items() if part.meta.get("usdcraft:rod")}
    neighbours: dict[str, list[str]] = {name: [] for name in parts}
    for joint in model.articulations:
        if "usdcraft:rodJoint" in joint.meta:
            continue
        if joint.parent in parts and joint.child in parts:
            neighbours[joint.parent].append(joint.child)
            neighbours[joint.child].append(joint.parent)

    def assembly_mass(start: str, blocked: set[str]) -> float:
        seen, pending, total = {start} | blocked, [start], 0.0
        while pending:
            part = parts[pending.pop()]
            if not part.rigid_in_simulation:
                total += _deformable_mass(part)
            elif part.inertial is not None:
                total += float(part.inertial.mass)
            for other in neighbours[part.name]:
                if other not in seen:
                    seen.add(other)
                    pending.append(other)
        return total

    rods: dict[str, list[Articulation]] = {}
    for joint in joints:
        rods.setdefault(str(joint.meta.get("usdcraft:flexibleMember", joint.name)), []).append(
            joint
        )
    report = []
    for rod, rod_joints in rods.items():
        segments = {
            name
            for name, part in parts.items()
            if part.meta.get("usdcraft:rod") and part.meta.get("usdcraft:flexibleMember") == rod
        }
        if not segments:
            continue
        info = cast(dict[str, Any], parts[next(iter(segments))].meta["usdcraft:cable"])
        # Each rod end held by a Part: the start and end joints, or the loop-closing joint.
        held = [
            name
            for joint in rod_joints
            for name in (joint.parent, joint.child)
            if name not in segments and name in rigid
        ]
        held += [
            str(parts[name].meta["usdcraft:rodClosure"]["part"])
            for name in segments
            if "usdcraft:rodClosure" in parts[name].meta
        ]
        # Each Part hung along the rod: fixed to a segment by a joint other than a rod joint.
        along = [
            other for name in segments for other in neighbours[name] if other not in all_segments
        ]
        held += along
        masses = {end: assembly_mass(end, all_segments) for end in set(held) if end in parts}
        load = max(masses.values(), default=0.0)
        pitch = float(info["segment_length_m"])
        ratio = GRAVITY * load * pitch * pitch / float(info["bending_stiffness_n_m2"])
        # A rod with a free end and nothing hung along it carries only its own weight (a
        # drawstring, a string off a ball); damping it would only slow its drape.
        bearing = len(held) >= 2 and ratio >= LOAD_BEARING_RATIO
        heavy = bearing and (ratio >= HEAVY_LOAD_RATIO or bool(along))
        factor = HEAVY_LOAD_FACTOR if heavy else LOAD_BEARING_FACTOR if bearing else 1.0
        report.append(
            {
                "rod": rod,
                "assembly_kg": masses,
                "ratio": ratio,
                "held_places": len(held),
                "carried_along": len(along),
                "tier": 2 if heavy else 1 if bearing else 0,
                "factor": factor,
                "damping_factor": (
                    HEAVY_LOAD_DAMPING_FACTOR if bearing and ratio >= HEAVY_LOAD_RATIO else factor
                ),
                "max_joint_velocity_deg_s": (
                    LOAD_BEARING_MAX_JOINT_VELOCITY_DEG_S if bearing and not heavy else None
                ),
            }
        )
    return report


def apply_rod_load_damping(model: Any) -> None:
    """Damp the joints of load-bearing rods by their ``rod_load_ratios`` tier.

    Tier 1 scales joint damping and armature by ``LOAD_BEARING_FACTOR`` and caps the rod joints'
    PhysX velocity at ``LOAD_BEARING_MAX_JOINT_VELOCITY_DEG_S``; tier 2 scales armature by
    ``HEAVY_LOAD_FACTOR`` and damping by the entry's ``damping_factor``. Stiffness, and so the
    rest drape, is unchanged. ``model`` must be the exporter's own copy.
    """
    factors = {info["rod"]: info for info in rod_load_ratios(model)}

    def scaled(spring: dict[str, Any], info: dict[str, Any]) -> dict[str, Any]:
        factor, damping = info["factor"], info["damping_factor"]
        out = {
            **spring,
            "bend_damping_n_m_s_rad": spring["bend_damping_n_m_s_rad"] * damping,
            "twist_damping_n_m_s_rad": spring["twist_damping_n_m_s_rad"] * damping,
            "armature_kg_m2": spring["armature_kg_m2"] * factor,
            "load_factor": factor,
            "load_damping_factor": damping,
        }
        if info["max_joint_velocity_deg_s"] is not None:
            out["max_joint_velocity_deg_s"] = info["max_joint_velocity_deg_s"]
        return out

    for joint in model.articulations:
        spring = joint.meta.get("usdcraft:rodJoint")
        info = factors.get(str(joint.meta.get("usdcraft:flexibleMember")))
        if (
            isinstance(spring, dict)
            and info
            and info["factor"] != 1.0
            and "load_factor" not in spring
        ):
            joint.meta = {**joint.meta, "usdcraft:rodJoint": scaled(spring, info)}
    for part in model.parts:
        info = factors.get(str(part.meta.get("usdcraft:flexibleMember")))
        if not part.meta.get("usdcraft:rod") or not info or info["factor"] == 1.0:
            continue
        meta = dict(part.meta)
        meta["usdcraft:cable"] = {
            **meta["usdcraft:cable"],
            "load_bearing": {
                "ratio": info["ratio"],
                "tier": info["tier"],
                "factor": info["factor"],
                "damping_factor": info["damping_factor"],
            },
        }
        closure = meta.get("usdcraft:rodClosure")
        if isinstance(closure, dict) and "load_factor" not in closure["spring"]:
            meta["usdcraft:rodClosure"] = {
                **closure,
                "spring": scaled(closure["spring"], info),
            }
        part.meta = meta


def rod_self_contact(part: Any) -> bool:
    """Whether ``part`` is a segment of a rod with ``RodProperties.self_contact``."""
    info = part.meta.get("usdcraft:cable")
    return isinstance(info, dict) and bool(info.get("self_contact"))
