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

"""Whether points lie inside an asset's solid material: a rigid body's collider (as PhysX builds
it from the authored approximation) or a volume deformable's tetrahedra or closed surface.

The hanging bar is placed through an opening found from sampled surface points; inside a solid
those samples leave an empty band too, so a bar could be set through a monolithic backpack's body.
These tests keep the bar out of material at set-up and check it in every sample of the run.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from numba import njit, prange

from . import inventory as inventory_module

# Approximations PhysX builds as one convex hull of the collider's points.
_HULL_APPROXIMATIONS = {"convexHull", "boundingCube", "boundingSphere"}
# A point counts as inside a closed surface when its winding number exceeds this.
_WINDING_INSIDE = 0.5
# Bar-axis samples per metre of bar.
BAR_SAMPLES_PER_M = 400


@dataclass
class Solid:
    """One collider's solid in its body's frame (meters): a convex hull's half-spaces
    (``hull``, rows a·x + b <= 0 inside) and its faces (``hull_triangles``), or a closed triangle
    soup (``triangles``)."""

    hull: np.ndarray | None = None
    triangles: np.ndarray | None = None
    hull_triangles: np.ndarray | None = None


def winding_number(points: np.ndarray, triangles: np.ndarray) -> np.ndarray:
    """Generalized winding number of each point with respect to a triangle soup (N, 3, 3):
    about 1 inside a closed surface, 0 outside, robust to small holes. A compiled kernel: a
    woven basket's 124k-triangle collider took numpy 28 minutes a run."""
    if len(points) == 0:
        return np.zeros(0)
    return _winding_kernel(
        np.ascontiguousarray(points, dtype=np.float64),
        np.ascontiguousarray(triangles, dtype=np.float64),
    )


@njit(cache=True, parallel=True)
def _winding_kernel(points: np.ndarray, triangles: np.ndarray) -> np.ndarray:  # pragma: no cover
    out = np.zeros(len(points))
    for n in prange(len(points)):  # type: ignore[attr-defined]
        px, py, pz = points[n, 0], points[n, 1], points[n, 2]
        total = 0.0
        for t in range(len(triangles)):
            ax, ay, az = triangles[t, 0, 0] - px, triangles[t, 0, 1] - py, triangles[t, 0, 2] - pz
            bx, by, bz = triangles[t, 1, 0] - px, triangles[t, 1, 1] - py, triangles[t, 1, 2] - pz
            cx, cy, cz = triangles[t, 2, 0] - px, triangles[t, 2, 1] - py, triangles[t, 2, 2] - pz
            la = np.sqrt(ax * ax + ay * ay + az * az)
            lb = np.sqrt(bx * bx + by * by + bz * bz)
            lc = np.sqrt(cx * cx + cy * cy + cz * cz)
            det = ax * (by * cz - bz * cy) + ay * (bz * cx - bx * cz) + az * (bx * cy - by * cx)
            den = (
                la * lb * lc
                + (ax * bx + ay * by + az * bz) * lc
                + (bx * cx + by * cy + bz * cz) * la
                + (cx * ax + cy * ay + cz * az) * lb
            )
            total += np.arctan2(det, den)
        out[n] = abs(total / (2 * np.pi))
    return out


def inside_solid(points: np.ndarray, solid: Solid, depth: float = 0.0) -> np.ndarray:
    """Whether each point lies inside the solid; in a convex hull, at least ``depth`` deep."""
    if solid.hull is not None:
        return np.all(points @ solid.hull[:, :3].T + solid.hull[:, 3] <= -depth, axis=1)
    assert solid.triangles is not None
    flat = solid.triangles.reshape(-1, 3)
    out = np.zeros(len(points), dtype=bool)
    near = np.all((points >= flat.min(0)) & (points <= flat.max(0)), axis=1)
    if near.any():
        out[near] = winding_number(points[near], solid.triangles) > _WINDING_INSIDE
    if depth > 0 and out.any():
        found = np.flatnonzero(out)
        out[found] = surface_distance(points[found], solid.triangles) >= depth
    return out


def surface_distance(points: np.ndarray, triangles: np.ndarray) -> np.ndarray:
    """Each point's distance to the nearest triangle of a soup (N, 3, 3) (Ericson's closest point
    on a triangle)."""
    a, b, c = triangles[:, 0], triangles[:, 1], triangles[:, 2]
    ab, ac = b - a, c - a
    out = np.empty(len(points))
    for start in range(0, len(points), 64):
        p = points[start : start + 64, None, :]
        ap, bp, cp = p - a, p - b, p - c
        d1, d2 = (ap * ab).sum(-1), (ap * ac).sum(-1)
        d3, d4 = (bp * ab).sum(-1), (bp * ac).sum(-1)
        d5, d6 = (cp * ab).sum(-1), (cp * ac).sum(-1)
        va = d3 * d6 - d5 * d4
        vb = d5 * d2 - d1 * d6
        vc = d1 * d4 - d3 * d2
        with np.errstate(divide="ignore", invalid="ignore"):
            denom = va + vb + vc
            v = np.where(denom != 0, vb / denom, 0.0)
            w = np.where(denom != 0, vc / denom, 0.0)
            closest = a + v[..., None] * ab + w[..., None] * ac  # inside the face
            # Edges and corners.
            t_ab = np.clip(d1 / np.where(d1 - d3 != 0, d1 - d3, 1.0), 0, 1)
            t_ac = np.clip(d2 / np.where(d2 - d6 != 0, d2 - d6, 1.0), 0, 1)
            t_bc = np.clip(
                (d4 - d3) / np.where((d4 - d3) + (d5 - d6) != 0, (d4 - d3) + (d5 - d6), 1.0), 0, 1
            )
        on_ab = a + t_ab[..., None] * ab
        on_ac = a + t_ac[..., None] * ac
        on_bc = b + t_bc[..., None] * (c - b)
        face = (va >= 0) & (vb >= 0) & (vc >= 0)
        candidates = np.stack(
            [np.where(face[..., None], closest, on_ab), on_ab, on_ac, on_bc], axis=0
        )
        dist = np.linalg.norm(candidates - p[None], axis=-1).min(0)
        out[start : start + 64] = dist.min(1)
    return out


def inside_tetrahedra(points: np.ndarray, nodes: np.ndarray, tets: np.ndarray) -> np.ndarray:
    """Whether each point lies in any tetrahedron of a volume mesh."""
    corners = nodes[tets]  # (M, 4, 3)
    lo, hi = corners.min(1), corners.max(1)
    edges = np.transpose(corners[:, 1:] - corners[:, :1], (0, 2, 1))
    keep = np.abs(np.linalg.det(edges)) > 1e-18
    inverse = np.zeros_like(edges)
    inverse[keep] = np.linalg.inv(edges[keep])
    out = np.zeros(len(points), dtype=bool)
    for i, p in enumerate(points):
        near = keep & np.all((lo <= p) & (p <= hi), axis=1)
        if not near.any():
            continue
        local = np.einsum("mij,mj->mi", inverse[near], p - corners[near, 0])
        out[i] = bool(np.any((local >= 0).all(1) & (local.sum(1) <= 1)))
    return out


def _triangles(prim: Any) -> np.ndarray:
    from pxr import UsdGeom

    mesh = UsdGeom.Mesh(prim)
    points = np.asarray(mesh.GetPointsAttr().Get() or [], dtype=float)
    counts = mesh.GetFaceVertexCountsAttr().Get() or []
    indices = np.asarray(mesh.GetFaceVertexIndicesAttr().Get() or [], dtype=int)
    tris, at = [], 0
    for n in counts:
        face = indices[at : at + n]
        tris += [(face[0], face[k], face[k + 1]) for k in range(1, n - 1)]
        at += n
    return points[np.asarray(tris, dtype=int)] if tris else np.zeros((0, 3, 3))


def _hull(points: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    """A convex hull's half-space equations and its triangles, or None when degenerate."""
    from scipy.spatial import ConvexHull, QhullError

    try:
        hull = ConvexHull(points)
    except (QhullError, ValueError):
        return None
    return np.asarray(hull.equations), np.asarray(hull.points[hull.simplices])


def body_solids(stage: Any, inv: inventory_module.Inventory) -> dict[str, list[Solid]]:
    """Each rigid body's collider solids in its own frame (meters), as body_points samples them."""
    from pxr import Usd, UsdGeom

    cache = UsdGeom.XformCache(Usd.TimeCode.Default())
    bodies = set(inv.rigid_bodies)
    out: dict[str, list[Solid]] = {}
    for prim in stage.Traverse():
        if "PhysicsCollisionAPI" not in inventory_module.applied_schemas(prim):
            continue
        body = inventory_module._body_of(prim, bodies)
        if body is None:
            continue
        to_body = np.asarray(
            cache.GetLocalToWorldTransform(prim)
            * inventory_module.body_frame(cache, stage.GetPrimAtPath(body)).GetInverse(),
            dtype=float,
        )
        scale = inv.meters_per_unit

        def frame(p: np.ndarray, m: np.ndarray = to_body) -> np.ndarray:
            return (p @ m[:3, :3] + m[3, :3]) * scale

        attr = prim.GetAttribute("physics:approximation")
        approximation = str(attr.Get()) if attr and attr.HasAuthoredValue() else "none"
        solid = Solid()
        if prim.IsA(UsdGeom.Mesh) and approximation not in _HULL_APPROXIMATIONS:
            triangles = _triangles(prim)
            if len(triangles):
                solid.triangles = frame(triangles.reshape(-1, 3)).reshape(-1, 3, 3)
        else:
            hull = _hull(frame(inventory_module._prim_points(prim)))
            if hull is not None:
                solid.hull, solid.hull_triangles = hull
        if solid.hull is not None or solid.triangles is not None:
            out.setdefault(body, []).append(solid)
    return out


def deformable_solids(stage: Any, inv: inventory_module.Inventory) -> dict[str, Solid]:
    """Each volume deformable's rest surface as a closed triangle soup, world frame (meters)."""
    from pxr import Usd, UsdGeom

    cache = UsdGeom.XformCache(Usd.TimeCode.Default())
    out = {}
    for d in inv.deformables:
        prim = stage.GetPrimAtPath(d.rest_points_source)
        if d.kind != "volume" or not prim or not prim.IsA(UsdGeom.Mesh):
            continue
        m = np.asarray(cache.GetLocalToWorldTransform(prim), dtype=float)
        triangles = _triangles(prim)
        if len(triangles):
            world = (triangles.reshape(-1, 3) @ m[:3, :3] + m[3, :3]) * inv.meters_per_unit
            out[d.path] = Solid(triangles=world.reshape(-1, 3, 3))
    return out


def bar_axis(bar: dict[str, Any]) -> np.ndarray:
    """Sample points along a bar prop's axis (world, meters)."""
    axis = {"X": 0, "Y": 1, "Z": 2}[str(bar.get("axis", "Y"))]
    length = float(bar.get("length_m") or bar["height_m"])
    n = max(2, int(BAR_SAMPLES_PER_M * length))
    points = np.tile(np.asarray(bar["center_m"], dtype=float), (n, 1))
    points[:, axis] += np.linspace(-length / 2, length / 2, n)
    return points


def rest_bar_inside(
    stage: Any, inv: inventory_module.Inventory, bar: dict[str, Any], pose: dict[str, Any]
) -> list[str]:
    """Parts whose solid the bar runs through with the asset at rest in ``pose`` (the asset's
    translation and orientation, as hung_pose returns them)."""
    from pxr import Usd, UsdGeom
    from scipy.spatial.transform import Rotation

    turn = (
        Rotation.from_quat(pose["orientation_xyzw"])
        if pose.get("orientation_xyzw") is not None
        else Rotation.identity()
    )
    # The bar in the asset's own (unplaced) frame.
    points = turn.inv().apply(bar_axis(bar) - np.asarray(pose["translation_m"], dtype=float))
    cache = UsdGeom.XformCache(Usd.TimeCode.Default())
    hit = []
    for body, solids in body_solids(stage, inv).items():
        m = np.asarray(inventory_module.body_frame(cache, stage.GetPrimAtPath(body)), dtype=float)
        local = (points - m[3, :3] * inv.meters_per_unit) @ m[:3, :3].T
        if any(inside_solid(local, s).any() for s in solids):
            hit.append(body)
    for path, solid in deformable_solids(stage, inv).items():
        if inside_solid(points, solid).any():
            hit.append(path)
    return hit


def bar_inside_share(
    traj: Any, bar: dict[str, Any], solids: dict[str, list[Solid]], every: int = 1
) -> float:
    """Share of trajectory samples (every ``every``-th) in which the bar's axis runs inside a
    rigid body's collider (``solids``, body frames) or a volume deformable's tetrahedra."""
    points = bar_axis(bar)
    index = {name: i for i, name in enumerate(traj.body_names)}
    frames = range(0, len(traj.time_s), every)
    inside = 0
    for k in frames:
        hit = False
        for body, body_solids_ in solids.items():
            i = index.get(body)
            if i is None:
                continue
            rotation = _rotation(traj.body_quat_xyzw[k, i])
            local = (points - traj.body_pos[k, i]) @ rotation
            if any(inside_solid(local, s).any() for s in body_solids_):
                hit = True
                break
        if not hit:
            for track in traj.deformables:
                if track.tetrahedra is not None and len(track.tetrahedra):
                    nodes = track.points[k]
                    near = points[np.all((points >= nodes.min(0)) & (points <= nodes.max(0)), 1)]
                    if len(near) and inside_tetrahedra(near, nodes, track.tetrahedra).any():
                        hit = True
                        break
        inside += hit
    return inside / max(1, len(frames))


def bar_gap(
    traj: Any, bar: dict[str, Any], solids: dict[str, list[Solid]], sample: int = -1
) -> float | None:
    """The gap between the bar's surface and the nearest rigid collider (``solids``, body
    frames) in one trajectory sample, from the colliders' faces: sampled collider points miss
    the middle of a long flat face, such as the top edge of a cutting board's hanging slot.
    Minus the bar radius when the bar's axis runs inside a collider; None without rigid
    colliders."""
    points = bar_axis(bar)
    index = {name: i for i, name in enumerate(traj.body_names)}
    nearest = None
    for body, body_solids_ in solids.items():
        i = index.get(body)
        if i is None:
            continue
        rotation = _rotation(traj.body_quat_xyzw[sample, i])
        local = (points - traj.body_pos[sample, i]) @ rotation
        for solid in body_solids_:
            faces = solid.triangles if solid.triangles is not None else solid.hull_triangles
            if faces is None or not len(faces):
                continue
            distance = surface_distance(local, faces)
            distance[inside_solid(local, solid)] = 0.0
            value = float(distance.min())
            nearest = value if nearest is None else min(nearest, value)
    return None if nearest is None else nearest - float(bar["radius_m"])


def _rotation(quat_xyzw: np.ndarray) -> np.ndarray:
    from scipy.spatial.transform import Rotation

    return np.asarray(Rotation.from_quat(quat_xyzw).as_matrix())


# Penetration (not passing through anything is the first requirement, beside
# not diverging). A deformable node counts as inside a rigid collider at least this deep, so
# contact within the rest offset does not.
PENETRATION_DEPTH_M = 0.001
# Sampled frames per run for the penetration observations (evenly spread, the last included).
PENETRATION_FRAMES = 40
SELF_INTERSECTION_FRAMES = 20


def _frames(count: int, limit: int = PENETRATION_FRAMES) -> np.ndarray:
    return np.unique(np.linspace(0, count - 1, min(count, limit)).round().astype(int))


# A share counts as held when it lasts this long (the table's
# penetration_sustain_s): a cloth striking a part or itself dips in for a sample or two.
PENETRATION_SUSTAIN_S = 0.1
# Frames whose share is below this are not followed (it is the flag share, run.py).
SUSTAIN_FOLLOW_SHARE = 0.001


def _held(times: np.ndarray, frames: np.ndarray, share_at: Any) -> tuple[float, float]:
    """(peak, held): the largest share over ``frames`` (``share_at(k)``, None at the first
    frame), and the largest share held for PENETRATION_SUSTAIN_S, read on the samples after
    each frame whose share reaches SUSTAIN_FOLLOW_SHARE."""
    shares = {int(k): share_at(int(k)) for k in frames}
    shares = {k: v for k, v in shares.items() if v is not None}
    if not shares:
        return 0.0, 0.0
    peak, held = max(shares.values()), 0.0
    for k, share in shares.items():
        if share < SUSTAIN_FOLLOW_SHARE or share <= held:
            continue
        level, j = share, k
        while j + 1 < len(times) and times[j + 1] - times[k] <= PENETRATION_SUSTAIN_S + 1e-9:
            j += 1
            nxt = shares.get(j)
            level = min(level, nxt if nxt is not None else share_at(j))
            if level <= held:
                break
        held = max(held, level)
    return float(peak), float(held)


def rigid_penetration(
    traj: Any, solids: dict[str, list[Solid]], partners: dict[str, set[str]] | None = None
) -> dict[str, Any]:
    """Deformable nodes pushed into a rigid collider: per sampled frame, the share of a
    deformable's nodes inside a rigid body's collider (``solids``, body frames) that were not
    inside one at the first sample (a node sewn into the part it is attached to starts there);
    the largest share over frames and deformables, its deformable, and the share at the end."""
    index = {name: i for i, name in enumerate(traj.body_names)}
    bodies = [(index[b], ss) for b, ss in solids.items() if b in index]
    if not bodies or not traj.deformables:
        return {}
    frames = _frames(len(traj.time_s))
    worst, worst_name, final, peak = 0.0, None, 0.0, 0.0
    for track in traj.deformables:
        nodes_all = track.points
        # The rigid partner a FIXED attachment pins this deformable to: their contact is filtered
        # by design and the pinned region lies in it (a pillow's foam around its cups, spinach
        # leaves in their grip).
        skip = (partners or {}).get(track.name, set())

        def inside_at(k: int, depth: float = PENETRATION_DEPTH_M) -> np.ndarray:
            nodes = nodes_all[k]
            inside = np.zeros(len(nodes), dtype=bool)
            for i, body_solids_ in bodies:
                if traj.body_names[i] in skip:
                    continue
                local = (nodes - traj.body_pos[k, i]) @ _rotation(traj.body_quat_xyzw[k, i])
                for solid in body_solids_:
                    inside |= inside_solid(local, solid, depth)
            return inside

        # A node inside a collider at the first sample at any depth is sewn into it: one at
        # 0.995 mm, just short of PENETRATION_DEPTH_M, crossed it as it jittered and was counted
        # as pushed in (a pet cot's sewn hem in its frame tubes).
        start = inside_at(int(frames[0]), 0.0)

        def share_at(k: int) -> float | None:
            if k == int(frames[0]):
                return None
            return float((inside_at(k) & ~start).sum() / max(1, len(start)))

        track_peak, held = _held(traj.time_s, frames, share_at)
        peak = max(peak, track_peak)
        if held > worst:
            worst, worst_name = held, track.name
        final = max(final, share_at(int(frames[-1])) or 0.0)
    return {
        # Held for PENETRATION_SUSTAIN_S; the peak is the largest sampled.
        "rigid_penetration_share_max": worst,
        "rigid_penetration_share_peak": peak,
        "rigid_penetration_worst": worst_name,
        "rigid_penetration_share_final": final,
    }


def _segments_hit_triangles(
    p: np.ndarray, q: np.ndarray, a: np.ndarray, b: np.ndarray, c: np.ndarray
) -> np.ndarray:
    """Whether segment p-q crosses triangle a-b-c (Moller-Trumbore), row by row."""
    d = q - p
    e1, e2 = b - a, c - a
    h = np.cross(d, e2)
    det = np.einsum("ij,ij->i", e1, h)
    ok = np.abs(det) > 1e-14
    inv = np.where(ok, 1.0 / np.where(ok, det, 1.0), 0.0)
    s = p - a
    u = inv * np.einsum("ij,ij->i", s, h)
    qv = np.cross(s, e1)
    v = inv * np.einsum("ij,ij->i", d, qv)
    t = inv * np.einsum("ij,ij->i", e2, qv)
    return ok & (u >= 0) & (v >= 0) & (u + v <= 1) & (t >= 0) & (t <= 1)


def crossed_triangles(points: np.ndarray, triangles: np.ndarray) -> np.ndarray:
    """Whether each triangle of a surface (``triangles`` indexing ``points``) is crossed by an
    edge of another triangle sharing no vertex with it (the cloth passed through itself);
    candidate pairs are triangles whose bounding spheres about their centres can meet."""
    from scipy.spatial import cKDTree

    corners = points[triangles]
    centres = corners.mean(1)
    radius = 2.0 * float(np.linalg.norm(corners - centres[:, None], axis=-1).max())
    pairs = cKDTree(centres).query_pairs(radius, output_type="ndarray")
    hit = np.zeros(len(triangles), dtype=bool)
    if not len(pairs):
        return hit
    shared = (triangles[pairs[:, 0], :, None] == triangles[pairs[:, 1], None, :]).any((1, 2))
    pairs = pairs[~shared]
    for first, second in ((0, 1), (1, 0)):
        edge_tri, face_tri = pairs[:, first], pairs[:, second]
        a, b, c = (corners[face_tri, j] for j in range(3))
        crossed = np.zeros(len(pairs), dtype=bool)
        for i, j in ((0, 1), (1, 2), (2, 0)):
            crossed |= _segments_hit_triangles(corners[edge_tri, i], corners[edge_tri, j], a, b, c)
        hit[edge_tri[crossed]] = True
        hit[face_tri[crossed]] = True
    return hit


def self_intersection(traj: Any) -> dict[str, Any]:
    """Cloth passing through cloth: per sampled frame, the share of the dynamic surfaces'
    triangles (all surfaces together, so one cloth through another counts) crossed by an edge
    of a triangle sharing no vertex with them, leaving out those crossed at the first sample (a
    seam authored overlapping); the largest share over frames and the share at the end."""
    tracks = [t for t in traj.deformables if t.triangles is not None and len(t.triangles)]
    tracks = [t for t in tracks if t.tetrahedra is None or not len(t.tetrahedra)]
    if not tracks:
        return {}
    offsets = np.cumsum([0] + [t.points.shape[1] for t in tracks])
    triangles = np.concatenate(
        [np.asarray(t.triangles, dtype=int) + o for t, o in zip(tracks, offsets, strict=False)]
    )
    frames = _frames(len(traj.time_s), SELF_INTERSECTION_FRAMES)

    def crossed_at(k: int) -> np.ndarray:
        return crossed_triangles(np.concatenate([t.points[k] for t in tracks]), triangles)

    start = crossed_at(int(frames[0]))

    def share_at(k: int) -> float | None:
        if k == int(frames[0]):
            return None
        return float((crossed_at(k) & ~start).sum() / len(triangles))

    peak, held = _held(traj.time_s, frames, share_at)
    return {
        # Held for PENETRATION_SUSTAIN_S; the peak is the largest sampled.
        "self_intersection_share_max": held,
        "self_intersection_share_peak": peak,
        "self_intersection_share_final": share_at(int(frames[-1])) or 0.0,
    }
