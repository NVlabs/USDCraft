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

"""Backend-independent observations computed from a saved trajectory.

These are observations, not verdicts: no function here decides pass or fail. Definitions that
need a constant (the rest speed) record it next to the value.
"""

from __future__ import annotations

import fnmatch
import math
from typing import Any

import numpy as np

from .protocol import GRAVITY, RESPONSE, REST_SPEED_M_S, RUNAWAY_SPEED_M_S, Probe
from .trajectory import Trajectory
from .workcell import TABLE_PLATE_THICKNESS_M, TABLE_SIZE_M


def rotate(quat_xyzw: np.ndarray, vectors: np.ndarray) -> np.ndarray:
    """Rotate ``vectors`` (..., 3) by unit quaternions (..., 4) in x, y, z, w order."""
    q = quat_xyzw / np.linalg.norm(quat_xyzw, axis=-1, keepdims=True)
    u, w = q[..., :3], q[..., 3:]
    t = 2 * np.cross(u, vectors)
    return vectors + w * t + np.cross(u, t)


# Elements (samples x points) handled at once when sweeping (T, P) arrays in time slabs: rotate()
# makes several float64 temporaries of a slab's size, so this bounds them near 100 MB each.
SLAB_ELEMENTS = 4_000_000


def _slabs(t: int, p: int) -> list[slice]:
    """Time slices covering ``t`` samples with about SLAB_ELEMENTS sample-points each."""
    step = max(1, SLAB_ELEMENTS // max(p, 1))
    return [slice(a, min(a + step, t)) for a in range(0, t, step)]


class _BodyPoints:
    """World collider samples of the rigid bodies, (T, P, 3), built only for the samples a slice
    asks for. A 92-body asset has 183,704 samples, and over a 30 s sweep (1801 samples) the whole
    array, and each temporary rotate() makes of it, took 8 GB; several at once took the host down.
    Observations reduce it per sample in time slabs (_per_sample) instead. ``keep`` selects
    samples (a boolean mask over P)."""

    def __init__(self, traj: Trajectory, keep: np.ndarray | None = None) -> None:
        self.traj = traj
        self.index = traj.body_point_index if keep is None else traj.body_point_index[keep]
        self.local = traj.body_point_local if keep is None else traj.body_point_local[keep]
        self.shape = (len(traj.time_s), len(self.local), 3)

    def __len__(self) -> int:
        return self.shape[0]

    def __getitem__(self, rows: slice) -> np.ndarray:
        if not len(self.local):
            return np.zeros((len(range(*rows.indices(self.shape[0]))), 0, 3))
        pos, quat = self.traj.body_pos[rows][:, self.index], self.traj.body_quat_xyzw[rows]
        return pos + rotate(quat[:, self.index], self.local[None])


def body_points_world(traj: Trajectory, keep: np.ndarray | None = None) -> np.ndarray:
    """World collider samples per time sample, (T, P, 3), or of those ``keep`` selects."""
    points = _BodyPoints(traj, keep)
    out = np.empty(points.shape)
    for s in _slabs(*points.shape[:2]):
        out[s] = points[s]
    return out


def _per_sample(points: np.ndarray | _BodyPoints, reduce: Any) -> np.ndarray:
    """``reduce`` (a function of a (t, N, 3) slab returning (t,)) applied in time slabs."""
    if not len(points):
        return np.zeros(0)
    return np.concatenate([reduce(points[s]) for s in _slabs(*points.shape[:2])])


def _anchor(traj: Trajectory, joint: int, side: int) -> np.ndarray:
    body = traj.joint_body_index[joint, side]
    local = traj.joint_local_pos[joint, side]
    if body < 0:
        return np.broadcast_to(local, (len(traj.time_s), 3))
    return traj.body_pos[:, body] + rotate(traj.body_quat_xyzw[:, body], local[None])


def joint_separation_m(traj: Trajectory) -> np.ndarray:
    """Distance between each joint's two anchors over time, (T, J). Zero for a closed joint;
    a prismatic joint's slide shows up here as its travel."""
    if not traj.joint_names:
        return np.zeros((len(traj.time_s), 0))
    return np.stack(
        [
            np.linalg.norm(_anchor(traj, j, 0) - _anchor(traj, j, 1), axis=-1)
            for j in range(len(traj.joint_names))
        ],
        axis=1,
    )


def part_displacement_m(traj: Trajectory) -> tuple[np.ndarray, int]:
    """How far each body moves in the frame of the heaviest body, (T, B), and that body's
    index. Joint motion (a door opening) and pass-through (a loose rack falling through a
    floor) both show up here; a body that only moves with the asset stays at zero."""
    if len(traj.body_names) < 2:
        return np.zeros((len(traj.time_s), len(traj.body_names))), 0
    ref = int(np.argmax(traj.body_mass_kg))
    inverse = traj.body_quat_xyzw[:, ref] * [-1, -1, -1, 1]
    local = rotate(inverse[:, None], traj.body_pos - traj.body_pos[:, ref : ref + 1])
    return np.linalg.norm(local - local[0], axis=-1), ref


def _deformable_masses(traj: Trajectory) -> list[float]:
    return [d.mass_kg for d in traj.deformables]


def body_centres(traj: Trajectory) -> np.ndarray:
    """Each rigid body's centre over time, (T, B, 3): its frame origin moved to the middle of its
    collider samples, turned with the body. A body whose frame sits far from its shape (a curtain's
    hem weight framed at the rail 2 m above) otherwise swings its origin round a 2 m
    circle as the thin rod spins about its own axis, and reads as a drifting asset at rest. A body
    without samples keeps its frame origin."""
    from scipy.spatial.transform import Rotation

    centres = np.array(traj.body_pos, dtype=float, copy=True)
    if not len(traj.body_point_local):
        return centres
    for b in range(len(traj.body_names)):
        mine = traj.body_point_index == b
        if not mine.any():
            continue
        offset = traj.body_point_local[mine].mean(0)
        quat = np.asarray(traj.body_quat_xyzw[:, b], dtype=float)
        # A diverged run's non-finite or zero quaternions keep the frame origin.
        good = np.isfinite(quat).all(1) & (np.linalg.norm(quat, axis=1) > 1e-9)
        if good.any():
            centres[good, b] += Rotation.from_quat(quat[good]).apply(offset)
    return centres


def center_of_mass(traj: Trajectory, only: set[str] | None = None) -> np.ndarray:
    """Mass-weighted centre over bodies and deformables, (T, 3), or over those named in
    ``only``. A deformable of unknown mass counts with the mean body mass (or 1 kg with no
    bodies)."""
    parts, weights = [], []
    if traj.body_names:
        keep = np.array([only is None or b in only for b in traj.body_names])
        mass = np.where(keep, traj.body_mass_kg, 0.0)
        if mass.sum() > 0:
            centres = body_centres(traj)
            parts.append((centres * mass[None, :, None]).sum(1) / mass.sum())
            weights.append(float(mass.sum()))
    default = float(traj.body_mass_kg.mean()) if traj.body_names else 1.0
    for d, m in zip(traj.deformables, _deformable_masses(traj), strict=True):
        if only is not None and d.name not in only:
            continue
        parts.append(d.points.mean(1))
        weights.append(m if math.isfinite(m) else default)
    if not parts:
        return np.zeros((len(traj.time_s), 3))
    w = np.asarray(weights)
    return np.tensordot(w / w.sum(), np.stack(parts), axes=1)


def compact_mass_share(traj: Trajectory, inventory: dict[str, Any] | None = None) -> float | None:
    """Share of the asset's mass in compact parts, which a lift carries whole: its rigid bodies
    outside rod chains and its volume deformables, against a cloth or a rod that a held spot
    lifts only in part. None when a deformable's mass is unknown."""
    masses = [d.mass_kg for d in traj.deformables]
    total = float(traj.body_mass_kg.sum()) + sum(masses)
    if not all(math.isfinite(m) for m in masses) or total <= 0:
        return None
    rods = {b for chain in (inventory or {}).get("rod_chains") or [] for b in chain}
    bodies = sum(m for b, m in zip(traj.body_names, traj.body_mass_kg) if b not in rods)
    volumes = sum(d.mass_kg for d in traj.deformables if d.tetrahedra is not None)
    return float(bodies + volumes) / total


def _sample_speeds(traj: Trajectory) -> np.ndarray:
    """Largest body or node speed at each sample, (T,). Node speeds use finite differences."""
    speeds = np.zeros(len(traj.time_s))
    if traj.body_names:
        speeds = np.maximum(speeds, np.linalg.norm(traj.body_lin_vel, axis=-1).max(1))
    dt = np.diff(traj.time_s)
    for d in traj.deformables:
        if len(dt):
            v = np.linalg.norm(np.diff(d.points, axis=0), axis=-1).max(1) / dt
            speeds[1:] = np.maximum(speeds[1:], v)
    return speeds


# After a fold lets go, how long the sheet springs back at the settle speed cap.
FOLD_SPRING_BACK_S = 1.0


def handling_speeds(traj: Trajectory) -> np.ndarray:
    """Speed of the asset as the video shows it at each sample, (T,): the largest speed of a
    rigid body's collider samples and the 99th percentile of deformable node speeds, both from
    their sampled positions, so a single node's one-step solver jitter does not count. PhysX reports
    a velocity for a link its drive holds against a joint limit while
    the link does not move (a preloaded stapler magazine), so a rigid body's reported
    velocity is used only when it has no collider samples."""
    speeds = np.zeros(len(traj.time_s))
    dt = np.diff(traj.time_s)
    if traj.body_names:
        sampled = np.zeros(len(traj.body_names), dtype=bool)
        if len(traj.body_point_local) and len(dt):
            sampled[traj.body_point_index] = True
            points = _BodyPoints(traj)
            for s in _slabs(len(dt), points.shape[1]):
                step = points[s.start : s.stop + 1]
                v = np.linalg.norm(np.diff(step, axis=0), axis=-1).max(1) / dt[s]
                speeds[1:][s] = np.maximum(speeds[1:][s], v)
        if not sampled.all():
            reported = np.linalg.norm(traj.body_lin_vel[:, ~sampled], axis=-1).max(1)
            speeds = np.maximum(speeds, reported)
    for d in traj.deformables:
        if len(dt) and d.points.shape[1]:
            v = np.linalg.norm(np.diff(d.points, axis=0), axis=-1) / dt[:, None]
            speeds[1:] = np.maximum(speeds[1:], np.percentile(v, 99, axis=1))
    speeds[~np.isfinite(speeds)] = np.inf
    return speeds


# Sinking is judged this far inside the table's edge: cloth draping over the edge hangs straight
# down along it, within a centimetre or two of the edge (bed sheets).
TABLE_EDGE_MARGIN_M = 0.05


def _over_table_z(points: np.ndarray, table_size_m: float = TABLE_SIZE_M) -> np.ndarray:
    """Heights of ``points`` (T, N, 3), (T, N), NaN for those not in the table top's plate: off
    its footprint (or within TABLE_EDGE_MARGIN_M of its edge), or below the plate, where a sheet
    hanging over the edge swings in under the table (24 cm down and 5 cm in)."""
    off = (np.abs(points[..., :2]) > table_size_m / 2 - TABLE_EDGE_MARGIN_M).any(-1)
    off |= points[..., 2] < -TABLE_PLATE_THICKNESS_M
    return np.where(off, np.nan, points[..., 2])


def _low_percentile(z: np.ndarray) -> np.ndarray:
    """The 1st percentile of each sample's heights ``z`` (T, N) ignoring NaN; NaN when none."""
    out = np.full(len(z), np.nan)
    some = ~np.isnan(z).all(1)
    if some.any():
        out[some] = np.nanpercentile(z[some], 1, axis=1)
    return out


def _sustained_low(times: np.ndarray, z: np.ndarray) -> float:
    """The lowest height ``z`` stays at or below for RESPONSE["penetration_sustain_s"]: the
    least, over every window that long, of the window's highest value."""
    span = RESPONSE["penetration_sustain_s"]
    lows = []
    for i in range(len(z)):
        j = int(np.searchsorted(times, times[i] + span - 1e-9))
        if j >= len(z):
            break
        lows.append(float(z[i : j + 1].max()))
    return min(lows) if lows else float(z.max())


def settle_time_s(times: np.ndarray, speeds: np.ndarray) -> float | None:
    """Earliest time after which every later speed stays below the rest speed; None if the
    asset never comes to rest within the run."""
    moving = np.nonzero(speeds >= REST_SPEED_M_S)[0]
    if not len(moving):
        return float(times[0])
    last = moving[-1]
    return float(times[last + 1]) if last + 1 < len(times) else None


def _mechanical_energy(traj: Trajectory) -> np.ndarray | None:
    """Translational kinetic plus gravitational energy of the rigid bodies, (T,); None without
    bodies. Rotation and deformable energy are not included."""
    if not traj.body_names:
        return None
    m = traj.body_mass_kg
    kinetic = 0.5 * (m[None] * (traj.body_lin_vel**2).sum(-1)).sum(1)
    potential = GRAVITY * (m[None] * traj.body_pos[..., 2]).sum(1)
    return np.asarray(kinetic + potential)


def _tet_volumes(points: np.ndarray, tets: np.ndarray) -> np.ndarray:
    a, b, c, d = (points[..., tets[:, k], :] for k in range(4))
    return np.einsum("...i,...i->...", np.cross(b - a, c - a), d - a) / 6


def _tri_areas(points: np.ndarray, tris: np.ndarray) -> np.ndarray:
    a, b, c = (points[..., tris[:, k], :] for k in range(3))
    return np.linalg.norm(np.cross(b - a, c - a), axis=-1) / 2


def _closed(tris: np.ndarray) -> bool:
    """Every edge of the triangles is shared by exactly two of them: a watertight shell."""
    edges = np.sort(tris[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1)
    _, counts = np.unique(edges, axis=0, return_counts=True)
    return bool((counts == 2).all())


def _enclosed_volumes(points: np.ndarray, tris: np.ndarray) -> np.ndarray:
    """Volume a closed triangle shell encloses at each sample (divergence theorem), (T,)."""
    a, b, c = (points[..., tris[:, k], :] for k in range(3))
    return np.abs(np.einsum("...i,...i->...", a, np.cross(b, c)).sum(-1) / 6)


# A closed shell whose mean face separation (twice its enclosed volume over its area) is below
# this share of its middle extent is a flat two-face envelope, not a bladder.
FLAT_ENVELOPE_GAP_SHARE = 0.02


def _flat_envelope(points: np.ndarray, volume: float, area: float) -> bool:
    """Whether a closed shell's faces lie as close together as the two layers of a flat sewn
    envelope: its mean face gap ``2V/A`` against the middle side of its rest bounding box."""
    middle = float(np.sort(np.ptp(points, axis=0))[1])
    return middle > 0 and 2 * volume / area < FLAT_ENVELOPE_GAP_SHARE * middle


def _aligned_rms(rest: np.ndarray, current: np.ndarray) -> float:
    """RMS node distance after removing the best rigid motion (Kabsch)."""
    a, b = rest - rest.mean(0), current - current.mean(0)
    u, _, vt = np.linalg.svd(b.T @ a)
    sign = np.sign(np.linalg.det(u @ vt))
    rotation = u @ np.diag([1, 1, sign]) @ vt
    return float(np.sqrt(((b @ rotation - a) ** 2).sum(1).mean()))


def deformable_observations(traj: Trajectory) -> list[dict[str, Any]]:
    out = []
    for d in traj.deformables:
        first, last = d.points[0], d.points[-1]
        item: dict[str, Any] = {
            "name": d.name,
            "nodes": int(d.points.shape[1]),
            "shape_change_rms_mm": 1000 * _aligned_rms(first, last),
            "rest_extent_m": float(np.ptp(first, axis=0).max()),
        }
        if d.tetrahedra is not None and len(d.tetrahedra):
            v0 = _tet_volumes(first, d.tetrahedra)
            vs = _tet_volumes(d.points, d.tetrahedra)
            sign = np.sign(v0)
            item.update(
                tetrahedra=int(len(d.tetrahedra)),
                volume_ratio_final=float(vs[-1].sum() / v0.sum()),
                volume_ratio_min=float((vs.sum(1) / v0.sum()).min()),
                inverted_final=int(((vs[-1] * sign) <= 0).sum()),
                inverted_max=int(((vs * sign) <= 0).sum(1).max()),
            )
        if d.triangles is not None and len(d.triangles):
            a0 = _tri_areas(first, d.triangles).sum()
            a = _tri_areas(d.points, d.triangles).sum(1)
            item.update(
                triangles=int(len(d.triangles)),
                area_ratio_final=float(a[-1] / a0),
                area_ratio_min=float((a / a0).min()),
            )
            # A closed shell (a balloon, a ball's bladder, a sealed pouch) keeps its area while it
            # collapses into a heap; what it encloses shows that.
            if d.tetrahedra is None and _closed(d.triangles):
                v = _enclosed_volumes(d.points, d.triangles)
                # A flat sewn envelope (a zipped duvet cover, a pillowcase) encloses only the gap
                # its two faces start apart for self-collision: 18 mm across a 2 m duvet cover
                # (0.9 % of its width), against 5-48 % for every bladder, pouch and ball. Spread
                # over a table edge or lifted by a corner the faces part or close with no air or
                # filling to hold them, so what it encloses says nothing about the cloth.
                if v[0] > 0 and _flat_envelope(first, v[0], a0):
                    item["enclosed_volume_skipped"] = "flat envelope"
                elif v[0] > 0:
                    item.update(
                        enclosed_volume_ratio_final=float(v[-1] / v[0]),
                        enclosed_volume_ratio_min=float((v / v[0]).min()),
                    )
        out.append(item)
    return out


def hold_surface_strain(traj: Trajectory, settled: int) -> float | None:
    """The largest 99th-percentile edge strain over the dynamic surfaces at the end of a run,
    against their pose at sample `settled`: where a held cloth stretched locally, which its whole
    area dilutes. Volumes are left out; their tetrahedra edges shear by a third or more in a held
    bunch of grapes that keeps its shape."""
    worst = None
    for d in traj.deformables:
        if d.tetrahedra is not None or d.triangles is None or not len(d.triangles):
            continue
        tris = np.asarray(d.triangles)
        edges = np.unique(
            np.sort(np.r_[tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]], 1), axis=0
        )

        def lengths(p: np.ndarray, e: np.ndarray = edges) -> np.ndarray:
            return np.linalg.norm(p[e[:, 0]] - p[e[:, 1]], axis=1)

        rest = lengths(d.points[settled])
        strain = lengths(d.points[-1])[rest > 0] / rest[rest > 0] - 1
        if len(strain) and np.isfinite(strain).all():
            p99 = float(np.percentile(strain, 99))
            worst = p99 if worst is None else max(worst, p99)
    return worst


def _lift_observations(
    traj: Trajectory,
    probe: Probe,
    com: np.ndarray,
    speeds: np.ndarray,
    points: np.ndarray,
    pieces: list[list[str]] | None = None,
) -> dict[str, Any]:
    """pick: how the asset follows a part lifted at constant speed and then held still. An asset
    of separate ``pieces`` (inventory components) is also judged by the piece that rose most."""
    lift = float(probe.params["lift_m"])
    if lift <= 0:
        # An installed asset is held where its mounts hold it, not lifted (run.build_input).
        return {"lift_observations": "not lifted: the asset is held on its mounts"}
    settle = float(probe.params.get("settle_s", 0.0))
    lift_end = settle + lift / float(probe.params["lift_speed_m_s"])
    times = traj.time_s
    # Measure from where the grip engaged, after the settle.
    start = int(np.searchsorted(times, settle - 1e-9))
    if start >= len(times):
        return {
            "lift_observations": f"unavailable: the run ended at {times[-1]:.2f} s, before "
            f"the grip engaged at {settle:.2f} s"
        }
    late = times >= max(lift_end, times[-1] - 2.0)
    grip_z, lowest = traj.grip_pos[:, 2], points[..., 2].min(1)
    hang = grip_z - lowest
    # The lift is judged from the first sample after the grip engaged, against how far the grip
    # actually rose: at the settle's end the grip has not yet moved to a
    # toppled asset, and an apron that fell in a pile had its held corner at the bottom, under
    # the pile's top that the old reference took.
    engaged = min(start + 1, len(times) - 1)
    rise = float(grip_z[-1] - grip_z[engaged])
    rise = rise if rise > 0.2 * lift else lift
    top = points[..., 2].max(1)
    out: dict[str, Any] = {
        "settle_s": settle,
        "grip_rise_m": float(grip_z[-1] - grip_z[engaged]),
        "com_lift_m": float(com[-1, 2] - com[engaged, 2]),
        "com_lift_to_grip_lift": float((com[-1, 2] - com[engaged, 2]) / rise),
        "final_lowest_height_m": float(lowest[-1]),
        # A cloth held by one spot rises there while the rest still lies on the table: its top
        # rises from the held spot (or from its own top, when lower) as far as the grip does.
        "highest_point_lift_to_grip_lift": float(
            (top[-1] - min(top[engaged], grip_z[engaged])) / rise
        ),
        "hang_below_grip_initial_mm": float(1000 * hang[start]),
        "hang_below_grip_final_mm": float(1000 * hang[-1]),
        "hang_growth_mm": float(1000 * (hang[-1] - hang[start])),
    }
    if pieces:
        # A pair of separate pieces: the hand carries one, the others stay on the table.
        lifts = [
            float(c[-1, 2] - c[engaged, 2])
            for c in (center_of_mass(traj, set(piece)) for piece in pieces)
        ]
        out["pieces"] = len(pieces)
        out["held_piece_lift_to_grip_lift"] = max(lifts) / rise
    if traj.grip_body_index >= 0:
        # Test-rig compliance: how far the held part's frame drifts from the grip point.
        i = traj.grip_body_index
        # Where the held point of the part is now, against where the grip is.
        held = traj.body_pos[start:, i] + rotate(
            traj.body_quat_xyzw[start:, i], np.asarray(traj.grip_local_offset)[None]
        )
        grip = traj.grip_pos[start:]
        slip = np.linalg.norm((held - grip) - (held[0] - grip[0]), axis=1)
        out["grip_slip_max_mm"] = float(1000 * slip.max())
        out["grip_slip_final_mm"] = float(1000 * slip[-1])
    if late.sum() >= 2:
        window = com[late]
        out["hold_window_s"] = float(times[late][-1] - times[late][0])
        out["hold_com_swing_mm"] = float(
            1000 * np.linalg.norm(window - window.mean(0), axis=1).max()
        )
        out["hold_max_speed_m_s"] = float(speeds[late].max())
    return out


def _scale(kind: str) -> tuple[float, str]:
    """Report rotations in degrees and translations in millimetres."""
    return (180 / math.pi, "deg") if kind == "rotation" else (1000.0, "mm")


def _scalar_joint_dofs(traj: Trajectory, inventory: dict[str, Any] | None) -> list[int]:
    """DOFs of revolute and prismatic joints outside rod and cable chains; every DOF when the
    inventory is unknown."""
    if not inventory:
        return list(range(len(traj.dof_names)))
    joints = {j["path"]: j for j in inventory.get("joints", [])}
    chains = [set(c) for c in inventory.get("rod_chains", [])]
    keep = []
    for d, name in enumerate(traj.dof_names):
        joint = joints.get(name)
        if joint and joint["type"] in ("PhysicsRevoluteJoint", "PhysicsPrismaticJoint"):
            if not any({joint["body0"], joint["body1"]} <= c for c in chains):
                keep.append(d)
    return keep


def joint_hold_observations(
    traj: Trajectory, inventory: dict[str, Any] | None = None
) -> dict[str, Any]:
    """gravity_hold: how far each scalar joint drifts while the root is held and gravity acts (rod and
    cable bending joints sag by design and are left to the L probes)."""
    q = traj.dof_pos
    drift = np.abs(q - q[0])
    items: list[dict[str, Any]] = []
    for d in _scalar_joint_dofs(traj, inventory):
        name = traj.dof_names[d]
        scale, unit = _scale(traj.dof_kind[d])
        low, high = traj.dof_limits[d] if len(traj.dof_limits) > d else (-np.inf, np.inf)
        past = np.maximum(q[:, d] - high, low - q[:, d])
        items.append(
            {
                "dof": name,
                "unit": unit,
                "drift_max": float(scale * drift[:, d].max()),
                "drift_final": float(scale * drift[-1, d]),
                "overshoot": float(scale * max(float(np.nan_to_num(past, nan=np.inf).max()), 0.0)),
            }
        )
    out: dict[str, Any] = {"joint_hold": items}
    declared = {j["path"]: j.get("gravity_hold") for j in (inventory or {}).get("joints", [])}
    for item in items:
        item["gravity_hold"] = declared.get(item["dof"])
    for unit in ("deg", "mm"):
        sel = [i for i in items if i["unit"] == unit]
        if sel:
            out[f"hold_overshoot_max_{unit}"] = max(i["overshoot"] for i in sel)
        # R20: the joints the Author declared must stay where released.
        held = [i for i in sel if i["gravity_hold"] is True]
        if held:
            worst = max(held, key=lambda i: i["drift_max"])
            out[f"declared_hold_drift_max_{unit}"] = worst["drift_max"]
            out[f"declared_hold_drift_worst_{unit}"] = worst["dof"]
    for kind in ("rotation", "translation"):
        sel = [i for i in items if i["unit"] == _scale(kind)[1]]
        if sel:
            worst = max(sel, key=lambda i: i["drift_max"])
            out[f"joint_drift_max_{worst['unit']}"] = worst["drift_max"]
            out[f"joint_drift_worst_{kind}"] = worst["dof"]
    return out


def _mimic_pairs(traj: Trajectory, inventory: dict[str, Any] | None) -> list[tuple[int, int, dict]]:
    if not inventory:
        return []
    by_name = {n.rsplit("/", 1)[-1]: i for i, n in enumerate(traj.dof_names)}
    by_path = {n: i for i, n in enumerate(traj.dof_names)}
    pairs = []
    for joint in inventory.get("joints", []):
        mimic = joint.get("mimic")
        if not mimic or joint["path"] not in by_path or "multiplier" not in mimic:
            continue
        leader = mimic["leader"] or ""
        index = by_path.get(leader, by_name.get(leader.rsplit("/", 1)[-1]))
        if index is not None:
            pairs.append((by_path[joint["path"]], index, mimic))
    return pairs


def joint_sweep_observations(traj: Trajectory, inventory: dict[str, Any] | None) -> dict[str, Any]:
    """joint_sweep: each driven joint swept to its limits and back; overshoot, reach, tracking, and how
    mimic followers follow."""
    q, target = traj.dof_pos, traj.dof_target
    swept = [d for d in range(len(traj.dof_names)) if np.ptp(target[:, d]) > 1e-9]
    items: list[dict[str, Any]] = []
    for d in swept:
        scale, unit = _scale(traj.dof_kind[d])
        low, high = traj.dof_limits[d]
        moving = np.abs(target[:, d] - target[0, d]) > 1e-9
        window = q[moving, d] if moving.any() else q[:, d]
        item = {
            "dof": traj.dof_names[d],
            "unit": unit,
            "limits": [float(scale * low), float(scale * high)],
            "commanded": [float(scale * target[:, d].min()), float(scale * target[:, d].max())],
            "reached": [float(scale * window.min()), float(scale * window.max())],
            "overshoot": float(scale * max(window.max() - high, low - window.min(), 0.0)),
            "tracking_error_max": float(scale * np.abs(target[moving, d] - q[moving, d]).max())
            if moving.any()
            else 0.0,
        }
        # Reach is measured from the commanded start; a side with (almost) no commanded travel,
        # such as a door that starts at its lower limit, has no reach to report.
        t0 = target[0, d]
        span_up, span_down = target[:, d].max() - t0, t0 - target[:, d].min()
        least = 1e-3 if traj.dof_kind[d] == "rotation" else 1e-4
        item["reach_up"] = float((window.max() - t0) / span_up) if span_up > least else None
        item["reach_down"] = float((t0 - window.min()) / span_down) if span_down > least else None
        items.append(item)
    out: dict[str, Any] = {"joint_sweep": items, "joints_swept": len(items)}
    if items:
        out["sweep_overshoot_worst"] = max(items, key=lambda i: i["overshoot"])["dof"]
        reaches = [r for i in items for r in (i["reach_up"], i["reach_down"]) if r is not None]
        if reaches:
            out["sweep_reach_min"] = float(min(reaches))
        for unit in ("deg", "mm"):
            sel = [i for i in items if i["unit"] == unit]
            if sel:
                out[f"sweep_overshoot_max_{unit}"] = max(i["overshoot"] for i in sel)
                out[f"sweep_tracking_error_max_{unit}"] = max(i["tracking_error_max"] for i in sel)
    mimic: list[dict[str, Any]] = []
    for follower, leader, spec in _mimic_pairs(traj, inventory):
        scale, unit = _scale(traj.dof_kind[follower])
        expected = spec["multiplier"] * q[:, leader] + spec["offset"]
        mimic.append(
            {
                "follower": traj.dof_names[follower],
                "leader": traj.dof_names[leader],
                "source": spec["source"],
                "unit": unit,
                "error_max": float(scale * np.abs(q[:, follower] - expected).max()),
                "leader_range": float(scale * np.ptp(q[:, leader])),
            }
        )
    if mimic:
        out["mimic"] = mimic
        out["mimic_error_max"] = max(m["error_max"] for m in mimic)
    return out


def _longest_run_s(times: np.ndarray, flags: np.ndarray) -> float:
    """The longest time ``flags`` stays true, from the sample before it starts."""
    longest, k = 0.0, 0
    while k < len(flags):
        if not flags[k]:
            k += 1
            continue
        end = k
        while end + 1 < len(flags) and flags[end + 1]:
            end += 1
        longest = max(longest, float(times[end] - times[max(k - 1, 0)]))
        k = end + 1
    return longest


def joint_drive_observations(traj: Trajectory, probe: Probe) -> dict[str, Any]:
    """joint_velocity_drive: how far each driven joint travels each way under the velocity drive, and the fastest
    it moves against the commanded speed. A joint moved when one way reaches the bench's
    threshold: moved_deg, or moved_range_share of its range (of 0.1 m when unlimited)."""
    q, target = traj.dof_pos, traj.dof_target
    times = traj.time_s
    items: list[dict[str, Any]] = []
    for d in range(len(traj.dof_names)):
        if not np.abs(target[:, d]).max(initial=0.0) > 0:
            continue
        kind = traj.dof_kind[d]
        scale, unit = _scale(kind)
        travel, fastest = {}, 0.0
        for way, mask in (("up", target[:, d] > 0), ("down", target[:, d] < 0)):
            if not mask.any():
                travel[way] = 0.0
                continue
            idx = np.flatnonzero(mask)
            start = q[max(idx[0] - 1, 0), d]
            moved = q[idx, d] - start
            travel[way] = float(scale * (moved.max() if way == "up" else -moved.min()))
            if len(idx) > 1:
                rate = np.abs(np.diff(q[idx, d])) / np.diff(times[idx])
                fastest = max(fastest, float(rate.max()))
        commanded = float(np.abs(target[:, d]).max())
        low, high = traj.dof_limits[d]
        if kind == "rotation":
            threshold = float(probe.params["moved_deg"])
        else:
            span = high - low if np.isfinite(high - low) and abs(high - low) < 1e6 else 0.1
            threshold = float(probe.params["moved_range_share"]) * float(span) * scale
        items.append(
            {
                "dof": traj.dof_names[d],
                "unit": unit,
                "travel_up": travel["up"],
                "travel_down": travel["down"],
                "moved_threshold": threshold,
                "moved": max(travel.values()) >= threshold,
                "speed_max_to_commanded": fastest / commanded,
            }
        )
    out: dict[str, Any] = {"joint_drive": items, "joints_driven": len(items)}
    if items:
        out["joints_moved"] = sum(i["moved"] for i in items)
        out["drive_stuck"] = [i["dof"] for i in items if not i["moved"]]
        out["drive_speed_ratio_min"] = min(i["speed_max_to_commanded"] for i in items)
    return out


def slope_observations(traj: Trajectory, probe: Probe) -> dict[str, Any]:
    """slope_drop on the collider samples. Against the ramp's top plane (perpendicular distance, positive
    above), while every sample lies over the part of the ramp above the floor: the gap after first
    contact and the longest time it stays over launch_gap_m (``slope_launch`` at launch_s, the
    bench's launch), and how deep a sample goes under the plane. The centre of mass's travel down
    the ramp after contact (``slope_slid`` at slide_m), and when it passes the ramp's foot."""
    ramp, params = probe.params["ramp"], probe.params
    pts = body_points_world(traj)
    if not pts.shape[1]:
        return {}
    times, y, z = traj.time_s, pts[..., 1], pts[..., 2]
    tangent = ramp["tangent"]
    plane = ramp["center_z_m"] - y * tangent
    above = (z - plane) / math.sqrt(1 + tangent**2)
    foot = min(ramp["edge_y_m"], ramp["center_z_m"] / tangent)
    over = (y >= -ramp["edge_y_m"]) & (y <= foot)
    gap = np.where(over.all(1), above.min(1), np.nan)
    under = np.where(over, -above, -np.inf).max(1)
    obs: dict[str, Any] = {
        "ramp_penetration_max_mm": float(1000 * max(0.0, under.max(initial=0.0))),
    }
    touched = np.flatnonzero(gap <= float(params["contact_tolerance_m"]))
    if not len(touched):
        obs["slope_contact"] = False
        return obs
    first = int(touched[0])
    com_y = center_of_mass(traj)[:, 1]
    after = slice(first, None)
    tracked = np.isfinite(gap[after])
    obs |= {
        "slope_contact": True,
        "slope_contact_s": float(times[first] - times[0]),
        "slope_gap_max_mm": float(1000 * np.nanmax(gap[after])) if tracked.any() else None,
        "slope_downhill_m": float(com_y[after].max() - com_y[first]),
        "slope_uphill_m": float(com_y[first] - com_y[after].min()),
    }
    launched = np.nan_to_num(gap[after], nan=0.0) > float(params["launch_gap_m"])
    longest = _longest_run_s(times[after], launched)
    obs["slope_gap_over_launch_longest_s"] = longest
    obs["slope_launch"] = longest >= float(params["launch_s"]) - 1e-9
    obs["slope_slid"] = obs["slope_downhill_m"] >= float(params["slide_m"])
    past = np.flatnonzero(com_y > foot)
    obs["slope_foot_s"] = float(times[past[0]] - times[0]) if len(past) else None
    return obs


def fit_observations(traj: Trajectory, probe: Probe) -> dict[str, Any]:
    """insert_seat: where the insert comes to rest against the geometric seat of the visual meshes:
    released 2 cm above it, it falls 2 cm if the colliders match the visible shape."""
    com = center_of_mass(traj)
    fallen = float(com[0, 2] - com[-1, 2])
    return {
        "fit_fall_mm": 1000 * fallen,
        "fit_rest_above_seat_mm": 1000 * (float(probe.params["start_above_m"]) - fallen),
        "fit_lateral_shift_mm": float(1000 * np.linalg.norm(com[-1, :2] - com[0, :2])),
    }


ATTACHED_WITHIN_M = 0.006


# After a hand lets go of a part it held from the start, attachments may jolt this long.
RELEASE_JOLT_S = 0.5


def attachment_separation_m(
    traj: Trajectory,
    inventory: dict[str, Any] | None,
    start: int,
    stop: int | None = None,
    skip_s: tuple[float, float] | None = None,
) -> float | None:
    """How far the asset's attached parts come apart from ``start`` on: for every attachment
    pair, the points of one part within 6 mm of the other in the first sample, where PhysX pins
    them, are each followed against that nearest point of the other part, and the median of how
    much those gaps grew after ``start`` is the pair's separation (the 90th
    percentile caught unattached neighbours of a wrist loop's attached nodes swinging away); the
    largest over pairs and samples. The points are chosen at the start, not after the settle:
    a backpack folded in its settle laid loose folds against its zipper
    pulls, which then moved away and read as 11-103 mm while the pinned nodes moved 0.1-1.7 mm.
    None without a pair to follow (an asset of joints only). A part that comes off, like a
    scissor blade falling away from its handle, separates by centimetres; an attachment that
    holds stays within millimetres. Samples in ``skip_s`` (a time window) are not judged: the
    jolt of a hand letting go of a hung part (a hook dropping onto the bar pulled its leather 10 mm
    for one sample, then 0.6 mm)."""
    from scipy.spatial import cKDTree

    judged = slice(start, stop)
    keep = np.ones(len(traj.time_s[judged]), dtype=bool)
    if skip_s is not None:
        t = traj.time_s[judged]
        keep = (t <= skip_s[0]) | (t > skip_s[1])
    worst = None
    for a, b in (inventory or {}).get("attachment_pairs") or []:
        pa, pb = part_points(traj, a), part_points(traj, b)
        if pa is None or pb is None or not pa.shape[1] or not pb.shape[1]:
            continue
        gap, nearest = cKDTree(pb[0]).query(pa[0])
        near = gap < ATTACHED_WITHIN_M
        if not near.any() or not keep.any():
            continue
        gaps = np.linalg.norm(pa[start:stop, near] - pb[start:stop, nearest[near]], axis=-1)
        sep = float(np.median(gaps - gaps[0], axis=1)[keep].max())
        worst = sep if worst is None else max(worst, sep)
    return worst


# R2 for a probe's fixture: a node counts as inside it this deep, as solids.rigid_penetration counts
# a node inside a rigid collider.
FIXTURE_INSIDE_M = 0.001


def surface_observations(traj: Trajectory, probe: Probe) -> dict[str, Any]:
    """cloth_drape: the closest approach to the sphere, and at the end; and (R2) the largest
    share of a deformable's nodes inside the sphere that were not inside it at the start, held
    for at least penetration_sustain_s (a cloth landing on the sphere dips in for a sample or
    two and is pushed out)."""
    out: dict[str, Any] = {}
    if not traj.deformables or probe.id != "cloth_drape":
        return out
    points = np.concatenate([d.surface_points for d in traj.deformables], axis=1)
    center = np.asarray(probe.params["sphere_center_m"])
    radius = float(probe.params["sphere_radius_m"])
    gap = np.linalg.norm(points - center, axis=-1) - radius
    out["sphere_gap_min_mm"] = float(1000 * gap.min())
    out["sphere_gap_final_mm"] = float(1000 * gap[-1].min())
    shares = []
    for d in traj.deformables:
        depth = radius - np.linalg.norm(d.points - center, axis=-1)
        inside = depth >= FIXTURE_INSIDE_M
        shares.append((inside & ~inside[:1]).mean(axis=1))
    share = np.max(shares, axis=0)
    out["fixture_penetration_share_max"] = float(
        _sustained_high(traj.time_s, share, RESPONSE["penetration_sustain_s"])
    )
    out["fixture_penetration_worst"] = "sphere"
    return out


def _sustained_high(times: np.ndarray, values: np.ndarray, sustain_s: float) -> float:
    """The highest level ``values`` stays at or above for at least ``sustain_s``."""
    if not len(values):
        return 0.0
    dt = float(np.median(np.diff(times))) if len(times) > 1 else sustain_s
    k = max(1, int(round(sustain_s / dt)))
    if len(values) < k:
        return float(values.min())
    return float(max(values[i : i + k].min() for i in range(len(values) - k + 1)))


def rod_observations(
    traj: Trajectory, probe: Probe, inventory: dict[str, Any] | None
) -> dict[str, Any]:
    """rod_root_hold: how far the tip sags below the root at the end of the cantilever (lift_s
    plus cantilever_s) and at the end of the hang, the root-to-tip distance at the start and the
    end (a hanging rod keeps its length), and the residual swing in the last second."""
    out: dict[str, Any] = {}
    ends = (inventory or {}).get("rod_ends") or []
    if ends and all(e in traj.body_names for e in ends[0]):
        root, tip = (traj.body_names.index(e) for e in ends[0])
        rel = traj.body_pos[:, tip] - traj.body_pos[:, root]
        level = _index_at(
            traj.time_s,
            float(probe.params.get("lift_s", 0.0)) + float(probe.params.get("cantilever_s", 0.0)),
        )
        out["tip_below_root_cantilever_mm"] = float(-1000 * rel[level, 2])
        out["tip_below_root_final_mm"] = float(-1000 * rel[-1, 2])
        out["root_to_tip_initial_mm"] = float(1000 * np.linalg.norm(rel[0]))
        out["root_to_tip_final_mm"] = float(1000 * np.linalg.norm(rel[-1]))
    window = traj.time_s >= traj.time_s[-1] - 1.0
    if traj.body_names and window.sum() >= 2:
        last = traj.body_pos[window]
        out["last_second_excursion_mm"] = float(
            1000 * np.linalg.norm(last - last.mean(0), axis=-1).max()
        )
    return out


# Probes whose own settle is judged as the asset's rest (the lift holds the
# rest; only an asset that rests stably on the table is lifted).
REST_JUDGED_PROBES = ("pick",)
# The asset fell off its support at rest when its lowest point (a deformable's 1st percentile)
# ends the settle this far below the table top.
REST_FELL_M = 0.05
# The first REST_START_S of a rest is the asset settling into its placement (relax its start): it
# only has to stay finite and under RUNAWAY_SPEED_M_S, and attachments are
# judged by how far they separate after it. A backpack-strap hinge carrier on 5 nodes and a
# hammock's carabiners on 11 came 13-18 mm off in the first 0.25 s and moved at most 3 mm after.
REST_START_S = 0.5
# ... during which an attachment may part by up to this much (a hammock's carabiners settled
# 13-18 mm onto their nodes), but no more.
REST_START_SEPARATION_MAX_M = 0.02
# ... and a volume counts as inverted only when over the limit through the rest's last
# REST_INVERTED_SPAN_S: an ultrasonic cleaner's four rubber feet under its 3.5 kg flickered
# between 0 and 21 % inverted tetrahedra and ended its lift at 0.
REST_INVERTED_SPAN_S = 0.5


def rest_observations(
    traj: Trajectory,
    inventory: dict[str, Any] | None,
    settle_s: float,
    handling: np.ndarray,
    sustained: np.ndarray,
    surface: np.ndarray | None,
    allpts: np.ndarray | None,
) -> dict[str, Any]:
    """The asset's rest, judged over a probe's settle (its first ``settle_s``) with the limits
    every action uses: finite and under the settle speed cap, sunk no deeper into the table than
    RESPONSE["ground_penetration_max_mm"], still on the table, its volumes' tetrahedra and its
    joints and attachments intact; its first REST_START_S is held to looser limits. ``rest_ok``
    is False when any fails; an action judged on a failed rest is not judged further
    (responses.judge)."""
    times = traj.time_s
    end = _index_at(times, settle_s)
    start = min(_index_at(times, times[0] + REST_START_S), end)
    window = slice(0, end + 1)
    out: dict[str, Any] = {"rest_s": float(times[end] - times[0])}
    out["rest_finite"] = bool(np.isfinite(handling[window]).all())
    out["rest_handling_max_m_s"] = float(handling[window].max(initial=0.0))
    out["rest_over_speed_cap"] = bool(
        sustained[start : end + 1].any() or (handling[:start] > RUNAWAY_SPEED_M_S).any()
    )
    failed = [k for k in ("rest_over_speed_cap",) if out[k]]
    if not out["rest_finite"]:
        failed.append("rest_finite")
    if surface is not None:
        out["rest_penetration_mm"] = float(
            max(0.0, -_sustained_low(times[window], surface[window])) * 1000
        )
        if out["rest_penetration_mm"] > RESPONSE["ground_penetration_max_mm"]:
            failed.append("rest_penetration_mm")
    if allpts is not None:
        lowest = (
            [float(_BodyPoints(traj)[end : end + 1][..., 2].min())]
            if len(traj.body_point_local)
            else []
        )
        lowest += [
            float(np.percentile(d.surface_points[end][:, 2], 1))
            for d in traj.deformables
            if d.surface_points.shape[1]
        ]
        if lowest:
            out["rest_lowest_m"] = float(min(lowest))
            if out["rest_lowest_m"] < -REST_FELL_M:
                failed.append("rest_lowest_m")
    if traj.joint_names:
        out["rest_joint_separation_mm"] = float(1000 * joint_separation_m(traj)[window].max())
        if out["rest_joint_separation_mm"] > 1000 * RESPONSE["joint_max_separation_m"]:
            failed.append("rest_joint_separation_mm")
    attached = attachment_separation_m(traj, inventory, start, end + 1)
    if attached is not None:
        out["rest_attachment_separation_mm"] = float(1000 * attached)
        if attached > RESPONSE["joint_max_separation_m"]:
            failed.append("rest_attachment_separation_mm")
    # The settling-in itself is held to a looser limit: a fitting that came off
    # its body 32 cm in the first 0.5 s passed when only the separation after it counted.
    early = attachment_separation_m(traj, inventory, 0, start + 1)
    if early is not None:
        out["rest_attachment_separation_start_mm"] = float(1000 * early)
        if early > REST_START_SEPARATION_MAX_M:
            failed.append("rest_attachment_separation_start_mm")
    shares = []
    last = slice(min(_index_at(times, times[end] - REST_INVERTED_SPAN_S), end), end + 1)
    for d in traj.deformables:
        if d.tetrahedra is not None and len(d.tetrahedra):
            sign = np.sign(_tet_volumes(d.points[0], d.tetrahedra))
            inverted = (_tet_volumes(d.points[last], d.tetrahedra) * sign <= 0).mean(-1)
            shares.append(float(inverted.min()))
    if shares:
        out["rest_mesh_inverted_share_max"] = max(shares)
        if out["rest_mesh_inverted_share_max"] > RESPONSE["mesh_inverted_max_share"]:
            failed.append("rest_mesh_inverted_share_max")
    out["rest_failed"] = failed
    out["rest_ok"] = not failed
    return out


def observe(
    traj: Trajectory,
    probe: Probe,
    inventory: dict[str, Any] | None = None,
    action: dict[str, Any] | None = None,
    table_size_m: float = TABLE_SIZE_M,
) -> dict[str, Any]:
    """Generic observations for the free-standing probes (rest, drop) and a common
    base for the others; ``table_size_m`` is the side of the run's table."""
    times = traj.time_s
    speeds = _sample_speeds(traj)
    step_speeds = traj.step_max_speed_m_s
    com = center_of_mass(traj)
    points = [_BodyPoints(traj)] + [d.surface_points for d in traj.deformables]
    points = [p for p in points if p.shape[1]]
    # Lowest and highest point per sample, (T, 2, 3) with only z set: all the lift and
    # penetration observations read, without concatenating every point (which ran out of memory).
    allpts = None
    if points:
        lowest = np.min([_per_sample(p, lambda x: x[..., 2].min(1)) for p in points], 0)
        highest = np.max([_per_sample(p, lambda x: x[..., 2].max(1)) for p in points], 0)
        allpts = np.zeros((len(times), 2, 3))
        allpts[:, 0, 2], allpts[:, 1, 2] = lowest, highest
    obs: dict[str, Any] = {
        "simulated_s": float(times[-1] - times[0]),
        "samples": int(len(times)),
        "max_speed_m_s": float(max(speeds.max(), step_speeds.max(initial=0.0))),
        "final_speed_m_s": float(speeds[-1]),
        "rest_speed_definition_m_s": REST_SPEED_M_S,
        "settle_time_s": settle_time_s(times, speeds),
        "com_displacement_m": (com[-1] - com[0]).tolist(),
    }
    # A run can finish with finite but absurd states (speeds of 1e12 m/s); say when the speed
    # first left anything a tabletop asset reaches, rather than report it as completed physics.
    fast = speeds > RUNAWAY_SPEED_M_S
    obs["runaway_speed_definition_m_s"] = RUNAWAY_SPEED_M_S
    # Deformable nodes spike between samples without the cloth going anywhere (a tutu's tulle
    # reports 89 m/s in single substeps while no sample shows over 11 m/s), so with
    # deformables only the sampled positions count; rigid bodies keep the substep speed too.
    spiked = step_speeds.max(initial=0.0) > RUNAWAY_SPEED_M_S and not traj.deformables
    obs["runaway"] = bool(fast.any() or spiked)
    if fast.any():
        obs["runaway_from_s"] = float(times[int(np.argmax(fast))])
    handling = handling_speeds(traj)
    obs["handling_speed_max_m_s"] = float(handling.max(initial=0.0))
    settle = float(probe.params.get("settle_s", 1.0))
    if action is not None and action.get("start") == "hung":
        # A hang settles in the hand until it lets go: a 1.3 m poncho laid flat over the bar
        # swung its halves down at up to 5 m/s while held.
        settle = max(settle, float(action.get("released_at_s") or action.get("release_s") or 0))
    settling = times - times[0] < settle
    released = (action or {}).get("released_at_s") or (action or {}).get("release_s")
    if probe.id == "fold" and released is not None:
        # A folded sheet let go springs back on the bending energy the fold stored: a 6 mm foam
        # yoga mat gained 0.3 J (its bend stiffness over a 4 cm crease) and rose 30 cm at up
        # to 2.6 m/s. That second is held to the settle cap, as a hang's is.
        since = times - times[0] - float(released)
        settling |= (since >= 0) & (since < FOLD_SPRING_BACK_S)
    obs["handling_speed_max_after_settle_m_s"] = float(handling[~settling].max(initial=0.0))
    cap = np.where(settling, RESPONSE["settle_max_speed_m_s"], RESPONSE["max_speed_m_s"])
    # An asset falling (an apron sliding off the bar) honestly reaches the
    # free-fall speed of how far its centre of mass dropped within the last second: the cap
    # grows by that speed.
    recent = (
        np.array([com[(times >= t - 1.0) & (times <= t), 2].max() for t in times])
        if len(com)
        else np.zeros(0)
    )
    if len(recent):
        cap = cap + np.sqrt(2 * GRAVITY * np.maximum(recent - com[:, 2], 0.0))
    over = ~(handling <= cap)
    # A runaway keeps going; a taut cord let go whips back for one sample (a hoodie's drawcord).
    # Over the cap counts once it lasts max_speed_sustain_s, a non-finite speed at once.
    sustained, longest = ~np.isfinite(handling), 0.0
    k = 0
    while k < len(over):
        if not over[k]:
            k += 1
            continue
        end = k
        while end + 1 < len(over) and over[end + 1]:
            end += 1
        lasted = float(times[end] - times[k - 1]) if k else float(times[end] - times[0])
        longest = max(longest, lasted)
        if lasted >= RESPONSE["max_speed_sustain_s"] - 1e-9:
            sustained[k : end + 1] = True
        k = end + 1
    obs["handling_over_cap_longest_s"] = longest
    obs["handling_over_cap"] = bool(sustained.any())
    if sustained.any():
        obs["handling_fast_from_s"] = float(times[int(np.argmax(sustained))] - times[0])
    window = times >= times[-1] - 1.0
    if window.sum() >= 2 and times[-1] - times[0] >= 1.0:
        start = int(np.argmax(window))
        span = float(times[-1] - times[start])
        obs["last_second_com_drift_mm_s"] = float(
            1000 * np.linalg.norm(com[-1] - com[start]) / span
        )
    if allpts is not None:
        lowest = allpts[..., 2].min(1)
        obs["min_height_m"] = float(lowest.min())
        obs["ground_penetration_max_mm"] = float(max(0.0, -lowest.min()) * 1000)
        obs["ground_penetration_final_mm"] = float(max(0.0, -lowest[-1]) * 1000)
        # What a daily action judges (no sinking the video would show): after
        # the settle, where a dropped cord's end may dip for one sample, and for a deformable its
        # 1st-percentile node, as handling_speeds does, so a few nodes pressed by a fold do not
        # count.
        # Only over the table top: a bed sheet larger than the 2 m table hangs over its edge,
        # below z = 0 without sinking into anything.
        depth = (
            [
                _per_sample(
                    _BodyPoints(traj),
                    lambda x: np.fmin.reduce(_over_table_z(x, table_size_m), 1),
                )
            ]
            if len(traj.body_point_local)
            else []
        )
        depth += [
            _low_percentile(_over_table_z(d.surface_points, table_size_m)) for d in traj.deformables
        ]
        depth = [np.nan_to_num(d, nan=np.inf) for d in depth if len(d)]
        surface = np.min(np.stack(depth), axis=0) if depth else None
        if surface is not None and (~settling).any():
            low = surface[~settling]
            obs["ground_penetration_after_settle_peak_mm"] = float(max(0.0, -low.min()) * 1000)
            # As deep as it stays for penetration_sustain_s: a rope segment landing hard dips
            # for one sample and is back on the table.
            obs["ground_penetration_after_settle_mm"] = float(
                max(0.0, -_sustained_low(times[~settling], low)) * 1000
            )
        if probe.id in REST_JUDGED_PROBES:
            obs.update(
                rest_observations(traj, inventory, settle, handling, sustained, surface, allpts)
            )
    energy = _mechanical_energy(traj)
    if energy is not None:
        rise = float((energy - energy[0]).max())
        obs["body_energy_rise_j"] = rise
        obs["body_energy_rise_j_per_kg"] = rise / max(float(traj.body_mass_kg.sum()), 1e-12)
        obs["body_energy_definition"] = "translational kinetic + gravitational, rigid bodies"
    if traj.joint_names:
        sep = joint_separation_m(traj)
        worst = int(np.argmax(sep.max(0)))
        obs["joint_separation_max_mm"] = float(1000 * sep.max())
        obs["joint_separation_final_mm"] = float(1000 * sep[-1].max())
        obs["joint_separation_worst"] = traj.joint_names[worst]
        # R1: how far a joint that should stay closed (not a slide) parts from where it started.
        slides = {
            j["path"]
            for j in (inventory or {}).get("joints", [])
            if j.get("type") == "PhysicsPrismaticJoint"
        }
        keep = [k for k, name in enumerate(traj.joint_names) if name not in slides]
        if keep:
            growth = np.nan_to_num(sep[:, keep] - sep[:1, keep], nan=np.inf)
            obs["joint_opening_max_mm"] = float(1000 * growth.max())
            obs["joint_opening_worst"] = traj.joint_names[keep[int(np.argmax(growth.max(0)))]]
    if len(traj.body_names) >= 2:
        moved, ref = part_displacement_m(traj)
        worst = int(np.argmax(moved.max(0)))
        obs["part_displacement_reference"] = traj.body_names[ref]
        obs["part_displacement_max_mm"] = float(1000 * moved.max())
        obs["part_displacement_final_mm"] = float(1000 * moved[-1].max())
        obs["part_displacement_worst"] = traj.body_names[worst]
    if traj.deformables:
        obs["deformables"] = deformable_observations(traj)
        volumes = [d for d in obs["deformables"] if d.get("tetrahedra")]
        if volumes:
            obs["mesh_inverted_final_share_max"] = max(
                d["inverted_final"] / d["tetrahedra"] for d in volumes
            )
            obs["mesh_volume_change_final_max"] = max(
                abs(d["volume_ratio_final"] - 1) for d in volumes
            )
    deformable_kg = [d.mass_kg for d in traj.deformables]
    if all(math.isfinite(m) for m in deformable_kg):
        obs["asset_mass_kg"] = float(traj.body_mass_kg.sum() + sum(deformable_kg))
    if action or probe.id == "pick":
        # Attached parts (no joint between them) that come apart during the action.
        at = _index_at(times, float(probe.params.get("settle_s", 1.0)))
        skip = None
        if action and action.get("hold_from_s") is not None and action.get("release_s"):
            # Started in the hand (hang): the release's jolt is not a parting.
            release = float(action["release_s"])
            # Let go once still (hang): any time from the earliest release on.
            earliest = float((action.get("release_when_still") or {}).get("min_s", release))
            skip = (earliest, release + RELEASE_JOLT_S)
        attached = attachment_separation_m(traj, inventory, at, skip_s=skip)
        if attached is not None:
            obs["attachment_separation_max_mm"] = float(1000 * attached)
    else:
        # R1 for a run with no hand: attachments part after the asset settles into its placement.
        attached = attachment_separation_m(traj, inventory, _index_at(times, REST_START_S))
        if attached is not None:
            obs["attachment_separation_max_mm"] = float(1000 * attached)
    mounts = (inventory or {}).get("mounts") or []
    if probe.id == "pick" and mounts:
        obs["mounts"] = len(mounts)
    if probe.id == "pick" and len(traj.grip_pos) and allpts is not None:
        pieces = (inventory or {}).get("components") or []
        obs.update(_lift_observations(traj, probe, com, speeds, allpts, pieces))
        share = compact_mass_share(traj, inventory)
        if share is not None:
            obs["compact_mass_share"] = share
        if probe.id == "pick":
            strain = hold_surface_strain(traj, _index_at(times, settle))
            if strain is not None:
                obs["hold_surface_strain_p99"] = strain
    if probe.id == "insert_seat":
        obs.update(fit_observations(traj, probe))
    if probe.id == "cloth_drape":
        obs.update(surface_observations(traj, probe))
    if probe.id == "rod_root_hold":
        obs.update(rod_observations(traj, probe, inventory))
    if probe.id == "gravity_hold" and traj.dof_names:
        obs.update(joint_hold_observations(traj, inventory))
    if probe.id == "joint_sweep" and traj.dof_names and traj.dof_target.size:
        obs.update(joint_sweep_observations(traj, inventory))
    if probe.id == "joint_velocity_drive" and traj.dof_names and traj.dof_target.size:
        obs.update(joint_drive_observations(traj, probe))
    if probe.id == "slope_drop":
        obs.update(slope_observations(traj, probe))
    if action and probe.id in (
        "squeeze",
        "open_close",
        "pull",
        "hang",
        "place_in",
        "fold",
        "stretch",
        "turn_page",
    ):
        obs.update(daily_observations(traj, probe, action, inventory))
    if probe.id == "liquid_carry_pour":
        from .liquid import observations as liquid_observations

        obs.update(liquid_observations(traj, probe, action))
    if probe.id == "drop":
        height = float(probe.params["drop_height_m"])
        reference = math.sqrt(2 * GRAVITY * height)
        obs["free_fall_speed_m_s"] = reference
        obs["max_speed_to_free_fall"] = obs["max_speed_m_s"] / reference
    return obs


def bend_sides(points: np.ndarray, bend: dict[str, Any]) -> tuple[np.ndarray, ...]:
    """(held leaf, swung leaf, fold) masks of a part folded in two (actions.bend_leaves), from
    its points where the plan found the layers."""
    s = (points - np.asarray(bend["center_m"])) @ np.asarray(bend["normal"])
    split, band = float(bend["split_m"]), float(bend["band_m"])
    low, high = s < split - band, s > split + band
    held, swung = (low, high) if bend["held"] == "low" else (high, low)
    return held, swung, np.abs(s - split) < band


def bend_opening_deg(pts: np.ndarray, bend: dict[str, Any]) -> np.ndarray:
    """Angle between the two leaves about the fold over time, (T,): each leaf's centre seen
    from the fold's, across the fold axis (0 deg shut, 180 deg flat open)."""
    held, swung, fold = bend_sides(pts[0], bend)
    axis = np.asarray(bend["axis"])

    def across(v: np.ndarray) -> np.ndarray:
        v = v - np.outer(v @ axis, axis)
        return v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-12)

    pivot = pts[:, fold].mean(1)
    a, b = across(pts[:, held].mean(1) - pivot), across(pts[:, swung].mean(1) - pivot)
    return np.degrees(np.arccos(np.clip((a * b).sum(1), -1.0, 1.0)))


def matches_part(name: str, part: str) -> bool:
    """Whether prim ``name`` belongs to the GT part mapped to ``part``: the same path, or a match
    of a pattern such as ``/Asset/Links/coil_segment_*`` for a part built from many links (a rod)."""
    return name == part or ("*" in part and fnmatch.fnmatchcase(name, part))


def part_points(traj: Trajectory, part: str) -> np.ndarray | None:
    """World points of one part over time, (T, N, 3): the collider samples of every rigid body
    and the surface points of every deformable a pattern matches (a slipper's rigid sole and
    soft upper: the upper was left out, so pressing it measured no give)."""
    chunks = []
    bodies = [i for i, name in enumerate(traj.body_names) if matches_part(name, part)]
    if bodies:
        mask = np.isin(traj.body_point_index, bodies)
        chunks.append(body_points_world(traj, mask) if mask.any() else traj.body_pos[:, bodies])
    chunks += [t.surface_points for t in traj.deformables if matches_part(t.name, part)]
    return np.concatenate(chunks, axis=1) if chunks else None


def _others_com(traj: Trajectory, part: str) -> np.ndarray:
    """Centre of every point of the asset except ``part``, (T, 3)."""
    total, count = np.zeros((len(traj.time_s), 3)), 0
    if len(traj.body_point_local):
        bodies = [i for i, name in enumerate(traj.body_names) if matches_part(name, part)]
        keep = ~np.isin(traj.body_point_index, bodies)
        if keep.any():
            points = _BodyPoints(traj, keep)
            for s in _slabs(*points.shape[:2]):
                total[s] += points[s].sum(1)
            count += int(keep.sum())
    for t in traj.deformables:
        if not matches_part(t.name, part) and t.surface_points.shape[1]:
            total += t.surface_points.sum(1)
            count += t.surface_points.shape[1]
    return total / count if count else np.full((len(traj.time_s), 3), np.nan)


def _index_at(times: np.ndarray, t: float) -> int:
    return min(int(np.searchsorted(times, t - 1e-9)), len(times) - 1)


def daily_observations(
    traj: Trajectory, probe: Probe, action: dict[str, Any], inventory: dict[str, Any] | None = None
) -> dict[str, Any]:
    """The daily actions (actions.py): how the acted-on part and the rest of the asset moved."""
    times = traj.time_s
    part = action.get("target_part")
    pts = part_points(traj, part) if part else None
    settle = float(probe.params.get("settle_s", 1.0))
    start = _index_at(times, settle)
    out: dict[str, Any] = {"daily_action": action.get("gt", {}).get("action")}
    if probe.id == "squeeze":
        from ._physx_press import SCHEDULE, yaw_turn

        if pts is None:
            return out | {"daily_observations": f"unavailable: no trajectory for {part}"}
        first = _index_at(times, SCHEDULE[1][0])
        axis = action.get("squeeze_axis", "z")
        if axis == "z":
            height = pts[..., 2].max(1) - pts[..., 2].min(1)
        else:
            # A side pinch: the part's width across the pinch over the middle half of its height
            # at the end of the settle, followed point by point, across the pinch's own frame.
            pts = pts @ yaw_turn(float(action.get("squeeze_yaw_deg", 0.0)))
            z = pts[first, :, 2]
            bottom, span = float(z.min()), float(z.max() - z.min())
            band = (z >= bottom + 0.25 * span) & (z <= bottom + 0.75 * span)
            k = "xyz".index(axis)
            height = pts[:, band, k].max(1) - pts[:, band, k].min(1)
        before = float(height[first])
        hold = (times >= SCHEDULE[2][0] + 0.2) & (times <= SCHEDULE[3][0] - 0.1)
        out |= {
            "squeeze_axis": axis,
            "part_height_before_mm": 1000 * before,
            "squeeze_compression_share": float(1 - height[hold].mean() / before)
            if hold.any() and before > 0
            else None,
            "squeeze_recovery_share": float(height[-1] / before) if before > 0 else None,
            "squeeze_hold_force_n": float(traj.probe_force_n[hold].mean())
            if hold.any() and traj.probe_force_n.size
            else None,
        }
        return out
    if probe.id == "place_in" and action.get("receiver", {}).get("kind") == "container":
        block = traj.grip_pos
        low, high = (
            np.asarray(action["receiver"]["low_m"]),
            np.asarray(action["receiver"]["high_m"]),
        )
        end = block[-1]
        inside = bool(
            np.all(end[:2] >= low[:2]) and np.all(end[:2] <= high[:2]) and end[2] <= high[2]
        )
        return out | {
            "block_final_m": end.tolist(),
            "block_inside_container": inside,
            "block_height_above_container_floor_mm": float(1000 * (end[2] - low[2])),
        }
    if pts is None or part is None:
        return out | {"daily_observations": f"unavailable: no trajectory for {part}"}
    if probe.id == "stretch":
        # The part's two ends as the settle left them (actions.stretch_ends), followed point by
        # point: how much longer it is while held, and how much of that it keeps once let go.
        ends = action["stretch"]
        direction = np.asarray(ends["direction"], dtype=float)
        along = (pts[start] - pts[start].mean(0)) @ direction
        span, share = float(along.max() - along.min()), float(ends["end_share"])
        near, far = along <= along.min() + share * span, along >= along.max() - share * span
        pinned, pulled = pts[:, near].mean(1), pts[:, far].mean(1)
        length = np.linalg.norm((pulled - pinned)[:, :2], axis=1)
        # The held stretch is read before the hands bring the ends back (hold_end_s).
        release = float(action.get("hold_end_s") or action["release_s"])
        hold = (times >= release - 0.5) & (times <= release)
        before, held = float(length[start]), float(length[hold].mean())
        gained = held - before
        return out | {
            "stretch_length_before_mm": 1000 * before,
            "stretch_length_held_mm": 1000 * held,
            "stretch_length_final_mm": 1000 * float(length[-1]),
            "stretch_share": gained / before if before > 0 else None,
            "stretch_kept_share": float(length[-1] - before) / gained if gained > 0 else None,
            "stretch_pinned_drift_mm": 1000
            * float(np.linalg.norm(pinned[start:] - pinned[start], axis=1).max()),
        }
    centroid = pts.mean(1)
    others = _others_com(traj, part)
    release_s = action.get("release_s")
    at_release = _index_at(times, float(release_s)) if release_s is not None else len(times) - 1
    path = np.array([w[1:] for w in action.get("path") or [[0, 0, 0, 0]]], dtype=float)
    commanded = float(np.linalg.norm(path, axis=1).max())
    moved = centroid - centroid[start]
    rest_moved = others - others[start]
    out["commanded_grip_travel_m"] = commanded
    if probe.id == "pull":
        direction = np.asarray(action["direction"])
        along = float(moved[at_release] @ direction)
        out["pulled_part_centroid_travel_m"] = along
        soft = any(matches_part(track.name, part) for track in traj.deformables)
        if soft and traj.grip_pos is not None and len(traj.grip_pos):
            # A deformable part follows where the hand holds it: a 10 cm pull moves the material
            # within 10 cm of the hand, not a whole skirt by its tie (the tie moved
            # 0.1 m, the skirt's centroid 8 mm). Whether the far end comes is rest_* and
            # drags_body; a part bonded beside the hand still stays behind.
            reach = np.linalg.norm(pts[start] - traj.grip_pos[start], axis=1) <= commanded
            out["pulled_reach_nodes"] = int(reach.sum())
            along = (
                float((pts[at_release, reach] - pts[start, reach]).mean(0) @ direction)
                if reach.any()
                else 0.0
            )
        out |= {
            "pulled_part_travel_m": along,
            "pulled_follow_share": along / commanded if commanded > 0 else None,
            "rest_of_asset_travel_m": float(np.linalg.norm(rest_moved[at_release]))
            if np.isfinite(rest_moved).all()
            else None,
        }
    elif probe.id == "open_close" and action.get("bend"):
        # One deformable folded in two: the opening angle the swung leaf gains, as a share of the
        # commanded swing; the held leaf is the base.
        bend = action["bend"]
        opening = bend_opening_deg(pts, bend)
        goal = math.degrees(float(action["commanded"]["travel"]))
        gained = opening - opening[start]
        held = pts[:, bend_sides(pts[0], bend)[0]].mean(1)
        out |= {
            "operated_opening_start_deg": float(opening[start]),
            "operated_opening_peak_deg": float(opening[start : at_release + 1].max()),
            "operated_opening_final_deg": float(opening[-1]),
            "operated_reach_share": float(gained[start : at_release + 1].max() / goal),
            "operated_final_share": float(gained[-1] / goal),
            "base_travel_max_m": float(np.linalg.norm(held[start:] - held[start], axis=1).max()),
            "joint_kind": "bend",
        }
    elif probe.id == "open_close":
        relative = moved - (rest_moved if np.isfinite(rest_moved).all() else 0.0)
        peak = float(np.linalg.norm(relative, axis=1)[start : at_release + 1].max())
        reach = peak / commanded if commanded > 0 else None
        final = float(np.linalg.norm(relative[-1]) / commanded) if commanded > 0 else None
        command = action.get("commanded", {})
        joint = command.get("joint")
        if command.get("joint_q") and joint in traj.dof_names and traj.dof_pos.size:
            # Along the joint the action drives, as a share of the commanded joint travel: a
            # door's centroid moves less than its handle, a blade's more.
            goal = float(command["joint_q"])
            q = traj.dof_pos[:, traj.dof_names.index(joint)]
            along = (q - q[start]) * np.sign(goal)
            reach = float(along[start : at_release + 1].max() / abs(goal))
            final = float(abs(q[-1] - q[start]) / abs(goal))
            out["operated_joint_travel"] = float(along[start : at_release + 1].max())
        base_moved = rest_moved
        base = command.get("base")
        if base in traj.body_names and len(traj.body_point_local):
            # The body the operated part turns or slides on, which the other hand holds: a
            # folding walker's other links swing with the fold, so the rest of the asset moves
            # while the frame the hinge sits on stays put.
            mask = traj.body_point_index == traj.body_names.index(base)
            if mask.any():
                points = _BodyPoints(traj, mask)
                centre = np.concatenate([points[s].mean(1) for s in _slabs(*points.shape[:2])])
                base_moved = centre - centre[start]
        out |= {
            "operated_part_relative_travel_m": peak,
            "operated_reach_share": reach,
            "base_travel_max_m": float(np.linalg.norm(base_moved, axis=1).max())
            if np.isfinite(base_moved).all()
            else None,
            "operated_final_relative_m": float(np.linalg.norm(relative[-1])),
            "operated_final_share": final,
            "joint_kind": command.get("kind"),
            # Opening needs a part that moves on a joint; an asset without one (parts only
            # attached or welded) cannot open however its points move.
            "asset_movable_joints": sum(
                j.get("type") != "PhysicsFixedJoint" for j in (inventory or {}).get("joints", [])
            ),
        }
    elif probe.id == "hang":
        bar = np.asarray(action["bar_center_m"])
        radius = float(probe.params["bar_radius_m"])
        axis = next(
            (p.get("axis", "Y") for p in action.get("props", []) if p["kind"] == "bar"), "Y"
        )
        k = 1 if axis == "X" else 0  # the horizontal axis across the bar
        gap = np.sqrt((pts[..., k] - bar[k]) ** 2 + (pts[..., 2] - bar[2]) ** 2) - radius
        com = center_of_mass(traj)
        size = float(action.get("asset_size_m") or 0.1)
        # The whole asset at the end: whichever part bears on the bar (a
        # lanyard's cable loop, not the crimp sleeve declared as the hang part below it), and its
        # lowest point over the table. Of separate pieces (a pair of briefs, inventory
        # components) only the piece hung: the other lies where it was and may fall.
        piece = next(
            (
                set(c)
                for c in (inventory or {}).get("components") or []
                if action.get("hung_by") in c
            ),
            None,
        )
        hung_points = None
        if piece is not None and traj.body_names:
            hung_points = np.isin(np.asarray(traj.body_names)[traj.body_point_index], sorted(piece))
        end_points = [body_points_world(traj, hung_points)[-1]] if traj.body_names else []
        end_points += [
            d.surface_points[-1] for d in traj.deformables if piece is None or d.name in piece
        ]
        last = np.concatenate([f for f in end_points if len(f)]) if end_points else pts[-1]
        asset_gap = np.sqrt((last[:, k] - bar[k]) ** 2 + (last[:, 2] - bar[2]) ** 2) - radius
        dt = float(times[-1] - times[-2]) if len(times) > 1 else 0.0
        out |= {
            "hang_asset_bar_gap_final_m": float(asset_gap.min()),
            "hang_asset_lowest_final_m": float(last[:, 2].min()),
            "hang_com_speed_final_m_s": float(np.linalg.norm(com[-1] - com[-2]) / dt)
            if dt > 0
            else 0.0,
            "hang_part_bar_gap_final_m": float(gap[-1].min()),
            "hang_com_below_bar_m": float(bar[2] - com[-1, 2]),
            "hang_com_below_bar_share": float((bar[2] - com[-1, 2]) / size),
            "hang_lowest_final_m": float(min(pts[-1, :, 2].min(), com[-1, 2])),
        }
    elif probe.id == "place_in":
        receiver = action["receiver"]
        center = np.asarray(receiver["center_m"])
        com = center_of_mass(traj)
        out |= {
            "placed_offset_from_plate_m": float(np.linalg.norm(com[-1, :2] - center[:2])),
            "placed_lowest_above_plate_mm": float(1000 * (pts[-1, :, 2].min() - receiver["top_m"])),
        }
    elif probe.id == "turn_page":
        # How far the page lies from the vertical plane through its bound edge, signed, at the
        # end of the settle and at the end: -1 of it is turned flat onto the other side.
        point = np.asarray(action["hinge_point_m"])
        axis = np.asarray(action["hinge_axis"])
        side = np.cross(axis, [0.0, 0.0, 1.0])
        side /= np.linalg.norm(side)

        def lean(k: int) -> float:
            return float(((pts[k] - point) @ side).mean())

        before, after = lean(start), lean(len(times) - 1)
        out |= {
            "page_lean_before_m": before,
            "page_lean_final_m": after,
            "page_turned_share": -after / before if abs(before) > 1e-6 else None,
        }
    elif probe.id == "fold":

        def area(k: int) -> float:
            span = pts[k, :, :2].max(0) - pts[k, :, :2].min(0)
            return float(span[0] * span[1])

        def length(k: int) -> float:
            along = pts[k, :, int(action.get("fold_axis", 0))]
            return float(along.max() - along.min())

        out |= {
            "fold_area_share": area(len(times) - 1) / area(start) if area(start) > 0 else None,
            # A fold halves the cloth along the axis it is folded across, flat or bunched.
            "fold_length_share": length(len(times) - 1) / length(start)
            if length(start) > 0
            else None,
            "fold_height_final_mm": float(1000 * (pts[-1, :, 2].max() - pts[-1, :, 2].min())),
        }
    if traj.joint_names:
        # A prismatic joint's anchors part by its travel; only the other joints say whether the
        # asset holds together.
        slides = {
            j["path"]
            for j in (inventory or {}).get("joints", [])
            if j.get("type") == "PhysicsPrismaticJoint"
        }
        keep = [k for k, name in enumerate(traj.joint_names) if name not in slides]
        if keep:
            sep = joint_separation_m(traj)[start:, keep]
            out["joint_separation_max_mm_during_action"] = float(1000 * sep.max())
    return out
