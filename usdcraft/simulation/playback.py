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

"""Turn one eval run (``usdcraft.simulation.eval``) into the Viewer's playback format.

A run directory holds ``traj.npz`` (``eval/trajectory.py``), ``input.json`` and ``run.json``.
:func:`convert_run` writes two files the Viewer streams to the browser:

- ``playback.json``: format, scenario, timing, engine versions, the run's status and scalar
  observations, the table, and one entry per track, each naming its arrays in ``playback.bin``;
- ``playback.bin``: little-endian blocks, each 4-byte aligned, described by
  ``{"offset", "dtype", "shape"}`` (``dtype`` ``float32``, ``int16`` or ``uint32``).

Everything is in the **asset frame** (the frame of the record's ``model.usdz`` and of the
Viewer's model, Z up, metres): the eval's world pose of the asset, its ``placement``, is taken
off, so frame 0 is the authored rest and the table top lies at ``table.center_m``.

Tracks:

- ``bodies``: every rigid body by its path below the default prim (``Links/<identifier>``),
  position (F, 3) and quaternion (F, 4, x y z w) as float32.
- ``deformables``: the simulation nodes (F, N, 3) quantized to int16 per axis
  (``origin + (q + 32767) * scale``), and the render meshes the Viewer draws for the part
  (``Visuals`` meshes when present, else the surface mesh or the volume's ``Visual``, plus
  ``Decorations``), each with its rest points (M, 3) float32 and how it follows the nodes:
  ``barycentric`` (position = sum of weights x nodes: the rest tetrahedra, or the nodes themselves
  when the mesh is the simulation mesh) or ``offset`` (position = rest + sum of weights x node
  displacement: a surface's display shell or decoration, by its four nearest rest nodes). This
  is the RTX replay video's embedding (``eval/embedding.py``). The browser matches its loaded
  vertices to the rest points by position.
- ``liquids``: particle positions (F, P, 3), int16 like the nodes, when the run recorded them.
- ``grip``: the grip point (F, 3) float32 of a probe that holds a part with a hand.
- ``fixtures``: what the test puts beside the asset, as the RTX replay video draws it
  (``eval/_replay_video.py``): the cloth_drape sphere, a bar or plate, a dropped block, squeeze
  plates, the pour tray and stretch's second hand. Each is a ``box`` (``size_m``), ``sphere``
  (``radius_m``) or ``cylinder`` (``radius_m``, ``height_m``, along its local Z) with a colour, an
  opacity and an orientation, at a fixed ``position_m`` or a ``position`` track (F, 3).
- ``rest_copy``: liquid_carry_pour's resting copy of the asset (copy A), as a pose of the model.

Frames are the trajectory's samples, thinned to at most ``max_fps`` and, when the file would
pass ``budget_bytes``, further until it fits (never below 10 fps). Non-finite samples repeat the
previous frame, and positions are clamped to 20 m around the asset so one runaway node cannot
spoil the int16 precision of a whole track.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from usdcraft.simulation.eval.embedding import nearest_node_embedding, tetrahedral_embedding
from usdcraft.simulation.eval.trajectory import Trajectory

PLAYBACK_FORMAT = "usdcraft.sim_playback.v1"
PLAYBACK_JSON = "playback.json"
PLAYBACK_BIN = "playback.bin"
MAX_FPS = 30.0
MIN_FPS = 10.0
BUDGET_BYTES = 30_000_000
# A render mesh with the simulation node count is the simulation mesh when every point lies on
# its node within this distance.
DIRECT_TOLERANCE_M = 1e-4
CLAMP_M = 20.0
TABLE_SIZE_M = 2.0
_INT16_SPAN = 65534.0


@dataclass
class _Blocks:
    """The binary blocks of one playback file, 4-byte aligned."""

    parts: list[bytes] = field(default_factory=list)
    size: int = 0

    def add(self, array: np.ndarray, dtype: str) -> dict[str, Any]:
        data = np.ascontiguousarray(array, dtype=np.dtype(dtype).newbyteorder("<"))
        offset = self.size
        raw = data.tobytes()
        self.parts.append(raw)
        self.size += len(raw)
        pad = (-self.size) % 4
        if pad:
            self.parts.append(b"\0" * pad)
            self.size += pad
        return {"offset": offset, "dtype": dtype, "shape": list(data.shape)}

    def quantized(self, positions: np.ndarray) -> dict[str, Any]:
        """(F, N, 3) positions as int16 per axis with their origin and scale."""
        origin = positions.reshape(-1, 3).min(0) if positions.size else np.zeros(3)
        extent = positions.reshape(-1, 3).max(0) - origin if positions.size else np.zeros(3)
        scale = np.where(extent > 0, extent / _INT16_SPAN, 1e-9)
        q = np.rint((positions - origin) / scale) - 32767.0
        block = self.add(np.clip(q, -32767, 32767), "int16")
        return block | {"origin": origin.tolist(), "scale": scale.tolist()}

    def write(self, path: Path) -> None:
        with path.open("wb") as handle:
            for part in self.parts:
                handle.write(part)


def _quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Hamilton product of xyzw quaternions, broadcasting."""
    ax, ay, az, aw = np.moveaxis(a, -1, 0)
    bx, by, bz, bw = np.moveaxis(b, -1, 0)
    return np.stack(
        [
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
            aw * bw - ax * bx - ay * by - az * bz,
        ],
        -1,
    )


def _quat_matrix(q: np.ndarray) -> np.ndarray:
    x, y, z, w = q / np.linalg.norm(q)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


@dataclass(frozen=True)
class Placement:
    """The eval's pose of the asset frame in its world: ``world = R @ asset + t``."""

    translation: np.ndarray
    quaternion_xyzw: np.ndarray

    @classmethod
    def from_input(cls, spec: dict[str, Any]) -> Placement:
        placed = spec.get("placement") or {}
        translation = np.asarray(placed.get("translation_m") or (0.0, 0.0, 0.0), dtype=float)
        orientation = placed.get("orientation_xyzw")
        quat = np.asarray(orientation or (0.0, 0.0, 0.0, 1.0), dtype=float)
        return cls(translation, quat / np.linalg.norm(quat))

    @property
    def rotation(self) -> np.ndarray:
        return _quat_matrix(self.quaternion_xyzw)

    def points_to_asset(self, points: np.ndarray) -> np.ndarray:
        # Row vectors: (p - t) @ R is R^T (p - t).
        return (np.asarray(points, dtype=float) - self.translation) @ self.rotation

    def quats_to_asset(self, quats: np.ndarray) -> np.ndarray:
        inverse = self.quaternion_xyzw * np.array([-1.0, -1.0, -1.0, 1.0])
        return _quat_mul(np.broadcast_to(inverse, quats.shape), quats)


def _forward_fill(track: np.ndarray) -> np.ndarray:
    """Replace each non-finite sample of a (F, ...) track with the previous finite one."""
    out = np.array(track, dtype=float)
    for f in range(len(out)):
        bad = ~np.isfinite(out[f])
        if bad.any():
            out[f][bad] = out[f - 1][bad] if f else 0.0
    return out


def _frame_indices(time_s: np.ndarray, stride: int) -> np.ndarray:
    indices = np.arange(0, len(time_s), stride)
    if indices[-1] != len(time_s) - 1:
        indices = np.append(indices, len(time_s) - 1)
    return indices


def _sample_rate(time_s: np.ndarray) -> float:
    if len(time_s) < 2:
        return MAX_FPS
    step = float(np.median(np.diff(time_s)))
    return 1.0 / step if step > 0 else MAX_FPS


def _rel(path: str, prefix: str) -> str:
    return path[len(prefix) :].lstrip("/") if path.startswith(prefix) else path.lstrip("/")


@dataclass
class RenderMesh:
    path: str  # below the deformable's prim
    rest_points: np.ndarray  # (M, 3) asset frame


def render_meshes(stage: Any, part_path: str, kind: str) -> list[RenderMesh]:
    """The meshes the Viewer draws for one deformable part (``usdDeformableVisuals`` and the
    ``Visuals`` scope in ``useUrdfLoader.ts``), with their rest points in the stage frame."""
    from pxr import Usd, UsdGeom

    part = stage.GetPrimAtPath(part_path)
    if not part or not part.IsValid():
        return []
    roots: list[Any] = []
    visuals = part.GetChild("Visuals")
    if visuals and visuals.IsValid():
        roots.append(visuals)
    else:
        if part.IsA(UsdGeom.Mesh):
            roots.append(part)
        else:
            body = part.GetChild("simulation" if kind == "surface" else "Visual")
            if body and body.IsValid():
                roots.append(body)
        decorations = part.GetChild("Decorations")
        if decorations and decorations.IsValid():
            roots.append(decorations)
    cache = UsdGeom.XformCache(Usd.TimeCode.Default())
    out: list[RenderMesh] = []
    for root in roots:
        prims = [root] if root == part else list(Usd.PrimRange(root))
        for prim in prims:
            if not prim.IsA(UsdGeom.Mesh):
                continue
            raw = UsdGeom.Mesh(prim).GetPointsAttr().Get()
            if not raw:
                continue
            local = np.asarray(raw, dtype=float).reshape(-1, 3)
            matrix = np.asarray(cache.GetLocalToWorldTransform(prim), dtype=float)
            points = local @ matrix[:3, :3] + matrix[3, :3]
            out.append(RenderMesh(_rel(str(prim.GetPath()), part_path), points))
    return out


def follow(
    mesh_points: np.ndarray, rest_nodes: np.ndarray, tetrahedra: np.ndarray | None
) -> tuple[str, np.ndarray, np.ndarray]:
    """How a render mesh follows the nodes: ``(kind, indices, weights)``; see the module text."""
    if len(mesh_points) == len(rest_nodes):
        if float(np.abs(mesh_points - rest_nodes).max(initial=0.0)) <= DIRECT_TOLERANCE_M:
            index = np.arange(len(mesh_points))[:, None]
            return "barycentric", index, np.ones((len(mesh_points), 1))
    if tetrahedra is not None and len(tetrahedra):
        indices, weights = tetrahedral_embedding(mesh_points, rest_nodes, tetrahedra)
        return "barycentric", indices, weights
    indices, weights = nearest_node_embedding(mesh_points, rest_nodes, 4)
    return "offset", indices, weights


def _scalar_observations(observations: Any) -> dict[str, Any]:
    out: dict[str, Any] = {}
    if not isinstance(observations, dict):
        return out
    for key, value in observations.items():
        if isinstance(value, bool | str) or value is None:
            out[key] = value
        elif isinstance(value, int | float):
            out[key] = value if math.isfinite(float(value)) else None
    return out


GREY_RGB = (0.35, 0.36, 0.38)
TRAY_RGB = (0.92, 0.92, 0.9)
BLOCK_RGB = (0.8, 0.2, 0.15)
SQUEEZE_RGB = (0.85, 0.75, 0.35)
PRESS_RGB = (0.75, 0.55, 0.2)
MARKER_RGB = (0.82, 0.2, 0.08)
# Plates are drawn see-through so the part they press stays visible.
PLATE_OPACITY = 0.3
_AXES = {"X": (1.0, 0.0, 0.0), "Y": (0.0, 1.0, 0.0), "Z": (0.0, 0.0, 1.0)}


def _yaw_quat(yaw_deg: float) -> np.ndarray:
    half = math.radians(yaw_deg) / 2
    return np.array([0.0, 0.0, math.sin(half), math.cos(half)])


def _z_to(axis: str) -> np.ndarray:
    """The rotation taking local +Z to the world axis ``axis`` (a cylinder's)."""
    target = _AXES.get(str(axis).upper(), _AXES["Z"])
    if target == _AXES["Z"]:
        return np.array([0.0, 0.0, 0.0, 1.0])
    # A quarter turn about the axis perpendicular to both.
    perpendicular = np.cross((0.0, 0.0, 1.0), target)
    half = math.pi / 4
    return np.array([*(perpendicular * math.sin(half)), math.cos(half)])


@dataclass
class Fixture:
    """One fixture in the eval world; ``track`` (F, 3) when it moves, else ``position``."""

    name: str
    shape: str
    color: tuple[float, float, float]
    position: np.ndarray | None = None
    track: np.ndarray | None = None
    orientation: np.ndarray = field(default_factory=lambda: np.array([0.0, 0.0, 0.0, 1.0]))
    size: dict[str, Any] = field(default_factory=dict)
    opacity: float = 1.0


def fixtures(
    spec: dict[str, Any], record: dict[str, Any], trajectory: Trajectory
) -> tuple[list[Fixture], bool]:
    """The fixtures of a run in the eval world, and whether its grip track is a hand (drawn as
    the grip point) rather than a block, a plate or liquid_carry_pour's hidden hand."""
    probe = spec.get("probe") or {}
    params = probe.get("params") or {}
    action = spec.get("action") or {}
    grip = trajectory.grip_pos if len(trajectory.grip_pos) else None
    out: list[Fixture] = []
    hand = grip is not None
    if probe.get("id") == "cloth_drape" and "sphere_center_m" in params:
        out.append(
            Fixture(
                "sphere",
                "sphere",
                GREY_RGB,
                position=np.asarray(params["sphere_center_m"], dtype=float),
                size={"radius_m": float(params["sphere_radius_m"])},
            )
        )
    for k, prop in enumerate(action.get("props") or []):
        center = np.asarray(prop["center_m"], dtype=float)
        if prop["kind"] in ("bar", "plate"):
            bar = prop["kind"] == "bar"
            out.append(
                Fixture(
                    prop["kind"],
                    "cylinder",
                    GREY_RGB if bar else TRAY_RGB,
                    position=center,
                    orientation=_z_to(prop.get("axis", "Y") if bar else "Z"),
                    size={
                        "radius_m": float(prop["radius_m"]),
                        "height_m": float(prop.get("length_m") or prop["height_m"]),
                    },
                )
            )
        elif prop["kind"] == "block" and grip is not None:
            # The trajectory's grip is the dropped block's centre.
            hand = False
            out.append(
                Fixture(
                    f"block{k}",
                    "box",
                    BLOCK_RGB,
                    track=grip,
                    size={"size_m": [float(prop["size_m"])] * 3},
                )
            )
    if action.get("kind") == "liquid":
        hand = False
        for k, (center, extent) in enumerate((action.get("tray") or {}).get("boxes") or []):
            out.append(
                Fixture(
                    f"tray{k}",
                    "box",
                    TRAY_RGB,
                    position=np.asarray(center, dtype=float),
                    size={"size_m": [float(e) for e in extent]},
                )
            )
    press = spec.get("press") or {}
    if probe.get("id") == "squeeze" and press and grip is not None:
        hand = False
        out.extend(_squeeze_plates(spec, record, trajectory))
    if len(trajectory.anchor_pos) and hand:
        # stretch's second hand at the other end.
        out.append(
            Fixture(
                "anchor",
                "sphere",
                MARKER_RGB,
                track=trajectory.anchor_pos,
                size={"radius_m": GRIP_MARKER_RADIUS_M},
            )
        )
    return out, hand


GRIP_MARKER_RADIUS_M = 0.008


def _squeeze_plates(
    spec: dict[str, Any], record: dict[str, Any], trajectory: Trajectory
) -> list[Fixture]:
    """squeeze's plates where the PhysX worker authors them: from above one plate at the grip
    track; from the sides the first plate at the grip track and the second moved by the same
    travel past its planned approach (``_replay_video.squeeze_plates``)."""
    from usdcraft.simulation.eval._physx_press import (
        APPROACH_S,
        AXES,
        PLATE_THICKNESS_M,
        SCHEDULE,
        yaw_turn,
    )

    press = spec["press"]
    grip = _forward_fill(trajectory.grip_pos)
    axis = str(press.get("axis", "z"))
    if axis == "z":
        sx, sy = press["size_xy_m"]
        return [
            Fixture(
                "plate",
                "box",
                PRESS_RGB,
                track=grip,
                size={"size_m": [float(sx), float(sy), PLATE_THICKNESS_M]},
                opacity=PLATE_OPACITY,
            )
        ]
    planned = (record.get("press") or {}).get("planned") or {}
    approach = planned.get("approach_m") or [0.0, 0.0]
    k = AXES[axis]
    yaw = float(press.get("frame_yaw_deg", 0.0))
    turn = yaw_turn(yaw)
    gap = float(press["gap_m"])
    size = [float(v) for v in press["size_m"]]
    size[k] = PLATE_THICKNESS_M
    first = np.asarray(press["center_m"], dtype=float)
    second = first.copy()
    first[k] = float(press["part_low_m"]) - gap - PLATE_THICKNESS_M / 2
    second[k] = float(press["part_high_m"]) + gap + PLATE_THICKNESS_M / 2
    other = np.empty_like(grip)
    for f, (t, plate0) in enumerate(zip(trajectory.time_s, grip, strict=True)):
        ramp = float(np.clip((t - SCHEDULE[1][0]) / APPROACH_S, 0.0, 1.0))
        travel = float((plate0 @ turn)[k] - first[k])
        moved = second.copy()
        moved[k] = second[k] - (travel + (approach[1] - approach[0]) * ramp)
        other[f] = moved @ turn.T
    orientation = _yaw_quat(yaw)
    return [
        Fixture(
            f"plate{i}",
            "box",
            SQUEEZE_RGB,
            track=track,
            orientation=orientation,
            size={"size_m": size},
            opacity=PLATE_OPACITY,
        )
        for i, track in enumerate((grip, other))
    ]


def _read_json(path: Path) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text())
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def convert_run(
    run_dir: Path,
    render_usd: Path,
    out_dir: Path,
    *,
    max_fps: float = MAX_FPS,
    budget_bytes: int = BUDGET_BYTES,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Write ``playback.json`` and ``playback.bin`` for one run into ``out_dir``; returns the
    JSON document. ``render_usd`` is the record's ``model.usdz`` (the Viewer's render file)."""
    from pxr import Usd

    trajectory = Trajectory.load(run_dir / "traj.npz")
    spec = _read_json(run_dir / "input.json")
    record = _read_json(run_dir / "run.json")
    placement = Placement.from_input(spec)
    prefix = str((spec.get("inventory") or {}).get("default_prim") or "")
    stage = Usd.Stage.Open(str(render_usd))
    if stage is None:
        raise ValueError(f"cannot open {render_usd}")
    default = stage.GetDefaultPrim()
    render_root = str(default.GetPath()) if default and default.IsValid() else ""
    kinds = {
        d.get("path"): d.get("kind") for d in (spec.get("inventory") or {}).get("deformables", [])
    }

    time_s = np.asarray(trajectory.time_s, dtype=float)
    # Static per-run data first, then the per-frame tracks, so the stride can be chosen to fit.
    bodies_pos = placement.points_to_asset(_forward_fill(trajectory.body_pos))
    bodies_quat = placement.quats_to_asset(_forward_fill(trajectory.body_quat_xyzw))
    if bodies_quat.size:
        bodies_quat /= np.maximum(np.linalg.norm(bodies_quat, axis=-1, keepdims=True), 1e-12)
    anchor = (
        bodies_pos[0].mean(0)
        if bodies_pos.size
        else (
            placement.points_to_asset(trajectory.deformables[0].points[0]).mean(0)
            if trajectory.deformables
            else np.zeros(3)
        )
    )

    def clamp(points: np.ndarray) -> np.ndarray:
        return np.clip(points, anchor - CLAMP_M, anchor + CLAMP_M)

    deformables = []
    for track in trajectory.deformables:
        nodes = clamp(placement.points_to_asset(_forward_fill(track.points)))
        rest = nodes[0]
        meshes = []
        for mesh in render_meshes(
            stage, render_root + "/" + _rel(track.name, prefix), kinds.get(track.name) or "surface"
        ):
            kind, indices, weights = follow(mesh.rest_points, rest, track.tetrahedra)
            meshes.append((mesh, kind, indices, weights))
        deformables.append((track, nodes, meshes))

    liquids = []
    liquid_time = np.asarray(trajectory.liquid_time_s, dtype=float)
    spacing = {
        q.get("particles"): q.get("spacing_m")
        for q in (spec.get("inventory") or {}).get("liquids", [])
    }
    for liquid in trajectory.liquids:
        points = clamp(placement.points_to_asset(_forward_fill(liquid.points)))
        liquids.append((liquid, points))

    fixture_list, hand = fixtures(spec, _read_json(run_dir / "raw.json"), trajectory)
    rate = _sample_rate(time_s)
    stride = max(1, math.ceil(rate / max_fps - 1e-9))

    def estimate(step: int) -> int:
        frames = len(_frame_indices(time_s, step))
        size = frames * (
            4 + 28 * len(trajectory.body_names) + (12 if len(trajectory.grip_pos) else 0)
        )
        for _, nodes, meshes in deformables:
            size += frames * nodes.shape[1] * 6
            size += sum(m.rest_points.size * 4 + idx.size * 8 for m, _, idx, _ in meshes)
        size += sum(frames * points.shape[1] * 6 for _, points in liquids)
        size += sum(frames * 12 for f in fixture_list if f.track is not None)
        return size

    while estimate(stride) > budget_bytes and rate / (stride + 1) >= MIN_FPS:
        stride += 1
    frames = _frame_indices(time_s, stride)

    blocks = _Blocks()
    document: dict[str, Any] = {
        "format": PLAYBACK_FORMAT,
        "scenario": (record.get("probe") or spec.get("probe") or {}).get("id"),
        "probe": record.get("probe") or spec.get("probe"),
        "status": record.get("status"),
        "failure": record.get("failure"),
        "versions": record.get("versions") or {},
        "grip_target": (record.get("grip") or spec.get("grip") or {}).get("part"),
        "observations": _scalar_observations(record.get("observations")),
        "placement": {
            "translation_m": placement.translation.tolist(),
            "orientation_xyzw": placement.quaternion_xyzw.tolist(),
        },
        "table": {
            "center_m": placement.points_to_asset(np.zeros((1, 3)))[0].tolist(),
            "normal": (np.array([0.0, 0.0, 1.0]) @ placement.rotation).tolist(),
            "size_m": float((spec.get("scene") or {}).get("table_size_m") or TABLE_SIZE_M),
        },
        "frame_count": len(frames),
        "duration_s": float(time_s[frames[-1]] - time_s[0]),
        "fps": rate / stride,
        "source_sample_hz": rate,
        "frames": blocks.add(time_s[frames] - time_s[0], "float32"),
        "bodies": [],
        "deformables": [],
        "liquids": [],
        "grip": None,
        "fixtures": [],
        "rest_copy": None,
    }
    for k, name in enumerate(trajectory.body_names):
        rel = _rel(name, prefix)
        document["bodies"].append(
            {
                "path": rel,
                "name": rel.rsplit("/", 1)[-1],
                "position": blocks.add(bodies_pos[frames, k], "float32"),
                "quaternion_xyzw": blocks.add(bodies_quat[frames, k], "float32"),
            }
        )
    for track, nodes, meshes in deformables:
        rel = _rel(track.name, prefix)
        entry: dict[str, Any] = {
            "path": rel,
            "name": rel.rsplit("/", 1)[-1],
            "kind": kinds.get(track.name)
            or ("volume" if track.tetrahedra is not None else "surface"),
            "node_count": int(nodes.shape[1]),
            "nodes": blocks.quantized(nodes[frames]),
            "meshes": [],
        }
        for mesh, kind, indices, weights in meshes:
            entry["meshes"].append(
                {
                    "path": mesh.path,
                    "point_count": len(mesh.rest_points),
                    "follow": kind,
                    "rest_points": blocks.add(mesh.rest_points, "float32"),
                    "indices": blocks.add(indices, "uint32"),
                    "weights": blocks.add(weights, "float32"),
                }
            )
        document["deformables"].append(entry)
    for liquid, points in liquids:
        picks = np.clip(
            np.searchsorted(liquid_time, time_s[frames] - 1e-9), 0, len(liquid_time) - 1
        )
        document["liquids"].append(
            {
                "path": _rel(liquid.name, prefix),
                "container": _rel(liquid.container, prefix) if liquid.container else None,
                "particle_count": int(points.shape[1]),
                "spacing_m": spacing.get(liquid.name),
                "particles": blocks.quantized(points[picks]),
            }
        )
    if len(trajectory.grip_pos) and hand:
        grip = clamp(placement.points_to_asset(_forward_fill(trajectory.grip_pos)))
        document["grip"] = {"position": blocks.add(grip[frames], "float32")}
    for fixture in fixture_list:
        entry = {
            "name": fixture.name,
            "shape": fixture.shape,
            "color": list(fixture.color),
            "opacity": fixture.opacity,
            "orientation_xyzw": placement.quats_to_asset(fixture.orientation[None])[0].tolist(),
            **fixture.size,
        }
        if fixture.track is not None:
            moving = clamp(placement.points_to_asset(_forward_fill(fixture.track)))
            entry["position"] = blocks.add(moving[frames], "float32")
        elif fixture.position is not None:
            entry["position_m"] = placement.points_to_asset(fixture.position[None])[0].tolist()
        else:
            continue
        document["fixtures"].append(entry)
    copy = ((spec.get("action") or {}).get("copies") or {}).get("A")
    if (spec.get("action") or {}).get("kind") == "liquid" and copy:
        quat = np.asarray(copy.get("orientation_xyzw") or (0.0, 0.0, 0.0, 1.0), dtype=float)
        document["rest_copy"] = {
            "translation_m": placement.points_to_asset(
                np.asarray(copy["translation_m"], dtype=float)[None]
            )[0].tolist(),
            "orientation_xyzw": placement.quats_to_asset((quat / np.linalg.norm(quat))[None])[
                0
            ].tolist(),
        }
    document["bin_bytes"] = blocks.size
    if extra:
        document.update(extra)
    out_dir.mkdir(parents=True, exist_ok=True)
    blocks.write(out_dir / PLAYBACK_BIN)
    (out_dir / PLAYBACK_JSON).write_text(json.dumps(document, indent=1, allow_nan=False) + "\n")
    return document
