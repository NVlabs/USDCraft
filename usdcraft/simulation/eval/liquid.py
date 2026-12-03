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

"""liquid_carry_pour, the liquid probe: its plan (launcher), the hand's motion (both workers) and its
observations (metrics).

The protocol: two copies of the asset stand on the table. Copy A rests for the whole run.
Copy B is turned so its declared pour outlet faces +x, where a tray stands, and a hidden hand
holds it at its container's mid height: it settles 1.5 s, is lifted 12 cm while it slides over
the tray's near wall (2 s), swirled two 1.5 cm circles at 1 Hz (2 s), held 0.5 s and tilted 115
degrees about +y over 2 s, so the liquid leaves over the +x rim; the run ends 4.5 s later. An
asset whose ``pour`` interaction declares ``tilt_angle`` (a teapot's spout) is tilted to that
angle instead and held there ``outlet_hold_s`` (6 s), the run ending then: it pours through its
outlet rather than being tipped out over its mouth.

A particle is in its container while, in the container's body frame, it lies inside the
container's rest collider bounds grown by 3 mm. The shares are read at the phase times:

- ``settle_leak_B_rest``: B's particles out at the end of the settle (1.5 s);
- ``held_leak``: B's particles out after the swirl and hold (6.0 s);
- ``settle_leak``: A's particles out at the end (12.5 s);
- ``pour_in_tray``: B's particles in the tray at the end (inside its walls, below their top);
- ``pour_left_in_container``: B's particles still in the container at the end.

The pass rules (``protocol.RESPONSE``: settle_leak <= 0.01, held_leak <= 0.02,
pour_in_tray >= 0.7 for an asset that declares a pour outlet, >= 0.1 when it is poured at its
declared tilt_angle and need not empty) are the probe's response.
"""

# mypy: disable-error-code="import-not-found,import-untyped"
from __future__ import annotations

import json
import math
from typing import Any

import numpy as np

from . import workcell
from .protocol import Probe


def hand_motion(params: dict[str, Any], t: float) -> np.ndarray:
    """The hand's offset from where it holds B at rest and its tilt about +y at time ``t``:
    (dx, dy, dz, tilt radians). Every phase eases in and out (half cosines)."""

    def ease(s: float) -> float:
        return 0.5 - 0.5 * math.cos(math.pi * min(1.0, max(0.0, s)))

    reach, lift = float(params["lift_dx_m"]), float(params["lift_m"])
    t -= float(params["settle_s"])
    if t < 0.0:
        return np.zeros(4)
    lift_phase = float(params["slide_start_s"]) + float(params["slide_s"])
    if t < lift_phase:
        sz = ease(t / float(params["lift_s"]))
        sx = ease((t - float(params["slide_start_s"])) / float(params["slide_s"]))
        return np.array([reach * sx, 0.0, lift * sz, 0.0])
    t -= lift_phase
    swirl = float(params["swirl_s"])
    if t < swirl:
        ramp = float(params["swirl_ramp_s"])
        r = float(params["swirl_radius_m"]) * min(1.0, t / ramp) * min(1.0, (swirl - t) / ramp)
        w = 2.0 * math.pi * float(params["swirl_hz"]) * t
        return np.array([reach + r * math.sin(w), r * (1.0 - math.cos(w)), lift, 0.0])
    t -= swirl
    if t < float(params["hold_s"]):
        return np.array([reach, 0.0, lift, 0.0])
    t -= float(params["hold_s"])
    # A declared tilt_angle replaces the 115 degree tip (motion_params adds it from the plan).
    degrees = params.get("outlet_tilt_deg") or params["tilt_deg"]
    tilt = math.radians(float(degrees)) * ease(t / float(params["tilt_s"]))
    return np.array([reach, 0.0, lift, tilt])


def pour_tilt_deg(default: Any, least_deg: float, most_deg: float) -> float | None:
    """The first ``pour`` interaction's declared ``tilt_angle`` in degrees, clamped to
    [least_deg, most_deg], or None when it declares none."""
    data = (default.GetCustomDataByKey("usdcraft") or {}).get("interactions") if default else None
    for item in json.loads(data) if isinstance(data, str) else data or []:
        if item.get("kind") != "pour":
            continue
        angle = item.get("tilt_angle")
        if angle is None:
            return None
        return min(most_deg, max(least_deg, abs(math.degrees(float(angle)))))
    return None


def pour_yaw_deg(default: Any) -> tuple[float, str]:
    """The turn about +z that brings the asset's declared pour outlet to +x: from the first
    ``pour`` interaction's approach direction in ``customData["usdcraft"]["interactions"]``
    (0 when it is vertical, as the experiment took it), else 0."""
    data = (default.GetCustomDataByKey("usdcraft") or {}).get("interactions") if default else None
    for item in json.loads(data) if isinstance(data, str) else data or []:
        if item.get("kind") != "pour":
            continue
        ax, ay = (item.get("approach") or [0.0, 0.0, 0.0])[:2]
        if math.hypot(ax, ay) <= 1e-6:
            return 0.0, f"pour interaction {item.get('name')} (vertical approach)"
        return round(-math.degrees(math.atan2(ay, ax)), 1), f"pour interaction {item.get('name')}"
    return 0.0, "no pour interaction"


def container_box(
    stage: Any, container: str, meters_per_unit: float = 1.0
) -> tuple[np.ndarray, np.ndarray]:
    """(corners, box): the world corners (meters) of each collider's axis-aligned bounds below
    the container prim, and their bounds in the container's body frame, (2, 3) meters."""
    from pxr import Usd, UsdGeom

    from .inventory import _transform, applied_schemas, body_frame

    cache = UsdGeom.XformCache(Usd.TimeCode.Default())
    bbox = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render", "proxy", "guide"])
    link = stage.GetPrimAtPath(container)
    corners = []
    for prim in Usd.PrimRange(link):
        if "PhysicsCollisionAPI" not in applied_schemas(prim):
            continue
        bound = bbox.ComputeWorldBound(prim).ComputeAlignedRange()
        if bound.IsEmpty():
            continue
        lo, hi = np.array(bound.GetMin()), np.array(bound.GetMax())
        corners.append(
            [[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])]
        )
    if not corners:
        raise ValueError(f"liquid_carry_pour: the container {container} has no collider")
    world = np.concatenate([np.asarray(c, dtype=float) for c in corners])
    local = _transform(world, body_frame(cache, link).GetInverse())
    box = np.stack([local.min(0), local.max(0)]) * meters_per_unit
    return world * meters_per_unit, box


def _yaw_matrix(yaw_deg: float) -> np.ndarray:
    c, s = math.cos(math.radians(yaw_deg)), math.sin(math.radians(yaw_deg))
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def _yaw_quat(yaw_deg: float) -> list[float]:
    half = math.radians(yaw_deg) / 2
    return [0.0, 0.0, math.sin(half), math.cos(half)]


def plan(stage: Any, inv: Any, probe: Probe) -> dict[str, Any]:
    """The run's plan (``input.json`` ``action``): where the two copies stand, the hand point,
    the tray, and each liquid's container with its rest bounds. ``yaw_deg`` in the probe's
    parameters (``--override yaw_deg=90``) replaces the declared pour outlet's turn."""
    from .inventory import rest_points_world

    params = probe.params
    liquids = [q for q in inv.liquids if q.get("container")]
    if not liquids:
        raise ValueError("liquid_carry_pour needs a liquid in a container (inventory liquids)")
    default = stage.GetDefaultPrim()
    yaw, source = pour_yaw_deg(default)
    declared = source != "no pour interaction"
    if "yaw_deg" in params:
        yaw, source = float(params["yaw_deg"]), "--override yaw_deg"
    mpu = inv.meters_per_unit
    tracked, corners = [], []
    for q in liquids:
        world, box = container_box(stage, q["container"], mpu)
        corners.append(world)
        tracked.append({**q, "box_m": box.tolist()})
    turned = np.concatenate(corners) @ _yaw_matrix(yaw).T
    lo, hi = turned.min(0), turned.max(0)
    size = hi - lo
    rest = rest_points_world(stage, inv)
    z = float(params["clearance_m"]) - (inv.lowest_point_z_m or 0.0)

    def place(yaw_deg: float, x: float) -> list[float]:
        """Translation that centres the turned asset's footprint at (x, the asset row)."""
        xy = (rest @ _yaw_matrix(yaw_deg).T)[:, :2] if len(rest) else np.zeros((1, 2))
        centre = (xy.min(0) + xy.max(0)) / 2
        return [x - float(centre[0]), workcell.ASSET_XY_M[1] - float(centre[1]), z]

    spacing = max(
        float(params["copy_spacing_min_m"]),
        float(params["copy_spacing_per_size"]) * float(size[:2].max()),
    )
    at_b = place(yaw, workcell.ASSET_XY_M[0])
    at_a = place(0.0, workcell.ASSET_XY_M[0] - spacing)
    hand = [at_b[0], at_b[1], at_b[2] + 0.5 * float(lo[2] + hi[2])]
    # Over the tray's near wall: 4 cm, and half of whatever the container is wider than 4 cm.
    lift_dx = 0.04 + max(0.0, 0.5 * float(size[0]) - 0.02)
    near = at_b[0] + float(hi[0]) + float(params["tray_gap_m"])
    length, width = (float(v) for v in params["tray_size_m"])
    wall, sheet = float(params["tray_wall_m"]), float(params["tray_sheet_m"])
    y0 = at_b[1]
    boxes = [
        ((near + length / 2, y0, sheet / 2), (length, width, sheet)),
        ((near, y0, wall / 2), (sheet, width, wall)),
        ((near + length, y0, wall / 2), (sheet, width, wall)),
        ((near + length / 2, y0 + width / 2, wall / 2), (length, sheet, wall)),
        ((near + length / 2, y0 - width / 2, wall / 2), (length, sheet, wall)),
    ]
    outlet = pour_tilt_deg(default, float(params["outlet_tilt_min_deg"]), float(params["tilt_deg"]))
    return {
        "kind": "liquid",
        "expect": "holds_and_pours",
        "pour_declared": declared,
        # Poured at the declared tilt_angle through the outlet, else None.
        "outlet_tilt_deg": outlet,
        "yaw_deg": yaw,
        "yaw_source": source,
        "container_size_m": size.round(4).tolist(),
        "copies": {
            "A": {"translation_m": at_a, "orientation_xyzw": _yaw_quat(0.0)},
            "B": {"translation_m": at_b, "orientation_xyzw": _yaw_quat(yaw)},
        },
        "copy_spacing_m": spacing,
        "hand_m": hand,
        "lift_dx_m": lift_dx,
        "tray": {
            "x_m": [near, near + length],
            "y_m": [y0 - width / 2, y0 + width / 2],
            "top_m": wall,
            "boxes": [[list(c), list(e)] for c, e in boxes],
        },
        "liquids": tracked,
    }


def motion_params(spec: dict[str, Any]) -> dict[str, Any]:
    """The probe's parameters with the plan's reach and declared pour angle, as ``hand_motion``
    takes them."""
    action = spec["action"]
    return {
        **spec["probe"]["params"],
        "lift_dx_m": action["lift_dx_m"],
        "outlet_tilt_deg": action.get("outlet_tilt_deg"),
    }


def outlet_duration_s(params: dict[str, Any]) -> float:
    """When a pour held at its declared angle ends: the tilt starts after the settle, lift and
    slide, swirl and hold, takes tilt_s and is held outlet_hold_s."""
    return float(
        params["settle_s"]
        + params["slide_start_s"]
        + params["slide_s"]
        + params["swirl_s"]
        + params["hold_s"]
        + params["tilt_s"]
        + params["outlet_hold_s"]
    )


def inside_container(liquid: Any, margin_m: float) -> np.ndarray:
    """(TL, N) whether each particle lies in its container's rest bounds grown by ``margin_m``,
    in the container's frame at each sample. A non-finite particle is out."""
    from .metrics import rotate

    pose = np.asarray(liquid.container_pose, dtype=float)
    conjugate = pose[:, None, 3:7] * np.array([-1.0, -1.0, -1.0, 1.0])
    local = rotate(conjugate, np.asarray(liquid.points, dtype=float) - pose[:, None, :3])
    lo, hi = np.asarray(liquid.container_box, dtype=float)
    with np.errstate(invalid="ignore"):
        return np.all((local > lo - margin_m) & (local < hi + margin_m), axis=-1)


def observations(traj: Any, probe: Probe, action: dict[str, Any] | None) -> dict[str, Any]:
    """The leak and pour shares at the phase times, and the particles out of each copy's
    containers at every liquid sample (``liquid_out_trace``: [t, out of A, out of B])."""
    if not traj.liquids:
        return {}
    params = probe.params
    times = np.asarray(traj.liquid_time_s, dtype=float)
    margin = float(params["container_margin_m"])
    inside: dict[str, list[Any]] = {"A": [], "B": []}
    points_b = []
    for liquid in traj.liquids:
        inside[liquid.copy].append(inside_container(liquid, margin))
        if liquid.copy == "B":
            points_b.append(np.asarray(liquid.points, dtype=float))
    mask = {
        k: np.concatenate(v, axis=1) if v else np.zeros((len(times), 0), bool)
        for k, v in inside.items()
    }
    count = {k: int(m.shape[1]) for k, m in mask.items()}
    out = {k: (~m).sum(1) for k, m in mask.items()}
    obs: dict[str, Any] = {
        "liquid_particles": count,
        "liquid_container_margin_m": margin,
        "liquid_out_trace": [
            [round(float(t), 2), int(a), int(b)]
            for t, a, b in zip(times, out["A"], out["B"], strict=True)
        ],
    }

    def at(name: str) -> int | None:
        due = times >= float(params["phases_s"][name]) - 1e-6
        return int(np.argmax(due)) if due.any() else None

    def share(copy: str, index: int | None) -> float | None:
        if index is None or not count[copy]:
            return None
        return float(out[copy][index] / count[copy])

    obs["settle_leak_B_rest"] = share("B", at("settle"))
    obs["held_leak"] = share("B", at("held"))
    end = at("pour")
    obs["settle_leak"] = share("A", end)
    tray = (action or {}).get("tray")
    if end is not None and count["B"] and tray:
        final = np.concatenate(points_b, axis=1)[end]
        with np.errstate(invalid="ignore"):
            landed = (
                (final[:, 0] > tray["x_m"][0])
                & (final[:, 0] < tray["x_m"][1])
                & (final[:, 1] > tray["y_m"][0])
                & (final[:, 1] < tray["y_m"][1])
                & (final[:, 2] < tray["top_m"])
            )
        obs["pour_in_tray"] = float(landed.mean())
        obs["pour_left_in_container"] = float(mask["B"][end].mean())
    return obs
