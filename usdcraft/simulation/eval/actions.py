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

"""Daily actions from an object's GT: which probes run, on which part, along which path.

The GT (one JSON per object, method-independent) names parts in words and lists 1-3 daily
actions with their expected response. A part map ties the GT's part
names to this asset's prims (``Links/drawer``; a deformable may add a region: ``Links/towel:edge``,
``:center``, ``:corner`` or ``:top:<m>``). For every action the launcher writes an ``action``
block into the run's input:

* ``path``: the grip's waypoints ``[t, dx, dy, dz]`` in the world frame, offsets from where it
  engages at ``settle_s``; the grip holds the last waypoint and lets go at ``release_s``.
* ``free_rotation``: the grip's hinges stay free once engaged (a door handle turns with its door).
* ``props``: a bar, a plate or a block the scene needs, in the world frame.
* ``press``: the squeeze plate over the target part.
* ``expect`` and the measured part, for the response (Resp%) in metrics.

Geometry is read at rest, after placement; the grip engages where the settle leaves the part, so a
path assumes the settle moves the asset little (it starts 1 mm above the table).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from . import inventory as inventory_module
from . import protocol

# Region of a deformable the grip takes: nodes within this radius of the chosen point, a share
# of the part's size between a pinch and a hand.
REGION_RADIUS_M = 0.02
HAND_RADIUS_M, HAND_SHARE = 0.04, 0.08
# A deformable this flat (height over its larger horizontal side) is a sheet: a towel, a scarf.
SHEET_SHARE = 0.15
# pick: the grip lifts half the asset's size, within these bounds.
LIFT_SHARE, LIFT_MIN_M, LIFT_MAX_M = 0.5, 0.10, 0.40
# open_close that closes (tongs, a trigger, a pump) rather than opens, from the GT's words.
CLOSING_WORDS = ("close", "shut", "press", "squeeze")
CONTAINER_WORDS = ("inside", "into")
# A plug into its socket needs the socket asset (insert_seat with --partner-usd), not yet a daily action.
INSERT_WORDS = ("socket", "port", "slot")


class PreconditionNotMet(ValueError):
    """A test whose starting state this asset cannot meet: the
    asset overlaps a prop at the start, the squeeze plate meets another part first, the fold
    sweeps over a pinned node or a rigid part. The run is set up but not simulated, and is not
    counted as the asset's failure."""


def load_gt(path: Path) -> dict[str, Any]:
    gt = json.loads(path.read_text())
    if "actions" not in gt or "parts" not in gt:
        raise ValueError(f"{path} is not a GT file (no parts or actions)")
    return gt


def plan(gt: dict[str, Any], part_map: dict[str, str]) -> list[tuple[protocol.Probe, dict]]:
    """The probes an object's GT calls for, each with its GT action (and the grasp for pick)."""
    out: list[tuple[protocol.Probe, dict]] = []
    grasp = gt.get("grasp") or {}
    # Every action checks that the parts the GT joins are one piece.
    connections = gt.get("connections") or []
    if grasp.get("target"):
        out.append(
            (protocol.PROBES["pick"], {"action": "pick", **grasp, "connections": connections})
        )
    for action in gt["actions"]:
        probe_id = protocol.DAILY_ACTIONS.get(action["action"])
        if probe_id is None:
            raise ValueError(f"Unknown daily action {action['action']!r}")
        if probe_id == "place_in" and not action.get("target"):
            # An object carried onto a plate is held where the GT's grasp holds it.
            action = {**action, "grasp_target": grasp.get("target")}
        out.append((protocol.PROBES[probe_id], {**action, "connections": connections}))
    if gt.get("mass_g"):
        # The object's real mass (empty, for a container): what the grip can lift and the
        # grasp's mass check go by it. An object sold both full and used up (a toothpaste tube)
        # gives ``mass_range_g``: the grip lifts up to its top and the mass
        # check accepts the whole range.
        span = gt.get("mass_range_g")
        reference = {"reference_mass_kg": (max(span) if span else gt["mass_g"]) / 1000}
        if span:
            reference["reference_mass_range_kg"] = [min(span) / 1000, max(span) / 1000]
        out = [(probe, {**action, **reference}) for probe, action in out]
    for _, action in out:
        target = action.get("target") or action.get("grasp_target")
        if target and target not in part_map and target not in _region_free(part_map):
            raise ValueError(f"GT part {target!r} has no entry in the part map")
    return out


# GT connections that hold two parts together; ``threaded`` (a lace through eyelets, a cap screwed
# on) holds by contact only and is not checked.
JOINED_CONNECTIONS = ("fixed", "hinge", "attached", "sewn", "slide")


def parts_apart(
    inv: inventory_module.Inventory, part_map: dict[str, str], connections: list[dict[str, Any]]
) -> list[list[str]]:
    """The GT connections whose two parts the asset does not join (a keychain
    whose ring is a separate free body is lifted by its figure while the ring stays behind): the
    links each part maps to are not one piece through joints and deformable attachments. A part
    that maps to no simulated link (a static chain) is a piece of its own."""
    from .metrics import matches_part

    nodes = list(inv.rigid_bodies) + [d.path for d in inv.deformables]
    parent = {n: n for n in nodes}

    def find(n: str) -> str:
        while parent[n] != n:
            parent[n] = parent[parent[n]]
            n = parent[n]
        return n

    pairs = [(j.body0, j.body1) for j in inv.joints] + [tuple(p) for p in inv.attachment_pairs]
    for a, b in pairs:
        if a in parent and b in parent:
            parent[find(a)] = find(b)

    def pieces(name: str) -> set[str]:
        mapped = target_spec(part_map, name).partition(":")[0].strip("/")
        pattern = f"{inv.default_prim}/{mapped}"
        return {find(n) for n in nodes if matches_part(n, pattern)} or {"static:" + pattern}

    apart = []
    for c in connections:
        if (
            c.get("type") not in JOINED_CONNECTIONS
            or c["a"] not in part_map
            or c["b"] not in part_map
        ):
            continue
        held = pieces(c["a"]) | pieces(c["b"])
        if len(held) > 1:
            apart.append([c["a"], c["b"]])
    return apart


def _region_free(part_map: dict[str, str]) -> set[str]:
    return {k.partition(":")[0] for k in part_map}


def target_spec(part_map: dict[str, str], name: str | None, default_region: str = "") -> str:
    """The run's ``--target`` string for a GT part: its prim, plus a region for a deformable."""
    if not name:
        raise ValueError("This action needs a target part")
    mapped = part_map[name]
    if ":" in mapped or not default_region:
        return mapped
    return f"{mapped}:{default_region}"


def part_points(
    stage: Any, inv: inventory_module.Inventory, path: str, translation: Any
) -> np.ndarray:
    """World points of one part at rest after placement: a rigid body's collider samples or a
    deformable's rest points; a pattern (``/Asset/Links/coil_segment_*``) takes every rigid body
    and deformable it matches, as for a rod's links."""
    from pxr import Usd, UsdGeom

    from .metrics import matches_part

    shift = np.asarray(translation, dtype=float)
    if "*" in path:
        members = [p for p in inv.rigid_bodies if matches_part(p, path)]
        members += [d.path for d in inv.deformables if matches_part(d.path, path)]
        if not members:
            raise ValueError(f"{path} matches no rigid body or deformable")
        return np.concatenate([part_points(stage, inv, p, translation) for p in members])
    if path in inv.rigid_bodies:
        cache = UsdGeom.XformCache(Usd.TimeCode.Default())
        local = inventory_module.body_points(stage, inv).get(path)
        if local is None:
            raise ValueError(f"{path} has no colliders")
        frame = np.asarray(
            inventory_module.body_frame(cache, stage.GetPrimAtPath(path)), dtype=float
        )
        mpu = inv.meters_per_unit
        return (local @ frame[:3, :3] + frame[3, :3] * mpu) + shift
    deformable = next((d for d in inv.deformables if d.path == path), None)
    if deformable is None:
        raise ValueError(f"{path} is neither a rigid body nor a deformable")
    return inventory_module.deformable_rest_points(stage, deformable, inv.meters_per_unit) + shift


def grip_radius(points: np.ndarray) -> float:
    """The radius of the region a grip takes on a deformable of these points."""
    size = float((points.max(0) - points.min(0)).max())
    return float(np.clip(HAND_SHARE * size, REGION_RADIUS_M, HAND_RADIUS_M))


def sized_lift(probe: protocol.Probe, asset: np.ndarray) -> protocol.Probe:
    """pick sized to the asset (world points at rest): lift half its size, then hold 3 s."""
    import dataclasses

    params = probe.params
    size = float((asset.max(0) - asset.min(0)).max())
    lift = float(np.clip(LIFT_SHARE * size, LIFT_MIN_M, LIFT_MAX_M))
    duration = float(params["settle_s"]) + lift / float(params["lift_speed_m_s"]) + 3.0
    return dataclasses.replace(
        probe, params={**params, "lift_m": round(lift, 3)}, duration_s=round(duration, 2)
    )


def closes(action: dict[str, Any]) -> bool:
    """Whether an open_close action closes the part (tongs together, a trigger or pump pressed)."""
    text = " ".join(str(action.get(k) or "") for k in ("motion", "travel", "note"))
    return any(word in text.lower() for word in CLOSING_WORDS)


def _segments(start_t: float, legs: list[tuple[np.ndarray, float]]) -> list[list[float]]:
    """Waypoints for straight legs: each (offset after the leg, speed m/s)."""
    path = [[start_t, 0.0, 0.0, 0.0]]
    t, here = start_t, np.zeros(3)
    for goal, speed in legs:
        goal = np.asarray(goal, dtype=float)
        t += max(float(np.linalg.norm(goal - here)) / speed, 0.2)
        path.append([t, *goal.tolist()])
        here = goal
    return path


def _horizontal_away(point: np.ndarray, center: np.ndarray) -> np.ndarray:
    away = np.array([point[0] - center[0], point[1] - center[1], 0.0])
    norm = float(np.linalg.norm(away))
    return away / norm if norm > 1e-3 else np.array([1.0, 0.0, 0.0])


def _joint_of(
    stage: Any, inv: inventory_module.Inventory, part: str, path: str | None = None
) -> dict[str, Any] | None:
    """The revolute or prismatic joint that moves ``part`` against another body (the joint at
    ``path`` when given), in the world frame at rest: anchor, axis, travel limits and which side
    the part is on."""
    from pxr import Gf, Usd, UsdGeom

    cache = UsdGeom.XformCache(Usd.TimeCode.Default())
    for joint in inv.joints:
        if joint.type not in ("PhysicsRevoluteJoint", "PhysicsPrismaticJoint"):
            continue
        if path is not None and joint.path != path:
            continue
        if part not in (joint.body0, joint.body1) or joint.excluded_from_articulation:
            continue
        prim = stage.GetPrimAtPath(joint.path)
        body0 = joint.body0 or ""
        frame0 = (
            inventory_module.body_frame(cache, stage.GetPrimAtPath(body0))
            if body0
            else Gf.Matrix4d(1)
        )
        rot0 = prim.GetAttribute("physics:localRot0").Get() or Gf.Quatf(1.0)
        axis_token = str(prim.GetAttribute("physics:axis").Get() or "X")
        unit = {"X": Gf.Vec3d(1, 0, 0), "Y": Gf.Vec3d(0, 1, 0), "Z": Gf.Vec3d(0, 0, 1)}[axis_token]
        local_axis = Gf.Rotation(Gf.Quatd(rot0)).TransformDir(unit)
        world_axis = np.array(frame0.TransformDir(local_axis), dtype=float)
        world_axis /= np.linalg.norm(world_axis)
        anchor = np.array(frame0.Transform(Gf.Vec3d(*joint.local_pos0)), dtype=float)
        lower = prim.GetAttribute("physics:lowerLimit").Get()
        upper = prim.GetAttribute("physics:upperLimit").Get()
        revolute = joint.type == "PhysicsRevoluteJoint"
        scale = math.pi / 180 if revolute else inv.meters_per_unit
        lower = float(lower) * scale if lower is not None and math.isfinite(lower) else None
        upper = float(upper) * scale if upper is not None and math.isfinite(upper) else None
        return {
            "joint": joint.path,
            "kind": "rotate" if revolute else "slide",
            "anchor_m": (anchor * inv.meters_per_unit).tolist(),
            "axis": world_axis.tolist(),
            "lower": lower,
            "upper": upper,
            # A positive joint coordinate moves body1 against body0; holding body0 inverts it.
            "sign": 1.0 if part == joint.body1 else -1.0,
            "base": joint.body0 if part == joint.body1 else joint.body1,
        }
    return None


UNLOCK_SPEED_M_S = 0.1  # how fast the other hand slides a lock open
UNLOCK_S = 1.5  # the time added before open_close for the lock to open


def unlock_joints(
    stage: Any, inv: inventory_module.Inventory, operated: dict[str, Any]
) -> list[dict[str, Any]]:
    """open_close that first opens a lock (tongs with a locking collar): every other
    slide joint of the asset is driven, at a hand's speed, to the end of its travel nearer the
    operated joint's anchor (a collar slides back toward the hinge). Asset frame, stage units."""
    from pxr import Gf, Usd, UsdGeom

    cache = UsdGeom.XformCache(Usd.TimeCode.Default())
    hinge = np.asarray(operated["anchor_m"]) / inv.meters_per_unit
    out = []
    for joint in inv.joints:
        if joint.type != "PhysicsPrismaticJoint" or joint.path == operated["joint"]:
            continue
        if joint.excluded_from_articulation or not joint.body0:
            continue
        prim = stage.GetPrimAtPath(joint.path)
        lower = prim.GetAttribute("physics:lowerLimit").Get()
        upper = prim.GetAttribute("physics:upperLimit").Get()
        if lower is None or upper is None or not (math.isfinite(lower) and math.isfinite(upper)):
            continue
        frame0 = inventory_module.body_frame(cache, stage.GetPrimAtPath(joint.body0))
        rot0 = prim.GetAttribute("physics:localRot0").Get() or Gf.Quatf(1.0)
        token = str(prim.GetAttribute("physics:axis").Get() or "X")
        unit = {"X": Gf.Vec3d(1, 0, 0), "Y": Gf.Vec3d(0, 1, 0), "Z": Gf.Vec3d(0, 0, 1)}[token]
        axis = Gf.Rotation(Gf.Quatd(rot0)).TransformDir(unit)

        def at(q: float) -> np.ndarray:
            local = Gf.Vec3d(*joint.local_pos0) + axis * float(q)
            return np.array(frame0.Transform(local), dtype=float)

        near_upper = np.linalg.norm(at(upper) - hinge) < np.linalg.norm(at(lower) - hinge)
        speed = UNLOCK_SPEED_M_S / inv.meters_per_unit
        out.append(
            {
                "joint": joint.path,
                "to": float(upper if near_upper else lower),
                "velocity": speed if near_upper else -speed,
            }
        )
    return out


def _rotate_about(
    point: np.ndarray, anchor: np.ndarray, axis: np.ndarray, angle: float
) -> np.ndarray:
    v = point - anchor
    k = axis / np.linalg.norm(axis)
    return anchor + (
        v * math.cos(angle)
        + np.cross(k, v) * math.sin(angle)
        + k * np.dot(k, v) * (1 - math.cos(angle))
    )


def operate_path(
    probe: protocol.Probe,
    grip_point: np.ndarray,
    center: np.ndarray,
    joint: dict[str, Any] | None,
    springs_back: bool,
    closing: bool = False,
    goal_q: float | None = None,
    overtravel_m: float = 0.0,
) -> dict[str, Any]:
    """open_close: along the part's joint to ``travel_share`` of its range (or straight out), hold, then
    back and let go; a spring part (tongs, a trigger) is let go at full travel instead. An action
    that closes moves the part toward the asset's centre, one that opens away from it. A declared
    operation gives the joint value it completes at (``goal_q``, from the rest pose), and the
    part moves ``travel_share`` of the way there. A slide pressed ``overtravel_m`` past that is
    pushed until it bottoms out, as a finger presses a button; it is judged on the share of its
    declared travel all the same. A rotating part is turned ``ROTATE_OVERTRAVEL_M`` of arc at the
    grip past its commanded angle, the lag of the grip behind a light part, judged the same way."""
    params = probe.params
    settle, move, hold = float(params["settle_s"]), float(params["move_s"]), float(params["hold_s"])
    share = float(params["travel_share"])
    samples = 12
    if joint is None:
        direction = _horizontal_away(grip_point, center) * (-1.0 if closing else 1.0)
        out_path = [
            direction * float(params["free_travel_m"]) * k / samples for k in range(samples + 1)
        ]
        commanded = {"kind": "free", "travel": float(params["free_travel_m"])}
    else:
        lo, hi = joint["lower"], joint["upper"]
        axis, anchor = np.asarray(joint["axis"]), np.asarray(joint["anchor_m"])
        default = math.pi / 2 if joint["kind"] == "rotate" else 0.10

        def offset(q: float) -> np.ndarray:
            if joint["kind"] == "slide":
                return axis * q
            return _rotate_about(grip_point, anchor, axis, q) - grip_point

        # Move toward a limit (90 deg / 10 cm either way when unlimited): opening takes the handle
        # away from the asset's centre, as a door or flap opens outward, closing toward it; then
        # the farther.
        limits = [x for x in (lo, hi) if x is not None and abs(x) > 1e-6] or [default, -default]
        if goal_q is not None:
            limits = [goal_q]
        options = [share * x * joint["sign"] for x in limits]
        toward = -1.0 if closing else 1.0
        q = max(
            options,
            key=lambda v: (
                toward * round(float(np.linalg.norm(grip_point + offset(v) - center)), 3),
                abs(v),
            ),
        )
        pushed = q
        if overtravel_m and joint["kind"] == "slide":
            pushed = q / share + math.copysign(overtravel_m, q)
        elif joint["kind"] == "rotate":
            arm = np.cross(axis / np.linalg.norm(axis), grip_point - anchor)
            radius = float(np.linalg.norm(arm))
            if radius > 1e-6:
                pushed = q + math.copysign(ROTATE_OVERTRAVEL_M / radius, q)
        out_path = [offset(pushed * k / samples) for k in range(samples + 1)]
        commanded = {
            "kind": joint["kind"],
            "travel": abs(q),
            # The joint coordinate the action drives the part to, from where it starts.
            "joint_q": q * joint["sign"],
            "joint": joint["joint"],
            "base": joint["base"],
        }
    times = [settle + move * k / samples for k in range(samples + 1)]
    path = [[t, *np.asarray(o, dtype=float).tolist()] for t, o in zip(times, out_path, strict=True)]
    top = settle + move + hold
    path.append([top, *path[-1][1:]])
    if springs_back:
        release = top
    else:
        back = [[top + move * k / samples, *path[samples - k][1:]] for k in range(1, samples + 1)]
        path += back
        release = back[-1][0]
    return {
        "path": path,
        "release_s": release,
        "free_rotation": joint is not None and joint["kind"] == "rotate",
        "commanded": commanded,
        "closing": closing,
    }


# A rotating part is turned this much arc at the grip past its commanded angle: the grip trailed
# a sprung ground clip's lever by about 1 mm of its 3 mm sweep, 10 mm from the pivot, and the clip
# reached 68 % of its angle against 70 %; on a door's arc a millimetre is nothing.
ROTATE_OVERTRAVEL_M = 0.001

# A declared press pushes this far past the button's travel: the grip follows a light part to
# within about half a millimetre, as much as a button travels, and a finger presses until the
# button stops (five buttons of 0.8-1.5 mm travel reached 0-66 % of 80 %).
PRESS_OVERTRAVEL_M = 0.002


def base_moves_with_mechanism(inv: Any, joint_path: str, base: str | None) -> bool:
    """Whether the body an operated joint moves against is itself carried by the mechanism: the
    joint lies on a cycle a loop joint closes (``_physx_joints.loop_members``), or a mimic joint
    moves the base (a jack's thrust nut, a vise's carriage)."""
    from ._physx_joints import loop_members

    if any(joint_path in group for group in loop_members({"inventory": inv.to_json()})):
        return True
    return bool(base) and any(j.mimic and base in (j.body0, j.body1) for j in inv.joints)


def moving_side(inv: inventory_module.Inventory, part: str, base: str | None) -> list[str]:
    """The rigid bodies an operated joint carries with ``part``: those reached from it through
    articulation and fixed joints without passing ``base`` (a seat's legs and their foot caps,
    a stroller's wheels on a folding frame)."""
    edges: dict[str, set[str]] = {}
    for j in inv.joints:
        fixed = j.type == "PhysicsFixedJoint"
        if j.body0 and j.body1 and (fixed or not j.excluded_from_articulation):
            edges.setdefault(j.body0, set()).add(j.body1)
            edges.setdefault(j.body1, set()).add(j.body0)
    seen = {part} | ({base} if base else set())
    stack = [part]
    while stack:
        for nxt in edges.get(stack.pop(), ()):
            if nxt not in seen:
                seen.add(nxt)
                stack.append(nxt)
    rigid = set(inv.rigid_bodies)
    return sorted(b for b in seen - {part, base} if b in rigid)


def swept_lowest(points: np.ndarray, joint: dict[str, Any], q: float, steps: int = 12) -> float:
    """The lowest height (world z) the part's points reach as its joint moves it by ``q`` (the
    part's own motion: metres along the axis or radians about it)."""
    axis, anchor = np.asarray(joint["axis"], dtype=float), np.asarray(joint["anchor_m"])
    lowest = float(points[:, 2].min())
    for k in range(1, steps + 1):
        v = q * k / steps
        if joint["kind"] == "slide":
            moved = points + axis * v
        else:
            rel = points - anchor
            k_axis = axis / np.linalg.norm(axis)
            moved = anchor + (
                rel * math.cos(v)
                + np.cross(k_axis, rel) * math.sin(v)
                + np.outer(rel @ k_axis, k_axis) * (1 - math.cos(v))
            )
        lowest = min(lowest, float(moved[:, 2].min()))
    return lowest


# How far joint_sweep moves a joint with no limit each way (_physx_joints.UNLIMITED).
UNLIMITED_SWEEP = {"rotate": math.pi / 2, "slide": 0.1}


def joint_swept_lowest(stage: Any, inv: inventory_module.Inventory) -> float | None:
    """The lowest height (the asset's own frame, at rest) any rigid part reaches as each revolute
    or prismatic joint (not a rod's, not a mimic) moves the side away from the articulation root
    through its limits, a quarter turn or 10 cm each way when it has none, the other joints at
    rest; None without such a joint. For the root-held probes' height (gravity_hold, joint_sweep:
    a drop-down door swings below its cabinet)."""
    rods = [set(c) for c in inv.rod_chains]
    edges: dict[str, set[str]] = {}
    for j in inv.joints:
        if j.body0 and j.body1 and not j.excluded_from_articulation:
            edges.setdefault(j.body0, set()).add(j.body1)
            edges.setdefault(j.body1, set()).add(j.body0)

    def side(start: str, cut: str) -> set[str]:
        seen, stack = {start}, [start]
        while stack:
            for nxt in edges.get(stack.pop(), ()):
                if nxt not in seen and nxt != cut:
                    seen.add(nxt)
                    stack.append(nxt)
        return seen

    roots = set(inv.articulation_roots)
    rigid = set(inv.rigid_bodies)
    lowest = None
    for j in inv.joints:
        if j.type not in ("PhysicsRevoluteJoint", "PhysicsPrismaticJoint") or j.mimic:
            continue
        if not (j.body0 and j.body1) or j.excluded_from_articulation:
            continue
        if any({j.body0, j.body1} <= c for c in rods):
            continue
        joint = _joint_of(stage, inv, j.body1, j.path)
        if joint is None:
            continue
        moving, sign = side(j.body1, j.body0), 1.0
        if moving & roots:
            moving, sign = side(j.body0, j.body1), -1.0
        moving &= rigid
        if not moving:
            continue
        points = np.vstack([part_points(stage, inv, b, [0.0, 0.0, 0.0]) for b in moving])
        free = UNLIMITED_SWEEP[joint["kind"]]
        low = joint["lower"] if joint["lower"] is not None else -free
        high = joint["upper"] if joint["upper"] is not None else free
        for q in (low, high):
            reached = swept_lowest(points, joint, sign * q)
            lowest = reached if lowest is None else min(lowest, reached)
    return lowest


BEND_BIN_M = 0.001  # open_close by bending: the layer histogram's bin across the folded part
BEND_FOLD_BAND_M = 0.0015  # points this close to the split between the layers are the fold
BEND_DEFAULT_TRAVEL_DEG = 90.0  # a GT without a travel angle opens the leaf this far


def bend_leaves(points: np.ndarray) -> dict[str, Any] | None:
    """open_close of two GT parts the asset builds as one deformable folded shut (a bifold wallet's
    leaves): two layers across the part's thinnest axis, joined along one edge.
    The split between the layers, the fold line (pivot and axis) and the layer that stays (the
    one with more points, a wallet's card side); None when the points are not two such layers."""
    center = points.mean(0)
    normal = np.linalg.svd(points - center, full_matrices=False)[2][2]
    normal = normal if normal[2] >= 0 else -normal
    s = (points - center) @ normal
    counts, edges = np.histogram(s, max(int(np.ceil(np.ptp(s) / BEND_BIN_M)), 1))
    # The widest run of all but empty bins between populated ones is the gap between the leaves
    # (a leaf's own two faces leave a narrower one).
    sparse = counts < 0.1 * counts.max()
    runs, i = [], 1
    while i < len(counts) - 1:
        j = i
        while sparse[i] and j < len(counts) - 1 and sparse[j]:
            j += 1
        runs += [(j - i, i, j)] if j > i else []
        i = max(j, i + 1)
    if not runs:
        return None
    _, first, stop = max(runs)
    split = float((edges[first] + edges[stop]) / 2)
    fold = np.abs(s - split) < BEND_FOLD_BAND_M
    low, high = s < split - BEND_FOLD_BAND_M, s > split + BEND_FOLD_BAND_M
    if fold.sum() < 10 or min(low.sum(), high.sum()) < 10:
        return None
    pivot = points[fold].mean(0)
    flat = points[fold] - pivot
    flat -= np.outer(flat @ normal, normal)
    axis = np.linalg.svd(flat, full_matrices=False)[2][0]
    across = np.cross(normal, axis)
    if np.mean((points[low | high] - pivot) @ across) < 0:
        across = -across
    reach = float(((points[low | high] - pivot) @ across).max())
    if np.abs(flat @ across).max() > 0.25 * reach:
        return None  # the layers meet all round (a pouch), not along one fold
    held = "low" if low.sum() >= high.sum() else "high"
    return {
        "center_m": center.tolist(),
        "normal": normal.tolist(),
        "split_m": split,
        "band_m": BEND_FOLD_BAND_M,
        "pivot_m": pivot.tolist(),
        "axis": axis.tolist(),
        "across": across.tolist(),
        "reach_m": reach,
        "held": held,
        "held_center_m": points[low if held == "low" else high].mean(0).tolist(),
        "thickness_m": float(np.ptp(s)),
    }


def bend_hold_radius(bend: dict[str, Any]) -> float:
    """The grip's and the anchor's sphere: small enough to take one leaf only."""
    return float(np.clip(0.3 * bend["thickness_m"], 0.003, 0.008))


def bend_leaf_point(
    points: np.ndarray, bend: dict[str, Any], leaf: str, out_share: float, near: Any = None
) -> np.ndarray:
    """A point on the outer face of one leaf ("held" or "swung"), out_share of the way from the
    fold to the free edge midway along it, or the outer-face point nearest ``near``."""
    from .metrics import bend_sides

    held, swung, _ = bend_sides(points, bend)
    mask = held if leaf == "held" else swung
    low = (bend["held"] == "low") == (leaf == "held")
    outward = -np.asarray(bend["normal"]) if low else np.asarray(bend["normal"])
    pivot, axis, across = (np.asarray(bend[k]) for k in ("pivot_m", "axis", "across"))
    leaf_points = points[mask]
    depth = leaf_points @ outward
    outer = leaf_points[depth >= np.median(depth)]
    if near is None:
        along = np.median((leaf_points - pivot) @ axis)
        near = pivot + axis * along + across * out_share * bend["reach_m"]
    return outer[np.argmin(np.linalg.norm(outer - np.asarray(near), axis=1))]


def bend_path(
    probe: protocol.Probe, grip_point: np.ndarray, bend: dict[str, Any], gt: dict[str, Any]
) -> dict[str, Any]:
    """open_close by bending: swing the grip about the fold, away from the held leaf, to travel_share
    of the GT's travel angle, hold, then let go there; whether the leaf stays open is not judged."""
    params = probe.params
    settle, move, hold = float(params["settle_s"]), float(params["move_s"]), float(params["hold_s"])
    travel = str(gt.get("travel") or "").rstrip("°").strip()
    try:
        degrees = float(travel)
    except ValueError:
        degrees = BEND_DEFAULT_TRAVEL_DEG
    q = math.radians(degrees) * float(params["travel_share"])
    pivot, axis = np.asarray(bend["pivot_m"]), np.asarray(bend["axis"])
    held = np.asarray(bend["held_center_m"])

    def away(sign: float) -> float:
        return float(np.linalg.norm(_rotate_about(grip_point, pivot, axis, sign * 0.2) - held))

    q *= 1.0 if away(1.0) >= away(-1.0) else -1.0
    samples = 12
    path = [
        [
            settle + move * k / samples,
            *(_rotate_about(grip_point, pivot, axis, q * k / samples) - grip_point).tolist(),
        ]
        for k in range(samples + 1)
    ]
    top = settle + move + hold
    path.append([top, *path[-1][1:]])
    return {
        "path": path,
        "release_s": top,
        "commanded": {"kind": "bend", "travel": abs(q)},
        "closing": False,
    }


def pull_path(
    probe: protocol.Probe,
    grip_point: np.ndarray,
    center: np.ndarray,
    toward: str | None = None,
    dragged: bool = False,
) -> dict[str, Any]:
    """pull: away from the asset's centre, or straight ``up``/``down`` when the GT says so. A pull
    declared to drag the asset goes ``dragged_distance_m`` at the same speed, so a slack cord is
    taut before the body is judged."""
    params = probe.params
    distance = float(params["dragged_distance_m"] if dragged else params["distance_m"])
    settle, hold = float(params["settle_s"]), float(params["hold_s"])
    move = float(params["move_s"]) * distance / float(params["distance_m"])
    vertical = {"up": [0.0, 0.0, 1.0], "down": [0.0, 0.0, -1.0]}
    if toward is not None and toward not in vertical:
        raise ValueError(f"pull direction {toward!r}: up, down or none")
    direction = np.array(vertical[toward]) if toward else _horizontal_away(grip_point, center)
    goal = direction * distance
    path = [
        [settle, 0.0, 0.0, 0.0],
        [settle + move, *goal.tolist()],
        [settle + move + hold, *goal.tolist()],
    ]
    return {"path": path, "release_s": settle + move + hold, "direction": direction.tolist()}


def hang_path(
    probe: protocol.Probe,
    grip_point: np.ndarray,
    asset_points: np.ndarray,
    target_points: np.ndarray,
    grip_kind: str = "body",
    drape: bool = False,
    hang_point: np.ndarray | None = None,
    bar_axis: str = "Y",
    grip_radius_m: float = 0.0,
) -> dict[str, Any]:
    """hang. Up until the asset hangs clear of the bar beside it, then one of three ways:

    * on a hook (a bag's handles, a key ring, a cap, a toy): over the bar and straight down until
      the held part sits on it, so the bar goes into a loop below the grip, and let go;
    * draped (a towel, a shirt, a scarf, a cord): over to the asset's side of the bar, down until
      the held spot is just above it, across the bar so what hangs below is drawn over it, then
      down the far side by ``drape_share`` of what hung from the grip (measured by the worker
      when the grip reaches the bar, ``drape``), so some hangs on each side, and let go;
    * by a declared hang point (``hang_point``, world, where the bar carries the asset): over past
      the bar's +y end with that point just above the bar's top, along the bar to its middle so
      the bar runs through the loop or hook, down onto it, and let go. The bar runs along
      ``bar_axis``: across the way a hook is declared to go onto its rail, so it threads the
      hook's throat.

    Waypoints after the first are world positions (``path_frame``), so an asset that moved while
    it settled still meets the bar."""
    params = probe.params
    low, high = asset_points.min(0), asset_points.max(0)
    size = float((high - low).max())
    center = (low + high) / 2
    radius = float(params["bar_radius_m"])
    bar = np.array(
        [
            center[0] + params["bar_offset_m"][0],
            center[1] + params["bar_offset_m"][1],
            max(size + 0.10, 0.25),
        ]
    )
    clear = float(params["clearance_m"])
    # A held rigid part (a key ring, a handle) reaches this far below the grip; a deformable is
    # held by its nodes within the grip's radius, which go where the grip goes: skimmed lower, a
    # gown's held patch was dragged through the bar.
    below = (
        float(grip_point[2] - target_points[:, 2].min()) if grip_kind == "body" else grip_radius_m
    )
    below = min(below, float(params["held_reach_max_m"]))
    # What hangs from the grip once lifted: at most as far as the asset reaches from the held spot.
    hanging = float(np.linalg.norm(asset_points - grip_point, axis=1).max())
    top = bar[2] + radius
    rest = grip_point.copy()
    speed = float(params["speed_m_s"])

    def at(x: float, z: float) -> np.ndarray:
        return np.array([x, bar[1], z]) - rest

    high_z = top + clear + hanging
    up = np.array([0.0, 0.0, high_z - rest[2]])
    out: dict[str, Any] = {}
    if drape:
        side = -1.0 if grip_point[0] <= bar[0] else 1.0
        reach = float(np.clip(params["side_share"] * size, *params["side_m"]))
        skim_z = top + below + clear
        # Down the far side clear of the bar by more than a hand's region, so the held cloth is
        # not drawn through the bar.
        past = bar[0] - side * (radius + float(params["far_side_m"]))
        legs = [
            (up, speed),
            (at(bar[0] + side * reach, high_z), speed),
            (at(bar[0] + side * reach, skim_z), speed / 2),
            (at(past, skim_z), speed / 2),
            # The worker lowers this waypoint by drape_share of the measured hanging length.
            (at(past, skim_z - 0.01), speed / 2),
        ]
        out["drape"] = {
            "measure_at": 3,
            "lower": [5, 6],
            "share": float(params["drape_share"]),
            "lowest_grip_m": clear,
            "hanging_max_m": hanging,
        }
    elif hang_point is not None:
        # The grip keeps its offset to the hang point; the point rides 1 cm above the bar's top
        # past its end, then is set down on it.
        offset = rest - np.asarray(hang_point, dtype=float)
        along = 1 if bar_axis == "Y" else 0
        end = bar[along] + float(params["bar_length_m"]) / 2 + clear + abs(offset[along])
        ride = top + 0.01 + offset[2]
        seat = top + HANG_SEAT_M + offset[2]

        def over(a: float, z: float) -> np.ndarray:
            point = bar + offset
            point[along], point[2] = a + offset[along], z
            return point - rest

        legs = [
            (up, speed),
            (over(end, high_z), speed),
            (over(end, ride), speed / 2),
            (over(bar[along], ride), speed / 2),
            (over(bar[along], seat), speed / 4),
        ]
    else:
        legs = [
            (up, speed),
            (at(bar[0], high_z), speed),
            (at(bar[0], top + below + 0.005), speed / 2),
        ]
    path = _segments(float(params["settle_s"]), legs)
    release = path[-1][0] + 0.3
    if drape:
        # Time to lower by up to the whole estimated hanging length at the descent speed.
        path[-1][0] = path[-2][0] + max(hanging / 2 / (speed / 2), 0.2)
        release = path[-1][0] + 0.3
    path.append([release, *path[-1][1:]])
    return out | {
        "path": path,
        "path_frame": "world",
        "release_s": release,
        "props": [
            {
                "kind": "bar",
                "center_m": bar.tolist(),
                "radius_m": radius,
                "length_m": float(params["bar_length_m"]),
                "axis": bar_axis if hang_point is not None and not drape else "Y",
            }
        ],
        "bar_center_m": bar.tolist(),
        "asset_size_m": size,
        "hanging_m": hanging,
    }


# hang by a declared hang point sets that point this far above the bar's top before letting go.
HANG_SEAT_M = 0.002


def bar_axis_across(approach: Any) -> str:
    """The horizontal axis ("X" or "Y") for a bar that a hook declared to go onto its rail along
    ``approach`` (world) threads: across that way, Y when it is vertical or not given."""
    if approach is None:
        return "Y"
    a = np.abs(np.asarray(approach, dtype=float))
    return "X" if a[1] > a[0] and a[1] >= 0.5 * float(np.linalg.norm(a)) else "Y"


STRETCH_END_SHARE = 0.12  # stretch: each end is the part's points within this share of its length


def stretch_ends(points: np.ndarray) -> dict[str, Any]:
    """The two ends stretch holds, at rest (world points of the part): along the horizontal direction
    the part is longest in (a spring's axis, a bracelet's diameter), the points within
    STRETCH_END_SHARE of its length from either end; the pinned end, the pulled end, the unit
    direction from one to the other and the length between their centres."""
    flat = points[:, :2] - points[:, :2].mean(0)
    direction = np.linalg.svd(flat, full_matrices=False)[2][0]
    along = flat @ direction
    span = float(along.max() - along.min())
    near = along <= along.min() + STRETCH_END_SHARE * span
    far = along >= along.max() - STRETCH_END_SHARE * span
    pinned, pulled = points[near].mean(0), points[far].mean(0)
    axis = np.array([*direction, 0.0])
    return {
        "pinned_m": pinned.tolist(),
        "pulled_m": pulled.tolist(),
        "direction": axis.tolist(),
        "length_m": float(np.linalg.norm((pulled - pinned)[:2])),
        "radius_m": max(0.004, STRETCH_END_SHARE * span),
        "end_share": STRETCH_END_SHARE,
    }


UPEND_CLEARANCE_M = 0.002  # poke: the poked part's tip starts this far above the table


def is_poke(action: dict[str, Any]) -> bool:
    """poke: the asset held upright by ``press_by`` and pushed down onto its target."""
    return action.get("action") == "poke"


def upend_pose(
    asset: np.ndarray, held: np.ndarray, target: np.ndarray, asset_xy: tuple[float, float]
) -> dict[str, Any]:
    """Turn the asset so the held part is straight above the poked one (a spatula head-down
    under its handle) and place it with the lowest point just clear of the table. Points are the
    asset's rest points in its own frame."""
    from scipy.spatial.transform import Rotation

    up = held.mean(0) - target.mean(0)
    if np.linalg.norm(up) < 1e-6:
        # One body for both parts (a spatula built as a single rigid link) has no end to stand on.
        raise ValueError("poke needs the held part and the poked part apart; they are one part")
    turn = Rotation.align_vectors([[0.0, 0.0, 1.0]], [up / np.linalg.norm(up)])[0]
    stood = turn.apply(asset)
    translation = np.zeros(3)
    translation[:2] = np.asarray(asset_xy, dtype=float) - (stood.min(0) + stood.max(0))[:2] / 2
    translation[2] = UPEND_CLEARANCE_M - float(stood[:, 2].min())
    return {"translation_m": translation.tolist(), "orientation_xyzw": turn.as_quat().tolist()}


def starts_hung(action: dict[str, Any]) -> bool:
    """The GT starts this action with the asset already hanging on the bar by ``hung_by``
    (a cloth tote cannot stand, so it is hung, not lifted onto the bar)."""
    return bool(action.get("hung_by"))


def hung_pose(
    asset: np.ndarray,
    held: np.ndarray,
    asset_xy: tuple[float, float],
    lift_m: float = 0.05,
    upright: bool = False,
    obstacles: np.ndarray | None = None,
    cloth: bool = False,
) -> dict[str, Any]:
    """Where to put the asset and a horizontal bar so the bar runs under the top of the held part
    (a tote's handles) through the opening below it, as on a hook. Points are the asset's rest
    points in its own frame; returns the asset translation, the bar (world) and the top of what
    hangs below the opening (the rim), or raises when the held part has no opening under its top.
    ``upright`` stands a flat loop (a bracelet lying on the table) on its edge first, so the bar
    runs through its hole instead of the loop being draped over the bar like a cloth.
    A ``cloth`` (a dynamic surface) lying on the table, at most DRAPE_CLOTH_SHARE as high as it is
    wide, is draped (_drape_pose); a standing one (a tote) hangs by the opening under its top.
    """
    from scipy.spatial.transform import Rotation

    turns = []
    if upright:
        turns.append(Rotation.from_euler("x", 90.0, degrees=True))
        asset, held = turns[-1].apply(asset), turns[-1].apply(held)
    extent = held.max(0) - held.min(0)
    flat = DRAPE_CLOTH_SHARE if cloth else SHEET_SHARE
    if not upright and extent[2] <= flat * extent[:2].max():
        return _drape_pose(asset, held, asset_xy, obstacles)
    if float(held[:, 2].max()) < float(asset[:, 2].max()) - 0.01:
        # The held part is not on top (a key ring at a keychain's foot): turn the asset so it
        # is, the rest hanging below it as from the bar.
        up = held.mean(0) - (asset.min(0) + asset.max(0)) / 2
        turns.append(Rotation.align_vectors([[0.0, 0.0, 1.0]], [up / np.linalg.norm(up)])[0])
        asset, held = turns[-1].apply(asset), turns[-1].apply(held)
    orientation = None
    if turns:
        turn = turns[0] if len(turns) == 1 else turns[1] * turns[0]
        orientation = turn.as_quat().tolist()
    top = float(held[:, 2].max())
    apex = held[held[:, 2] >= top - 0.005].mean(0)
    band = held[held[:, 2] >= top - 0.12]
    span = band.max(0) - band.min(0)
    near = np.vstack([held, asset[asset[:, 2] >= held[:, 2].min() - 0.05]])
    # The bar runs across the loops: first along the horizontal axis the held part spans least
    # (a tote's handles rise from its long walls), else along the other one (a carrier bag's
    # handles each arch from its front wall to its back).
    preferred = 1 if span[1] <= span[0] else 0
    for axis in (preferred, 1 - preferred):
        across = 1 - axis
        # The opening is the largest empty height under the top in a thin column of the held
        # part (a key ring's hole, the space between a tote's handle and its rim).
        # Everything over the held part's height counts: a separate handle's opening ends at the
        # bag's rim.
        width = min(0.01, 0.15 * float(span[across]))
        column = near[np.abs(near[:, across] - apex[across]) <= width, 2]
        zs = np.unique(np.round(column, 4))
        gaps = np.diff(zs) if len(zs) > 1 else np.zeros(0)
        # The bar is as thick as the opening allows, at most the hanging probe's bar (a
        # key ring takes a thinner bar).
        radius = float(protocol.PROBES["hang"].params["bar_radius_m"])
        if len(gaps):
            radius = min(radius, (float(gaps.max()) - 0.006) / 2)
        # An opening is far wider than the spacing of the points around it.
        if len(gaps) and radius >= 0.002 and gaps.max() >= 5 * float(np.median(gaps)):
            break
    else:
        raise NotImplementedError("no opening under the held part's top to hang it on a bar")
    i = int(np.argmax(gaps))
    rim, under = float(zs[i]), float(zs[i + 1])
    bar_local = np.array(apex, dtype=float)
    # The opening's top HANG_SEAT_M over the bar's (held 2 mm above the bar).
    bar_local[2] = under - radius - min(HANG_SEAT_M, (under - rim - 2 * radius) / 2)
    translation = np.zeros(3)
    translation[across] = asset_xy[across] - apex[across]
    translation[axis] = asset_xy[axis] - (asset[:, axis].min() + asset[:, axis].max()) / 2
    translation[2] = lift_m - float(asset[:, 2].min())
    bar = bar_local + translation
    bar[axis] = asset_xy[axis]
    return {
        "translation_m": translation.tolist(),
        "orientation_xyzw": orientation,
        "bar": {
            "kind": "bar",
            "center_m": bar.tolist(),
            "radius_m": radius,
            "length_m": hang_bar_length(asset, axis),
            "axis": "XY"[axis],
        },
        "rim_m": rim + float(translation[2]),
    }


def declared_hung_pose(
    asset: np.ndarray,
    held: np.ndarray,
    hang_point: np.ndarray,
    asset_xy: tuple[float, float],
    lift_m: float = 0.05,
) -> dict[str, Any]:
    """hung_pose for a declared hang point (asset frame, where the rail carries the asset): the
    asset turned so the point is straight above the rest (a ring at a hammock's corner, lying
    flat, stands on its edge) and the held part's thin axis, the way a rail runs through its hole
    or hook, lies along y; the bar's top just under the point, as thick as the probe's bar where
    no asset point is inside it. Raises when the hook stays flat or the bar finds no room."""
    from scipy.spatial.transform import Rotation

    hang_point = np.asarray(hang_point, dtype=float)
    up = hang_point - asset.mean(0)
    if np.linalg.norm(up) < 1e-6:
        up = np.array([0.0, 0.0, 1.0])
    turn = Rotation.align_vectors([[0.0, 0.0, 1.0]], [up / np.linalg.norm(up)])[0]
    # The held part's thinnest principal axis is the way a rail goes through it.
    near = held - held.mean(0)
    thin = turn.apply(np.linalg.svd(near, full_matrices=False)[2][-1])
    if np.linalg.norm(thin[:2]) < 0.5:
        raise NotImplementedError("the declared hook's opening does not face sideways when hung")
    yaw = Rotation.from_euler("z", np.pi / 2 - np.arctan2(thin[1], thin[0]))
    turn = yaw * turn
    turned, point = turn.apply(asset), turn.apply(hang_point)
    params = protocol.PROBES["hang"].params
    length = hang_bar_length(turned, 1)
    radius = float(params["bar_radius_m"])
    while radius >= 0.002:
        center = point - np.array([0.0, 0.0, radius + HANG_SEAT_M])
        off = turned - center
        inside = (np.abs(off[:, 1]) <= length / 2) & (
            np.hypot(off[:, 0], off[:, 2]) < radius + 0.001
        )
        if not inside.any():
            break
        radius /= 2
    else:
        raise NotImplementedError("no room for a bar under the declared hang point")
    translation = np.array([asset_xy[0] - point[0], asset_xy[1] - point[1], 0.0])
    translation[2] = lift_m - float(turned[:, 2].min())
    return {
        "translation_m": translation.tolist(),
        "orientation_xyzw": turn.as_quat().tolist(),
        "bar": {
            "kind": "bar",
            "center_m": (center + translation).tolist(),
            "radius_m": radius,
            "length_m": length,
            "axis": "Y",
        },
        "rim_m": None,
    }


# A cloth lying at most this high for its width is draped over the bar (a garment with a hood,
# a folded sleeve or padding, 15-33 %, hung by a gap between its layers as on a hook and slid
# off); a taller one stands, as a tote does (157 %).
DRAPE_CLOTH_SHARE = 0.5
DRAPE_CLEARANCE_M = 0.05  # a draped cloth's ends hang this far above the table, at least
# The line a draped cloth is held along keeps this far from its rigid parts (the cloth wraps the
# bar some 1.6 cm either side of it, and a button is 3 cm across: buttons 2.5 cm off the line
# still ended on the bar), moving off the middle in these steps by at most this share
# of the cloth's width across the bar.
DRAPE_LINE_CLEAR_M = 0.05
DRAPE_LINE_STEP_M = 0.01
DRAPE_LINE_SHIFT_SHARE = 0.25
# The bar runs along the cloth's long side only when the line there leaves this much more of the
# cloth on the lighter side.
DRAPE_SHARE_TIE = 0.05
# A hanging bar runs this far past the asset's width along it.
HANG_BAR_MARGIN_M = 0.2


def hang_bar_length(points: np.ndarray, axis: int) -> float:
    """A hanging bar's length: the asset's width along the bar (axis 0 = x, 1 = y) plus
    HANG_BAR_MARGIN_M."""
    return float(np.ptp(points[:, axis])) + HANG_BAR_MARGIN_M


def _drape_line(held: np.ndarray, axis: int, obstacles: np.ndarray | None) -> tuple[float, float]:
    """(the line across ``axis`` a cloth is draped along, the share of its nodes on the lighter
    side) for a bar along ``axis``: the line that halves its nodes (straps or a hood stretch the
    bounds but carry little: a camisole draped at its bounds' middle had 72 % on one side and slid
    off), moved to the nearest one DRAPE_LINE_CLEAR_M clear of the ``obstacles``."""
    across = 1 - axis
    values = held[:, across]
    line = float(np.median(values))
    if obstacles is not None and len(obstacles):
        span = held.max(0) - held.min(0)
        middle = (held.min(0) + held.max(0)) / 2
        inside = np.abs(obstacles[:, axis] - middle[axis]) <= span[axis] / 2 + DRAPE_LINE_CLEAR_M
        rows = obstacles[inside, across]
        reach = DRAPE_LINE_SHIFT_SHARE * float(span[across])
        start = line
        for k in range(int(reach / DRAPE_LINE_STEP_M) + 1):
            options = (start + k * DRAPE_LINE_STEP_M, start - k * DRAPE_LINE_STEP_M)
            clear = [c for c in options if not (np.abs(rows - c) < DRAPE_LINE_CLEAR_M).any()]
            if clear:
                line = clear[0]
                break
        else:
            return line, 0.0  # no clear line within reach: the halving one, ranked last
    share = float((values < line).mean())
    return line, min(share, 1.0 - share)


def _drape_pose(
    asset: np.ndarray,
    held: np.ndarray,
    asset_xy: tuple[float, float],
    obstacles: np.ndarray | None = None,
) -> dict[str, Any]:
    """A flat cloth (a scarf) that starts on the bar (like the tote): laid flat
    just above a bar under the line that halves it, high enough that the halves hang clear of the
    table, so it drapes over the bar as it settles. The hand holds the cloth along the line over
    the bar (run._hang_grip), its nodes HANG_SEAT_M over the bar's top.

    The bar runs along the cloth's short side unless the line across the other side is more
    nearly balanced: over one bar a cloth stays only near balanced. ``obstacles`` (points of the
    asset's rigid parts) move the line to the nearest one DRAPE_LINE_CLEAR_M clear of them: a
    coat's buttons down its middle, held between the cloth and the bar, ran into the bar and tore
    at their attachments; a nursing cover's stay along its top edge pushed the line
    along its short side to 26 % of the cloth, which slid off, while the line across its long side
    was clear and balanced. The seat is read from the cloth's nodes along the line."""
    span = held.max(0) - held.min(0)
    short = 1 if span[1] <= span[0] else 0
    lines = {a: _drape_line(held, a, obstacles) for a in (short, 1 - short)}
    axis = short if lines[short][1] >= lines[1 - short][1] - DRAPE_SHARE_TIE else 1 - short
    across = 1 - axis
    params = protocol.PROBES["hang"].params
    radius = float(params["bar_radius_m"])
    middle = (held.min(0) + held.max(0)) / 2
    line = lines[axis][0]
    # The halves either side of the line hang clear of the table.
    longer = max(line - float(held[:, across].min()), float(held[:, across].max()) - line)
    bar_z = longer + DRAPE_CLEARANCE_M
    strip = held[np.abs(held[:, across] - line) < DRAPE_LINE_CLEAR_M]
    seat = float((strip if len(strip) else held)[:, 2].min())
    translation = np.zeros(3)
    translation[axis] = float(asset_xy[axis]) - float(middle[axis])
    translation[across] = float(asset_xy[across]) - line
    translation[2] = bar_z + radius + HANG_SEAT_M - seat
    return {
        "translation_m": translation.tolist(),
        "orientation_xyzw": None,
        "bar": {
            "kind": "bar",
            "center_m": [float(asset_xy[0]), float(asset_xy[1]), bar_z],
            "radius_m": radius,
            "length_m": hang_bar_length(asset, axis),
            "axis": "XY"[axis],
        },
        "rim_m": None,
        "drape": True,
    }


def hang_region(points: np.ndarray) -> str:
    """Where hang takes a deformable whose part map names no region: a flat cloth by the middle of
    its short edge, as a towel is put over a rail; anything else at its top."""
    extent = points.max(0) - points.min(0)
    return "edge" if extent[2] <= SHEET_SHARE * extent[:2].max() else "top"


def place_path(
    probe: protocol.Probe,
    grip_point: np.ndarray,
    asset_points: np.ndarray,
    container: bool,
    opening: np.ndarray | None = None,
) -> dict[str, Any]:
    """place_in: carry the object onto a plate beside it, or drop a block into the container, over
    its declared ``opening`` (world) when given, else over its middle."""
    params = probe.params
    low, high = asset_points.min(0), asset_points.max(0)
    center = (low + high) / 2
    if container:
        block = float(params["block_m"])
        over = center if opening is None else np.asarray(opening, dtype=float)
        start = np.array([over[0], over[1], high[2] + float(params["drop_above_m"]) + block / 2])
        return {
            "path": None,
            "release_s": None,
            "props": [
                {"kind": "block", "center_m": start.tolist(), "size_m": block, "mass_kg": 0.05}
            ],
            "receiver": {"kind": "container", "low_m": low.tolist(), "high_m": high.tolist()},
        }
    plate_h, radius = float(params["plate_height_m"]), float(params["plate_radius_m"])
    # Beside the asset, not under it: a 1.2 m rug sat on the plate a fixed 25 cm off its middle.
    plate = np.array([high[0] + float(params["plate_gap_m"]) + radius, center[1], plate_h / 2])
    lift = plate_h + 0.06
    up = np.array([0.0, 0.0, lift])
    over = up + np.array([plate[0] - center[0], plate[1] - center[1], 0.0])
    down = over.copy()
    down[2] = plate_h + 0.01
    speed = float(params["speed_m_s"])
    path = _segments(float(params["settle_s"]), [(up, speed), (over, speed), (down, speed / 2)])
    release = path[-1][0] + 0.3
    path.append([release, *down.tolist()])
    return {
        "path": path,
        "path_frame": "world",
        "release_s": release,
        "props": [
            {"kind": "plate", "center_m": plate.tolist(), "radius_m": radius, "height_m": plate_h}
        ],
        "receiver": {
            "kind": "plate",
            "center_m": plate.tolist(),
            "radius_m": radius,
            "top_m": plate_h,
        },
    }


def fold_body_span(points: np.ndarray, axis: int) -> tuple[float, float]:
    """(low, high) along ``axis`` of the sheet's body: the slices across it that cover at least
    FOLD_BODY_MIN_WIDTH_SHARE of the widest slice's covered width. A strap, tie or tab sticking
    out of a sheet is not where a hand takes it to fold it (a quilted sofa cover
    taken by a 4 cm strap tip folded corner-wise and kept its length)."""
    along, other = points[:, axis], points[:, 1 - axis]
    lo, hi = float(along.min()), float(along.max())
    if hi - lo <= 0:
        return lo, hi
    width_bin = max(float(np.ptp(other)) / FOLD_BODY_BINS, 1e-4)
    slices = np.minimum(((along - lo) / (hi - lo) * FOLD_BODY_BINS).astype(int), FOLD_BODY_BINS - 1)
    cells = np.floor((other - other.min()) / width_bin).astype(int)
    covered = np.zeros(FOLD_BODY_BINS)
    for k in np.unique(slices):
        covered[k] = len(np.unique(cells[slices == k]))
    body = np.flatnonzero(covered >= FOLD_BODY_MIN_WIDTH_SHARE * covered.max())
    first, last = int(body[0]), int(body[-1])
    in_body = (slices >= first) & (slices <= last)
    low, high = float(along[in_body].min()), float(along[in_body].max())
    # Only a narrow member reaching well out is left out: a garment's tapering cuff or hem is
    # still the sheet.
    least = FOLD_BODY_MIN_TRIM_SHARE * (hi - lo)
    return (low if low - lo >= least else lo), (high if hi - high >= least else hi)


def fold_axis(points: np.ndarray) -> tuple[int, float]:
    """The horizontal axis to fold across (the longer one of the sheet's body, fold_body_span)
    and the body's extent along it."""
    spans = [fold_body_span(points, a) for a in (0, 1)]
    lengths = [high - low for low, high in spans]
    axis = int(np.argmax(lengths))
    return axis, float(lengths[axis])


def fold_side(points: np.ndarray) -> int:
    """The end the fold starts from: +1 the low end along the fold axis, -1 the high end. The hand
    takes the end whose middle reaches furthest out: a pair of trousers by its waist, not one
    leg's hem (a hand at the hems lifted one leg and the length stayed)."""
    axis, length = fold_axis(points)
    start, end = fold_body_span(points, axis)
    other = 1 - axis
    mid = (points[:, other].min() + points[:, other].max()) / 2
    span = float(np.ptp(points[:, other]))
    line = points[np.abs(points[:, other] - mid) <= max(0.02 * span, 0.005), axis]
    line = line[(line >= start) & (line <= end)]
    if len(line) == 0:
        return 1
    low = line.min() - start
    high = end - line.max()
    solid = high <= FOLD_SIDE_SOLID_SHARE * length
    return -1 if solid and high + FOLD_SIDE_MARGIN_SHARE * length < low else 1


def fold_grip(points: np.ndarray) -> np.ndarray:
    """The rest point at the middle of the body's edge the fold starts from (fold_side)."""
    axis, _ = fold_axis(points)
    other = 1 - axis
    side = fold_side(points)
    start, end = fold_body_span(points, axis)
    body = points[(points[:, axis] >= start) & (points[:, axis] <= end)]
    along = side * body[:, axis]
    edge = body[along <= along.min() + 0.01]
    mid = (edge[:, other].min() + edge[:, other].max()) / 2
    return edge[np.argmin(np.abs(edge[:, other] - mid))]


# A fold runs on a sheet whose gravity bending length is at most this share of the fold's length:
# every passing fold was at or below 0.15 and every one at 0.16 or above failed.
FOLD_MAX_BENDING_SHARE = 0.15
FOLD_ARC_LEGS = 12
# fold_body_span: slices along the axis, and the covered-width share a slice of the body keeps.
FOLD_BODY_BINS = 50
FOLD_BODY_MIN_WIDTH_SHARE = 0.1
FOLD_BODY_MIN_TRIM_SHARE = 0.1
# The high end is taken when its middle reaches out further by more than this share of the length.
FOLD_SIDE_MARGIN_SHARE = 0.02
# ... and its middle comes within this share of the end (a neckline, not the gap between leaves).
FOLD_SIDE_SOLID_SHARE = 0.1


def surface_bending_length(stage: Any, part: str) -> float | None:
    """A dynamic surface's gravity bending length (D / (rho t g))^(1/3) in metres, from the
    physics material bound to ``part`` (D = bend stiffness x thickness^3), or None."""
    from pxr import UsdShade

    prim = stage.GetPrimAtPath(part)
    if not prim.IsValid():
        return None
    material, _ = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial("physics")
    if not material:
        return None
    mat = material.GetPrim()

    def value(name: str) -> float | None:
        attr = mat.GetAttribute(name)
        got = attr.Get() if attr else None
        return float(got) if got is not None else None

    bend = value("omniphysics:surfaceBendStiffness")
    thickness = value("omniphysics:surfaceThickness")
    density = value("omniphysics:density")
    if not bend or not thickness or not density:
        return None
    return float((bend * thickness**3 / (density * thickness * protocol.GRAVITY)) ** (1 / 3))


def fold_path(probe: protocol.Probe, points: np.ndarray) -> dict[str, Any]:
    params = probe.params
    axis, length = fold_axis(points)
    speed = float(params["speed_m_s"])
    side = fold_side(points)
    # The edge swings over on a half circle about the fold line, the cloth between them kept at
    # its length, so the hand neither drags the rest of the cloth nor lowers a hanging flap onto
    # itself; it ends carry_share along the axis, 1 cm over where it started.
    radius = float(params["carry_share"]) * length / 2
    legs = []
    for k in range(1, FOLD_ARC_LEGS + 1):
        angle = np.pi * k / FOLD_ARC_LEGS
        offset = np.zeros(3)
        offset[axis] = side * radius * (1 - np.cos(angle))
        offset[2] = radius * np.sin(angle)
        legs.append((offset, speed))
    down = legs[-1][0] + np.array([0.0, 0.0, 0.01])
    legs[-1] = (down, speed / 2)
    path = _segments(float(params["settle_s"]), legs)
    release = path[-1][0] + 0.3
    path.append([release, *down.tolist()])
    return {"path": path, "release_s": release, "fold_axis": axis, "fold_length_m": length}


# turn_page: a page's nodes this close to the part it is bound to are its bound edge (PhysX pins a
# deformable's nodes within 4 mm of the body it is attached to).
PAGE_BOUND_M = 0.005


def page_hinge(page: np.ndarray, binding: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(a point on, unit direction of) the line a page turns about: a line through its rest
    nodes next to the part it is bound to (a book's spine), along their longest spread."""
    from scipy.spatial import cKDTree

    near, _ = cKDTree(binding).query(page)
    bound = page[near <= PAGE_BOUND_M]
    if len(bound) < 2:
        raise NotImplementedError("turn_page needs a page bound along one edge to a rigid part")
    middle = bound.mean(0)
    axis = np.linalg.svd(bound - middle)[2][0]
    return middle, axis / np.linalg.norm(axis)


def page_corner(page: np.ndarray, hinge: tuple[np.ndarray, np.ndarray]) -> np.ndarray:
    """The rest node a hand pinches to turn the page: on its free edge, the farthest from the
    hinge, at the end of that edge toward +axis (a page's top corner)."""
    point, axis = hinge
    offset = page - point
    along = offset @ axis
    reach = np.linalg.norm(offset - np.outer(along, axis), axis=1)
    edge = reach >= reach.max() - 0.005
    end = edge & (along >= along[edge].max() - 0.001)
    return page[end][np.argmax(reach[end])]


def turn_page_path(
    probe: protocol.Probe, grip: np.ndarray, hinge: tuple[np.ndarray, np.ndarray]
) -> dict[str, Any]:
    """The grip's path that turns a page: its corner swings up and over the hinge on a half
    circle about it, ends lay_m above the mirrored rest place and lets go."""
    from scipy.spatial.transform import Rotation

    params = probe.params
    point, axis = hinge
    radial = grip - point
    radial -= (radial @ axis) * axis
    # Turn the way that first lifts the corner off the page under it.
    if np.cross(axis, radial)[2] < 0:
        axis = -axis
    settle, arc = float(params["settle_s"]), float(params["arc_s"])
    steps = int(params["arc_steps"])
    path = [[settle, 0.0, 0.0, 0.0]]
    for i in range(1, steps + 1):
        share = i / steps
        turned = Rotation.from_rotvec(axis * math.pi * share).apply(radial)
        offset = turned - radial + np.array([0.0, 0.0, float(params["lay_m"]) * share])
        path.append([settle + arc * share, *offset.tolist()])
    release = path[-1][0] + 0.3
    path.append([release, *path[-1][1:]])
    return {
        "path": path,
        "release_s": release,
        "hinge_point_m": point.tolist(),
        "hinge_axis": axis.tolist(),
    }


# squeeze: a part this much taller than its thinner horizontal side is pinched from both sides.
SIDE_SQUEEZE_ASPECT = 1.5


def squeeze_spec(
    probe: protocol.Probe,
    part: np.ndarray,
    asset: np.ndarray,
    yaw_deg: float = 0.0,
    squeeze_from: str | None = None,
) -> dict[str, Any]:
    """squeeze on one part (world points at rest, as is the whole asset): a plate from above over the
    part's footprint, or two plates across the thinner horizontal axis of a tall part (a bottle,
    a carton) over the middle half of its height. The worker re-plans the plates' approach and
    depth on the settled asset (_physx_press.Press.plan).

    A perturbed repeat turns the asset by ``yaw_deg``; the side pinch turns with it, as a hand
    would, so its ``center_m``, ``part_low_m`` and ``part_high_m`` are in that pinch frame
    (_physx_press.yaw_turn). World-aligned plates met a turned carton on its corners and turned
    it square, which the width across the pinch read as no recovery.

    A GT action's ``squeeze_from`` ("top" or "side") fixes the choice, so every method's asset of
    one object is squeezed the same way (T2's two bears fell either side of the
    aspect threshold)."""
    from ._physx_press import yaw_turn

    params = probe.params
    gap, compression = float(params["gap_m"]), float(params["compression"])
    world = part
    part = part @ yaw_turn(yaw_deg)
    low, high = part.min(0), part.max(0)
    extent = high - low
    height = float(extent[2])
    common = {
        "part_height_m": height,
        "gap_m": gap,
        "compression": compression,
        "force_cap_n": float(params["force_cap_n"]),
        "plan_at_settle": True,
    }
    thin = int(np.argmin(extent[:2]))
    if squeeze_from not in (None, "top", "side"):
        raise ValueError(f"squeeze_from must be 'top' or 'side', not {squeeze_from!r}")
    tall = height > SIDE_SQUEEZE_ASPECT * float(extent[thin])
    if squeeze_from == "top" or (squeeze_from is None and not tall):
        low, high = world.min(0), world.max(0)
        footprint = (low[:2] + high[:2]) / 2, (high - low)[:2] + 0.02
        inside = np.all(np.abs(asset[:, :2] - footprint[0]) <= footprint[1] / 2, axis=1)
        top = float(asset[inside, 2].max()) if inside.any() else float(high[2])
        if top > float(high[2]) + SQUEEZE_TOUCH_TOLERANCE_M:
            # The plate would meet another part first (a cap over a bottle's wall): it would
            # squeeze that part, not the target.
            raise PreconditionNotMet(
                f"the squeeze plate meets another part {1000 * (top - float(high[2])):.0f} mm "
                "above the target first"
            )
        return common | {
            "axis": "z",
            "center_xy_m": footprint[0].tolist(),
            "size_xy_m": footprint[1].tolist(),
            "asset_height_m": top,
            "start_bottom_m": top + gap,
            "depth_m": compression * height,
        }
    band = (low[2] + 0.25 * height, low[2] + 0.75 * height)
    middle = part[(part[:, 2] >= band[0]) & (part[:, 2] <= band[1])]
    if not len(middle):
        middle = part
    other = 1 - thin
    center = (low + high) / 2
    center[2] = sum(band) / 2
    size = np.array([0.0, 0.0, band[1] - band[0]])
    size[other] = extent[other] + 0.04
    lo, hi = float(middle[:, thin].min()), float(middle[:, thin].max())
    # Nothing else of the asset in the plates' way across the band (a handle beside a carton).
    turned = asset @ yaw_turn(yaw_deg)
    way = (
        (turned[:, 2] >= band[0])
        & (turned[:, 2] <= band[1])
        & (np.abs(turned[:, other] - center[other]) <= size[other] / 2)
    )
    tol = SQUEEZE_TOUCH_TOLERANCE_M
    blocked = way & ((turned[:, thin] < lo - tol) | (turned[:, thin] > hi + tol))
    if blocked.any():
        raise PreconditionNotMet("a squeeze plate meets another part before the target")
    return common | {
        "axis": "xy"[thin],
        "frame_yaw_deg": float(yaw_deg),
        "center_m": center.tolist(),
        "size_m": size.tolist(),
        "band_z_m": [float(band[0]), float(band[1])],
        "part_low_m": lo,
        "part_high_m": hi,
        "depth_m": compression * (hi - lo) / 2,
    }


# squeeze's precondition: the plates first touch the target, nothing else of the asset more than this
# beyond it on their way.
SQUEEZE_TOUCH_TOLERANCE_M = 0.003


def is_insert(action: dict[str, Any]) -> bool:
    receiver = str(action.get("receiver") or "").lower()
    return any(word in receiver for word in INSERT_WORDS)


def is_container(action: dict[str, Any]) -> bool:
    receiver = str(action.get("receiver") or "").lower()
    return any(word in receiver for word in CONTAINER_WORDS)
