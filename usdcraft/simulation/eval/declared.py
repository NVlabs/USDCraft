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

"""The asset's own declarations as its test plan: which tests run, where pick lifts it and how.

The Author lists the action tests the asset is meant to pass with ``model.action_tests(...)``
(exported on the USD root as ``usdcraft:actionTests``, read by ``read_test_plan``) and declares
how the asset is used with ``model.interaction`` (``usdcraft:interactions``, each pose in its
part's frame). This module turns those declarations into the same GT plan a hand-written object
GT gives (``actions.plan``), so a generated asset runs its grasp and daily actions without a GT
file or a part map. ``declared_plan`` plans the daily actions among ``tests``:

- the first ``pick`` is the pick grasp, held at its declared point (pick always runs);
- open_close: every operated joint gets one open_close along its declared travel (``pull``, ``push``,
  ``rotate``, ``turn``, ``press``, ``toggle``), held at the declared point; a joint with a
  spring drive is let go at full travel and must spring back;
- hang: a ``hang`` part is hung on the bar;
- place_in: an upward ``receive`` opening wide enough for the probe's block receives it;
- pull: a ``pull`` with no joint is pulled at its declared point, the rest of the asset
  dragged along or staying as its ``drags_body`` says;
- stretch: a ``stretch`` part is stretched by both ends and must retract unless it
  declares ``retracts=False``;
- turn_page: a ``turn_page`` leaf is turned over the edge it is bound by;
- squeeze: the largest soft dynamic volume is squeezed, else the largest dynamic body;
- fold: the largest flat dynamic surface lying on the table is folded, else the largest
  dynamic surface.

An interaction schedules nothing by itself: a declared plan runs only the tests it lists (the
type tests, gravity_hold, joint_sweep, rod_root_hold, cloth_drape and liquid_carry_pour, are run
by run.py). An asset without a plan (records made before plans existed) is planned as ``legacy``
(``tests=None``): drop, pick and the daily actions its interactions imply, without squeeze or
fold. ``pour`` runs in liquid_carry_pour when the asset holds a liquid; ``support`` and
``insert`` need a partner object and are listed as not run.
"""

from __future__ import annotations

import json
import math
from collections.abc import Collection
from typing import Any

import numpy as np

from . import inventory as inventory_module
from . import protocol
from .actions import SIDE_SQUEEZE_ASPECT

JOINT_KINDS = ("pull", "push", "rotate", "turn", "press", "toggle")
# At most this many joints are operated, one of each declared kind before a second of any: a
# curtain declares a pull for each of its 108 rings, which test the same slide.
MAX_OPERATED = 4
# An opening receives the probe's block when it faces up within this angle and its narrowest
# span leaves the block this margin on each side.
RECEIVE_MAX_TILT_DEG = 30.0
RECEIVE_MARGIN_M = 0.01
# A dynamic volume this soft is squeezed and must give way and come back; a firmer one (rubber,
# 1 MPa) gives way less than the squeeze's 10 % under the 30 N press and is not squeezed.
SQUEEZE_MAX_MODULUS_PA = 200_000.0
# Hands squeeze a body up to this footprint. The probe's plate presses the whole footprint, so
# its 30 N spreads thinner over a larger one: 30 cm foam gave way 4.5 %, above the 3 % the check
# then asks (squeeze_threshold), while 40-45 cm seat cushions gave way 0.2-2.4 % and a 90 cm pool
# ring 3 %; hand-sized foam and bags at 100 kPa gave way 13-19 % (raised from 25 cm
# when the threshold began to follow the material).
SQUEEZE_MAX_FOOTPRINT_M2 = 0.35 * 0.35
# What squeeze asks a volume to give way: half the compression the probe's force gives the body's
# modulus over its pressed face (F / (A E), thresholds follow the object), no
# more than the check's default 10 % and no less than 3 %, half again the most a rigid body may
# give (2 %). Measured compressions ran 1-60 times that estimate (the plate meets a rounded body on
# less than its face); inflated bodies, stiffened by their pressure, take the floor.
SQUEEZE_EXPECTED_SHARE = 0.5
SQUEEZE_MIN_COMPRESSION = 0.03
# A volume is not squeezed when rigid parts it is not attached to cover more than this share of
# its footprint from above (a pad in a closed case, a cushion under a chair's frame): the plate
# lands on them.
SQUEEZE_MAX_COVERED_SHARE = 0.2
# A dynamic surface this flat (height over largest horizontal extent) is a cloth to fold ...
FOLD_MAX_HEIGHT_SHARE = 0.15
# ... when it lies on the table (its lowest point this close to the asset's) and is not bonded to
# a soft volume: a page on a book's block, a plant's leaf, a fabric shelf at 73 cm, a release liner
# on its foam and an upholstery cover did not fold.
FOLD_MAX_LIFT_M = 0.01


# Tolerance on the bounds of a loose part passing through the part a joint moves (pulled_first).
PULLED_MARGIN_M = 0.001


# The daily-action tests an asset's interactions imply when it declares no plan.
LEGACY_DAILY = ("open_close", "hang", "place_in", "stretch", "turn_page")
TEST_PLAN_KEY = "usdcraft:actionTests"


def read_test_plan(stage: Any, inv: inventory_module.Inventory) -> list[str] | None:
    """The asset's declared action tests (``model.action_tests``), or None when it declares no
    plan. Names outside the catalog are dropped."""
    data = stage.GetPrimAtPath(inv.default_prim).GetCustomDataByKey(TEST_PLAN_KEY)
    if data is None:
        return None
    names = json.loads(data) if isinstance(data, str) else list(data)
    return [str(n) for n in names if str(n) in protocol.CATALOG]


def asset_tests(usd: Any) -> list[str]:
    """The catalog tests the asset is meant to run, in catalog order, without an engine: drop,
    pick and its declared plan; for an asset without a plan, the type-based set of ``--probe
    applicable``: every daily action its declarations and bodies allow and the type tests its
    bodies fit (``protocol.applicable_probes``)."""
    from pxr import Usd

    inv = inventory_module.classify(usd)
    stage = Usd.Stage.Open(str(usd))
    listed = read_test_plan(stage, inv)
    tests = set(protocol.ALWAYS_RUN)
    if listed is not None:
        tests.update(listed)
    else:
        gt, _, _ = declared_plan(stage, inv, protocol.DAILY_TESTS, any_body=False)
        tests.update(protocol.DAILY_ACTIONS.get(a["action"], a["action"]) for a in gt["actions"])
        tests.update(
            p.id
            for p in protocol.applicable_probes(set(inv.types))
            if p.id not in protocol.DAILY_TESTS
        )
    return [t for t in protocol.CATALOG if t in tests]


def read_interactions(stage: Any, inv: inventory_module.Inventory) -> list[dict[str, Any]]:
    data = stage.GetPrimAtPath(inv.default_prim).GetCustomDataByKey("usdcraft:interactions")
    entries = json.loads(data) if isinstance(data, str) else (data or [])
    return [e for e in entries if isinstance(e, dict) and e.get("part_prim")]


def part_point(stage: Any, part_prim: str, point: Any) -> np.ndarray:
    """A point given in a part's frame, in the asset frame at rest (stage units)."""
    from pxr import Gf, Usd, UsdGeom

    cache = UsdGeom.XformCache(Usd.TimeCode.Default())
    frame = cache.GetLocalToWorldTransform(stage.GetPrimAtPath(part_prim))
    return np.array(frame.Transform(Gf.Vec3d(*map(float, point))), dtype=float)


def _owning_body(inv: inventory_module.Inventory, part_prim: str) -> str | None:
    """The rigid body or deformable a part's prim is, or lies under."""
    deformables = {d.path for d in inv.deformables}
    candidates = [*inv.rigid_bodies, *deformables]
    owners = [c for c in candidates if part_prim == c or part_prim.startswith(c.rstrip("/") + "/")]
    return max(owners, key=len) if owners else None


def hold_target(stage: Any, inv: inventory_module.Inventory, entry: dict[str, Any]) -> str:
    """The run's grip target for a declared hold: ``part:local:x,y,z`` on a rigid body (its
    body frame) or ``part:point:x,y,z`` on a deformable (the asset frame), relative to the
    default prim."""
    from pxr import Usd, UsdGeom

    body = _owning_body(inv, entry["part_prim"])
    if body is None:
        raise ValueError(f"{entry['name']!r} acts on {entry['part_prim']}, which is no body")
    world = part_point(stage, entry["part_prim"], entry["point"]) * inv.meters_per_unit
    relative = body.removeprefix(inv.default_prim.rstrip("/") + "/")
    if body in inv.rigid_bodies:
        cache = UsdGeom.XformCache(Usd.TimeCode.Default())
        frame = np.asarray(
            inventory_module.body_frame(cache, stage.GetPrimAtPath(body)), dtype=float
        )
        local = (world - frame[3, :3] * inv.meters_per_unit) @ np.linalg.inv(frame[:3, :3])
        return f"{relative}:local:{local[0]:.5f},{local[1]:.5f},{local[2]:.5f}"
    return f"{relative}:point:{world[0]:.5f},{world[1]:.5f},{world[2]:.5f}"


def pick_target(stage: Any, inv: inventory_module.Inventory) -> dict[str, Any] | None:
    """The first declared ``pick`` that resolves to a body, as an auto grip target."""
    for entry in read_interactions(stage, inv):
        if entry.get("kind") != "pick":
            continue
        try:
            target = hold_target(stage, inv, entry)
        except ValueError:
            continue
        return {"target": target, "feature": entry["name"], "function": "pick"}
    return None


def _springs_back(stage: Any, joint_prim: str) -> bool:
    """Whether a joint's drive pulls it back to rest (a stiff position drive)."""
    prim = stage.GetPrimAtPath(joint_prim)
    for name in ("drive:angular:physics:stiffness", "drive:linear:physics:stiffness"):
        attr = prim.GetAttribute(name)
        if attr and (attr.Get() or 0.0) > 0.0:
            return True
    return False


def _receive_fits(entry: dict[str, Any], block_m: float) -> bool:
    approach = np.asarray(entry.get("approach") or [0, 0, 0], dtype=float)
    if np.linalg.norm(approach) == 0 or -approach[2] / np.linalg.norm(approach) < math.cos(
        math.radians(RECEIVE_MAX_TILT_DEG)
    ):
        return False
    extent = entry.get("extent") or {}
    if extent.get("radius") is not None:
        narrowest = 2 * float(extent["radius"])
    elif extent.get("size") is not None:
        narrowest = float(min(extent["size"]))
    else:
        return False
    return narrowest >= block_m * math.sqrt(2) + 2 * RECEIVE_MARGIN_M


def _box_triangles(low: np.ndarray, high: np.ndarray) -> np.ndarray:
    corners = np.array([[x, y, z] for x in (0, 1) for y in (0, 1) for z in (0, 1)], dtype=float)
    corners = low + corners * (high - low)
    faces = [(0, 1, 3), (0, 3, 2), (4, 6, 7), (4, 7, 5), (0, 4, 5), (0, 5, 1)]
    faces += [(2, 3, 7), (2, 7, 6), (0, 2, 6), (0, 6, 4), (1, 5, 7), (1, 7, 3)]
    return corners[np.array(faces)]


def pulled_first(
    stage: Any, inv: inventory_module.Inventory, joint_prim: str, entries: list[dict[str, Any]]
) -> list[str]:
    """Loose parts a hand pulls before operating a joint: a free body with a declared pick or
    insert that passes through the part the joint moves at rest (an extinguisher's safety pin
    through its lever, squeezing with it in place shot the pin out at 3 m/s or jammed the
    lever). Through: along one axis it sticks out of the moved part's bounds on both
    sides, and its cross-section within them lies inside them along the other two (the pin's
    shaft, not its ring); a cap resting on top or a mixer's bowl around its beater does not."""
    joint = next((j for j in inv.joints if j.path == joint_prim), None)
    if joint is None or not joint.body1 or not inv.free_bodies:
        return []
    handled = {
        _owning_body(inv, e["part_prim"]) for e in entries if e.get("kind") in ("pick", "insert")
    }
    loose = [b for b in inv.free_bodies if b in handled]
    if not loose:
        return []
    triangles = collider_triangles(stage, inv)
    moved = triangles.get(joint.body1)
    if moved is None:
        return []
    low, high = moved.reshape(-1, 3).min(0), moved.reshape(-1, 3).max(0)
    out = []
    for body in loose:
        if body not in triangles:
            continue
        points = _edge_samples(triangles[body], PULLED_MARGIN_M)
        if any(_passes_through(points, low, high, axis) for axis in range(3)):
            out.append(body)
    return out


def _edge_samples(triangles: np.ndarray, spacing: float) -> np.ndarray:
    """Points along every triangle edge, at most ``spacing`` apart (a cylinder's long faces have
    vertices only at its ends)."""
    starts = triangles.reshape(-1, 3)
    ends = np.roll(triangles, -1, axis=1).reshape(-1, 3)
    steps = np.clip(np.ceil(np.linalg.norm(ends - starts, axis=1) / spacing), 1, 400).astype(int)
    out = [starts]
    for n in np.unique(steps[steps > 1]):
        rows = steps == n
        t = (np.arange(1, n) / n)[None, :, None]
        out.append(
            (starts[rows][:, None] + t * (ends[rows] - starts[rows])[:, None]).reshape(-1, 3)
        )
    return np.concatenate(out)


def _passes_through(points: np.ndarray, low: np.ndarray, high: np.ndarray, axis: int) -> bool:
    margin = PULLED_MARGIN_M
    along = points[:, axis]
    if not ((along < low[axis] - margin).any() and (along > high[axis] + margin).any()):
        return False
    section = points[(along >= low[axis]) & (along <= high[axis])]
    others = [a for a in range(3) if a != axis]
    return bool(len(section)) and bool(
        (section[:, others] >= low[others] - margin).all()
        and (section[:, others] <= high[others] + margin).all()
    )


def collider_triangles(stage: Any, inv: inventory_module.Inventory) -> dict[str, np.ndarray]:
    """Each rigid body's collider triangles at rest, (N, 3, 3) in the asset frame (meters): mesh
    colliders as authored, shapes as their bounding boxes."""
    from pxr import Usd, UsdGeom

    cache = UsdGeom.XformCache(Usd.TimeCode.Default())
    bounds = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render", "proxy", "guide"])
    scale = inv.meters_per_unit
    bodies = sorted(inv.rigid_bodies, key=len, reverse=True)
    out: dict[str, list[np.ndarray]] = {}
    for prim in stage.Traverse():
        if "PhysicsCollisionAPI" not in inventory_module.applied_schemas(prim):
            continue
        path = str(prim.GetPath())
        body = next((b for b in bodies if path == b or path.startswith(b.rstrip("/") + "/")), None)
        if body is None:
            continue
        if prim.IsA(UsdGeom.Mesh):
            mesh = UsdGeom.Mesh(prim)
            points = np.asarray(mesh.GetPointsAttr().Get() or [], dtype=float)
            counts = np.asarray(mesh.GetFaceVertexCountsAttr().Get() or [], dtype=int)
            indices = np.asarray(mesh.GetFaceVertexIndicesAttr().Get() or [], dtype=int)
            if not len(points) or not len(counts):
                continue
            matrix = np.asarray(cache.GetLocalToWorldTransform(prim), dtype=float)
            world = (points @ matrix[:3, :3] + matrix[3, :3]) * scale
            starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
            fan = [
                (indices[s], indices[s + k], indices[s + k + 1])
                for s, c in zip(starts, counts, strict=True)
                for k in range(1, c - 1)
            ]
            if fan:
                out.setdefault(body, []).append(world[np.array(fan)])
        elif prim.IsA(UsdGeom.Gprim):
            box = bounds.ComputeWorldBound(prim).ComputeAlignedRange()
            if not box.IsEmpty():
                low, high = np.array(box.GetMin()) * scale, np.array(box.GetMax()) * scale
                out.setdefault(body, []).append(_box_triangles(low, high))
    return {body: np.concatenate(parts) for body, parts in out.items()}


def highest_over(triangles: np.ndarray, xy: np.ndarray) -> np.ndarray:
    """For each (x, y) in ``xy`` (K, 2), the highest z of the triangles straight above or below
    it, or -inf where none lies over it."""
    top = np.full(len(xy), -np.inf)
    if not len(triangles):
        return top
    a, b, c = triangles[:, 0], triangles[:, 1], triangles[:, 2]
    v0, v1 = (b - a)[:, :2], (c - a)[:, :2]
    det = v0[:, 0] * v1[:, 1] - v0[:, 1] * v1[:, 0]
    ok = np.abs(det) > 1e-14
    a, b, c, v0, v1, det = a[ok], b[ok], c[ok], v0[ok], v1[ok], det[ok]
    for k, point in enumerate(xy):
        w = point - a[:, :2]
        u = (w[:, 0] * v1[:, 1] - w[:, 1] * v1[:, 0]) / det
        v = (v0[:, 0] * w[:, 1] - v0[:, 1] * w[:, 0]) / det
        inside = (u >= 0) & (v >= 0) & (u + v <= 1)
        if inside.any():
            z = a[inside, 2] + u[inside] * (b - a)[inside, 2] + v[inside] * (c - a)[inside, 2]
            top[k] = float(z.max())
    return top


def _grid(low: np.ndarray, high: np.ndarray, n: int = 5) -> np.ndarray:
    xs, ys = np.linspace(low[0], high[0], n), np.linspace(low[1], high[1], n)
    return np.array([[x, y] for x in xs for y in ys])


def _attached(inv: inventory_module.Inventory, path: str) -> set[str]:
    return {b for pair in inv.attachment_pairs if path in pair for b in pair if b != path}


def covered_share(
    stage: Any, inv: inventory_module.Inventory, deformable: Any, triangles: dict[str, np.ndarray]
) -> float:
    """The share of a volume's footprint that rigid parts it is not attached to cover from
    above its top."""
    rest = inventory_module.deformable_rest_points(stage, deformable, inv.meters_per_unit)
    low, high = rest.min(0), rest.max(0)
    inset = 0.1 * (high - low)
    xy = _grid(low[:2] + inset[:2], high[:2] - inset[:2])
    attached = _attached(inv, deformable.path)
    covered = np.zeros(len(xy), dtype=bool)
    for body, tris in triangles.items():
        if body not in attached:
            covered |= highest_over(tris, xy) > high[2] + 0.002
    return float(covered.mean())


def clear_drop_point(
    stage: Any,
    inv: inventory_module.Inventory,
    entry: dict[str, Any],
    block_m: float,
    triangles: dict[str, np.ndarray],
) -> np.ndarray | None:
    """Where in a declared opening the probe's block drops in clear of everything above it (a
    basket's handle, a closed lid), in the asset frame, or None when nowhere is. Clear is
    nothing under the block's column higher than half the block below the opening: a kettle's
    closed lid 8 mm above its opening took the block on top."""
    point = np.asarray(entry["point"], dtype=float)
    extent = entry.get("extent") or {}
    half = block_m * math.sqrt(2) / 2 + RECEIVE_MARGIN_M
    if extent.get("radius") is not None:
        reach = max(float(extent["radius"]) - half, 0.0)
        offsets = [np.zeros(2)] + [
            reach * f * np.array([math.cos(a), math.sin(a)])
            for f in (0.5, 1.0)
            for a in np.linspace(0, 2 * math.pi, 8, endpoint=False)
        ]
    else:
        size = np.asarray(extent.get("size") or [0, 0], dtype=float)[:2]
        span = np.maximum(size / 2 - half, 0.0)
        offsets = [np.zeros(2)] + [
            span * np.array([i, j]) for i in (-1, -0.5, 0, 0.5, 1) for j in (-1, -0.5, 0, 0.5, 1)
        ]
    column = np.array([[i, j] for i in (-1, 0, 1) for j in (-1, 0, 1)]) * block_m / 2
    everything = np.concatenate(list(triangles.values())) if triangles else np.zeros((0, 3, 3))
    for offset in offsets:
        centre = part_point(stage, entry["part_prim"], [*(point[:2] + offset), point[2]])
        centre = centre * inv.meters_per_unit
        if (highest_over(everything, centre[:2] + column) <= centre[2] - block_m / 2).all():
            return centre
    return None


def _flexible_properties(stage: Any, inv: inventory_module.Inventory) -> dict[str, dict]:
    data = stage.GetPrimAtPath(inv.default_prim).GetCustomDataByKey("usdcraft:flexibles")
    entries = json.loads(data) if isinstance(data, str) else (data or [])
    return {
        str(e["prim"]): e.get("properties") or {}
        for e in entries
        if isinstance(e, dict) and e.get("prim")
    }


def declared_plan(
    stage: Any,
    inv: inventory_module.Inventory,
    tests: Collection[str] | None = None,
    *,
    any_body: bool = True,
) -> tuple[dict[str, Any], dict[str, str], list[dict[str, str]]]:
    """(GT, part map, not run) from the asset's declarations; the GT and part map have the
    shape ``actions.plan`` reads. ``tests`` are the tests to plan (the daily ones among them are
    planned here); None plans an asset without a declared plan (``LEGACY_DAILY``). With
    ``any_body`` False, squeeze and fold take only a body their rule picks (the type-based set
    of ``--probe applicable``), not the largest dynamic body as a listed test does."""
    wanted = set(LEGACY_DAILY if tests is None else tests)
    entries = read_interactions(stage, inv)
    part_map: dict[str, str] = {}
    actions: list[dict[str, Any]] = []
    skipped: list[dict[str, str]] = []
    gt: dict[str, Any] = {"id": "declared", "parts": [], "connections": [], "actions": actions}
    prefix = inv.default_prim.rstrip("/") + "/"

    pick = pick_target(stage, inv)
    if pick is not None:
        part_map[pick["feature"]] = pick["target"]
        gt["grasp"] = {"target": pick["feature"], "expect": "holds_together", "declared": "pick"}
    else:
        skipped.append({"action": "pick", "reason": "no pick declared"})

    joint_entries = [
        e
        for e in entries
        if "open_close" in wanted and e.get("kind") in JOINT_KINDS and e.get("joint_prim")
    ]
    # One open_close per joint, from the operation that starts at the rest pose when there is one.
    joint_entries.sort(key=lambda e: abs(float(e.get("start") or 0.0)) > 1e-9)
    per_joint: dict[str, dict[str, Any]] = {}
    for entry in joint_entries:
        per_joint.setdefault(entry["joint_prim"], entry)
    seen: dict[str, int] = {}
    ranked: list[tuple[int, int, dict[str, Any]]] = []
    for entry in per_joint.values():
        seen[entry["kind"]] = seen.get(entry["kind"], 0) + 1
        ranked.append((seen[entry["kind"]], len(ranked), entry))
    chosen = [entry for _, _, entry in sorted(ranked, key=lambda r: r[:2])[:MAX_OPERATED]]
    for entry in sorted(chosen, key=joint_entries.index):
        joint = entry["joint_prim"]
        try:
            part_map[entry["name"]] = hold_target(stage, inv, entry)
        except ValueError as exc:
            skipped.append({"action": "open_close", "name": entry["name"], "reason": str(exc)})
            continue
        start, target = float(entry.get("start") or 0.0), float(entry["target"])
        # From the rest pose (q = 0) to the declared target, or, for an operation declared from
        # another state (closing an open drawer), out to that state.
        goal = target if abs(start) <= 1e-9 else start
        operate = {
            "action": "open_close",
            "target": entry["name"],
            "expect": "reaches",
            "declared": entry["kind"],
            "joint_prim": joint,
            "goal_q": goal,
            "springs_back": _springs_back(stage, joint),
        }
        pulled = pulled_first(stage, inv, joint, entries)
        if pulled:
            operate["pulled_first"] = pulled
        actions.append(operate)

    for entry in entries:
        kind = entry.get("kind")
        if kind == "hang" and "hang" in wanted:
            body = _owning_body(inv, entry["part_prim"])
            if body is None:
                skipped.append({"action": "hang", "name": entry["name"], "reason": "no body"})
                continue
            # The part map names the hooked body, or a deformable's declared point.
            part_map[entry["name"]] = (
                body.removeprefix(prefix)
                if body in inv.rigid_bodies
                else hold_target(stage, inv, entry)
            )
            point = part_point(stage, entry["part_prim"], entry["point"]) * inv.meters_per_unit
            hang = {
                "action": "hang",
                "target": entry["name"],
                "expect": "stays_on",
                "declared": kind,
                "hang_point_m": point.tolist(),
            }
            # Every hang starts on the bar: a hook or ring by its hang point,
            # turned on edge when it lies flat (carrying it there is the hand's skill, not the
            # asset's, as a tote starts hung), a cloth laid over it by its
            # middle. An asset that cannot be set on the bar is not run (run.py).
            hang["hung_by"] = entry["name"]
            if entry.get("approach"):
                origin = part_point(stage, entry["part_prim"], [0, 0, 0])
                tip = part_point(stage, entry["part_prim"], entry["approach"])
                hang["approach"] = (tip - origin).tolist()
            actions.append(hang)
            break
    block = float(protocol.PROBES["place_in"].params["block_m"])
    triangles = collider_triangles(stage, inv)
    for entry in entries:
        if "place_in" in wanted and entry.get("kind") == "receive" and _receive_fits(entry, block):
            point = part_point(stage, entry["part_prim"], entry["point"]) * inv.meters_per_unit
            floor = inv.lowest_point_z_m if inv.lowest_point_z_m is not None else -math.inf
            if point[2] - floor < block:
                # A tablet's tray, a toy frame's net at 1 cm: no room under it for the block.
                skipped.append(
                    {"action": "place_in", "name": entry["name"], "reason": "opening too shallow"}
                )
                continue
            opening = clear_drop_point(stage, inv, entry, block, triangles)
            if opening is None:
                skipped.append(
                    {
                        "action": "place_in",
                        "name": entry["name"],
                        "reason": "opening covered at rest",
                    }
                )
                continue
            actions.append(
                {
                    "action": "place_in",
                    "receiver": "inside",
                    "expect": "block_inside",
                    "declared": "receive",
                    "name": entry["name"],
                    "opening_m": opening.tolist(),
                }
            )
            break
    free = [e for e in entries if _FREE_TESTS.get(str(e.get("kind"))) in wanted]
    actions.extend(_free_actions(stage, inv, free, part_map, skipped))
    for kind in ("support", "insert"):
        for entry in entries:
            if entry.get("kind") == kind:
                skipped.append(
                    {"action": kind, "name": entry["name"], "reason": "needs a partner object"}
                )

    if "squeeze" in wanted:
        actions.extend(_squeeze_actions(stage, inv, triangles, part_map, any_body))
    if "fold" in wanted:
        actions.extend(_fold_actions(stage, inv, part_map, any_body))
    if tests is not None and any_body:
        # A listed test with nothing to run it on says so (the check reports it at authoring).
        planned = {protocol.DAILY_ACTIONS[a["action"]] for a in actions}
        reported = {protocol.DAILY_ACTIONS.get(n["action"]) for n in skipped}
        for test in protocol.DAILY_TESTS:
            if test in wanted and test not in planned | reported:
                skipped.append(
                    {"action": _ACTION_NAME[test], "reason": "listed, but nothing declared to run"}
                )
    return gt, part_map, skipped


# The test a free interaction's daily action is, and the daily action's name for each test.
_FREE_TESTS = {"pull": "pull", "stretch": "stretch", "turn_page": "turn_page"}
_ACTION_NAME = {test: name for name, test in reversed(protocol.DAILY_ACTIONS.items())}


def _squeeze_actions(
    stage: Any,
    inv: inventory_module.Inventory,
    triangles: dict[str, np.ndarray],
    part_map: dict[str, str],
    any_body: bool,
) -> list[dict[str, Any]]:
    """squeeze on the largest soft dynamic volume a plate can reach, else (``any_body``) on the
    largest dynamic volume or surface (a squeeze bottle's wall); [] when there is none."""
    prefix = inv.default_prim.rstrip("/") + "/"
    properties = _flexible_properties(stage, inv)
    volumes = [d for d in inv.deformables if d.kind == protocol.VOLUME]
    soft = [
        d
        for d in volumes
        if (
            (properties.get(d.path) or {}).get("youngs_modulus_pa", math.inf)
            <= SQUEEZE_MAX_MODULUS_PA
            or (properties.get(d.path) or {}).get("inflation")
        )
        and float(np.prod(_extent(stage, inv, d)[:2])) <= SQUEEZE_MAX_FOOTPRINT_M2
        and covered_share(stage, inv, d, triangles) <= SQUEEZE_MAX_COVERED_SHARE
    ]
    candidates = soft or (volumes or list(inv.deformables) if any_body else [])
    if not candidates:
        return []
    largest = max(candidates, key=lambda d: _extent(stage, inv, d).prod())
    name = "squeeze:" + largest.path.removeprefix(prefix)
    part_map[name] = largest.path.removeprefix(prefix)
    threshold = (
        squeeze_threshold(_extent(stage, inv, largest), properties.get(largest.path) or {})
        if largest.kind == protocol.VOLUME
        else SQUEEZE_MIN_COMPRESSION
    )
    return [
        {
            "action": "squeeze",
            "target": name,
            "expect": "deforms_recovers",
            "declared": "volume" if largest.kind == protocol.VOLUME else "surface",
            "min_compression": threshold,
        }
    ]


def _fold_actions(
    stage: Any, inv: inventory_module.Inventory, part_map: dict[str, str], any_body: bool
) -> list[dict[str, Any]]:
    """fold on the largest flat dynamic surface lying on the table, not bonded to a volume, else
    (``any_body``) on the largest dynamic surface; [] when there is none."""
    prefix = inv.default_prim.rstrip("/") + "/"
    surfaces = [d for d in inv.deformables if d.kind == protocol.SURFACE]
    volume_paths = {d.path for d in inv.deformables if d.kind == protocol.VOLUME}
    floor = inv.lowest_point_z_m if inv.lowest_point_z_m is not None else math.inf
    flat = [
        d
        for d in surfaces
        if (e := _extent(stage, inv, d))[2] <= FOLD_MAX_HEIGHT_SHARE * max(e[0], e[1])
        and _lowest(stage, inv, d) <= floor + FOLD_MAX_LIFT_M
        and not _attached(inv, d.path) & volume_paths
    ]
    candidates = flat or (surfaces if any_body else [])
    if not candidates:
        return []
    largest = max(candidates, key=lambda d: _extent(stage, inv, d)[:2].prod())
    name = "fold:" + largest.path.removeprefix(prefix)
    part_map[name] = largest.path.removeprefix(prefix)
    return [{"action": "fold", "target": name, "expect": "folds_and_stays", "declared": "surface"}]


def _free_actions(
    stage: Any,
    inv: inventory_module.Inventory,
    entries: list[dict[str, Any]],
    part_map: dict[str, str],
    skipped: list[dict[str, str]],
) -> list[dict[str, Any]]:
    """pull for the first ``pull`` with no joint, stretch for the first ``stretch`` and turn_page for the
    first ``turn_page`` that this asset can run, each with its part map entry."""
    prefix = inv.default_prim.rstrip("/") + "/"
    out: list[dict[str, Any]] = []
    done: set[str] = set()
    for entry in entries:
        kind, name = entry.get("kind"), entry["name"]
        if kind in done:
            continue
        if kind == "pull" and not entry.get("joint"):
            action = "pull"
            try:
                part_map[name] = hold_target(stage, inv, entry)
            except ValueError as exc:
                skipped.append({"action": action, "name": name, "reason": str(exc)})
                continue
            out.append(
                {
                    "action": action,
                    "target": name,
                    "expect": "follows",
                    "declared": kind,
                    "body": "dragged" if entry.get("drags_body") else "stays",
                }
            )
        elif kind == "stretch":
            action = "stretch"
            target = stretch_target(inv, entry)
            if target is None:
                reason = "no elastic part: a stretch needs a deformable or a rod"
                skipped.append({"action": action, "name": name, "reason": reason})
                continue
            part_map[name] = target.removeprefix(prefix)
            out.append(
                {
                    "action": action,
                    "target": name,
                    "expect": "stretches_retracts",
                    "declared": kind,
                    "retracts": bool(entry.get("retracts", True)),
                }
            )
        elif kind == "turn_page":
            action = "turn_page"
            leaf = _owning_body(inv, entry["part_prim"])
            bound = _attached(inv, leaf) & set(inv.rigid_bodies) if leaf else set()
            if leaf is None or leaf in inv.rigid_bodies or not bound:
                reason = "no dynamic leaf bound to a rigid part"
                skipped.append({"action": action, "name": name, "reason": reason})
                continue
            part_map[name] = leaf.removeprefix(prefix)
            out.append({"action": action, "target": name, "expect": "turns", "declared": kind})
        else:
            continue
        done.add(kind)
    return out


def stretch_target(inv: inventory_module.Inventory, entry: dict[str, Any]) -> str | None:
    """What stretch holds by its two ends: every segment of a declared rod (a coil spring, as the
    pattern ``.../<rod>_segment_*``), or the deformable the part is; None for a lone rigid body."""
    member = entry.get("member")
    if member:
        parent = str(entry["part_prim"]).rsplit("/", 1)[0]
        return f"{parent}/{member}_segment_*"
    body = _owning_body(inv, entry["part_prim"])
    if body is None or body in inv.rigid_bodies:
        return None
    return body


def squeeze_threshold(extent: np.ndarray, properties: dict[str, Any]) -> float:
    """The compression share squeeze asks of a soft volume of this rest ``extent`` (x, y, z) and these
    material ``properties``: half of F / (A E) for the probe's force over the face the plates
    press (the top, or the side of a tall body, as actions.squeeze_spec chooses), within
    [SQUEEZE_MIN_COMPRESSION, the check's default]."""
    most = float(protocol.RESPONSE["deforms_min_compression"])
    modulus = properties.get("youngs_modulus_pa")
    if properties.get("inflation") or not modulus:
        return SQUEEZE_MIN_COMPRESSION
    extent = np.asarray(extent, dtype=float)
    if extent[2] > SIDE_SQUEEZE_ASPECT * float(extent[:2].min()):
        face = 0.5 * float(extent[2]) * float(extent[:2].max())
    else:
        face = float(extent[0] * extent[1])
    force = float(protocol.PROBES["squeeze"].params["force_cap_n"])
    expected = force / (max(face, 1e-6) * float(modulus))
    return round(min(most, max(SQUEEZE_MIN_COMPRESSION, SQUEEZE_EXPECTED_SHARE * expected)), 4)


def _lowest(stage: Any, inv: inventory_module.Inventory, deformable: Any) -> float:
    rest = inventory_module.deformable_rest_points(stage, deformable, inv.meters_per_unit)
    return float(rest[:, 2].min())


def _extent(stage: Any, inv: inventory_module.Inventory, deformable: Any) -> np.ndarray:
    rest = inventory_module.deformable_rest_points(stage, deformable, inv.meters_per_unit)
    return np.ptp(rest, axis=0)
