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

"""Run eval probes on one asset: uv run python -m usdcraft.simulation.eval --help.

The launcher runs in USDCraft's environment. It reads the asset's schemas, writes one
``input.json`` (plus collider samples) per run, starts a fresh engine process with the selected
backend worker, and then computes the observations from the worker's trajectory with the shared
metrics. Backend workers only load, step and record (contract in ``trajectory.py`` and
``RUNNER_CONTRACT`` below).
"""

from __future__ import annotations

import argparse
import csv
import dataclasses
import hashlib
import json
import math
import os
import re
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import IO, Any

import numpy as np

from ..engine import ENGINE_PYTHON_ENV, resolve_engine_python
from . import actions as actions_module
from . import declared as declared_module
from . import inventory as inventory_module
from . import liquid as liquid_module
from . import metrics, protocol, responses, rules, solids, workcell
from .trajectory import Trajectory

WORKERS = {
    "physx": Path(__file__).with_name("_physx_worker.py"),
}
SCHEMA_INPUT = "usdcraft.eval_input.v1"
RUNNER_CONTRACT = """\
Worker: <engine python> <worker.py> --input <input.json>
Reads input.json (schema usdcraft.eval_input.v1) and points.npz (body_point_local/index).
Writes input["raw_report"] (JSON) and input["trajectory"] (usdcraft.eval_trajectory.v1).
Raw report keys: status (completed | failed | not_implemented), failure ({step, time_s, reason}
or a string), versions ({package: version}), engine ({solver, dt_s, substeps, ...}),
backend_mapping ({...}), load ({counts, engine_check, step_ms_median, gpu_memory_mib, ...}).
Workers never repair or override asset coefficients and never compute observations."""
# Kit reads this; the USD 0.25.5 physics parser crashes on many colliders when
# multithreaded (e1), and one thread costs nothing in a single-asset run.
ENGINE_ENV = {"OMNI_KIT_ACCEPT_EULA": "YES", "PXR_WORK_THREAD_LIMIT": "1"}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _run_engine(
    command: list[str], log: IO[str], *, env: dict[str, str], cwd: Path, timeout: float | None
) -> int:
    """Run one wrapper process; on timeout kill its whole group so Kit cannot outlive it."""
    process = subprocess.Popen(
        command, stdout=log, stderr=subprocess.STDOUT, env=env, cwd=cwd, start_new_session=True
    )
    try:
        return process.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        process.wait()
        raise


def placement_z(inv: inventory_module.Inventory, probe: protocol.Probe, stage: Any = None) -> float:
    """World z offset that puts the asset's lowest collider point at the probe's height, or its
    mean height at ``com_height_m`` for the cloth probes that say so, raised when that would put
    its lowest point within COM_PLACED_CLEARANCE_M of the table or of the sphere's top (a tall
    cloth asset centred at 0.3 m started 18 cm into the table and inside the sphere)."""
    lowest = inv.lowest_point_z_m or 0.0
    if "com_height_m" in probe.params and stage is not None:
        points = inventory_module.rest_points_world(stage, inv)
        z = float(probe.params["com_height_m"]) - float(points[:, 2].mean())
        floor = COM_PLACED_CLEARANCE_M
        if "sphere_center_m" in probe.params:
            top = float(probe.params["sphere_center_m"][2]) + float(probe.params["sphere_radius_m"])
            floor += top
        return max(z, floor - float(points[:, 2].min()))
    if probe.id in MOUNTED_PROBES and inv.mounts:
        # Installed on its mounts, clear of the table (the mounts are welded where they are).
        return MOUNT_CLEARANCE_M - lowest
    if probe.id == "drop":
        return float(probe.params["drop_height_m"]) - lowest
    clearance = probe.params.get("clearance_m", protocol.TABLE_CLEARANCE_M)
    return float(clearance) - lowest


# A cloth probe placed by its mean height keeps its lowest point at least this far above the table
# (and above cloth_drape's sphere).
COM_PLACED_CLEARANCE_M = 0.05
# pick and drop of an asset with mounts hang it this far above the table, its mounts held by the
# scene (a stage curtain dropped with its 3 m rail from 4 m diverged; an
# installed asset is not dropped).
MOUNT_CLEARANCE_M = 0.05
# Points this close above the asset's lowest point are what it is set down on.
LOWEST_BAND_M = 0.005


def placed_xy(rest: np.ndarray, translation: Any, orientation: Any = None) -> np.ndarray:
    """Horizontal positions (N, 2) of the asset's rest points ``rest`` (its own world frame)
    once turned by ``orientation`` (xyzw, or None) and moved by ``translation``."""
    points = np.asarray(rest, dtype=float).reshape(-1, 3)
    if orientation is not None:
        from scipy.spatial.transform import Rotation

        points = Rotation.from_quat(orientation).apply(points)
    return points[:, :2] + np.asarray(translation[:2], dtype=float)


def lowest_point_off_table(
    rest: np.ndarray, translation: Any, table_size_m: float = workcell.TABLE_SIZE_M
) -> bool:
    """Whether none of the asset's lowest points (``LOWEST_BAND_M``) lies over the table top
    once placed at ``translation``: an installed object authored without mounts (an awning's pull
    cord hanging past the table edge) then falls past the edge onto the table instead of
    standing on it. ``rest`` holds the asset's rest points in its own world frame."""
    if not len(rest):
        return False
    band = rest[rest[:, 2] <= rest[:, 2].min() + LOWEST_BAND_M]
    xy = band[:, :2] + np.asarray(translation[:2], dtype=float)
    return not bool((np.abs(xy) <= table_size_m / 2).all(axis=1).any())


MOUNTED_PROBES = ("pick", "drop", "cloth_drape")

ROD_PROBES = ("rod_root_hold",)
# Probes that hold or hang a named part (--target).
TARGET_PROBES = ("pick",)
# --target auto: the grasp feature functions a hand carries an object by, most preferred first.
AUTO_GRIP_FUNCTIONS = ("handle", "grip", "rim", "body", "base")


# A root body this much smaller than the asset's largest deformable is hardware sewn on (a zipper
# pull, a buckle): a hand lifts a coat by its collar, not by its zipper pull.
HARDWARE_SIZE_RATIO = 0.15


def _hardware(stage: Any, inv: inventory_module.Inventory, roots: list[str]) -> set[str]:
    """The root bodies under HARDWARE_SIZE_RATIO of the largest deformable's extent."""
    if not inv.deformables or not roots:
        return set()
    from pxr import Usd, UsdGeom

    cloth = max(
        np.ptp(inventory_module.deformable_rest_points(stage, d, inv.meters_per_unit), axis=0).max()
        for d in inv.deformables
    )
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_])
    small = set()
    for body in roots:
        box = cache.ComputeWorldBound(stage.GetPrimAtPath(body)).ComputeAlignedRange()
        size = 0.0 if box.IsEmpty() else max(box.GetSize()) * inv.meters_per_unit
        if size < HARDWARE_SIZE_RATIO * cloth:
            small.add(body)
    return small


# A rod end whose welded parts weigh under this share of the other end's hangs from it: lifting
# a windsock's 0.47 kg mouth ring pushed its chain into the 16 kg mast and the sock went
# non-finite, where lifting the mast carried it all.
HANGING_END_MASS_SHARE = 0.1


def _weld_groups(inv: inventory_module.Inventory) -> dict[str, str]:
    """Each rigid body's representative among the bodies FIXED joints weld to it."""
    parent = {b: b for b in inv.rigid_bodies}

    def find(b: str) -> str:
        while parent[b] != b:
            parent[b] = parent[parent[b]]
            b = parent[b]
        return b

    for j in inv.joints:
        if j.type == "PhysicsFixedJoint" and j.body0 in parent and j.body1 in parent:
            parent[find(j.body0)] = find(j.body1)
    return {b: find(b) for b in inv.rigid_bodies}


def _hanging_rod_ends(stage: Any, inv: inventory_module.Inventory) -> set[str]:
    """Rod end fittings that hang from a much heavier part at the rod's other end."""
    if not inv.rod_ends:
        return set()
    group = _weld_groups(inv)
    mass: dict[str, float] = {}
    for b in inv.rigid_bodies:
        value = stage.GetPrimAtPath(b).GetAttribute("physics:mass").Get()
        mass[group[b]] = mass.get(group[b], 0.0) + float(value or 0.0)
    light = set()
    for ends in inv.rod_ends:
        groups = [mass.get(group[e], 0.0) if e in group else 0.0 for e in ends]
        for end, own, other in ((ends[0], groups[0], groups[1]), (ends[1], groups[1], groups[0])):
            if end in group and own < HANGING_END_MASS_SHARE * other:
                light.add(end)
    return light


def _part_mass(stage: Any, path: str) -> float:
    prim = stage.GetPrimAtPath(path)
    for name in ("physics:mass", "omniphysics:mass"):
        value = prim.GetAttribute(name).Get() if prim.GetAttribute(name) else None
        if value:
            return float(value)
    return 0.0


def _dangling_deformables(
    stage: Any, inv: inventory_module.Inventory, moved: set[str], group: dict[str, str]
) -> set[str]:
    """Deformables fastened only to rigid bodies that a joint moves (not to a root), which with
    their fittings weigh under HANGING_END_MASS_SHARE of the asset: they dangle from it, and a
    hand does not carry the asset by them. Lifting a 4.3 kg baby bouncer by the 12 g plush toy
    on its 85 mm toy-bar cord tore the cord apart (non-finite at the lift)."""
    total = sum(_part_mass(stage, b) for b in inv.rigid_bodies) + sum(
        _part_mass(stage, d.path) for d in inv.deformables
    )
    group_mass: dict[str, float] = {}
    for b in inv.rigid_bodies:
        group_mass[group[b]] = group_mass.get(group[b], 0.0) + _part_mass(stage, b)
    fittings: dict[str, set[str]] = {}
    for path in inv.attachments:
        prim = stage.GetPrimAtPath(path)
        ends = [
            str(t)
            for name in ("attachable0", "attachable1")
            for t in prim.GetRelationship(f"physxAutoDeformableAttachment:{name}").GetTargets()
        ]
        for end in ends:
            fittings.setdefault(end, set()).update(e for e in ends if e != end)
    dangling = set()
    for d in inv.deformables:
        held = fittings.get(d.path, set())
        if not held or not all(f in group and f in moved for f in held):
            continue
        mass = _part_mass(stage, d.path) + sum(group_mass[group[f]] for f in held)
        if total and mass < HANGING_END_MASS_SHARE * total:
            dangling.add(d.path)
    return dangling


# A volume this round (smallest over largest rest extent) is a ball to a one-point grip.
ROUND_SHARE = 0.8


def _held_on_top(
    stage: Any,
    inv: inventory_module.Inventory,
    data: dict[str, Any],
    feature: dict[str, Any],
    center: Any,
) -> bool:
    """Whether a one-point auto grip takes this volume at its top instead of at its feature's
    centre: an inflated or filled volume (``inflation`` in ``usdcraft:flexibles``), or a round one
    whose best feature is only its body or base, held lower than a hand's radius below its top
    and not by a handle. A one-point grip on the side of a ball rolls it about that point instead
    of lifting it: from the side a beach ball followed 2 % of the lift and an exercise ball 1 %,
    from the top 98 % and 92 % (PhysX)."""
    part = feature["part_prim"]
    deformable = next(d for d in inv.deformables if d.path == part)
    if deformable.kind != protocol.VOLUME or feature.get("function") == "handle":
        return False
    flexibles = data.get("flexibles") or "[]"
    flexibles = json.loads(flexibles) if isinstance(flexibles, str) else flexibles
    inflated = any(
        f.get("prim") == part and (f.get("properties") or {}).get("inflation") for f in flexibles
    )
    rest = inventory_module.deformable_rest_points(stage, deformable, inv.meters_per_unit)
    extent = np.ptp(rest, axis=0)
    round_body = extent.min() >= ROUND_SHARE * extent.max()
    if not (inflated or (round_body and feature.get("function") in ("body", "base"))):
        return False
    # The feature centre is in the asset frame, as grip_spec's point region reads it.
    return float(center[2]) < rest[:, 2].max() - actions_module.grip_radius(rest)


def declared_selection(
    listed: list[str] | None, probe: list[str] | None, *, every_applicable: bool
) -> tuple[str, set[str] | None, list[str]]:
    """What a ``--gt declared`` run selects: (selection, the tests declared_plan plans, the type
    tests run beside the planned actions).

    an asset runs drop, pick and the tests its plan lists (``declared``); one
    without a plan runs drop, pick and the daily actions its interactions imply (``legacy``,
    ``declared.LEGACY_DAILY``). ``--probe applicable`` asks for the type-based set
    (``applicable``: every daily action its declarations and bodies allow, the type probes
    added by main) and named ``--probe`` tests for exactly those (``requested``)."""
    if every_applicable:
        return "applicable", set(protocol.DAILY_TESTS), []
    if probe:
        return "requested", set(probe), []
    if listed is None:
        return "legacy", None, ["drop"]
    tests = {*protocol.ALWAYS_RUN, *listed}
    daily = (*protocol.DAILY_TESTS, "pick")
    return "declared", tests, [t for t in protocol.CATALOG if t in tests and t not in daily]


def lift_by_auto_target(
    gt: dict[str, Any], part_map: dict[str, str], not_run: list[dict[str, str]], target: str
) -> None:
    """Every asset is lifted: a declared plan without a pick lifts by ``target`` (the part
    auto_grip_target chooses), recorded as ``declared: auto``, instead of leaving pick out."""
    part_map["auto"] = target
    gt["grasp"] = {"target": "auto", "expect": "holds_together", "declared": "auto"}
    not_run[:] = [n for n in not_run if n.get("reason") != "no pick declared"]


def auto_grip_target(stage: Any, inv: inventory_module.Inventory) -> dict[str, Any]:
    """The asset's first declared ``pick``, held at its point (declared.pick_target); without
    one, the part a hand carries the asset by, from the graspable features in the default prim's
    ``customData["usdcraft"]["features"]``: a feature on a root body (one no joint moves, so
    lifting it carries the asset rather than pulling on a hinge) or on a deformable, by
    AUTO_GRIP_FUNCTIONS order, then root bodies first, then the features' own order; hardware
    (a root body much smaller than the asset's cloth, _hardware) only after all others. A
    deformable is taken at the node nearest its feature's region centre, or at its top when the
    feature has no region or the volume is a ball or other inflated body (_held_on_top). Without such a feature, the first root body, else the largest
    deformable at its centre. When every root body is a mount, any non-mount body counts."""
    declared = declared_module.pick_target(stage, inv)
    if declared is not None:
        return declared
    # A FIXED joint welds, it moves nothing: a mast welded to its bearing still carries the asset.
    moved = {
        j.body1
        for j in inv.joints
        if j.body0
        and j.body1
        and not j.excluded_from_articulation
        and j.type != "PhysicsFixedJoint"
    }
    # A mount is held by the scene, not carried by the hand. An asset hung on its mounts (a swing
    # whose roots are its two hooks) is taken by any body that is not a mount.
    group = _weld_groups(inv)
    held = {b for b in inv.rigid_bodies if group[b] in {group.get(m) for m in inv.mounts}}
    roots = [
        b
        for b in inv.rigid_bodies
        if b not in moved and b not in held and b not in _hanging_rod_ends(stage, inv)
    ]
    if not roots and inv.mounts:
        roots = [b for b in inv.rigid_bodies if b not in held]
    deformables = {d.path: d for d in inv.deformables}
    if not roots and not deformables:
        raise ValueError("no rigid body or deformable to grip")
    data = stage.GetPrimAtPath(inv.default_prim).GetCustomDataByKey("usdcraft") or {}
    features = data.get("features") or "[]"
    features = json.loads(features) if isinstance(features, str) else features
    rank = {f: i for i, f in enumerate(AUTO_GRIP_FUNCTIONS)}
    dangling = _dangling_deformables(stage, inv, moved, group)
    usable = [
        f
        for f in features
        if f.get("graspable")
        and not f.get("avoid_reason")
        and (f.get("part_prim") in roots or f.get("part_prim") in deformables)
        and f.get("part_prim") not in dangling
    ]
    hardware = _hardware(stage, inv, roots)
    usable.sort(
        key=lambda f: (
            f["part_prim"] in hardware,
            rank.get(f.get("function"), len(rank)),
            f["part_prim"] not in roots,
        )
    )
    prefix = inv.default_prim.rstrip("/") + "/"
    if usable:
        chosen = usable[0]
        part = chosen["part_prim"]
        target = part.removeprefix(prefix)
        center = (chosen.get("regions") or [{}])[0].get("center")
        if part in deformables and center and _held_on_top(stage, inv, data, chosen, center):
            target += ":top"
        elif part in deformables and center:
            x, y, z = (float(v) for v in center)
            target += f":point:{x:.4f},{y:.4f},{z:.4f}"
        elif part in deformables:
            target += ":top"
        return {"target": target, "feature": chosen.get("name"), "function": chosen.get("function")}
    if roots:
        return {"target": roots[0].removeprefix(prefix), "feature": None, "function": None}
    largest = max(
        inv.deformables,
        key=lambda d: np.ptp(inventory_module.deformable_rest_points(stage, d, 1.0), axis=0).max(),
    )
    return {
        "target": largest.path.removeprefix(prefix) + ":center",
        "feature": None,
        "function": None,
    }


ROD_ROOT_CLEARANCE_M = 0.05
# ... at most this high: a 5 m cable held 4.8 m up swung its plug to 8 m/s and
# diverged; past this the rod's end lies on the table. Lowered to 1 m: a chalk
# reel's line, two yarn strands and a curtain weight cord held near 2 m diverged, and passed with
# ten long ropes and cables that already passed at 1 m.
ROD_ROOT_MAX_HEIGHT_M = 1.0
# rod_root_hold starts with the rod lying on the table in its rest shape, its lowest point this
# far up, and the hand lifts the root to its height (soft ropes, a bungee cord
# and a bead garland held up in their coiled rest shape from the first step fell free, unrolled
# like a whip and diverged within 0.6 s).
ROD_ROOT_TABLE_CLEARANCE_M = 0.002
# ... after resting this long, along a smoothstep sampled at this many waypoints.
ROD_ROOT_REST_S = 0.5
ROD_ROOT_LIFT_WAYPOINTS = 9


def rod_length(stage: Any, inv: inventory_module.Inventory) -> float:
    """The longest rod chain's length along its members' centres (a coiled cord is longer than
    its extent), end to end."""
    best = 0.0
    for chain, ends in zip(inv.rod_chains, inv.rod_ends, strict=False):
        centers = {
            b: actions_module.part_points(stage, inv, b, [0.0, 0.0, 0.0]).mean(0) for b in chain
        }
        edges: dict[str, list[str]] = {b: [] for b in chain}
        for j in inv.joints:
            if j.body0 in centers and j.body1 in centers and not j.excluded_from_articulation:
                edges[j.body0].append(j.body1)
                edges[j.body1].append(j.body0)
        # Walk the path from one end.
        start = ends[0] if ends and ends[0] in centers else chain[0]
        order, prev = [start], None
        while True:
            nxt = [b for b in edges[order[-1]] if b != prev and b not in order]
            if not nxt:
                break
            prev = order[-1]
            order.append(nxt[0])
        steps = np.diff(np.array([centers[b] for b in order]), axis=0)
        best = max(best, float(np.linalg.norm(steps, axis=1).sum()))
    return best


def rod_root_probe(
    stage: Any, inv: inventory_module.Inventory, probe: protocol.Probe
) -> protocol.Probe:
    """rod_root_hold with its root as high as the rod is long (its chain, or its extent when that
    is longer) plus ROD_ROOT_CLEARANCE_M: a cantilever that droops all the way
    or a rod that hangs straight down stays clear of the table."""
    points = inventory_module.rest_points_world(stage, inv)
    extent = float(np.linalg.norm(np.ptp(points, axis=0))) if len(points) else 0.0
    height = min(max(extent, rod_length(stage, inv)) + ROD_ROOT_CLEARANCE_M, ROD_ROOT_MAX_HEIGHT_M)
    return dataclasses.replace(probe, params=probe.params | {"root_height_m": round(height, 4)})


def rod_pose(
    stage: Any, inv: inventory_module.Inventory, probe: protocol.Probe
) -> tuple[list[float], list[float]]:
    """Translation and (x, y, z, w) rotation for rod_root_hold: root-to-tip along +x, the root at
    (root_x_m, the asset's y), the asset lying on the table with its lowest point
    ROD_ROOT_TABLE_CLEARANCE_M up; the asset frame turns about its own origin."""
    from pxr import Usd, UsdGeom
    from scipy.spatial.transform import Rotation

    root, tip = inv.rod_ends[0]
    cache = UsdGeom.XformCache(Usd.TimeCode.Default())

    def origin(path: str) -> np.ndarray:
        matrix = cache.GetLocalToWorldTransform(stage.GetPrimAtPath(path))
        return np.array(matrix.ExtractTranslation(), dtype=float) * inv.meters_per_unit

    rotation, _ = Rotation.align_vectors([[1.0, 0.0, 0.0]], [origin(tip) - origin(root)])
    root_at = rotation.apply(origin(root))
    params = probe.params
    _, y = workcell.ASSET_XY_M
    translation = np.array([params["root_x_m"], y, 0.0]) - root_at
    # Lying on the table, turned: the hand lifts the root from there (rod_root_spec).
    points = inventory_module.rest_points_world(stage, inv)
    lowest = float(rotation.apply(points)[:, 2].min()) if len(points) else float(root_at[2])
    translation[2] = ROD_ROOT_TABLE_CLEARANCE_M - lowest
    return translation.tolist(), rotation.as_quat().tolist()


def rod_root_spec(
    stage: Any,
    inv: inventory_module.Inventory,
    probe: protocol.Probe,
    translation: list[float],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """rod_root_hold's hand and schedule: the hand holds the rigid body at the rod's root (the
    articulation root nearest it, as a hand takes a cord by its plug, else the root member) from
    the start, where the rod lies on the table (rod_pose). It rests ROD_ROOT_REST_S, lifts the
    root by a smoothstep to root_height_m at lift_s, keeps it level for cantilever_s, then turns
    it by turn_deg about +y over turn_s (root-to-tip +x turns to -z) and holds it there; it never
    lets go."""
    from pxr import Usd, UsdGeom
    from scipy.spatial.transform import Rotation

    root = inv.rod_ends[0][0]
    # A rod hung on an operated body is its own articulation, rooted at its first segment and
    # joined to the fitting it leaves outside the tree: the hand takes that fitting (a 0.35 kg
    # twine reel's case hung from the 28 mg segment it held diverged within 0.2 s).
    segments = {body for chain in inv.rod_chains for body in chain}
    root = next(
        (
            j.body0
            for j in inv.joints
            if j.body1 == root
            and j.excluded_from_articulation
            and j.body0 in inv.rigid_bodies
            and j.body0 not in segments
        ),
        root,
    )
    cache = UsdGeom.XformCache(Usd.TimeCode.Default())

    def origin(path: str) -> np.ndarray:
        matrix = cache.GetLocalToWorldTransform(stage.GetPrimAtPath(path))
        return np.array(matrix.ExtractTranslation(), dtype=float) * inv.meters_per_unit

    roots = [r for r in inv.articulation_roots if r in inv.rigid_bodies]
    held = min(roots, key=lambda r: float(np.linalg.norm(origin(r) - origin(root))), default=root)
    if held not in inv.rigid_bodies:
        held = root
    grip = grip_spec(stage, inv, held.removeprefix(inv.default_prim + "/"), translation)
    lift_s = float(probe.params["lift_s"])
    # From where the hand holds the root on the table to root_height_m, the root's set height.
    _, rotation = rod_pose(stage, inv, probe)
    root_at = Rotation.from_quat(rotation).apply(origin(inv.rod_ends[0][0])) + translation
    rise = max(float(probe.params["root_height_m"]) - float(root_at[2]), 0.0)
    path = [[0.0, 0.0, 0.0, 0.0]]
    for k in range(ROD_ROOT_LIFT_WAYPOINTS):
        u = k / (ROD_ROOT_LIFT_WAYPOINTS - 1)
        t = ROD_ROOT_REST_S + u * (lift_s - ROD_ROOT_REST_S)
        path.append([t, 0.0, 0.0, rise * u * u * (3 - 2 * u)])
    start = lift_s + float(probe.params["cantilever_s"])
    turn = [
        [start, 0.0, 0.0, 0.0],
        [start + float(probe.params["turn_s"]), 0.0, float(probe.params["turn_deg"]), 0.0],
    ]
    action = {
        "target_part": held,
        "hold_from_s": 0.0,
        "path": path,
        "turn_deg": turn,
    }
    return grip, action


def fit_spec(
    stage: Any,
    inv: inventory_module.Inventory,
    receiver_usd: Path,
    probe: protocol.Probe,
) -> tuple[list[float], dict[str, Any]]:
    """insert_seat: stand the receiver on the table; put the insert over the receiver's footprint centre,
    as authored (upright), at the height where its visual mesh first touches the receiver's
    (rays down from the insert and up from the receiver), plus the start gap."""
    import trimesh
    from pxr import Usd

    receiver_stage = Usd.Stage.Open(str(receiver_usd))
    receiver_inv = inventory_module.classify(receiver_usd)
    receiver_at = np.array(
        [*workcell.ASSET_XY_M, placement_z(receiver_inv, protocol.PROBES["pick"])]
    )
    receiver = inventory_module.visual_triangles(receiver_stage, receiver_inv) + receiver_at
    insert = inventory_module.visual_triangles(stage, inv)
    r_low, r_high = receiver.reshape(-1, 3).min(0), receiver.reshape(-1, 3).max(0)
    i_low, i_high = insert.reshape(-1, 3).min(0), insert.reshape(-1, 3).max(0)
    xy = (r_low[:2] + r_high[:2]) / 2 - (i_low[:2] + i_high[:2]) / 2
    above = np.array([xy[0], xy[1], r_high[2] - i_low[2] + 0.01])
    insert_mesh = trimesh.Trimesh(
        insert.reshape(-1, 3) + above, np.arange(len(insert) * 3).reshape(-1, 3)
    )
    receiver_mesh = trimesh.Trimesh(
        receiver.reshape(-1, 3), np.arange(len(receiver) * 3).reshape(-1, 3)
    )

    def clearance(origins: np.ndarray, mesh: trimesh.Trimesh, direction: float) -> float:
        rng = np.random.default_rng(0)
        if len(origins) > 4000:
            origins = origins[rng.choice(len(origins), 4000, replace=False)]
        directions = np.tile([0.0, 0.0, direction], (len(origins), 1))
        hits, rays, _ = mesh.ray.intersects_location(origins, directions, multiple_hits=False)
        if not len(hits):
            return float("inf")
        return float(np.abs(hits[:, 2] - origins[rays, 2]).min())

    drop = min(
        clearance(insert_mesh.vertices, receiver_mesh, -1.0),
        clearance(receiver_mesh.vertices, insert_mesh, 1.0),
    )
    if not np.isfinite(drop):
        raise ValueError("The insert never meets the receiver straight below it")
    seat = above - [0.0, 0.0, drop]
    start = seat + [0.0, 0.0, float(probe.params["start_above_m"])]
    return start.tolist(), {
        "receiver_usd": str(receiver_usd),
        "receiver_translation_m": receiver_at.tolist(),
        "seat_translation_m": seat.tolist(),
        "start_above_m": float(probe.params["start_above_m"]),
    }


def camera_view(
    stage: Any,
    inv: inventory_module.Inventory,
    probe: protocol.Probe,
    translation: list[float],
    orientation: list[float] | None = None,
    extra_points: np.ndarray | None = None,
) -> dict[str, list[float]]:
    """A fixed three-quarter view that frames the asset over the whole probe: from the ground
    to its start height, plus the lift of pick."""
    from scipy.spatial.transform import Rotation

    points = inventory_module.rest_points_world(stage, inv)
    if orientation is not None and len(points):
        points = Rotation.from_quat(orientation).apply(points)
    points = points + np.asarray(translation)
    if not len(points):
        points = np.zeros((1, 3))
    if extra_points is not None and len(extra_points):
        points = np.concatenate([points, extra_points])
    low, high = points.min(0), points.max(0)
    low[2] = 0.0
    if probe.id == "pick":
        high[2] += float(probe.params["lift_m"])
    center = (low + high) / 2
    radius = max(float(np.linalg.norm(high - low)) / 2, 0.08)
    # 18 mm focal length on the 20.955 x 15.7 mm aperture of a 960 x 720 frame: about 47 degrees
    # tall. Back off until the bounding sphere fits the height with a 15 % margin.
    half_height = np.arctan(15.7 / 2 / 18.0)
    direction = np.array([1.0, -1.4, 0.8]) / np.linalg.norm([1.0, -1.4, 0.8])
    eye = center + direction * 1.15 * radius / np.sin(half_height)
    return {"eye": eye.tolist(), "target": center.tolist()}


# open_close raises the held body until the operated part sweeps at least this far above the table.
OPERATE_TABLE_CLEARANCE_M = 0.01


# A deformable grip region: nodes within this distance of the corner nearest +x+y.
CORNER_RADIUS_M = 0.01


def grip_member(
    stage: Any, inv: inventory_module.Inventory, pattern: str, translation: list[float]
) -> str:
    """The one body a grip takes on a part mapped to many links (a rod spring's segments): the
    rigid member nearest the centre of them all, where a hand would take the coil, among those
    not far lighter than the heaviest (a bracelet is taken by a bead, not by a 1.6 mg segment of
    its thread, which blew up holding the 29 g bracelet)."""
    from .metrics import matches_part

    members = [p for p in inv.rigid_bodies if matches_part(p, pattern)]
    if not members:
        raise ValueError(f"pick target {pattern} matches no rigid body")
    centers = [actions_module.part_points(stage, inv, p, translation).mean(0) for p in members]
    middle = np.mean(centers, axis=0)
    weight = _member_weights(stage, members)
    kept = [i for i in range(len(members)) if weight[i] >= weight.max() / GRIP_MEMBER_MASS_RATIO]
    return members[min(kept, key=lambda i: float(np.linalg.norm(centers[i] - middle)))]


# A grip takes no member lighter than the heaviest by more than this factor.
GRIP_MEMBER_MASS_RATIO = 100.0


def _member_weights(stage: Any, members: list[str]) -> np.ndarray:
    """Each member's authored mass, or the volume of its world bounds when any has none."""
    from pxr import Usd, UsdGeom, UsdPhysics

    masses = []
    for path in members:
        prim = stage.GetPrimAtPath(path)
        mass = (
            UsdPhysics.MassAPI(prim).GetMassAttr().Get()
            if prim.HasAPI(UsdPhysics.MassAPI)
            else None
        )
        masses.append(float(mass or 0.0))
    if all(m > 0 for m in masses):
        return np.asarray(masses)
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_])
    sizes = [
        cache.ComputeWorldBound(stage.GetPrimAtPath(p)).ComputeAlignedRange().GetSize()
        for p in members
    ]
    return np.asarray([float(s[0] * s[1] * s[2]) for s in sizes])


def grip_spec(
    stage: Any, inv: inventory_module.Inventory, target: str, translation: list[float]
) -> dict[str, Any]:
    """Where pick holds the asset: a rigid part (by a fixed joint) or a deformable region (by an
    attached kinematic sphere). ``target`` is ``part`` or ``part:region`` with the part path
    relative to the default prim; region is ``corner``, ``top[:<m>]``, ``center``, ``edge`` or
    ``point:<x>,<y>,<z>`` (the nearest node to that asset-frame point). A rigid part is held at
    the centre of its collider bounds, or at ``local:<x>,<y>,<z>`` in its body frame (a declared
    hold)."""
    part, _, region = target.partition(":")
    path = f"{inv.default_prim}/{part.strip('/')}"
    if "*" in path:
        path = grip_member(stage, inv, path, translation)
    if path in inv.rigid_bodies and region.startswith("local:"):
        offset = [float(v) for v in region.removeprefix("local:").split(",")]
        return {"kind": "body", "part": path, "local_offset_m": offset, "region": "declared"}
    if path in inv.rigid_bodies:
        # Hold the part at the centre of its collider bounds, in its own frame: where a hand
        # would take it, not at its frame origin (a cabinet's origin sits at its base).
        points = inventory_module.body_points(stage, inv).get(path)
        centre = (points.min(0) + points.max(0)) / 2 if points is not None else np.zeros(3)
        return {"kind": "body", "part": path, "local_offset_m": centre.tolist()}
    deformable = next((d for d in inv.deformables if d.path == path), None)
    if deformable is None:
        raise ValueError(f"pick target {path} is neither a rigid body nor a deformable")
    rest = inventory_module.deformable_rest_points(stage, deformable, inv.meters_per_unit)
    rest = rest + np.asarray(translation)
    hand = actions_module.grip_radius(rest)
    if region == "corner":
        center, radius = rest[np.argmax(rest[:, 0] + rest[:, 1])], CORNER_RADIUS_M
    elif region == "top" or region.startswith("top:"):
        radius = float(region.removeprefix("top:")) if region != "top" else hand
        top = rest[rest[:, 2] >= rest[:, 2].max() - radius]
        # A real node nearest the top's centre: that centre can fall in a hole (a collar).
        center = top[np.argmin(np.linalg.norm(top - top.mean(0), axis=1))]
    elif region == "center":
        # The node nearest the middle of the part seen from above, on its top.
        middle = (rest[:, :2].min(0) + rest[:, :2].max(0)) / 2
        near = np.linalg.norm(rest[:, :2] - middle, axis=1)
        center, radius = rest[np.argmin(near - 1e-3 * rest[:, 2])], hand
    elif region == "edge":
        center = actions_module.fold_grip(rest)
        radius = hand
    elif region.startswith("point:"):
        # The node nearest a point given in the asset's frame (an auto target's feature).
        point = np.array([float(v) for v in region.removeprefix("point:").split(",")])
        near = np.linalg.norm(rest - (point + np.asarray(translation)), axis=1)
        center, radius = rest[np.argmin(near)], hand
    else:
        raise ValueError(
            "A deformable target needs a region (corner, top[:<m>], center, edge or "
            f"point:<x>,<y>,<z>): {target}"
        )
    return {
        "kind": "deformable",
        "part": path,
        "region": region,
        "center_m": center.tolist(),
        "radius_m": radius,
    }


def grip_world_point(
    stage: Any,
    inv: inventory_module.Inventory,
    grip: dict[str, Any],
    translation: list[float],
    orientation: list[float] | None = None,
) -> np.ndarray:
    """Where the grip takes the part at rest, in the world (the asset turned by ``orientation``
    first when the placement sets one)."""
    if grip["kind"] != "body":
        return np.asarray(grip["center_m"], dtype=float)
    from pxr import Usd, UsdGeom

    cache = UsdGeom.XformCache(Usd.TimeCode.Default())
    prim = stage.GetPrimAtPath(grip["part"])
    frame = np.asarray(inventory_module.body_frame(cache, prim), dtype=float)
    offset = np.asarray(grip["local_offset_m"], dtype=float)
    point = offset @ frame[:3, :3] + frame[3, :3] * inv.meters_per_unit
    if orientation is not None:
        from scipy.spatial.transform import Rotation

        point = Rotation.from_quat(orientation).apply(point)
    return point + np.asarray(translation)


# open_close holds a hinged part at its middle unless that is this close to the hinge axis, as a share of
# the part's farthest reach from it; then at its far end (a clothespin's middle
# is its pivot, and a push there cannot turn it).
LEVER_MIN_SHARE = 0.4
LEVER_END_SHARE = 0.8  # the far end: points this share of the farthest reach, or farther


def lever_grip(
    stage: Any, inv: inventory_module.Inventory, grip: dict[str, Any], joint: dict[str, Any] | None
) -> dict[str, Any]:
    """The body grip of open_close moved from the middle of a hinged part to its end farthest from the
    hinge axis when the middle is too near the axis to turn the part."""
    if grip["kind"] != "body" or joint is None or joint["kind"] != "rotate":
        return grip
    local = inventory_module.body_points(stage, inv).get(grip["part"])
    if local is None:
        return grip
    from pxr import Usd, UsdGeom

    cache = UsdGeom.XformCache(Usd.TimeCode.Default())
    frame = np.asarray(
        inventory_module.body_frame(cache, stage.GetPrimAtPath(grip["part"])), dtype=float
    )
    to_world = lambda p: p @ frame[:3, :3] + frame[3, :3] * inv.meters_per_unit  # noqa: E731
    anchor, axis = np.asarray(joint["anchor_m"]), np.asarray(joint["axis"])

    def reach(points: np.ndarray) -> np.ndarray:
        rel = to_world(points) - anchor
        return np.linalg.norm(rel - np.outer(rel @ axis, axis), axis=1)

    arms = reach(local)
    middle = np.asarray(grip["local_offset_m"], dtype=float)
    if float(reach(middle[None])[0]) >= LEVER_MIN_SHARE * float(arms.max()):
        return grip
    tip = local[int(np.argmax(arms))]
    end = (arms >= LEVER_END_SHARE * arms.max()) & (
        np.linalg.norm(local - tip, axis=1) <= (1 - LEVER_END_SHARE) * 2 * arms.max()
    )
    return grip | {"local_offset_m": local[end].mean(0).tolist()}


def end_hold(
    stage: Any,
    inv: inventory_module.Inventory,
    pattern: str,
    end: np.ndarray,
    radius: float,
    translation: list[float],
) -> dict[str, Any]:
    """How stretch holds one end of a part (a pattern may take many links): the deformable region
    around the end, or the rigid link nearest it among those at least 1/GRIP_MEMBER_MASS_RATIO as
    heavy as the heaviest (a bead, not a thread segment), at its bounds centre."""
    from .metrics import matches_part

    rigid = [p for p in inv.rigid_bodies if matches_part(p, pattern)]
    soft = [d for d in inv.deformables if matches_part(d.path, pattern)]
    if rigid:
        weight = _member_weights(stage, rigid)
        rigid = [p for p, w in zip(rigid, weight) if w >= weight.max() / GRIP_MEMBER_MASS_RATIO]

    def gap(points: np.ndarray) -> float:
        return float(np.linalg.norm(points - end, axis=1).min())

    best_soft = min(
        (
            (gap(pts), d.path, pts)
            for d in soft
            for pts in [
                inventory_module.deformable_rest_points(stage, d, inv.meters_per_unit)
                + np.asarray(translation)
            ]
        ),
        default=None,
        key=lambda x: x[0],
    )
    best_rigid = min(
        ((gap(actions_module.part_points(stage, inv, p, translation)), p) for p in rigid),
        default=None,
    )
    if best_soft is not None and (best_rigid is None or best_soft[0] <= best_rigid[0]):
        _, path, pts = best_soft
        node = pts[int(np.argmin(np.linalg.norm(pts - end, axis=1)))]
        return {
            "kind": "deformable",
            "part": path,
            "region": "end",
            "center_m": node.tolist(),
            "radius_m": radius,
        }
    if best_rigid is None:
        raise ValueError(f"stretch target {pattern} matches no rigid body or deformable")
    return grip_spec(stage, inv, best_rigid[1].removeprefix(inv.default_prim + "/"), translation)


def _stretch_action(
    stage: Any,
    inv: inventory_module.Inventory,
    probe: protocol.Probe,
    part: str,
    translation: list[float],
    action: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any], None]:
    """stretch: hold both ends, one per hand (the grip and the worker's second grip, the anchor), and
    draw them apart along the part, each by half of stretch_share of its length (both
    hands pull), hold, and bring them back together at the same speed before
    letting go, as a hand eases a band back (let go at full stretch the band
    snapped back, a tube into its handles and a tourniquet past handling speed). A part declared
    not to retract (``retracts: false``) is let go where it was held."""
    points = actions_module.part_points(stage, inv, part, translation)
    ends = actions_module.stretch_ends(points)
    radius = ends["radius_m"]
    anchor = end_hold(stage, inv, part, np.asarray(ends["pinned_m"]), radius, translation)
    grip = end_hold(stage, inv, part, np.asarray(ends["pulled_m"]), radius, translation)
    if anchor["part"] == grip["part"] and anchor["kind"] == "body":
        raise ValueError(f"stretch needs two ends that can move apart; {part} is one rigid body")
    params = probe.params
    settle, move, hold = float(params["settle_s"]), float(params["move_s"]), float(params["hold_s"])
    goal = np.asarray(ends["direction"]) * float(params["stretch_share"]) * ends["length_m"] / 2

    eases_back = bool((action.get("gt") or {}).get("retracts", True))

    def path_to(offset: np.ndarray) -> list[list[float]]:
        out = [
            [settle, 0.0, 0.0, 0.0],
            [settle + move, *offset.tolist()],
            [settle + move + hold, *offset.tolist()],
        ]
        if eases_back:
            out.append([settle + 2 * move + hold, 0.0, 0.0, 0.0])
        return out

    path = path_to(goal)
    action |= {
        "target_part": part,
        "anchor": anchor,
        "stretch": ends,
        "grip_point_m": grip_world_point(stage, inv, grip, translation).tolist(),
        "path": path,
        "anchor_path": path_to(-goal),
        "hold_end_s": settle + move + hold,
        "release_s": path[-1][0],
    }
    return action, grip, None


def _turn_page_action(
    stage: Any,
    inv: inventory_module.Inventory,
    probe: protocol.Probe,
    part: str,
    translation: list[float],
    action: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any], None]:
    """turn_page: pinch the page at its free corner and turn it over the edge it is bound by (its
    attachment to a rigid part, a book's spine)."""
    deformable = next((d for d in inv.deformables if d.path == part), None)
    if deformable is None:
        raise ValueError(f"turn_page target {part} is not a deformable page")
    page = inventory_module.deformable_rest_points(stage, deformable, inv.meters_per_unit)
    page = page + np.asarray(translation)
    bound = [b for a, b in inv.attachment_pairs if a == part] + [
        a for a, b in inv.attachment_pairs if b == part
    ]
    bodies = [b for b in bound if b in inv.rigid_bodies]
    if not bodies:
        raise NotImplementedError(f"turn_page needs {part} attached to a rigid part along one edge")
    binding = np.concatenate(
        [actions_module.part_points(stage, inv, b, translation) for b in bodies]
    )
    hinge = actions_module.page_hinge(page, binding)
    corner = actions_module.page_corner(page, hinge)
    grip = {
        "kind": "deformable",
        "part": part,
        "region": "corner",
        "center_m": corner.tolist(),
        "radius_m": CORNER_RADIUS_M,
    }
    action |= {
        "target_part": part,
        "grip_point_m": corner.tolist(),
        **actions_module.turn_page_path(probe, corner, hinge),
    }
    return action, grip, None


def _bend_action(
    stage: Any,
    inv: inventory_module.Inventory,
    probe: protocol.Probe,
    gt_action: dict[str, Any],
    part_map: dict[str, str],
    translation: list[float],
    action: dict[str, Any],
) -> tuple[protocol.Probe, dict[str, Any], dict[str, Any], None] | None:
    """open_close of two GT parts the asset builds as one surface deformable folded in two (a bifold
    wallet): hold one leaf where it rests (the worker's anchor) and swing the other
    about the fold. None when the parts are not one such deformable."""
    names = [gt_action.get("target"), gt_action.get("relative_to")]
    if not all(names):
        return None
    prims = {actions_module.target_spec(part_map, n).partition(":")[0].strip("/") for n in names}
    part = f"{inv.default_prim}/{prims.pop()}"
    # A sheet (leather, cloth) folds; a solid volume holding both parts is one soft block.
    if prims or part not in {d.path for d in inv.deformables if d.kind == protocol.SURFACE}:
        return None
    points = actions_module.part_points(stage, inv, part, translation)
    bend = actions_module.bend_leaves(points)
    if bend is None:
        return None
    radius = actions_module.bend_hold_radius(bend)
    held = actions_module.bend_leaf_point(points, bend, "held", 0.5)
    outward = held - np.asarray(bend["held_center_m"])
    outward = np.asarray(bend["normal"]) * np.sign(outward @ np.asarray(bend["normal"]))
    point = actions_module.bend_leaf_point(points, bend, "swung", 0.85)
    hold = {"kind": "deformable", "part": part, "region": "bend", "radius_m": radius}
    grip = hold | {"center_m": point.tolist()}
    action |= {
        "target_part": part,
        "grip_point_m": point.tolist(),
        "anchor": hold | {"center_m": (held + outward * radius).tolist()},
        "bend": bend,
    }
    action |= actions_module.bend_path(probe, point, bend, gt_action)
    end = action["release_s"] + 3.0
    if end > probe.duration_s:
        probe = dataclasses.replace(probe, duration_s=round(end, 2))
    return probe, action, grip, None


def _poke_pose(
    stage: Any, inv: inventory_module.Inventory, gt_action: dict[str, Any], part_map: dict[str, str]
) -> dict[str, Any]:
    """actions.upend_pose for poke: the ``press_by`` part straight above the poked target."""

    def points(name: str) -> np.ndarray:
        spec = actions_module.target_spec(part_map, name).partition(":")[0].strip("/")
        return actions_module.part_points(stage, inv, f"{inv.default_prim}/{spec}", [0.0] * 3)

    held, target = points(gt_action["press_by"]), points(gt_action["target"])
    asset = inventory_module.rest_points_world(stage, inv)
    return actions_module.upend_pose(asset, held, target, workcell.ASSET_XY_M)


HUNG_CLEARANCE_SHARE = 0.25
HUNG_TABLE_CLEAR_M = 0.05


def _hung_pose(
    stage: Any, inv: inventory_module.Inventory, gt_action: dict[str, Any], part_map: dict[str, str]
) -> tuple[str, dict[str, Any]]:
    """(the held part's prim, actions.hung_pose) for an action that starts on the bar."""
    spec = actions_module.target_spec(part_map, gt_action["hung_by"])
    held = f"{inv.default_prim}/{spec.partition(':')[0].strip('/')}"
    chain = _rod_chain_of(inv, held)
    if chain:
        # A cord hangs by its whole length laid over the bar, held at its middle (_hang_grip).
        held_points = np.vstack(
            [actions_module.part_points(stage, inv, b, [0.0, 0.0, 0.0]) for b in chain]
        )
    else:
        held_points = actions_module.part_points(stage, inv, held, [0.0, 0.0, 0.0])
    asset = inventory_module.rest_points_world(stage, inv)
    upright = bool(gt_action.get("hang_upright"))
    # Clear of the table by a quarter of the asset's height (5 cm at least): a backpack hung by
    # its handle 5 cm up sagged onto the table and stood on it.
    lift = max(0.05, HUNG_CLEARANCE_SHARE * float(np.ptp(asset, axis=0).max()))
    cloth = any(d.path == held and d.kind == protocol.SURFACE for d in inv.deformables)
    hang_point = gt_action.get("hang_point_m")
    if hang_point is not None and not cloth:
        # A declared hook: the bar goes where the asset says it hangs.
        pose = actions_module.declared_hung_pose(
            asset, held_points, hang_point, workcell.ASSET_XY_M, lift_m=lift
        )
    else:
        # A cloth (a declared garment too) lies over the bar by its middle (actions._drape_pose):
        # over one bar a cloth stays only near balanced, the heavier side at most e^(mu pi) ~ 4.8
        # times the lighter at mu 0.5, and a garment held at its collar has nearly all of it on
        # one side. A hanger between its layers needs them 2.3 cm apart for the probe's 1 cm bar
        # (cloth fell straight through 2-5 mm bars) and closed over the top, which generated
        # garments were not.
        rigid = [
            actions_module.part_points(stage, inv, b, [0.0, 0.0, 0.0])
            for b in inv.rigid_bodies
            if b != held
        ]
        pose = actions_module.hung_pose(
            asset,
            held_points,
            workcell.ASSET_XY_M,
            lift_m=lift,
            upright=upright,
            obstacles=np.vstack(rigid) if rigid else None,
            # A bag hung for place_in keeps its opening under the bar.
            cloth=cloth and gt_action.get("action") == "hang",
        )
    # The bar at least the asset's bounds diagonal plus HUNG_TABLE_CLEAR_M over the table, so no
    # way the asset hangs reaches it (a hung asset that ends on the table
    # fails; a 1.3 m coat draped over a bar at 0.73 m, a 1.2 m strap hung at 1.43 m and a 0.75 m
    # bag at 0.42 m reached it while still on the bar).
    size = max(float(np.linalg.norm(np.ptp(asset, axis=0))), _surface_span_m(stage, inv))
    raise_by = size + HUNG_TABLE_CLEAR_M - float(pose["bar"]["center_m"][2])
    if raise_by > 0:
        pose["translation_m"][2] += raise_by
        pose["bar"]["center_m"][2] += raise_by
        if pose.get("rim_m") is not None:
            pose["rim_m"] += raise_by
    # The opening comes from surface samples, which leave an empty band inside a solid too: a
    # bar there would run through the material (a backpack).
    inside = solids.rest_bar_inside(stage, inv, pose["bar"], pose)
    if inside:
        raise NotImplementedError(
            "no opening under the held part's top to hang it on a bar: the gap found runs "
            f"through the solid of {', '.join(inside)}"
        )
    return held, pose


def _surface_span_m(stage: Any, inv: inventory_module.Inventory) -> float:
    """The longest a dynamic surface can hang: the largest distance between two of its rest
    nodes along its mesh edges (two sweeps of shortest paths), 0 without one. A linen folded at
    rest unfolds to more than its bounds' diagonal."""
    from pxr import UsdGeom
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import dijkstra

    longest = 0.0
    for d in inv.deformables:
        prim = stage.GetPrimAtPath(d.rest_points_source)
        if d.kind != protocol.SURFACE or not prim or not prim.IsA(UsdGeom.Mesh):
            continue
        points = inventory_module.deformable_rest_points(stage, d, inv.meters_per_unit)
        mesh = UsdGeom.Mesh(prim)
        counts = mesh.GetFaceVertexCountsAttr().Get() or []
        indices = np.asarray(mesh.GetFaceVertexIndicesAttr().Get() or [], dtype=int)
        edges, at = [], 0
        for n in counts:
            face = indices[at : at + n]
            edges += [(face[k], face[(k + 1) % n]) for k in range(n)]
            at += n
        if not edges or len(points) < 2:
            continue
        e = np.asarray(edges)
        weight = np.linalg.norm(points[e[:, 0]] - points[e[:, 1]], axis=1)
        graph = coo_matrix((weight, (e[:, 0], e[:, 1])), shape=(len(points),) * 2).tocsr()
        far = dijkstra(graph, directed=False, indices=0)
        start = int(np.argmax(np.where(np.isfinite(far), far, -1)))
        far = dijkstra(graph, directed=False, indices=start)
        longest = max(longest, float(far[np.isfinite(far)].max()))
    return longest


# hang starts in the hand: the hung part 2 mm above the bar's top
# (actions.HANG_SEAT_M), the rest hanging, held this long and let go. A hook or ring is held by
# its part, a flat cloth along its middle line over the bar, a cord by its member over the bar.
HANG_HOLD_S = 1.0
# ... and, after that, until the asset is still (its 99th-percentile node or body speed under
# HANG_STILL_M_S) or HANG_HOLD_MAX_S: a cloth let go at once swung its halves
# into each other at 4-6 m/s and passed through itself.
HANG_STILL_M_S = 0.5
HANG_HOLD_MAX_S = 3.0
HANG_LINE_RADIUS_M = 0.01


def _rod_chain_of(inv: inventory_module.Inventory, held: str) -> list[str]:
    """The rod chain the held part (a body or a member pattern) belongs to, or []."""
    from .metrics import matches_part

    for chain in inv.rod_chains:
        if any(b == held or matches_part(b, held) for b in chain):
            return list(chain)
    return []


def _hang_grip(
    stage: Any,
    inv: inventory_module.Inventory,
    held: str,
    pose: dict[str, Any],
    translation: list[float],
) -> dict[str, Any]:
    """The hand that holds a hung asset at the start: a rigid part by a fixed joint (a cord by its
    member nearest the bar), a flat cloth along the middle line over the bar, any other
    deformable at its top (a strap handle)."""
    from scipy.spatial.transform import Rotation

    turn = Rotation.from_quat(pose["orientation_xyzw"]) if pose["orientation_xyzw"] else None

    def placed(points: np.ndarray) -> np.ndarray:
        return (turn.apply(points) if turn is not None else points) + np.asarray(translation)

    bar = np.asarray(pose["bar"]["center_m"], dtype=float)
    chain = _rod_chain_of(inv, held)
    if chain:
        centers = [
            placed(actions_module.part_points(stage, inv, b, [0.0, 0.0, 0.0])).mean(0)
            for b in chain
        ]
        held = chain[int(np.argmin([np.linalg.norm(c - bar) for c in centers]))]
    prefix = inv.default_prim + "/"
    if held in inv.rigid_bodies:
        return grip_spec(stage, inv, held.removeprefix(prefix), translation)
    deformable = next((d for d in inv.deformables if d.path == held), None)
    if deformable is None:
        raise ValueError(f"hang: {held} is neither a rigid body nor a deformable")
    rest = placed(inventory_module.deformable_rest_points(stage, deformable, inv.meters_per_unit))
    if pose.get("drape"):
        k = "XY".index(pose["bar"]["axis"])
        across = 1 - k
        center = bar.copy()
        center[k] = (rest[:, k].min() + rest[:, k].max()) / 2
        strip = rest[np.abs(rest[:, across] - bar[across]) < actions_module.DRAPE_LINE_CLEAR_M]
        center[2] = float((strip if len(strip) else rest)[:, 2].min())
        return {
            "kind": "deformable",
            "part": held,
            "region": "line",
            "center_m": center.tolist(),
            "radius_m": HANG_LINE_RADIUS_M,
            "line_axis": "XY"[k],
            "half_length_m": float(np.ptp(rest[:, k])) / 2,
        }
    radius = actions_module.grip_radius(rest)
    top = rest[rest[:, 2] >= rest[:, 2].max() - radius]
    center = top[np.argmin(np.linalg.norm(top - top.mean(0), axis=1))]
    return {
        "kind": "deformable",
        "part": held,
        "region": "top",
        "center_m": center.tolist(),
        "radius_m": radius,
    }


def _hung_action(
    stage: Any,
    inv: inventory_module.Inventory,
    probe: protocol.Probe,
    gt_action: dict[str, Any],
    part_map: dict[str, str],
    translation: list[float],
    action: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any] | None, None]:
    """hang or place_in that starts with the asset hanging on the bar by its ``hung_by`` part (placed by
    build_input). hang starts in the hand (_hang_grip) and lets go after HANG_HOLD_S; place_in has no
    grip and drops the block into the opening under the bar."""
    from scipy.spatial.transform import Rotation

    held, pose = _hung_pose(stage, inv, gt_action, part_map)
    asset = inventory_module.rest_points_world(stage, inv)
    if pose["orientation_xyzw"] is not None:
        asset = Rotation.from_quat(pose["orientation_xyzw"]).apply(asset)
    asset = asset + np.asarray(translation)
    bar = pose["bar"]
    action |= {"start": "hung", "hung_by": held, "path": None, "props": [bar]}
    if probe.id == "hang":
        size = float((asset.max(0) - asset.min(0)).max())
        grip = _hang_grip(stage, inv, held, pose, translation)
        return (
            action
            | {
                "target_part": held,
                "hold_from_s": 0.0,
                "path": [[0.0, 0.0, 0.0, 0.0]],
                "release_s": HANG_HOLD_MAX_S,
                "release_when_still": {
                    "min_s": HANG_HOLD_S,
                    "max_s": HANG_HOLD_MAX_S,
                    "speed_m_s": HANG_STILL_M_S,
                },
                "bar_center_m": bar["center_m"],
                "asset_size_m": size,
            },
            grip,
            None,
        )
    block = float(probe.params["block_m"])
    under = float(bar["center_m"][2]) - float(bar["radius_m"])
    start = list(bar["center_m"])
    start[2] = (pose["rim_m"] + under) / 2
    high = asset.max(0)
    high[2] = pose["rim_m"]
    action["props"] = [bar, {"kind": "block", "center_m": start, "size_m": block, "mass_kg": 0.05}]
    return (
        action
        | {
            "release_s": None,
            "receiver": {
                "kind": "container",
                "low_m": asset.min(0).tolist(),
                "high_m": high.tolist(),
            },
        },
        None,
        None,
    )


def _press_by(
    stage: Any,
    inv: inventory_module.Inventory,
    probe: protocol.Probe,
    gt_action: dict[str, Any],
    part_map: dict[str, str],
    translation: list[float],
    action: dict[str, Any],
    part: str,
    points: np.ndarray,
) -> tuple[dict[str, Any], dict[str, Any], None]:
    """squeeze by pushing a held part (a plunger's stick) straight down onto the target (its cup), as
    a hand uses it: the grip holds the part upright from the start, presses
    by the probe's share of the target's height on the plates' schedule, lifts back and keeps
    holding. Measured as the plates' squeeze (the target's height along z)."""
    from ._physx_press import SCHEDULE

    grip = grip_spec(
        stage, inv, actions_module.target_spec(part_map, gt_action["press_by"], "top"), translation
    )
    height = float(points[:, 2].max() - points[:, 2].min())
    depth = float(probe.params["compression"]) * height
    path = [[t, 0.0, 0.0, -depth * share] for t, share in SCHEDULE[1:]]
    action |= {
        "target_part": part,
        "part_height_m": height,
        "squeeze_axis": "z",
        "press_by": grip["part"],
        "path": path,
        "release_s": None,
    }
    return action, grip, None


def daily_spec(
    stage: Any,
    inv: inventory_module.Inventory,
    probe: protocol.Probe,
    gt_action: dict[str, Any],
    part_map: dict[str, str],
    translation: list[float],
    yaw_deg: float = 0.0,
    orientation: list[float] | None = None,
) -> tuple[protocol.Probe, dict[str, Any], dict[str, Any] | None, dict[str, Any] | None]:
    """A daily action on this asset: (probe sized to the action, action block, grip, press).
    ``yaw_deg`` is a perturbed repeat's turn, which a side pinch follows; ``orientation`` the
    placement's turn of the asset (poke stands it on the poked part)."""

    asset = inventory_module.rest_points_world(stage, inv) + np.asarray(translation)
    center = asset.mean(0)
    action: dict[str, Any] = {"gt": gt_action, "expect": gt_action.get("expect")}
    grip = press = None
    name = gt_action.get("target") or gt_action.get("grasp_target")
    if probe.id == "squeeze":
        prim = actions_module.target_spec(part_map, name).partition(":")[0].strip("/")
        part = f"{inv.default_prim}/{prim}"
        if orientation is None:
            points = actions_module.part_points(stage, inv, part, translation)
        else:
            from scipy.spatial.transform import Rotation

            points = actions_module.part_points(stage, inv, part, [0.0] * 3)
            points = Rotation.from_quat(orientation).apply(points) + np.asarray(translation)
        if gt_action.get("press_by"):
            return probe, *_press_by(
                stage, inv, probe, gt_action, part_map, translation, action, part, points
            )
        with_part = None
        if gt_action.get("squeeze_with"):
            # A pad squeezed against what backs it (a headphone cushion on its cup): the plates
            # close on both, the give is measured on the target.
            spec = actions_module.target_spec(part_map, gt_action["squeeze_with"])
            with_part = f"{inv.default_prim}/{spec.partition(':')[0].strip('/')}"
            points = np.concatenate(
                [points, actions_module.part_points(stage, inv, with_part, translation)]
            )
        press = actions_module.squeeze_spec(
            probe,
            points,
            asset,
            yaw_deg,
            gt_action.get("squeeze_from")
            or ("top" if gt_action.get("action") == "press" else None),
        )
        if with_part is not None:
            action["press_parts"] = [part, with_part]
        action |= {
            "target_part": part,
            "part_height_m": press["part_height_m"],
            "squeeze_axis": press["axis"],
            "squeeze_yaw_deg": press.get("frame_yaw_deg", 0.0),
        }
        return probe, action, None, press
    if probe.id == "stretch":
        prim = actions_module.target_spec(part_map, name).partition(":")[0].strip("/")
        part = f"{inv.default_prim}/{prim}"
        return probe, *_stretch_action(stage, inv, probe, part, translation, action)
    if probe.id == "turn_page":
        prim = actions_module.target_spec(part_map, name).partition(":")[0].strip("/")
        part = f"{inv.default_prim}/{prim}"
        return probe, *_turn_page_action(stage, inv, probe, part, translation, action)
    if probe.id in ("hang", "place_in") and actions_module.starts_hung(gt_action):
        return probe, *_hung_action(stage, inv, probe, gt_action, part_map, translation, action)
    if probe.id == "place_in" and actions_module.is_insert(gt_action):
        raise NotImplementedError(
            f"Inserting into {gt_action.get('receiver')!r} needs the receiver asset (insert_seat)"
        )
    if probe.id == "open_close":
        bent = _bend_action(stage, inv, probe, gt_action, part_map, translation, action)
        if bent is not None:
            return bent
    container = probe.id == "place_in" and actions_module.is_container(gt_action)
    point = center
    if not container:
        region = {"fold": "edge"}.get(probe.id, "center")
        sheet = False
        mapped = actions_module.target_spec(part_map, name).partition(":")[0].strip("/")
        deformable = next(
            (d for d in inv.deformables if d.path == f"{inv.default_prim}/{mapped}"), None
        )
        if probe.id == "hang" and deformable is not None:
            rest = inventory_module.deformable_rest_points(stage, deformable, inv.meters_per_unit)
            region = actions_module.hang_region(rest)
            sheet = region == "edge"
        grip = grip_spec(
            stage, inv, actions_module.target_spec(part_map, name, region), translation
        )
        if probe.id == "open_close":
            joint = actions_module._joint_of(stage, inv, grip["part"], gt_action.get("joint_prim"))
            grip = lever_grip(stage, inv, grip, joint)
        point = grip_world_point(stage, inv, grip, translation)
        part = grip["part"]
        target_points = actions_module.part_points(stage, inv, part, translation)
        action |= {"target_part": part, "grip_point_m": point.tolist()}
    if probe.id == "open_close":
        joint = actions_module._joint_of(stage, inv, part, gt_action.get("joint_prim"))
        unlocks = (
            actions_module.unlock_joints(stage, inv, joint)
            if gt_action.get("unlock") and joint is not None
            else []
        )
        if unlocks:
            # The lock opens first; the grip takes the part once it has.
            settle = float(probe.params.get("settle_s", 1.0)) + actions_module.UNLOCK_S
            probe = dataclasses.replace(probe, params={**probe.params, "settle_s": settle})
            action["unlock"] = unlocks
        if joint is not None:
            # The joint frame is read in the asset's own frame; the probe places the asset.
            joint["anchor_m"] = (np.asarray(joint["anchor_m"]) + np.asarray(translation)).tolist()
        springs = bool(gt_action.get("springs_back"))
        closing = actions_module.closes(gt_action)
        action |= actions_module.operate_path(
            probe,
            point,
            center,
            joint,
            springs,
            closing,
            gt_action.get("goal_q"),
            actions_module.PRESS_OVERTRAVEL_M if gt_action.get("declared") == "press" else 0.0,
        )
        roots = set(inv.articulation_roots) | set(inventory_module.held_root_links(inv.to_json()))
        if joint is not None and not unlocks:
            # The hand is on the handle from the start: the path is planned on
            # the rest pose, and a bail or hook that fell during the settle was fought back.
            action["hold_from_s"] = 0.0
        loose_base = joint is not None and actions_module.base_moves_with_mechanism(
            inv, joint["joint"], joint["base"]
        )
        if loose_base:
            # A joint on a closed loop, or one whose base a mimic moves, has no fixed base: holding
            # it locks the mechanism or tears a loop pin. The asset's root
            # (held, as for every operation) is what must stay instead.
            root_bodies = [r for r in inv.articulation_roots if r in inv.rigid_bodies]
            root_bodies += inventory_module.held_root_links(inv.to_json())
            if root_bodies:
                action["commanded"]["base"] = root_bodies[0]
        elif gt_action.get("joint_prim") and joint and joint["base"] and joint["base"] not in roots:
            # A declared operation: the other hand holds what the joint moves against.
            action["hold_bodies"] = [joint["base"]]
        if joint is not None and "joint_q" in action["commanded"]:
            q = float(action["commanded"]["joint_q"]) * joint["sign"]
            # Every body the joint carries sweeps with the part, not just the gripped one.
            swept = [target_points] + [
                actions_module.part_points(stage, inv, body, translation)
                for body in actions_module.moving_side(inv, part, joint["base"])
            ]
            action["swept_lowest_m"] = actions_module.swept_lowest(np.concatenate(swept), joint, q)
    elif probe.id == "pull":
        dragged = gt_action.get("body") == "dragged"
        action |= actions_module.pull_path(
            probe, point, center, gt_action.get("direction"), dragged=dragged
        )
        if actions_module.starts_hung(gt_action):
            # pull while the asset hangs on the bar by ``hung_by`` (build_input placed it there).
            if orientation is not None:
                raise NotImplementedError("a pull from a turned hung pose")
            held, pose = _hung_pose(stage, inv, gt_action, part_map)
            action |= {"start": "hung", "hung_by": held, "props": [pose["bar"]]}
    elif probe.id == "hang":
        # A flat cloth (held at its edge or at a declared point) or a cord drapes over the bar;
        # anything else goes on it as on a hook.
        assert grip is not None
        rods = {body for chain in inv.rod_chains for body in chain}
        drape = sheet or (grip["kind"] == "body" and part in rods)
        hang_point = gt_action.get("hang_point_m")
        if hang_point is not None and not drape:
            hang_point = np.asarray(hang_point) + np.asarray(translation)
        else:
            hang_point = None
        action |= actions_module.hang_path(
            probe,
            point,
            asset,
            target_points,
            grip["kind"],
            drape,
            hang_point,
            actions_module.bar_axis_across(gt_action.get("approach")),
            float(grip.get("radius_m", 0.0)),
        )
    elif probe.id == "place_in":
        opening = gt_action.get("opening_m")
        if opening is not None:
            opening = np.asarray(opening) + np.asarray(translation)
        action |= actions_module.place_path(probe, point, asset, container, opening)
    elif probe.id == "fold":
        action |= actions_module.fold_path(probe, target_points)
        # Only a sheet soft enough to fold is folded: one whose gravity bending
        # length passes FOLD_MAX_BENDING_SHARE of the fold is dragged or springs back (paper,
        # card, tags; every fold of with a share of 0.16 or more failed).
        bending = actions_module.surface_bending_length(stage, part)
        if bending is not None:
            share = bending / max(float(action["fold_length_m"]), 1e-9)
            action["bending_length_share"] = round(share, 4)
            if share > actions_module.FOLD_MAX_BENDING_SHARE:
                raise actions_module.PreconditionNotMet(
                    f"the sheet is too stiff to fold: its bending length {100 * bending:.1f} cm "
                    f"is {share:.2f} of the fold, over {actions_module.FOLD_MAX_BENDING_SHARE}"
                )
    # The action ends, then the asset has time to settle (5 s on the bar).
    rest_after = 5.0 if probe.id == "hang" else 3.0
    end = (action.get("release_s") or float(probe.params.get("settle_s", 1.0))) + rest_after
    if end > probe.duration_s:
        probe = dataclasses.replace(probe, duration_s=round(end, 2))
    return probe, action, grip, press


def shift_grip(
    stage: Any,
    inv: inventory_module.Inventory,
    grip: dict[str, Any],
    shift: np.ndarray,
    translation: list[float],
) -> dict[str, Any]:
    """A perturbed repeat's grip: a body held ``shift`` away from its planned offset (in the
    body's frame), a deformable at its rest node nearest the shifted centre."""
    if grip["kind"] == "body":
        return grip | {"local_offset_m": (np.asarray(grip["local_offset_m"]) + shift).tolist()}
    deformable = next(d for d in inv.deformables if d.path == grip["part"])
    rest = inventory_module.deformable_rest_points(stage, deformable, inv.meters_per_unit)
    rest = rest + np.asarray(translation)
    target = np.asarray(grip["center_m"]) + shift
    return grip | {"center_m": rest[np.argmin(np.linalg.norm(rest - target, axis=1))].tolist()}


def perturbed_usd(usd: Path, run_dir: Path, yaw_deg: float, name: str = "perturbed.usda") -> Path:
    """A layer over ``usd`` that turns its default prim about the vertical through its origin.
    The engines keep this turn: the placement sets only the translation (Isaac Lab keeps a
    prim's own orientation when none is given)."""
    from pxr import Usd, UsdGeom

    path = run_dir / name
    stage = Usd.Stage.CreateNew(str(path))
    stage.GetRootLayer().subLayerPaths.append(str(usd))
    source = Usd.Stage.Open(str(usd))
    root = source.GetDefaultPrim()
    UsdGeom.SetStageMetersPerUnit(stage, UsdGeom.GetStageMetersPerUnit(source))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.GetStageUpAxis(source))
    prim = stage.OverridePrim(root.GetPath())
    stage.SetDefaultPrim(prim)
    xformable = UsdGeom.Xformable(prim)
    order = list(xformable.GetXformOpOrderAttr().Get() or [])
    turn = xformable.AddRotateZOp(opSuffix="perturb")
    turn.Set(float(yaw_deg))
    # First in the order: applied last, about the parent's (the stage's) origin.
    xformable.GetXformOpOrderAttr().Set([turn.GetOpName(), *order])
    stage.GetRootLayer().Save()
    return path


def perturbed_inputs(
    usd: Path, reference: Path, run_dir: Path, yaw_deg: float
) -> tuple[Path, Path]:
    """The simulated file and the reference file of one perturbed repeat, each turned by the
    same yaw. A backend file distinct from its reference (``--reference-usd``) gets its own
    layer, so every repeat simulates the same backend file."""
    run_usd = perturbed_usd(usd, run_dir, yaw_deg)
    if usd == reference:
        return run_usd, run_usd
    return run_usd, perturbed_usd(reference, run_dir, yaw_deg, "perturbed_reference.usda")


def pulled_usd(usd: Path, run_dir: Path, paths: list[str], name: str = "pulled.usda") -> Path:
    """A layer over ``usd`` without the loose parts a hand pulled before the action
    (``declared.pulled_first``): their prims are deactivated."""
    from pxr import Usd, UsdGeom

    path = run_dir / name
    stage = Usd.Stage.CreateNew(str(path))
    stage.GetRootLayer().subLayerPaths.append(str(usd))
    source = Usd.Stage.Open(str(usd))
    UsdGeom.SetStageMetersPerUnit(stage, UsdGeom.GetStageMetersPerUnit(source))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.GetStageUpAxis(source))
    stage.SetDefaultPrim(stage.OverridePrim(source.GetDefaultPrim().GetPath()))
    for prim in paths:
        stage.OverridePrim(prim).SetActive(False)
    stage.GetRootLayer().Save()
    return path


def pulled_inputs(usd: Path, reference: Path, run_dir: Path, paths: list[str]) -> tuple[Path, Path]:
    """The simulated file and the reference file without the pulled parts (as
    ``perturbed_inputs``)."""
    run_usd = pulled_usd(usd, run_dir, paths)
    if usd == reference:
        return run_usd, run_usd
    return run_usd, pulled_usd(reference, run_dir, paths, "pulled_reference.usda")


def build_input(
    usd: Path,
    reference: Path,
    inv: inventory_module.Inventory,
    probe: protocol.Probe,
    backend: str,
    run_dir: Path,
    repeat: int,
    target: str | None = None,
    video: bool = False,
    partner: Path | None = None,
    daily: dict[str, Any] | None = None,
    perturb: dict[str, Any] | None = None,
) -> dict[str, Any]:
    from pxr import Usd

    stage = Usd.Stage.Open(str(reference))
    points = inventory_module.body_points(stage, inv)
    names = sorted(points)
    np.savez_compressed(
        run_dir / "points.npz",
        body_names=np.array(names, dtype=str),
        body_point_local=np.concatenate([points[n] for n in names]) if names else np.zeros((0, 3)),
        body_point_index=np.concatenate([np.full(len(points[n]), i) for i, n in enumerate(names)])
        if names
        else np.zeros(0, dtype=int),
    )
    # Every probe stands the asset on the workbench; rod probes turn and place it by its root and
    # tip.
    # Centred on the table by its footprint, not by its origin (a scarf
    # modelled from one end slid off the table).
    rest = inventory_module.rest_points_world(stage, inv)
    footprint = (rest[:, :2].min(0) + rest[:, :2].max(0)) / 2 if len(rest) else np.zeros(2)
    translation = [
        *(np.asarray(workcell.ASSET_XY_M) - footprint).tolist(),
        placement_z(inv, probe, stage),
    ]
    if probe.id in ("gravity_hold", "joint_sweep") and len(rest):
        # Held by the root high enough that no joint swings a part into the table.
        swept = actions_module.joint_swept_lowest(stage, inv)
        if swept is not None and swept < float(rest[:, 2].min()):
            translation[2] = float(probe.params["clearance_m"]) - swept
    orientation = None
    if (
        daily is not None
        and probe.id in ("hang", "place_in", "pull")
        and actions_module.starts_hung(daily["action"])
    ):
        pose = _hung_pose(stage, inv, daily["action"], daily["part_map"])[1]
        translation, orientation = pose["translation_m"], pose["orientation_xyzw"]
    if daily is not None and probe.id == "squeeze" and actions_module.is_poke(daily["action"]):
        pose = _poke_pose(stage, inv, daily["action"], daily["part_map"])
        translation, orientation = pose["translation_m"], pose["orientation_xyzw"]
    if probe.id == "rod_root_hold" and inv.rod_ends:
        probe = rod_root_probe(stage, inv, probe)
    if probe.id in ROD_PROBES and inv.rod_ends:
        translation, orientation = rod_pose(stage, inv, probe)
    scene = run_dir.parent / "workcell.usda"
    extra = None
    if probe.id == "slope_drop":
        # Its own scene, sized to the asset; the metrics read the ramp from the probe.
        ramp = workcell.slope_ramp(rest, probe.params)
        translation = workcell.slope_placement(rest, ramp, probe.params)
        probe = dataclasses.replace(probe, params=probe.params | {"ramp": ramp})
        scene = workcell.write_slope(run_dir / "slope.usda", ramp)
        edge = ramp["edge_y_m"]
        extra = np.array([[0.0, -edge, ramp["center_z_m"] + edge * ramp["tangent"]], [0, edge, 0]])
    fit = None
    if probe.id == "insert_seat":
        if partner is None:
            raise ValueError("insert_seat needs the receiver (--partner-usd)")
        translation, fit = fit_spec(stage, inv, partner, probe)
    grip = grip_spec(stage, inv, target, translation) if probe.id == "pick" and target else None
    action = press = None
    raised = False
    if daily is not None and probe.id in protocol.DAILY_ACTIONS.values():
        planned_probe = probe
        probe, action, grip, press = daily_spec(
            stage,
            inv,
            planned_probe,
            daily["action"],
            daily["part_map"],
            translation,
            perturb["yaw_deg"] if perturb else 0.0,
            orientation,
        )
        low = action.get("swept_lowest_m")
        if probe.id == "open_close" and low is not None and low < OPERATE_TABLE_CLEARANCE_M:
            # open_close holds the body in the air (the other hand): a part that opens downward (a
            # clamp's lower jaw, a drop-down flap) would otherwise run into the table.
            translation = [*translation[:2], translation[2] - low + OPERATE_TABLE_CLEARANCE_M]
            raised = True
            probe, action, grip, press = daily_spec(
                stage,
                inv,
                planned_probe,
                daily["action"],
                daily["part_map"],
                translation,
                perturb["yaw_deg"] if perturb else 0.0,
                orientation,
            )
        action["parts_apart"] = actions_module.parts_apart(
            inv, daily["part_map"], daily["action"].get("connections") or []
        )
        props = [np.asarray(p["center_m"]) for p in action.get("props", [])]
        offsets = [np.asarray(w[1:]) for w in action.get("path") or []]
        if grip is not None and offsets:
            reach = grip_world_point(stage, inv, grip, translation, orientation) + np.array(offsets)
            props += list(reach)
        extra = np.array(props) if props else None
    elif daily is not None and probe.id == "pick":
        # The GT's grasp, judged for holding together; the lift scales with the asset, so a
        # towel or a plunger leaves the table as a mug does.
        action = {"gt": daily["action"], "expect": "holds_together"}
        action["parts_apart"] = actions_module.parts_apart(
            inv, daily["part_map"], daily["action"].get("connections") or []
        )
        probe = actions_module.sized_lift(probe, inventory_module.rest_points_world(stage, inv))
        if inv.mounts:
            # Installed: the hand holds the part where the mounts hold the asset and does not
            # lift it toward them (a pull chain lifted toward its welded mount
            # was crushed between the two and diverged). Its lift is not judged (_stays_on_table).
            probe = dataclasses.replace(probe, params={**probe.params, "lift_m": 0.0})
    elif probe.id == "rod_root_hold" and inv.rod_ends:
        grip, action = rod_root_spec(stage, inv, probe, translation)
        # The camera also takes in the rod hanging straight down from the lifted hand.
        hand = grip_world_point(stage, inv, grip, translation, orientation)
        top = float(probe.params["root_height_m"]) + ROD_ROOT_CLEARANCE_M
        extra = np.array([[hand[0], hand[1], max(top, hand[2])], [hand[0], hand[1], 0.0]])
    elif probe.id == "liquid_carry_pour":
        # Two copies, a tray and a hidden hand (liquid.plan); the placement is the held copy's.
        action = liquid_module.plan(stage, inv, probe)
        if action.get("outlet_tilt_deg") is not None:
            # Held at its declared pour angle: the pour is read when that hold ends.
            end = liquid_module.outlet_duration_s(probe.params)
            phases = {**probe.params["phases_s"], "pour": end}
            probe = dataclasses.replace(
                probe, params={**probe.params, "phases_s": phases}, duration_s=end
            )
        placed = action["copies"]["B"]
        translation, orientation = placed["translation_m"], placed["orientation_xyzw"]
        # The camera takes in the resting copy, the tray and the held copy at the top of its lift.
        rest_a = inventory_module.rest_points_world(stage, inv) + np.asarray(
            action["copies"]["A"]["translation_m"]
        )
        tray = action["tray"]
        corners = [[x, y, tray["top_m"]] for x in tray["x_m"] for y in tray["y_m"]]
        lift = np.array([0.0, 0.0, float(probe.params["lift_m"])])
        extra = np.concatenate([rest_a, np.array(corners), [np.asarray(action["hand_m"]) + lift]])
    if perturb is not None and grip is not None and any(perturb["grip_shift_m"]):
        grip = shift_grip(stage, inv, grip, np.asarray(perturb["grip_shift_m"]), translation)
        if action is not None and action.get("bend"):
            # The shifted grip stays on the swung leaf's outer face and swings from there.
            leaf = actions_module.part_points(stage, inv, grip["part"], translation)
            point = actions_module.bend_leaf_point(
                leaf, action["bend"], "swung", 0.85, near=grip["center_m"]
            )
            grip["center_m"] = point.tolist()
            action |= actions_module.bend_path(probe, point, action["bend"], action["gt"])
        if action is not None and "grip_point_m" in action:
            action["grip_point_m"] = grip_world_point(
                stage, inv, grip, translation, orientation
            ).tolist()
    if perturb is not None and perturb["yaw_deg"] and orientation is not None:
        # A set orientation replaces the prim's own, so it carries the perturbing turn too.
        from scipy.spatial.transform import Rotation

        turn = Rotation.from_euler("z", perturb["yaw_deg"], degrees=True)
        orientation = (Rotation.from_quat(orientation) * turn).as_quat().tolist()
    planned = action or {}
    for prop in planned.get("props") or []:
        # The solid cylinder, except under an SDF collider (a key ring), which finds the finely
        # meshed bar's vertices (_physx_worker.bar_mesh) but not a cylinder's sides. Both at once
        # made the key ring chatter on the coincident surfaces. A rigid chain's eye resting on the
        # hollow mesh sank through it over 10 s, so convex parts get the cylinder.
        if prop["kind"] == "bar":
            # An SDF collider on the hung part (a key ring) finds a cylinder only at its ends
            # and sinks through it, so it gets the mesh even beside a deformable; a
            # deformable strap beside an SDF hook still needs the cylinder.
            hung = (planned.get("target_part") or "") + "/"
            sdf_hung = any(path.startswith(hung) for path in inv.sdf_colliders)
            prop["collider"] = "mesh" if sdf_hung else "cylinder"
            # The GT can name the bar's collider for one object (``bar_collider``).
            prop["collider"] = (planned.get("gt") or {}).get("bar_collider", prop["collider"])
    table_size = workcell.TABLE_SIZE_M
    if probe.id != "slope_drop":
        # The table holds the probe's work area (workcell.table_size_for): the asset as placed,
        # the props set beside it, and for the liquid probe its resting copy and tray.
        work = [placed_xy(rest, translation, orientation)]
        if probe.id in UNROLL_PROBES:
            # A rolled or folded mat may unroll on the table: room for its whole length each way
            # (a rolled runner rug unrolled 1.06 m, over the table's edge).
            reach = unrolled_reach(stage, inv)
            if reach > 0:
                centre = placed_xy(rest, translation, orientation).mean(0)
                work.append(centre + np.array([[reach, reach], [-reach, -reach]]))
        for prop in planned.get("props") or []:
            reach = sum(float(prop.get(key) or 0.0) for key in ("radius_m", "size_m"))
            reach += float(prop.get("length_m") or 0.0) / 2
            center = np.asarray(prop.get("center_m") or [0.0, 0.0], dtype=float)[:2]
            work.append(center + np.array([[reach, reach], [-reach, -reach]]))
        if planned.get("kind") == "liquid":
            rest_copy = planned["copies"]["A"]
            work.append(placed_xy(rest, rest_copy["translation_m"], rest_copy["orientation_xyzw"]))
            tray = planned["tray"]
            work.append(
                np.array([[tray["x_m"][0], tray["y_m"][0]], [tray["x_m"][1], tray["y_m"][1]]])
            )
        table_size = workcell.table_size_for(np.concatenate(work))
        if table_size > workcell.TABLE_SIZE_M:
            scene = workcell.write_workcell(run_dir / "workcell.usda", size_m=table_size)
    if probe.id not in ("slope_drop", "liquid_carry_pour"):
        placed = rest
        if orientation is not None:
            from scipy.spatial.transform import Rotation

            placed = Rotation.from_quat(orientation).apply(placed)
        placed = placed + np.asarray(translation)
        clashes = placement_overlaps(placed, planned.get("props") or [], probe, table_size)
        if clashes:
            raise actions_module.PreconditionNotMet("; ".join(clashes))
    return {
        "schema": SCHEMA_INPUT,
        "backend": backend,
        "usd": str(usd),
        "source_sha256": sha256(usd),
        "reference_usd": str(reference),
        "probe": probe.to_json(),
        "repeat": repeat,
        "inventory": inv.to_json(),
        "perturbation": perturb,
        "placement": {
            "translation_m": translation,
            "orientation_xyzw": orientation,
            # Judged for the upright placement on the table, not a turned, hung or mounted one.
            "lowest_point_off_table": orientation is None
            and probe.id != "slope_drop"
            and not (probe.id in MOUNTED_PROBES and inv.mounts)
            and not raised
            and lowest_point_off_table(rest, translation, table_size),
        },
        "grip": _with_rod_flag(grip, inv),
        "press": press,
        "action": action,
        "fit": fit,
        "video": str(run_dir / "video.mp4") if video else None,
        "camera": camera_view(stage, inv, probe, translation, orientation, extra)
        if video
        else None,
        "scene": {
            "table_size_m": table_size,
            "ground_friction": protocol.GROUND_FRICTION,
            "ground_restitution": protocol.GROUND_RESTITUTION,
            "gravity_m_s2": protocol.GRAVITY,
        },
        "dt_s": probe.dt,
        "substeps": protocol.SUBSTEPS,
        "sample_hz": 30,
        "points": str(run_dir / "points.npz"),
        "workcell": str(scene),
        "raw_report": str(run_dir / "raw.json"),
        "trajectory": str(run_dir / "traj.npz"),
    }


# The pre-run overlap check: asset points this far inside a prop or the table
# count as starting inside it.
OVERLAP_TOLERANCE_M = 0.001


UNROLL_PROBES = ("drop", "cloth_drape")
ROLLED_MIN_HEIGHT_M = 0.05


def unrolled_reach(stage: Any, inv: inventory_module.Inventory) -> float:
    """How far a rolled asset's dynamic surfaces could spread when they unroll: their total area
    over the asset's largest horizontal rest extent (the unrolled length), in metres; 0 for an
    asset that is not rolled (under ROLLED_MIN_HEIGHT_M tall, or holding no more than its
    footprint) or has no surfaces."""
    from pxr import UsdGeom

    area = 0.0
    for d in inv.deformables:
        if d.kind != protocol.SURFACE:
            continue
        prim = stage.GetPrimAtPath(d.rest_points_source)
        if not prim.IsA(UsdGeom.Mesh):
            continue
        mesh = UsdGeom.Mesh(prim)
        points = inventory_module.deformable_rest_points(stage, d, inv.meters_per_unit)
        counts = np.asarray(mesh.GetFaceVertexCountsAttr().Get() or [], dtype=int)
        indices = np.asarray(mesh.GetFaceVertexIndicesAttr().Get() or [], dtype=int)
        start = 0
        for n in counts:
            face = points[indices[start : start + n]]
            start += n
            for k in range(1, n - 1):
                area += 0.5 * float(
                    np.linalg.norm(np.cross(face[k] - face[0], face[k + 1] - face[0]))
                )
    if area <= 0:
        return 0.0
    rest = inventory_module.rest_points_world(stage, inv)
    if not len(rest):
        return 0.0
    extent = float(np.ptp(rest[:, :2], axis=0).max())
    reach = area / max(extent, 0.05)
    # Only a rolled surface stands tall and holds more than its footprint; a flat garment or a
    # sewn cover (two layers) lies within its own.
    rolled = float(np.ptp(rest[:, 2])) >= ROLLED_MIN_HEIGHT_M and reach > extent
    return reach if rolled else 0.0


def placement_overlaps(
    points: np.ndarray, props: list[dict[str, Any]], probe: protocol.Probe, table_size_m: float
) -> list[str]:
    """What the placed asset (world points, (N, 3)) starts inside: the table top (below z = 0
    over the table), a scene prop (bar, plate, block) or the probe's own fixture (the sphere)."""
    tol = OVERLAP_TOLERANCE_M
    out = []
    over = np.all(np.abs(points[:, :2]) <= table_size_m / 2, axis=1)
    if (over & (points[:, 2] < -tol)).any():
        out.append(f"the asset starts {-1000 * points[over, 2].min():.1f} mm into the table")
    shapes = list(props)
    params = probe.params
    if probe.id == "cloth_drape":
        shapes.append(
            {
                "kind": "sphere",
                "center_m": params["sphere_center_m"],
                "radius_m": params["sphere_radius_m"],
            }
        )
    for shape in shapes:
        offset = points - np.asarray(shape["center_m"], dtype=float)
        kind = shape["kind"]
        if kind == "bar":
            k = "XYZ".index(str(shape.get("axis", "Y")))
            radial = np.delete(offset, k, axis=1)
            inside = (np.linalg.norm(radial, axis=1) < float(shape["radius_m"]) - tol) & (
                np.abs(offset[:, k]) < float(shape["length_m"]) / 2 - tol
            )
        elif kind == "plate":
            inside = (np.linalg.norm(offset[:, :2], axis=1) < float(shape["radius_m"]) - tol) & (
                np.abs(offset[:, 2]) < float(shape["height_m"]) / 2 - tol
            )
        elif kind == "block":
            inside = np.all(np.abs(offset) < float(shape["size_m"]) / 2 - tol, axis=1)
        elif kind == "sphere":
            inside = np.linalg.norm(offset, axis=1) < float(shape["radius_m"]) - tol
        else:
            continue
        if inside.any():
            out.append(f"the asset starts inside the {kind} ({int(inside.sum())} points)")
    return out


def _environment_check(versions: dict[str, Any], backend: str) -> dict[str, Any]:
    keys = ("isaacsim", "isaaclab")
    mismatched = {
        k: {"found": versions.get(k), "reference": protocol.REFERENCE_ENVIRONMENT[k]}
        for k in keys
        if versions.get(k) != protocol.REFERENCE_ENVIRONMENT[k]
    }
    return {"matches_reference": not mismatched, "mismatched": mismatched}


def table_size_of(spec: dict[str, Any]) -> float:
    """The table side a run's input set, or the fixed one for runs that predate its record."""
    return float((spec.get("scene") or {}).get("table_size_m") or workcell.TABLE_SIZE_M)


def probe_as_run(recorded: dict[str, Any]) -> protocol.Probe:
    """The probe with the settings a run used (``--override`` included)."""
    return protocol.Probe(
        id=recorded["id"],
        title=recorded["title"],
        applies_to=recorded["applies_to"],
        duration_s=float(recorded["duration_s"]),
        params=dict(recorded["params"]),
        repeats=int(recorded["repeats"]),
    )


def finalize(run_dir: Path, spec: dict[str, Any], returncode: int, timed_out: bool) -> dict:
    raw_path, traj_path = Path(spec["raw_report"]), Path(spec["trajectory"])
    try:
        raw: dict[str, Any] = json.loads(raw_path.read_text())
    except (OSError, ValueError):
        raw = {"status": "failed", "failure": "No valid worker report"}
    record: dict[str, Any] = {
        "schema": protocol.SCHEMA_RUN,
        "backend": spec["backend"],
        "probe": spec["probe"],
        "repeat": spec["repeat"],
        "perturbation": spec.get("perturbation"),
        "asset": {
            "path": spec["usd"],
            "sha256": spec["source_sha256"],
            "reference_usd": spec["reference_usd"],
        },
        "inventory_types": spec["inventory"]["types"],
        "placement": spec["placement"],
        "grip": {**(spec.get("grip") or {}), **(raw.get("grip") or {})} or None,
        "video": raw.get("video"),
        "scene": spec["scene"],
        "status": raw.get("status", "failed"),
        "failure": raw.get("failure"),
        "versions": raw.get("versions", {}),
        "environment": _environment_check(raw.get("versions", {}), spec["backend"]),
        "engine": raw.get("engine", {}),
        "backend_mapping": raw.get("backend_mapping", {}),
        "load": raw.get("load", {}),
        "process_returncode": returncode,
        "process_timed_out": timed_out,
        "source_file_unchanged": Path(spec["usd"]).is_file()
        and sha256(Path(spec["usd"])) == spec["source_sha256"],
        "observations": None,
    }
    if record["status"] != "not_implemented" and (returncode or timed_out):
        record["status"] = "failed"
    if not record["source_file_unchanged"]:
        record["status"] = "failed"
    if traj_path.is_file():
        try:
            traj = Trajectory.load(traj_path)
            record["observations"] = metrics.observe(
                traj,
                probe_as_run(spec["probe"]),
                spec.get("inventory"),
                _with_release(spec.get("action"), record["grip"]),
                table_size_m=table_size_of(spec),
            )
        except Exception as exc:  # recorded; the run's other outputs stay
            record["observation_error"] = f"{type(exc).__name__}: {exc}"
        if record["observations"] is not None:
            record["observations"] |= _bar_observations(spec, traj, record["observations"])
            record["observations"] |= _penetration_observations(spec, traj)
    record["action"] = spec.get("action")
    record["response"] = responses.judge(
        spec["probe"]["id"], spec.get("action"), record["observations"]
    )
    record = protocol.finite(record)
    (run_dir / "run.json").write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
    return record


def _with_release(
    action: dict[str, Any] | None, grip: dict[str, Any] | None
) -> dict[str, Any] | None:
    """The action with the time the grip let go (``released_at_s``), when it did."""
    released = (grip or {}).get("released_at_s")
    return action if action is None or released is None else action | {"released_at_s": released}


def _bar_observations(
    spec: dict[str, Any], traj: Trajectory, obs: dict[str, Any]
) -> dict[str, Any]:
    """For a run with a hanging bar: bar_inside_share, the share of samples in which the bar runs
    through the asset's solid material (solids.bar_inside_share), and for a hang, the rigid
    colliders' gap to the bar at the end measured on their faces (solids.bar_gap), which
    hang_asset_bar_gap_final_m takes when it is nearer than the sampled points."""
    bars = [p for p in (spec.get("action") or {}).get("props") or [] if p["kind"] == "bar"]
    if not bars:
        return {}
    from pxr import Usd

    usd = spec.get("reference_usd") or spec["usd"]
    inv = inventory_module.classify(Path(usd))
    body = solids.body_solids(Usd.Stage.Open(usd), inv)
    out: dict[str, Any] = {"bar_inside_share": solids.bar_inside_share(traj, bars[0], body)}
    sampled = obs.get("hang_asset_bar_gap_final_m")
    if sampled is not None:
        rigid = solids.bar_gap(traj, bars[0], body)
        if rigid is not None:
            out["hang_rigid_bar_gap_final_m"] = rigid
            out["hang_asset_bar_gap_final_m"] = min(float(sampled), rigid)
    return out


def _penetration_observations(spec: dict[str, Any], traj: Trajectory) -> dict[str, Any]:
    """For a run with deformables: nodes pushed into rigid colliders and cloth passed through
    cloth (solids.rigid_penetration, solids.self_intersection)."""
    if not traj.deformables or not (spec.get("reference_usd") or spec.get("usd")):
        return {}
    from pxr import Usd

    usd = spec.get("reference_usd") or spec["usd"]
    inv = inventory_module.classify(Path(usd))
    body = solids.body_solids(Usd.Stage.Open(usd), inv)
    partners: dict[str, set[str]] = {}
    for a, b in inv.attachment_pairs:
        partners.setdefault(a, set()).add(b)
        partners.setdefault(b, set()).add(a)
    return solids.rigid_penetration(traj, body, partners) | solids.self_intersection(traj)


def _setup_failure(
    run_dir: Path, probe: protocol.Probe, backend: str, repeat: int, exc: Exception
) -> dict[str, Any]:
    """run.json for a run whose input could not be built: no engine process started."""
    record = {
        "schema": protocol.SCHEMA_RUN,
        "backend": backend,
        "probe": probe.to_json(),
        "repeat": repeat,
        "status": "precondition_not_met"
        if isinstance(exc, actions_module.PreconditionNotMet)
        else "failed",
        "failure": {"reason": f"setup: {type(exc).__name__}: {exc}"},
        "environment": {"matches_reference": None},
        "observations": None,
    }
    (run_dir / "run.json").write_text(json.dumps(record, indent=2) + "\n")
    return record


def _override_value(text: str) -> Any:
    """A probe setting as JSON (10, 0.5, [0, 0.1, 0.15], "kinematic"), else the bare string."""
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return text


def _asset_name(usd: Path) -> str:
    """The folder an asset's files live in: ``<asset>/build/isaac/model.usdc`` gives
    ``<asset>``, a record's ``<record>/isaac/model.usdc`` gives ``<record>``."""
    folder = usd.parent
    while folder.name in ("isaac", "build") and folder.parent != folder:
        folder = folder.parent
    return folder.name


def _summary_row(asset: str, record: dict[str, Any]) -> dict[str, Any]:
    obs = record.get("observations") or {}
    row = {
        "asset": asset,
        "backend": record["backend"],
        "probe": record["probe"]["id"],
        "repeat": record["repeat"],
        "status": record["status"],
        "env_ok": record["environment"]["matches_reference"],
        "failure": json.dumps(record["failure"]) if record["failure"] else "",
        "daily_action": ((record.get("action") or {}).get("gt") or {}).get("action", ""),
        "expect": (record.get("response") or {}).get("expect", ""),
        "resp_matched": (record.get("response") or {}).get("matched", ""),
    }
    for key in (
        "max_speed_m_s",
        "runaway",
        "max_speed_to_free_fall",
        "settle_time_s",
        "last_second_com_drift_mm_s",
        "ground_penetration_max_mm",
        "body_energy_rise_j_per_kg",
        "joint_separation_max_mm",
        "part_displacement_max_mm",
        "joint_drift_max_deg",
        "joint_drift_max_mm",
        "sweep_overshoot_max_deg",
        "sweep_overshoot_max_mm",
        "sweep_reach_min",
        "joints_driven",
        "joints_moved",
        "drive_speed_ratio_min",
        "slope_slid",
        "slope_launch",
        "slope_gap_max_mm",
        "ramp_penetration_max_mm",
        "mimic_error_max",
        "tip_below_root_cantilever_mm",
        "tip_below_root_final_mm",
        "root_to_tip_initial_mm",
        "root_to_tip_final_mm",
        "last_second_excursion_mm",
        "sphere_gap_min_mm",
        "fold_height_final_mm",
        "fit_rest_above_seat_mm",
        "settle_leak",
        "held_leak",
        "pour_in_tray",
        "settle_leak_B_rest",
        "pour_left_in_container",
    ):
        value = obs.get(key)
        row[key] = "" if value is None else value
    row["fold_grade"] = (record.get("response") or {}).get("fold_grade") or ""
    row["step_ms_median"] = record.get("load", {}).get("step_ms_median", "")
    row["problem"] = run_problem(record) or ""
    row["unmeasured"] = run_unmeasured(record) or ""
    row["flag"] = run_flag(record) or ""
    return row


def main(argv: list[str] | None = None) -> int:
    if argv is None:
        argv = sys.argv[1:]
    if argv[:1] == ["reobserve"]:
        parser = argparse.ArgumentParser(description=reobserve.__doc__)
        parser.add_argument("output", type=Path)
        parser.add_argument("--name", required=True)
        args = parser.parse_args(argv[1:])
        return reobserve(args.output.resolve(), args.name)
    if argv[:1] == ["screen"]:
        from . import screen

        return screen.main(argv[1:])
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--engine-python",
        type=Path,
        help="Python of the engine environment (Isaac Sim 6.2.0 with Isaac Lab); default "
        "$USDCRAFT_ENGINE_PYTHON",
    )
    parser.add_argument(
        "--render-python",
        type=Path,
        help="Python with Isaac Sim (Kit) that renders the videos from saved trajectories; "
        "default --engine-python.",
    )
    parser.add_argument("--usd", type=Path, required=True, help="Flattened backend USD")
    parser.add_argument(
        "--reference-usd",
        type=Path,
        help="Asset definition read for types, collider samples and grips; default --usd.",
    )
    parser.add_argument("--backend", choices=sorted(WORKERS), required=True)
    parser.add_argument(
        "--probe",
        action="append",
        help="Probe ID; repeat it. Default: the lift (pick) by the auto target only, or with "
        "--gt declared the asset's plan; 'applicable' runs every probe that applies to the "
        "asset's schema types",
    )
    parser.add_argument("--name", help="Asset label in the summary; default the record folder")
    parser.add_argument(
        "--mount",
        action="append",
        default=[],
        help="Rigid part below the default prim that a scene fixes in place (e.g. Links/rod), in "
        "addition to the asset's declared mounts; repeat it. rest then hangs the asset on its "
        "mounts, clear of the table",
    )
    parser.add_argument(
        "--target",
        help="pick grip target: part path below the default prim, plus :corner or :top:<m> for "
        "a deformable region (e.g. Links/towel:corner), or auto: the root part that carries "
        "the asset, chosen from its graspable features (recorded in grip_target.json)",
    )
    parser.add_argument(
        "--skip-probe",
        action="append",
        default=[],
        help="Probe ID to leave out of the run (of --probe applicable or the asset's plan); "
        "repeat it (e.g. drop)",
    )
    parser.add_argument("--output", type=Path, required=True, help="New or empty directory")
    parser.add_argument("--process-timeout", type=float, default=1800.0)
    parser.add_argument(
        "--reuse-kit",
        action="store_true",
        help="PhysX: run all of the asset's runs in one Kit process, a new stage each, instead of "
        "one process per run; a run left without a report is run again in its own process",
    )
    parser.add_argument(
        "--startup-timeout",
        type=float,
        default=0.0,
        help="PhysX: restart the worker once when Kit has not finished starting after this "
        "many seconds (Kit start-up occasionally deadlocks); 0 (default) waits for "
        "--process-timeout",
    )
    parser.add_argument(
        "--override",
        action="append",
        default=[],
        help="Change a probe setting for this run: duration_s=10 or a parameter, lift_m=0.2 "
        "(recorded in input.json; observations keep the protocol's definitions)",
    )
    parser.add_argument(
        "--partner-usd",
        type=Path,
        help="insert_seat: the receiving asset the probe's asset is inserted into",
    )
    parser.add_argument(
        "--gt",
        type=Path,
        help="Object GT (a JSON file per object): run its grasp (pick) and its daily actions "
        "instead of the schema-typed probes; needs --part-map. 'declared' takes them from the "
        "asset's own declarations instead, without a part map: drop, pick and the tests its "
        "model.action_tests plan lists, planned on its interactions and bodies (an asset "
        "without a plan: drop, pick and the daily actions its interactions imply); written to "
        "declared_plan.json. With --probe applicable it runs the type-based set instead, and "
        "with named --probe tests exactly those",
    )
    parser.add_argument(
        "--part-map",
        help="JSON object, or a file holding one, from each GT part name to this asset's part "
        'below the default prim, e.g. {"drawer_top": "Links/drawer", "towel": "Links/towel"}',
    )
    parser.add_argument(
        "--scene-iterations",
        type=int,
        metavar="N",
        help="PhysX: solve the whole scene at no fewer than N solver position iterations (1 to "
        "255), as beside a robot at N in a downstream scene (GPU PhysX runs every body at the "
        "scene's largest count); e.g. 64 beside a robot arm. Not for liquid_carry_pour",
    )
    parser.add_argument(
        "--max-repeats",
        type=int,
        help="Run at most this many repeats of each probe (e.g. 1 for a video pass)",
    )
    parser.add_argument(
        "--perturb",
        type=int,
        metavar="N",
        help="Run every probe N times under protocol.perturbation (repeat 0 as authored, then "
        "the asset turned and the grip moved), instead of the probe's own repeats",
    )
    parser.add_argument(
        "--video",
        choices=("first", "all", "problems", "none"),
        default="none",
        help="Record a 15 fps RTX video of the first repeat of each probe, of every repeat, "
        "of every run with a problem or flag (PhysX; see --keep-trajectory), or none "
        "(default). The "
        "video is rendered from the saved trajectory after the simulation, so it does not "
        "change the physics.",
    )
    parser.add_argument(
        "--playback",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Also write each run's Viewer playback (playback.json and playback.bin, the "
        "format of the Viewer's Simulation tab) next to its trajectory (default: on).",
    )
    parser.add_argument(
        "--keep-trajectory",
        choices=("all", "problems"),
        default="all",
        help="Keep every run's traj.npz (default), or only those of runs with a problem (not "
        "completed, no observations, a runaway, not at rest after rest/drop, or a response that "
        "did not match) or a flag (over handling speed); the video is rendered first. Runs "
        "without their trajectory cannot be reobserved.",
    )
    args = parser.parse_args(argv)
    try:
        if args.probe and args.probe != ["applicable"]:
            args.probe = list(dict.fromkeys(protocol.probe_id(p) for p in args.probe))
        args.skip_probe = [protocol.probe_id(p) for p in args.skip_probe]
    except ValueError as exc:
        parser.error(str(exc))
    # A daily action's probe is planned from the GT action; without it nothing would press, pull
    # or hang the asset, and the run would rest and report completed.
    daily_probes = sorted(set(args.probe or ()) & set(protocol.DAILY_ACTIONS.values()))
    if daily_probes and not args.gt:
        parser.error(f"{', '.join(daily_probes)} run an object's GT daily action: pass --gt")
    args.engine_python = resolve_engine_python(args.engine_python)
    if args.engine_python is None:
        parser.error(
            f"pass --engine-python or set ${ENGINE_PYTHON_ENV} (or install usdcraft-isaac-env)"
        )
    usd = args.usd.resolve()
    reference = (args.reference_usd or args.usd).resolve()
    worker = WORKERS[args.backend]
    if not usd.is_file() or not reference.is_file() or not args.engine_python.exists():
        parser.error("--usd, --reference-usd and --engine-python must exist")
    render_python = args.render_python or args.engine_python
    if args.video != "none" and not render_python.exists():
        parser.error("--render-python must exist")
    if not worker.is_file():
        parser.error(f"No {args.backend} worker at {worker}")
    if args.scene_iterations is not None and (
        args.backend != "physx" or not 1 <= args.scene_iterations <= 255
    ):
        parser.error("--scene-iterations needs --backend physx and a count from 1 to 255")
    if not math.isfinite(args.process_timeout) or args.process_timeout < 0:
        parser.error("--process-timeout must be finite and nonnegative")
    output = args.output.resolve()
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        parser.error("Output directory must be new or empty")
    output.mkdir(parents=True, exist_ok=True)
    inv = inventory_module.classify(reference)
    if abs(inv.meters_per_unit - 1.0) > 1e-9:
        # Engines report poses in stage units; the trajectory contract is SI.
        parser.error(
            f"{reference} has metersPerUnit {inv.meters_per_unit:g}: convert the asset to meters"
        )
    for part in args.mount:
        body = inv.default_prim.rstrip("/") + "/" + part.strip("/")
        if body not in inv.rigid_bodies:
            parser.error(f"--mount {part}: no rigid body {body}")
        if body not in inv.mounts:
            inv.mounts.append(body)
    workcell.write_workcell(output / "workcell.usda")
    (output / "inventory.json").write_text(json.dumps(inv.to_json(), indent=2) + "\n")
    applicable = protocol.applicable_probes(set(inv.types))
    every_applicable = args.probe == ["applicable"]
    if every_applicable:
        args.probe = None
    elif not args.probe and not args.gt:
        # By default only the lift runs, by the part that carries the asset (every other test means
        # something only for an asset that rests and lifts).
        args.probe = ["pick"]
        args.target = args.target or "auto"
    auto: dict[str, Any] | None = None
    if args.target == "auto":
        from pxr import Usd

        auto = auto_grip_target(Usd.Stage.Open(str(reference)), inv)
        (output / "grip_target.json").write_text(json.dumps(auto, indent=2) + "\n")
        print(f"Grip target: {auto['target']} ({auto['feature'] or 'no feature'})", flush=True)
        args.target = auto["target"]
    if args.probe:
        unknown = [p for p in args.probe if p not in protocol.PROBES]
        if unknown:
            parser.error(f"Unknown probes {unknown}")
        probes = [protocol.PROBES[p] for p in args.probe]
        if not args.target and not args.gt and any(p.id in TARGET_PROBES for p in probes):
            parser.error(f"{', '.join(TARGET_PROBES)} need --target")
    else:
        probes = [p for p in applicable if p.id not in args.skip_probe]
        if not args.target:
            skipped = [p.id for p in probes if p.id in TARGET_PROBES]
            probes = [p for p in probes if p.id not in TARGET_PROBES]
            if skipped and not args.gt:
                print(f"No --target: skipping {', '.join(skipped)}", flush=True)
    changes: dict[str, Any] = {}
    params: dict[str, Any] = {}
    if args.override:
        for item in args.override:
            key, _, value = item.partition("=")
            (changes if key == "duration_s" else params)[key] = _override_value(value)
        probes = [dataclasses.replace(p, params={**p.params, **params}, **changes) for p in probes]
    # Each run: (probe, daily action or None, grip target).
    runs: list[tuple[protocol.Probe, dict[str, Any] | None, str | None]]
    declared_gt = args.gt is not None and str(args.gt) == "declared"
    # The type tests a declared plan runs beside its GT actions (drop and its listed ones).
    type_tests: list[str] = []
    plan_record: dict[str, Any] = {}
    if declared_gt:
        from pxr import Usd

        stage = Usd.Stage.Open(str(reference))
        listed = declared_module.read_test_plan(stage, inv)
        selection, tests, type_tests = declared_selection(
            listed, args.probe, every_applicable=every_applicable
        )
        gt, part_map, not_run = declared_module.declared_plan(
            stage, inv, tests, any_body=selection != "applicable"
        )
        if not gt.get("grasp") and not args.target:
            chosen = auto_grip_target(stage, inv)
            (output / "grip_target.json").write_text(json.dumps(chosen, indent=2) + "\n")
            lift_by_auto_target(gt, part_map, not_run, chosen["target"])
            print(f"No pick declared: pick by {chosen['target']} (auto)", flush=True)
        for hang in [a for a in gt["actions"] if actions_module.starts_hung(a)]:
            # A hang that cannot start on the bar (no room for one under a hook) is not run.
            try:
                _hung_pose(stage, inv, hang, part_map)
            except (NotImplementedError, ValueError) as exc:
                gt["actions"].remove(hang)
                not_run.append(
                    {"action": hang["action"], "name": hang["target"], "reason": str(exc)}
                )
        plan_record = {
            # "declared": the asset lists its tests (model.action_tests); "legacy": it lists none.
            "plan": "legacy" if listed is None else "declared",
            "declared_tests": listed,
            "selection": selection,
            "gt": gt,
            "part_map": part_map,
            "not_run": not_run,
        }
        print(
            f"Declared plan ({plan_record['plan']}): "
            + ", ".join(
                ["pick"] * bool(gt.get("grasp"))
                + [protocol.DAILY_ACTIONS.get(a["action"], a["action"]) for a in gt["actions"]]
            )
            + "".join(f", {t}" for t in type_tests)
            + "".join(f"; not run {n['action']} ({n['reason']})" for n in not_run),
            flush=True,
        )
    if args.gt:
        if not declared_gt:
            if not args.part_map:
                parser.error("--gt needs --part-map")
            text = args.part_map
            part_map = json.loads(Path(text).read_text() if Path(text).is_file() else text)
            gt = actions_module.load_gt(args.gt)
        runs = []
        for probe, action in actions_module.plan(gt, part_map):
            if probe.id == "pick":
                grasp = actions_module.target_spec(part_map, action["target"])
                deformable = f"{inv.default_prim}/{grasp.partition(':')[0].strip('/')}" in {
                    d.path for d in inv.deformables
                }
                if deformable and ":" not in grasp:
                    grasp += ":top"
                runs.append((probe, {"action": action, "part_map": part_map}, grasp))
            else:
                runs.append(
                    (probe, {"action": action, "part_map": part_map, "gt_id": gt.get("id")}, None)
                )
        if args.probe:
            runs = [r for r in runs if r[0].id in args.probe]
        planned = {r[0].id for r in runs}
        if every_applicable:
            # --probe applicable with a GT: the type probes too, beside the GT's actions.
            runs += [(p, None, args.target) for p in probes if p.id not in planned]
        elif args.probe and declared_gt:
            # Type tests named beside the declared plan run as asked.
            named = [p for p in probes if p.id not in set(protocol.DAILY_TESTS) | planned]
            runs += [(p, None, args.target) for p in named]
        elif args.probe:
            # Type probes named beside a GT run too, where they apply to the asset.
            fits = {p.id for p in applicable} - set(protocol.DAILY_ACTIONS.values())
            runs += [(p, None, args.target) for p in probes if p.id in fits - planned]
        else:
            runs += [(protocol.PROBES[t], None, args.target) for t in type_tests]
        runs = [r for r in runs if r[0].id not in args.skip_probe]
        if declared_gt:
            plan_record["tests"] = list(dict.fromkeys(r[0].id for r in runs))
            (output / "declared_plan.json").write_text(json.dumps(plan_record, indent=2) + "\n")
        if args.override:
            # The daily actions' probes come from the GT plan: change them the same way.
            runs = [
                (dataclasses.replace(p, params={**p.params, **params}, **changes), daily, target)
                for p, daily, target in runs
            ]
    else:
        runs = [(p, None, args.target) for p in probes]
    name = args.name or _asset_name(usd)
    applicable_ids = (
        {p.id for p in applicable} | set(protocol.DAILY_ACTIONS.values())
        if args.gt
        else {p.id for p in applicable}
    )
    env = os.environ.copy()
    env.pop("VIRTUAL_ENV", None)
    env.pop("CONDA_PREFIX", None)
    env.update(ENGINE_ENV)
    # Each entry: a finished record (a set-up failure), or a prepared run waiting for the engine.
    entries: list[dict[str, Any]] = []
    seen: dict[str, int] = {}
    for probe, daily, target in runs:
        seen[probe.id] = seen.get(probe.id, 0) + 1
        label = probe.id if seen[probe.id] == 1 else f"{probe.id}{seen[probe.id]}"
        repeats = args.perturb or min(probe.repeats, args.max_repeats or probe.repeats)
        for repeat in range(repeats):
            run_dir = output / f"{args.backend}_{label}_r{repeat}"
            run_dir.mkdir()
            video = args.video in ("all", "problems") or (args.video == "first" and repeat == 0)
            perturb = protocol.perturbation(repeat) if args.perturb else None
            run_usd, run_reference, run_inv = usd, reference, inv
            try:
                if perturb is not None and perturb["yaw_deg"]:
                    run_usd, run_reference = perturbed_inputs(
                        usd, reference, run_dir, perturb["yaw_deg"]
                    )
                    run_inv = inventory_module.classify(run_reference)
                pulled = daily["action"].get("pulled_first") if isinstance(daily, dict) else None
                if pulled:
                    run_usd, run_reference = pulled_inputs(run_usd, run_reference, run_dir, pulled)
                    run_inv = inventory_module.classify(run_reference)
                spec = build_input(
                    run_usd,
                    run_reference,
                    run_inv,
                    probe,
                    args.backend,
                    run_dir,
                    repeat,
                    target,
                    video,
                    args.partner_usd.resolve() if args.partner_usd else None,
                    daily,
                    perturb,
                )
            except Exception as exc:  # one asset's bad setup must not lose the other runs
                record = _setup_failure(run_dir, probe, args.backend, repeat, exc)
                entries.append({"record": record, "label": f"{probe.id} r{repeat}"})
                continue
            if args.scene_iterations:
                spec["scene"]["min_position_iterations"] = args.scene_iterations
            if auto and spec.get("grip") and target == auto["target"]:
                # The auto target's feature function, for judging whether the lift carries.
                spec["grip"]["function"] = auto["function"]
            if declared_gt and probe.id == "pick" and spec.get("grip"):
                spec["grip"]["function"] = "pick"
            # PhysX simulates with the camera off and the video is rendered afterwards from the
            # trajectory: rendering in the physics process changed a backpack's rigid-surface
            # attachments enough to blow up 6 of 6 runs that were stable without it.
            replay_video = spec["video"]
            if replay_video:
                spec["video"] = None
            (run_dir / "input.json").write_text(json.dumps(spec, indent=2) + "\n")
            entries.append(
                {
                    "probe": probe,
                    "run_dir": run_dir,
                    "spec": spec,
                    "replay_video": replay_video,
                    "label": f"{probe.id} r{repeat}",
                }
            )
    pending = [e for e in entries if "record" not in e]
    if args.reuse_kit and args.backend == "physx" and len(pending) > 1:
        # One Kit process runs every prepared input in turn; a run it leaves without a report
        # (the process died or hung) is run again in its own process below.
        print(f"{name}: {args.backend} {len(pending)} runs in one Kit process", flush=True)
        command = [str(args.engine_python.absolute()), str(worker)]
        for e in pending:
            command += ["--input", str(e["run_dir"] / "input.json")]
        _engine(
            command,
            output / "engine_shared.log",
            env=env,
            cwd=output,
            timeout=args.process_timeout,
            startup_timeout=args.startup_timeout,
            progress=RUN_DONE,
            kit=True,
        )
        for e in pending:
            raw = Path(e["spec"]["raw_report"])
            if raw.is_file():
                status = json.loads(raw.read_text()).get("status")
                e["result"] = (0 if status in ("completed", "not_implemented") else 1, False)
                e["shared"] = True
    rows = []
    for e in entries:
        print(f"{name}: {args.backend} {e['label']}", flush=True)
        if "record" in e:
            rows.append(_summary_row(name, e["record"]))
            print(f"  -> failed: {e['record']['failure']['reason']}", flush=True)
            continue
        run_dir, spec, replay_video = e["run_dir"], e["spec"], e["replay_video"]
        if "result" not in e:
            # A venv interpreter path stays unresolved: resolving its symlink leaves the venv.
            command = [str(args.engine_python.absolute()), str(worker), "--input"]
            command.append(str(run_dir / "input.json"))
            e["result"] = _engine(
                command,
                run_dir / "engine.log",
                env=env,
                cwd=run_dir,
                timeout=args.process_timeout,
                startup_timeout=args.startup_timeout if args.backend == "physx" else 0.0,
                kit=args.backend == "physx",
            )
        returncode, timed_out = e["result"]
        # --video problems renders only once the run's observations show a problem.
        render_later = args.video == "problems"
        if replay_video and not render_later and (run_dir / "traj.npz").is_file():
            _replay(run_dir, spec | {"video": replay_video}, render_python, env)
        record = finalize(run_dir, spec, returncode, timed_out)
        problem = run_problem(record) or run_unmeasured(record) or run_flag(record)
        if replay_video and render_later and problem and (run_dir / "traj.npz").is_file():
            _replay(run_dir, spec | {"video": replay_video}, render_python, env)
            record = finalize(run_dir, spec, returncode, timed_out)
        if e.get("shared"):
            record["kit_process"] = "shared"
            _write_run(run_dir, record)
        if args.playback and (run_dir / "traj.npz").is_file():
            _write_playback(run_dir, usd)
        if args.keep_trajectory == "problems" and problem is None:
            record = _drop_trajectory(run_dir, record)
        elif (run_dir / "traj.npz").is_file():
            _pack_trajectory(run_dir)
        if e["probe"].id not in applicable_ids:
            record["note"] = "probe requested although the asset's schema types exclude it"
        rows.append(_summary_row(name, record))
        print(f"  -> {record['status']}", flush=True)
    _write_summary(output, rows)
    return 0


def _engine(
    command: list[str],
    log_path: Path,
    *,
    env: dict[str, str],
    cwd: Path,
    timeout: float,
    startup_timeout: float,
    progress: str | None = None,
    kit: bool = False,
) -> tuple[int, bool]:
    """(returncode, timed out) of one worker process, its output in ``log_path``; ``kit``: a
    worker that starts Kit, watched for a failed start-up (``_run_engine_watched``)."""
    if startup_timeout or progress or kit:
        return _run_engine_watched(
            command,
            log_path,
            env=env,
            cwd=cwd,
            timeout=timeout,
            startup_timeout=startup_timeout,
            progress=progress,
        )
    with log_path.open("w") as log:
        try:
            return _run_engine(command, log, env=env, cwd=cwd, timeout=timeout or None), False
        except subprocess.TimeoutExpired:
            log.write(f"\nTimed out after {timeout:g} s\n")
            return -1, True
        except OSError as exc:
            log.write(str(exc))
            return -1, False


# Probes that end with the asset left to rest on the table.
REST_END_PROBES = ("drop",)
# Deformable judgement: a rest run fails when the asset stays sunk this deep
# after its settle; any run when a surface's area or a volume's volume ends this far from its
# rest, or a closed shell's enclosed volume does; a lift is flagged when something still moves
# this fast in its hold.
SINK_MAX_MM = 5.0
# A run fails when more than this share of a deformable's nodes ends up inside a rigid collider,
# or of the cloth's triangles is crossed by other cloth, in any sampled frame,
# and is flagged above PENETRATION_FLAG_SHARE: in the fold and hang runs every share
# over 1 % was a strap or film passing through, most between 0.1 and 1 % lay inside a crumpled
# fold or 1-2 mm into a fitting.
PENETRATION_MAX_SHARE = 0.01
PENETRATION_FLAG_SHARE = 0.001
SHAPE_CHANGE_MAX = 0.2
# Held still, the asset's centre of mass swinging this far means a loose piece knocked over or
# a part still swinging; the fastest node is no measure, cloth nodes jitter at 1-4 m/s on the
# table while the centre of mass stays within a few mm.
HOLD_SWING_FLAG_MM = 15.0
# An asset whose mass is mostly compact (rigid bodies and volumes, not cloth or rods) has not
# been lifted when its centre of mass, or the separate piece held, rises less than this share
# of the grip's rise: a 2.6 g cloth handle stretched up alone from a 1.8 kg pouf (0.1-1.4 %), while
# the edge of a flat volume tile or pad lifts its body by 10-17 %. A
# cloth or a rod held by one spot rises there while the rest lies on the table, and a mounted
# asset hangs on its mount, so neither is judged on it. Held by a feature to carry it by (a
# handle, its body), the asset fails; by one to work it with (a page corner, a tie, a peel tab:
# auto target function "grip"), the hand need not carry it and the run is flagged.
COMPACT_MIN_SHARE = 0.5
NOT_LIFTED_MAX_SHARE = 0.05
WORKING_GRIP_FUNCTIONS = ("grip",)
# A cloth or strap held slack: its top followed the grip while its area stayed within this share
# of rest. A 0.1 m lift takes up the slack of a long strap, hammock or net lying on the table
# (area +0.1 to +0.9 %, top 1.0-1.04 of the rise) without loading the body it
# carries; a handle drawn taut from the pouf it is sewn to stretches instead.
SLACK_HOLD_MAX_STRETCH = 0.02
SLACK_HOLD_MIN_TOP_SHARE = 0.8
# A closed surface shell holds no air (anything air or liquid holds up is an inflated volume), so
# it may slump like a bag set down but not fall flat: it fails below half of what it enclosed at
# rest and is flagged below 0.8. A 1.8 m ski bag slumped to 0.67, shells around a
# filling keep 0.95-1.0, while balloons and pool rings authored as bare cloth fell to 0.08-0.39.
SHELL_COLLAPSE_MIN = 0.5
# Held by a carry handle (auto target function "handle"), a compact asset whose centre of mass
# rose less than this share of the grip's rise was barely carried: the handle tore, stretched or
# pulled out of its body (torn soft straps 0.00-0.26, a rigid handle
# at one end or side, where the body pivots on its far edge, 0.39-0.49, centred 0.8-1.0).
WEAK_LIFT_MAX_SHARE = 0.35
CARRY_GRIP_FUNCTIONS = ("handle", "pick")
# Held in a lift (pick), a dynamic surface whose 99th-percentile edge stretched by this share since
# the settle is pulled apart locally where it is held: a water carrier's handle cloth 0.41 (0.04
# once stiffened), a pillow cover 0.19 (0.09). Over 338 passing lifts with surfaces the median is
# 0.015 and the 90th percentile 0.14; elastic headlamp straps stretch past it by design.
HOLD_STRAIN_FLAG = 0.15


# R3: a held or swept joint passing its limit by more than this has not been
# held by the solver; 99 % of the joint_sweep runs stayed within 0.08 degrees.
LIMIT_OVERSHOOT_MAX = {"deg": 2.0, "mm": 2.0}
LIMIT_PROBES = ("gravity_hold", "joint_sweep")
# R20 (the simulation does what the asset was modeled to do): a joint the
# Author declared gravity_hold=True drifting more than this under gravity does not hold. Declared
# holds of the campaign drifted at most 0.5 degrees and 2.5 mm.
DECLARED_HOLD_DRIFT_MAX = {"deg": 2.0, "mm": 2.0}
# R4: probes judged on sinking into the table after they settle (a hand's run checks it in its
# response).
SINK_PROBES = ("drop", "cloth_drape")


def _penetration(obs: dict[str, Any], share: float) -> str | None:
    """R2's part named in a run whose penetration passes ``share``: an asset part, cloth through
    cloth or the test's fixture."""
    if (obs.get("rigid_penetration_share_max") or 0.0) > share:
        return str(obs.get("rigid_penetration_worst") or "").rsplit("/", 1)[-1]
    if (obs.get("self_intersection_share_max") or 0.0) > share:
        return "cloth through cloth"
    if (obs.get("fixture_penetration_share_max") or 0.0) > share:
        return str(obs.get("fixture_penetration_worst") or "fixture")
    return None


def run_problem(record: dict[str, Any]) -> str | None:
    """Why a finished run failed, or None, as the code of the rule it broke (rules.RULES) and
    what broke it. Stability comes first (R0-R8), then what the action should do (R10-R19):
    - R0: the run did not finish or was not observed.
    - R6: a lift's settle was not a rest (metrics.rest_observations; a part of it that is
      another rule's is reported under that rule), or a drop still moves at rest speed in its
      last second.
    - R5: a runaway.
    - R4: a drop or a cloth drape stays sunk into the table.
    - R1: in a run without a hand's response, a closed joint or an attachment parted.
    - R3: a held or swept joint passed its limit.
    - R7: a deformable ends stretched or crushed, a closed shell flat.
    - R2: passing through anything, the test's fixture included.
    - R10: a mostly compact asset held by a feature to carry it by stays on the table.
    - a response check that failed, under its own rule (rules.CHECK_RULES).
    Tipping over on the way fails nothing."""
    if record.get("status") != "completed":
        failure = record.get("failure")
        if isinstance(failure, dict) and failure.get("reason") == "non-finite state":
            # The engine stopped because the state diverged: a runaway, not a broken run.
            return "R5 runaway: non-finite state"
        return f"R0 status {record.get('status')}"
    obs = record.get("observations")
    if obs is None or record.get("observation_error"):
        return "R0 no observations"
    probe_id = record["probe"]["id"]
    if obs.get("rest_ok") is False:
        failed = obs.get("rest_failed") or []
        code = min(
            (rules.REST_RULES.get(f, "R6") for f in failed), key=rules.rule_order, default="R6"
        )
        return f"{code} rest failed: " + ", ".join(failed)
    if obs.get("runaway"):
        return "R5 runaway"
    drift = obs.get("last_second_com_drift_mm_s")
    if probe_id in REST_END_PROBES and drift is not None:
        if drift >= protocol.REST_SPEED_M_S * 1000:
            return "R6 not at rest"
    sunk = obs.get("ground_penetration_after_settle_mm")
    if probe_id in SINK_PROBES and sunk is not None and sunk > SINK_MAX_MM:
        return "R4 sinking"
    limit = 1000 * protocol.RESPONSE["joint_max_separation_m"]
    if record.get("response") is None:
        if (obs.get("joint_opening_max_mm") or 0.0) > limit:
            return "R1 parts apart: " + str(obs.get("joint_opening_worst") or "").rsplit("/", 1)[-1]
        if (obs.get("attachment_separation_max_mm") or 0.0) > limit:
            return "R1 parts apart: attachment"
    if probe_id in LIMIT_PROBES:
        for unit, most in LIMIT_OVERSHOOT_MAX.items():
            past = max(
                obs.get(f"sweep_overshoot_max_{unit}") or 0.0,
                obs.get(f"hold_overshoot_max_{unit}") or 0.0,
            )
            if past > most:
                return f"R3 past joint limit: {past:.1f} {unit}"
    for d in obs.get("deformables") or []:
        ratio = d.get("area_ratio_final", d.get("volume_ratio_final"))
        if ratio is not None and abs(ratio - 1) > SHAPE_CHANGE_MAX:
            return "R7 shape change"
        enclosed = d.get("enclosed_volume_ratio_final")
        # A shell that encloses more without gaining area has opened (an empty shower bag hung
        # by its top, 1.285 at area 1.002); stretching is the area's check above.
        if enclosed is not None and enclosed < SHELL_COLLAPSE_MIN:
            return "R7 collapse"
    through = _penetration(obs, PENETRATION_MAX_SHARE)
    if through is not None:
        return f"R2 penetration: {through}"
    working = (record.get("grip") or {}).get("function") in WORKING_GRIP_FUNCTIONS
    if _stays_on_table(record) and not working and not _held_slack(record):
        return "R10 not lifted"
    if probe_id == "gravity_hold":
        for unit, most in DECLARED_HOLD_DRIFT_MAX.items():
            drift = obs.get(f"declared_hold_drift_max_{unit}") or 0.0
            if drift > most:
                joint = str(obs.get(f"declared_hold_drift_worst_{unit}") or "").rsplit("/", 1)[-1]
                return f"R20 declared hold drifts: {joint} {drift:.1f} {unit}"
    response = record.get("response")
    if response is not None and response.get("matched") is not True:
        if response.get("range_insufficient"):
            return None
        failed = rules.failed_check(response.get("checks") or {})
        if failed:
            return f"{failed[0]} {failed[1]}"
        if not rules.unmeasured_checks(response.get("checks") or {}):
            return "R0 response not judged"
    return None


def run_unmeasured(record: dict[str, Any]) -> str | None:
    """A run that cannot be judged: nothing failed, but a response check's
    observation could not be measured (a liquid whose particles were not tracked, a page that
    starts upright). Neither the asset's failure nor a pass: the measurement is the test's to
    fix. As "R0 not measured: <checks>", or None."""
    if run_problem(record) is not None:
        return None
    response = record.get("response") or {}
    if response.get("matched") is True or response.get("range_insufficient"):
        return None
    missing = rules.unmeasured_checks(response.get("checks") or {})
    return "R0 not measured: " + ", ".join(missing) if missing else None


def run_flag(record: dict[str, Any]) -> str | None:
    """What to look at in a run, as a rule code and what: its asset was set down with its lowest
    point off the table (R9, any run); in a run that did not fail, a squeeze past the press's
    range (R11), some penetration below the failing share (R2, PENETRATION_FLAG_SHARE), a part
    that moved faster than handling speed (R8: an asset that tipped over and came to rest) or
    something still moving in a lift's hold (R10: a loose piece knocked over), a compact asset
    held by a feature to work it with that stayed on the table in a lift or one held by a carry
    handle that rose only part of the way (R10), a closed shell that slumped without falling flat
    (R7), a dynamic surface stretched where it is held (R10), an asset still moving on the bar
    (R15) or a fold that held only partly (R17); or None."""
    obs = record.get("observations") or {}
    # The premise of the run, flagged whatever its outcome: a failure is likely its consequence.
    if (record.get("placement") or {}).get("lowest_point_off_table"):
        return "R9 off table"
    if run_problem(record) is not None or run_unmeasured(record) is not None:
        return None
    if (record.get("response") or {}).get("range_insufficient"):
        return "R11 range insufficient"
    if (record.get("response") or {}).get("fold_grade") == "partly":
        # A fold that kept only part of itself warns, not fails.
        return "R17 partly folded"
    through = _penetration(obs, PENETRATION_FLAG_SHARE)
    if through is not None:
        return f"R2 penetration: {through}"
    if (obs.get("hang_com_speed_final_m_s") or 0.0) >= protocol.RESPONSE["hang_moving_flag_m_s"]:
        return "R15 moving on bar"
    if _stays_on_table(record):
        return "R10 not lifted"
    if _weak_lift(record):
        return "R10 weak lift"
    if any(
        (d.get("enclosed_volume_ratio_final") or 1.0) < 1 - SHAPE_CHANGE_MAX
        for d in obs.get("deformables") or []
    ):
        return "R7 slumped"
    if obs.get("handling_over_cap"):
        return "R8 handling speed"
    if (obs.get("hold_com_swing_mm") or 0.0) > HOLD_SWING_FLAG_MM:
        return "R10 moving in hold"
    if (obs.get("hold_surface_strain_p99") or 0.0) > HOLD_STRAIN_FLAG:
        return "R10 stretched in hold"
    return None


def _weak_lift(record: dict[str, Any]) -> bool:
    """A lift by a carry handle whose mostly compact asset, not hung on a mount, rose but stayed
    below WEAK_LIFT_MAX_SHARE of the grip's rise."""
    obs = record.get("observations") or {}
    lift = obs.get("com_lift_to_grip_lift")
    compact = (obs.get("compact_mass_share") or 0.0) >= COMPACT_MIN_SHARE
    carry = (record.get("grip") or {}).get("function") in CARRY_GRIP_FUNCTIONS
    if record["probe"]["id"] != "pick" or not (compact and carry) or obs.get("mounts"):
        return False
    if lift is None:
        return False
    held = obs.get("held_piece_lift_to_grip_lift")
    return max(lift, held if held is not None else lift) < WEAK_LIFT_MAX_SHARE


def _with_rod_flag(grip: dict[str, Any] | None, inv: Any) -> dict[str, Any] | None:
    """The grip, marked ``rod`` when it holds a segment of a rod (a cord, strap or lanyard)."""
    if not grip or grip.get("kind") != "body":
        return grip
    rods = {body for chain in inv.rod_chains for body in chain}
    return grip | {"rod": True} if grip.get("part") in rods else grip


def _held_slack(record: dict[str, Any]) -> bool:
    """A lift that took up the slack of the surface or cord held: its top followed the grip and
    a surface's area stayed at rest, so the hand never loaded the body it carries. Binoculars
    lifted 21 cm at the middle of their 80 cm neck cord, as their prompt asks, only drew the cord
    straight; a cord pulled out of its body fails on its joint separation."""
    grip = record.get("grip") or {}
    obs = record.get("observations") or {}
    top = obs.get("highest_point_lift_to_grip_lift")
    if top is None or top < SLACK_HOLD_MIN_TOP_SHARE:
        return False
    if grip.get("rod"):
        return True
    if grip.get("kind") != "deformable":
        return False
    for deformable in obs.get("deformables") or []:
        if deformable.get("name") == grip.get("part"):
            area = deformable.get("area_ratio_final")
            return area is not None and abs(area - 1.0) <= SLACK_HOLD_MAX_STRETCH
    return False


def _stays_on_table(record: dict[str, Any]) -> bool:
    """A lift whose mostly compact asset, not hung on a mount, stayed on the table."""
    obs = record.get("observations") or {}
    lift = obs.get("com_lift_to_grip_lift")
    compact = (obs.get("compact_mass_share") or 0.0) >= COMPACT_MIN_SHARE
    if record["probe"]["id"] != "pick" or not compact or obs.get("mounts") or lift is None:
        return False
    held = obs.get("held_piece_lift_to_grip_lift")
    return max(lift, held if held is not None else lift) < NOT_LIFTED_MAX_SHARE


def _drop_trajectory(run_dir: Path, record: dict[str, Any]) -> dict[str, Any]:
    """Delete a clean run's traj.npz and note it in run.json; the observations stay."""
    (run_dir / "traj.npz").unlink(missing_ok=True)
    record = {**record, "trajectory_dropped": True}
    _write_run(run_dir, record)
    return record


def _write_playback(run_dir: Path, usd: Path) -> None:
    """The run's Viewer playback (``usdcraft.simulation.playback``) beside its trajectory, drawn
    on the asset's ``model.usdz`` (the compile output's, beside or above ``isaac/``) and bound to
    the SHA-256 of its ``isaac/model.usdc``. A run without a ``model.usdz`` gets none; a failed
    conversion is reported and never fails the run."""
    from usdcraft.pipeline.hashing import sha256_file
    from usdcraft.simulation.playback import convert_run

    folder = usd.parent.parent if usd.parent.name == "isaac" else usd.parent
    render = folder / "model.usdz"
    if not render.is_file():
        return
    physx = folder / "isaac" / "model.usdc"
    extra = {"materialization_sha256": sha256_file(physx) if physx.is_file() else None}
    try:
        convert_run(run_dir, render, run_dir, extra=extra)
    except Exception as exc:  # noqa: BLE001 - playback is a convenience, never a verdict
        print(f"  playback not written: {type(exc).__name__}: {exc}", flush=True)


def _pack_trajectory(run_dir: Path) -> None:
    """Rewrite a kept traj.npz packed (trajectory.save(pack=True)); the values are unchanged."""
    path = run_dir / "traj.npz"
    try:
        traj = Trajectory.load(path)
    except Exception:  # an unreadable trajectory is kept as the worker wrote it
        return
    packed = path.with_name("traj.packed.npz")
    traj.save(packed, pack=True)
    packed.replace(path)


def _write_run(run_dir: Path, record: dict[str, Any]) -> None:
    (run_dir / "run.json").write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")


# The PhysX worker prints this, flushed, after each input it finishes.
RUN_DONE = "RUN_DONE "
# Isaac Lab prints this to stderr, flushed, once Kit has started: "KitLauncher" in Isaac Lab 44,
# "AppLauncher" in earlier releases. Missing it, the start-up watch killed every run that took
# longer than --startup-timeout as if Kit had hung.
KIT_STARTED = "[ISAACLAB] KitLauncher initialization complete"
KIT_STARTED_RE = re.compile(r"\[ISAACLAB\] (?:Kit|App)Launcher initialization complete")
# Warp prints this when the worker's CUDA context is up, before the asset loads. Every Kit crash of
# the stability scan that followed KIT_STARTED (10 of about 1650 PhysX runs, in
# Kit's CUDA interop) came before it, and each run was fine when rerun; every finished run logged it.
WARP_STARTED = re.compile(r"^Warp \S+ initialized", re.MULTILINE)
# Kit's crash reporter prints this when the process crashes, and the process can then hang in
# the reporter instead of exiting: a shared worker that crashed restarting Kit between inputs
# sat until the 3000 s process timeout. Past this grace it is killed; inputs left without a
# report run again in their own process.
KIT_CRASHED = "crash has occurred"
KIT_CRASH_GRACE_S = 30.0


def _run_engine_watched(
    command: list[str],
    log_path: Path,
    *,
    env: dict[str, str],
    cwd: Path,
    timeout: float,
    startup_timeout: float,
    progress: str | None = None,
) -> tuple[int, bool]:
    """(returncode, timed out) of one worker whose Kit start-up is watched: a worker that has not
    logged KIT_STARTED after ``startup_timeout`` seconds (0: not watched) is killed with its
    process group and started once more; the stuck attempt's log is kept as
    ``engine_startup_hang.log``. A worker that exits with an error before KIT_STARTED, or after it
    but before WARP_STARTED, is started once more too, its log kept as
    ``engine_startup_crash.log``. With ``progress``, a worker
    running several inputs, the timeout counts from the last line holding it (one finished input)
    rather than from the start."""
    for attempt in (1, 2):
        with log_path.open("w") as log:
            try:
                process = subprocess.Popen(
                    command,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    env=env,
                    cwd=cwd,
                    start_new_session=True,
                )
            except OSError as exc:
                log.write(str(exc))
                return -1, False
            start, started = time.monotonic(), False
            last, finished = start, 0
            crashes, crashed_at = 0, None
            died_starting = False
            while True:
                try:
                    returncode = process.wait(timeout=2.0)
                except subprocess.TimeoutExpired:
                    pass
                else:
                    text = log_path.read_text(errors="replace")
                    died_starting = (
                        returncode != 0
                        and attempt == 1
                        and (not KIT_STARTED_RE.search(text) or not WARP_STARTED.search(text))
                    )
                    if not died_starting:
                        return returncode, False
                    break
                now = time.monotonic()
                text = log_path.read_text(errors="replace")
                started = started or bool(KIT_STARTED_RE.search(text))
                if progress and text.count(progress) > finished:
                    last, finished = now, text.count(progress)
                if text.count(KIT_CRASHED) > crashes:
                    crashes, crashed_at = text.count(KIT_CRASHED), now
                crashed = crashed_at is not None and now - crashed_at > KIT_CRASH_GRACE_S
                hung = bool(startup_timeout) and not started and now - start > startup_timeout
                if crashed:
                    try:
                        os.killpg(process.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    process.wait()
                    with log_path.open("a") as log:
                        log.write(f"\nKit crashed and hung for {KIT_CRASH_GRACE_S:g} s; killed\n")
                    return -1, False
                if hung or (timeout and now - last > timeout):
                    try:
                        os.killpg(process.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    process.wait()
                    break
        if died_starting:
            # Kit occasionally segfaults in its start-up (memory tracking, CUDA interop) before
            # it loads anything: 3 of 851 kept PhysX runs of the stability
            # scan before KIT_STARTED, and more after it but before WARP_STARTED, each fine when
            # rerun. Nothing ran, so start it once more.
            log_path.replace(log_path.with_name("engine_startup_crash.log"))
            continue
        if not hung:
            with log_path.open("a") as log:
                log.write(f"\nTimed out after {timeout:g} s\n")
            return -1, True
        if attempt == 2:
            with log_path.open("a") as log:
                log.write(f"\nKit did not start within {startup_timeout:g} s, twice\n")
            return -1, True
        log_path.replace(log_path.with_name("engine_startup_hang.log"))
    raise AssertionError("unreachable")


REPLAY_TIMEOUT_S = 600


def _replay(run_dir: Path, spec: dict[str, Any], engine_python: Path, env: dict[str, str]) -> None:
    """Render ``spec["video"]`` from the run's saved trajectory in a separate Kit process and
    record the video entry in the worker's raw report, where ``finalize`` reads it."""
    replay_input = run_dir / "input_replay.json"
    replay_input.write_text(json.dumps(spec, indent=2) + "\n")
    command = [str(engine_python.absolute()), str(Path(__file__).with_name("_replay_video.py"))]
    command += ["--input", str(replay_input)]
    entry: dict[str, Any] = {"video": None, "error": "replay did not run"}
    with (run_dir / "replay.log").open("w") as log:
        # Kit start-up occasionally deadlocks before rendering a frame; retry once.
        for _ in range(2):
            try:
                done = subprocess.run(
                    command,
                    capture_output=True,
                    text=True,
                    env=env,
                    cwd=run_dir,
                    timeout=REPLAY_TIMEOUT_S,
                )
            except subprocess.TimeoutExpired:
                entry = {"video": None, "error": f"replay timed out ({REPLAY_TIMEOUT_S} s)"}
                continue
            log.write(done.stdout + done.stderr)
            lines = [x for x in done.stdout.splitlines() if x.startswith("REPLAY_VIDEO ")]
            if lines:
                entry = json.loads(lines[-1].removeprefix("REPLAY_VIDEO "))
            else:
                entry = {"video": None, "error": f"replay exited {done.returncode}"}
            break
    raw_path = Path(spec["raw_report"])
    if raw_path.is_file():
        raw = json.loads(raw_path.read_text())
        raw["video"] = entry
        raw_path.write_text(json.dumps(raw, indent=2) + "\n")


def _write_summary(output: Path, rows: list[dict[str, Any]]) -> None:
    with (output / "summary.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]) if rows else ["asset"])
        writer.writeheader()
        writer.writerows(rows)


def reobserve(output: Path, name: str) -> int:
    """Recompute observations and the summary of an existing output directory from its saved
    trajectories, after the shared metrics change; no engine runs."""
    rows = []
    for run_json in sorted(output.glob("*_r*/run.json")):
        record = json.loads(run_json.read_text())
        traj_path = run_json.with_name("traj.npz")
        if traj_path.is_file():
            record.pop("observation_error", None)
            try:
                traj = Trajectory.load(traj_path)
                inv_path = run_json.parent.parent / "inventory.json"
                inv = json.loads(inv_path.read_text()) if inv_path.is_file() else None
                spec_path = run_json.with_name("input.json")
                spec = json.loads(spec_path.read_text()) if spec_path.is_file() else {}
                record["observations"] = metrics.observe(
                    traj,
                    probe_as_run(record["probe"]),
                    inv,
                    _with_release(record.get("action"), record.get("grip")),
                    table_size_m=table_size_of(spec),
                )
                if spec and Path(spec.get("reference_usd") or spec.get("usd") or "").is_file():
                    record["observations"] |= _bar_observations(spec, traj, record["observations"])
                    record["observations"] |= _penetration_observations(spec, traj)
                record["response"] = responses.judge(
                    record["probe"]["id"], record.get("action"), record["observations"]
                )
            except Exception as exc:  # recorded per run, like finalize
                record["observations"] = None
                record["observation_error"] = f"{type(exc).__name__}: {exc}"
            record = protocol.finite(record)
            run_json.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
        rows.append(_summary_row(name, record))
    _write_summary(output, rows)
    return 0


if __name__ == "__main__":
    sys.exit(main())
