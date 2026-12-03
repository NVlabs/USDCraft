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

"""Isaac Lab PhysX worker for eval runs: one Kit process runs one input, or several in turn. Invoked
by usdcraft.simulation.eval.run.

Loads the asset unchanged in Isaac Lab manager-based environment physics settings (1/120 s,
decimation 8, stock ``PhysxCfg``), steps it, and records the shared trajectory. It computes no observations.
"""

# mypy: disable-error-code="import-not-found,import-untyped"
from __future__ import annotations

import argparse
import json
import math
import sys
import time
import traceback
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from usdcraft.simulation.eval._physx_grip import ASSET_ROOT, PhysxGrip
from usdcraft.simulation.eval._worker_common import (
    WARMUP_STEPS,
    DeformableMeta,
    Recorder,
    RestStop,
    Snapshot,
    gpu_memory_mib,
    snapshot_points,
    versions,
)
from usdcraft.simulation.eval.inventory import held_root_links
from usdcraft.simulation.eval.protocol import finite

# Control decimation of the Isaac Lab manager-based environment settings (sim.dt 1/120 s x 8 =
# 15 Hz); it sets only the render cadence.
DECIMATION = 8
IMPLEMENTED = (
    "drop", "pick", "gravity_hold", "joint_sweep", "joint_velocity_drive", "slope_drop", "rod_root_hold",
    "cloth_drape", "insert_seat",
    "squeeze", "open_close", "pull", "hang", "place_in", "fold", "stretch", "turn_page", "liquid_carry_pour",
)  # fmt: skip
# Probes that hold the articulation root fixed to the world. open_close holds the body as the other
# hand does while one hand works the door or drawer; an asset without the joint then cannot open.
FIXED_ROOT = (
    "gravity_hold",
    "joint_sweep",
    "joint_velocity_drive",
    "open_close",
)
# The hand that opens a lock before open_close (actions.unlock_joints).
UNLOCK_DAMPING = 100.0
UNLOCK_MAX_FORCE_N = 20.0


ANCHOR_ATTACHMENT = "/World/AnchorAttachment"


def schema_default_scene(stage: Any) -> dict[str, Any]:
    """SimReady Bench's physics scene: a bare UsdPhysics.Scene, so every PhysX scene setting is
    the schema's fallback. Clears what Isaac Lab authored on the scene (its 0.5 m/s bounce
    threshold, enlarged GPU pair capacities and others) except the step rate; returns the
    cleared values."""
    from pxr import UsdPhysics

    cleared = {}
    for prim in stage.Traverse():
        if not prim.IsA(UsdPhysics.Scene):
            continue
        for attr in prim.GetAttributes():
            name = attr.GetName()
            if name.startswith("physxScene:") and name != "physxScene:timeStepsPerSecond":
                if attr.HasAuthoredValue():
                    value = attr.Get()
                    cleared[name] = (
                        value if isinstance(value, (bool, int, float, str)) else str(value)
                    )
                    attr.Clear()
    return cleared


def pin_anchor(stage: Any, spec: dict[str, Any], anchor: dict[str, Any]) -> str:
    """stretch's other hand: hold one end of the part where it rests for the whole run, a rigid link
    by a fixed joint to the world, a deformable region by a kinematic sphere joined with a PhysX
    auto attachment as the grip joins one (_physx_grip)."""
    from pxr import Gf, PhysxSchema, Sdf, Usd, UsdGeom, UsdPhysics

    target = ASSET_ROOT + anchor["part"].removeprefix(spec["inventory"]["default_prim"])
    if anchor["kind"] == "body":
        pose = UsdGeom.Xformable(stage.GetPrimAtPath(target)).ComputeLocalToWorldTransform(
            Usd.TimeCode.Default()
        )
        pose = pose.RemoveScaleShear()
        hold = UsdPhysics.FixedJoint.Define(stage, "/World/AnchorHold")
        hold.CreateBody1Rel().SetTargets([target])
        hold.CreateLocalPos0Attr().Set(Gf.Vec3f(pose.ExtractTranslation()))
        hold.CreateLocalRot0Attr().Set(Gf.Quatf(pose.ExtractRotationQuat()))
        hold.CreateExcludeFromArticulationAttr(True)
        return "fixed joint to the world"
    xform = UsdGeom.Xform.Define(stage, "/World/Anchor")
    xform.AddTranslateOp().Set(Gf.Vec3d(*anchor["center_m"]))
    UsdPhysics.RigidBodyAPI.Apply(xform.GetPrim()).CreateKinematicEnabledAttr(True)
    PhysxSchema.PhysxRigidBodyAPI.Apply(xform.GetPrim()).CreateDisableGravityAttr(True)
    sphere = UsdGeom.Sphere.Define(stage, "/World/Anchor/Marker")
    sphere.CreateRadiusAttr(float(anchor["radius_m"]))
    UsdPhysics.CollisionAPI.Apply(sphere.GetPrim()).CreateCollisionEnabledAttr(False)
    scope = UsdGeom.Scope.Define(stage, ANCHOR_ATTACHMENT).GetPrim()
    scope.AddAppliedSchema("PhysxAutoDeformableAttachmentAPI")
    ns = "physxAutoDeformableAttachment:"
    scope.CreateRelationship(ns + "attachable0").SetTargets([target])
    scope.CreateRelationship(ns + "attachable1").SetTargets(["/World/Anchor"])
    scope.CreateAttribute(ns + "deformableVertexOverlapOffset", Sdf.ValueTypeNames.Float).Set(0.004)
    for name, value in (
        ("enableDeformableVertexAttachments", True),
        ("enableRigidSurfaceAttachments", False),
        ("enableCollisionFiltering", True),
    ):
        scope.CreateAttribute(ns + name, Sdf.ValueTypeNames.Bool).Set(value)
    return "kinematic sphere joined by a PhysX auto attachment"


def add_iteration_pacer(stage: Any, iterations: int) -> str:
    """A shapeless, never-sleeping rigid body without gravity far below the table, with
    ``iterations`` solver position iterations. GPU PhysX solves the whole scene at the largest
    count among its active bodies, deformables and particle systems (``PxgContext.cpp``), so the
    pacer raises every body to at least ``iterations``, as a robot at that count does in a
    downstream scene."""

    from pxr import Gf, PhysxSchema, UsdGeom, UsdPhysics

    path = "/World/IterationPacer"
    xform = UsdGeom.Xform.Define(stage, path)
    xform.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, -10.0))
    prim = xform.GetPrim()
    UsdPhysics.RigidBodyAPI.Apply(prim)
    mass = UsdPhysics.MassAPI.Apply(prim)
    mass.CreateMassAttr(1.0)
    mass.CreateDiagonalInertiaAttr(Gf.Vec3f(1e-3, 1e-3, 1e-3))
    body = PhysxSchema.PhysxRigidBodyAPI.Apply(prim)
    body.CreateDisableGravityAttr(True)
    body.CreateSleepThresholdAttr(0.0)
    body.CreateSolverPositionIterationCountAttr(int(iterations))
    return path


def articulation_of(inventory: dict[str, Any], body: str) -> str | None:
    """The articulation root whose articulation ``body`` is in (inventory JSON), if any."""
    links: dict[str, set[str]] = {}
    for j in inventory["joints"]:
        if j["excluded_from_articulation"] or not j["body0"] or not j["body1"]:
            continue
        links.setdefault(j["body0"], set()).add(j["body1"])
        links.setdefault(j["body1"], set()).add(j["body0"])
    for root in inventory["articulation_roots"]:
        seen, todo = {root}, [root]
        while todo:
            for other in links.get(todo.pop(), ()):
                if other not in seen:
                    seen.add(other)
                    todo.append(other)
        if body in seen:
            return root
    return None


def add_prop(sim_utils: Any, prop: dict[str, Any]) -> None:
    """A daily action's scene prop (actions.py), on the workbench beside the asset: a fixed bar to
    hang on, a fixed plate to put on, or a free block to drop into a container."""
    center = tuple(prop["center_m"])
    if prop["kind"] == "bar" and prop.get("collider") == "mesh":
        bar_mesh(sim_utils.get_current_stage(), prop)
    elif prop["kind"] == "bar":
        cfg = sim_utils.CylinderCfg(
            radius=prop["radius_m"],
            height=prop["length_m"],
            axis=prop.get("axis", "Y"),
            collision_props=sim_utils.CollisionPropertiesCfg(),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.35, 0.36, 0.38)),
        )
        cfg.func("/World/Bar", cfg, translation=center)
    elif prop["kind"] == "plate":
        white = sim_utils.PreviewSurfaceCfg(diffuse_color=(0.92, 0.92, 0.9))
        cfg = sim_utils.CylinderCfg(
            radius=prop["radius_m"],
            height=prop["height_m"],
            axis="Z",
            collision_props=sim_utils.CollisionPropertiesCfg(),
            visual_material=white,
        )
        cfg.func("/World/Plate", cfg, translation=center)
    elif prop["kind"] == "block":
        size = float(prop["size_m"])
        red = sim_utils.PreviewSurfaceCfg(diffuse_color=(0.8, 0.2, 0.15))
        cfg = sim_utils.CuboidCfg(
            size=(size, size, size),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(),
            mass_props=sim_utils.MassPropertiesCfg(mass=float(prop["mass_kg"])),
            collision_props=sim_utils.CollisionPropertiesCfg(),
            visual_material=red,
        )
        cfg.func("/World/Block", cfg, translation=center)
    else:
        raise ValueError(f"Unknown prop {prop['kind']!r}")


def bar_mesh(stage: Any, prop: dict[str, Any], spacing_m: float = 0.002) -> None:
    """The bar as a finely ringed triangle mesh, for a rigid asset. An SDF collider (a key ring)
    finds contacts at the other shape's vertices, and a cylinder has them only at its ends: the
    ring fell through the middle of the bar. Cloth slides through this hollow
    mesh, so a deformable asset keeps the cylinder."""
    from pxr import Gf, UsdGeom, UsdPhysics, Vt

    radius, length = float(prop["radius_m"]), float(prop["length_m"])
    sides, rings = 24, max(2, int(round(length / spacing_m)) + 1)
    angle = np.linspace(0.0, 2 * np.pi, sides, endpoint=False)
    along = np.linspace(-length / 2, length / 2, rings)
    points = np.stack(
        [
            np.repeat(radius * np.cos(angle)[None], rings, 0),
            np.repeat(radius * np.sin(angle)[None], rings, 0),
            np.repeat(along[:, None], sides, 1),
        ],
        -1,
    ).reshape(-1, 3)
    faces = []
    for r in range(rings - 1):
        for k in range(sides):
            a, b = r * sides + k, r * sides + (k + 1) % sides
            faces += [a, b, b + sides, a + sides]
    # Caps: one fan per end.
    caps = [list(range(sides))[::-1], list(range((rings - 1) * sides, rings * sides))]
    counts = [4] * (len(faces) // 4) + [sides, sides]
    faces += caps[0] + caps[1]
    # The ring axis is local z; turn it onto the bar's axis.
    points = points[:, {"X": [2, 0, 1], "Y": [0, 2, 1], "Z": [0, 1, 2]}[prop.get("axis", "Y")]]
    mesh = UsdGeom.Mesh.Define(stage, "/World/BarMesh")
    mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(points.astype(np.float32)))
    mesh.CreateFaceVertexCountsAttr(counts)
    mesh.CreateFaceVertexIndicesAttr(faces)
    mesh.CreateDisplayColorAttr([(0.35, 0.36, 0.38)])
    mesh.AddTranslateOp().Set(Gf.Vec3d(*map(float, prop["center_m"])))
    UsdPhysics.CollisionAPI.Apply(mesh.GetPrim())
    UsdPhysics.MeshCollisionAPI.Apply(mesh.GetPrim()).CreateApproximationAttr("none")


class State:
    """Reads every rigid body and deformable of the asset through PhysX tensor views."""

    def __init__(self, spec: dict[str, Any], sim_view: Any) -> None:
        inv = spec["inventory"]
        prefix = inv["default_prim"]

        def world(path: str) -> str:
            return ASSET_ROOT + path.removeprefix(prefix)

        self.views: list[tuple[str, Any]] = []
        self.body_names: list[str] = []
        masses = []
        for root in inv["articulation_roots"]:
            view = sim_view.create_articulation_view(world(root))
            self.views.append(("articulation", view))
            self.body_names += [prefix + p.removeprefix(ASSET_ROOT) for p in view.link_paths[0]]
            masses.append(view.get_masses().numpy().reshape(-1)[: view.max_links])
        for body in inv["free_bodies"]:
            view = sim_view.create_rigid_body_view(world(body))
            self.views.append(("rigid", view))
            self.body_names.append(body)
            masses.append(view.get_masses().numpy().reshape(-1))
        self.mass = np.concatenate(masses) if masses else np.zeros(0)
        # Joint DOFs of every articulation, in view order (paths below the default prim).
        self.dof_names: list[str] = []
        self.dof_kind: list[str] = []
        limits = []
        for kind, view in self.views:
            if kind != "articulation" or not view.max_dofs:
                continue
            self.dof_names += [prefix + p.removeprefix(ASSET_ROOT) for p in view.dof_paths[0]]
            types = view.get_dof_types().numpy().reshape(-1)[: view.max_dofs]
            self.dof_kind += ["translation" if t == 1 else "rotation" for t in types]
            limits.append(view.get_dof_limits().numpy().reshape(-1, view.max_dofs, 2)[0])
        self.dof_limits = np.concatenate(limits) if limits else np.zeros((0, 2))
        self.deformable_views: list[Any] = []
        self.deformables: list[DeformableMeta] = []
        for d in inv["deformables"]:
            volume = d["kind"] == "volume"
            create = (
                sim_view.create_volume_deformable_body_view
                if volume
                else sim_view.create_surface_deformable_body_view
            )
            view = create(world(d["path"]))
            elements = view.get_simulation_element_indices().numpy()[0].astype(int)
            self.deformable_views.append(view)
            self.deformables.append(
                DeformableMeta(d["path"], elements.reshape(-1, 4 if volume else 3))
            )
        views = [v for _, v in self.views] + self.deformable_views
        self.check = bool(sim_view.check()) and all(bool(v.check()) for v in views)

    def read(self) -> Snapshot:
        poses, vels = [], []
        for kind, view in self.views:
            if kind == "articulation":
                n = view.max_links
                poses.append(view.get_link_transforms().numpy().reshape(-1, n, 7)[0])
                vels.append(view.get_link_velocities().numpy().reshape(-1, n, 6)[0])
            else:
                poses.append(view.get_transforms().numpy().reshape(-1, 7))
                vels.append(view.get_velocities().numpy().reshape(-1, 6))
        dofs = [
            view.get_dof_positions().numpy().reshape(-1, view.max_dofs)[0]
            for kind, view in self.views
            if kind == "articulation" and view.max_dofs
        ]
        views = self.deformable_views
        return Snapshot(
            dof=np.concatenate(dofs).astype(float) if dofs else None,
            pose=np.concatenate(poses) if poses else np.zeros((0, 7)),
            vel=np.concatenate(vels) if vels else np.zeros((0, 6)),
            nodes=[v.get_simulation_nodal_positions().numpy()[0] for v in views],
            node_vel=[v.get_simulation_nodal_velocities().numpy()[0] for v in views],
            collision=[v.get_collision_nodal_positions().numpy()[0] for v in views],
        )


def read_materials(stage: Any, spec: dict[str, Any], sim_view: Any) -> list[dict[str, Any]]:
    """What PhysX holds for each deformable's bound physics material (audit 3a: does the
    authored Young's modulus arrive?)."""
    prefix = spec["inventory"]["default_prim"]
    out = []
    for d in spec["inventory"]["deformables"]:
        prim = stage.GetPrimAtPath(ASSET_ROOT + d["path"].removeprefix(prefix))
        rel = prim.GetRelationship("material:binding:physics")
        targets = rel.GetTargets() if rel else []
        item: dict[str, Any] = {
            "deformable": d["path"],
            "material": str(targets[0]) if targets else None,
        }
        if targets:
            authored = stage.GetPrimAtPath(targets[0]).GetAttribute("omniphysics:youngsModulus")
            item["authored_youngs_modulus"] = float(authored.Get()) if authored else None
            try:
                view = sim_view.create_deformable_material_view(str(targets[0]))
                item["engine_youngs_modulus"] = (
                    view.get_youngs_modulus().numpy().reshape(-1).tolist()
                )
                item["engine_poissons_ratio"] = (
                    view.get_poissons_ratio().numpy().reshape(-1).tolist()
                )
            except Exception as exc:  # the readback is evidence, never a run failure
                item["engine_readback_error"] = f"{type(exc).__name__}: {exc}"
        out.append(item)
    return out


class LiquidSampler:
    """Each liquid's particles and its container's pose, read back from USD at the recorder's
    sample times (the particles have no tensor view)."""

    def __init__(self, stage: Any, spec: dict[str, Any], liquids: list[dict[str, Any]]) -> None:
        from pxr import Usd, UsdGeom

        prefix = spec["inventory"]["default_prim"]
        self.liquids = liquids
        self.points = [
            UsdGeom.Points(stage.GetPrimAtPath(ASSET_ROOT + q["particles"].removeprefix(prefix)))
            for q in liquids
        ]
        self.containers = [
            stage.GetPrimAtPath(ASSET_ROOT + str(q["container"] or "").removeprefix(prefix))
            if q.get("container")
            else None
            for q in liquids
        ]
        bbox = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render", "proxy", "guide"])
        self.boxes = []
        for prim in self.containers:
            box = np.zeros((2, 3))
            if prim is not None and prim.IsValid():
                bound = bbox.ComputeRelativeBound(prim, prim).ComputeAlignedRange()
                if not bound.IsEmpty():
                    box = np.array([bound.GetMin(), bound.GetMax()], dtype=float)
            self.boxes.append(box)
        self.t: list[float] = []
        self.samples: list[list[np.ndarray]] = [[] for _ in liquids]
        self.poses: list[list[np.ndarray]] = [[] for _ in liquids]

    def counts(self) -> dict[str, int]:
        return {
            q["particles"]: len(self._world(points))
            for q, points in zip(self.liquids, self.points, strict=True)
        }

    @staticmethod
    def _world(points: Any) -> np.ndarray:
        from pxr import Usd

        raw = points.GetPointsAttr().Get()
        local = np.asarray(raw if raw is not None else [], dtype=float).reshape(-1, 3)
        matrix = np.asarray(
            points.ComputeLocalToWorldTransform(Usd.TimeCode.Default()), dtype=float
        )
        return local @ matrix[:3, :3] + matrix[3, :3]

    @staticmethod
    def _pose(prim: Any) -> np.ndarray:
        from pxr import Usd, UsdGeom

        if prim is None or not prim.IsValid():
            return np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0])
        matrix = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
        matrix = matrix.RemoveScaleShear()
        q = matrix.ExtractRotationQuat()
        return np.array([*matrix.ExtractTranslation(), *q.GetImaginary(), q.GetReal()], dtype=float)

    def sample(self, t: float) -> None:
        self.t.append(t)
        for k, points in enumerate(self.points):
            self.samples[k].append(self._world(points))
            self.poses[k].append(self._pose(self.containers[k]))

    def tracks(self) -> tuple[np.ndarray, list[Any]]:
        from usdcraft.simulation.eval.trajectory import LiquidTrack

        tracks = []
        for k, q in enumerate(self.liquids):
            count = min((len(p) for p in self.samples[k]), default=0)
            tracks.append(
                LiquidTrack(
                    name=q["particles"],
                    copy="A",
                    container=str(q.get("container") or ""),
                    points=np.stack([p[:count] for p in self.samples[k]]),
                    container_pose=np.stack(self.poses[k]),
                    container_box=self.boxes[k],
                )
            )
        return np.asarray(self.t, dtype=float), tracks


def region_tracker(spec: dict[str, Any], state: State, latest: dict[str, Snapshot]) -> Any:
    """For a deformable grip: the mean displacement, since the start, of the nodes in the held
    region (within its radius of the grip point at the start)."""
    grip = spec["grip"]
    k = [meta.name for meta in state.deformables].index(grip["part"])
    start = state.read().nodes[k]
    distance = np.linalg.norm(start - np.asarray(grip["center_m"]), axis=1)
    near = distance <= grip["radius_m"]
    if not near.any():
        near = distance == distance.min()
    origin = start[near].mean(0)

    def shift() -> np.ndarray:
        return np.asarray(latest["snapshot"].nodes[k][near].mean(0) - origin, dtype=float)

    return shift


def asset_speed_p99(snapshot: Snapshot) -> float:
    """The 99th-percentile speed over the asset's deformable nodes and rigid bodies now."""
    speeds = [np.linalg.norm(np.asarray(v, dtype=float), axis=-1) for v in snapshot.node_vel or []]
    if snapshot.vel is not None and len(snapshot.vel):
        speeds.append(np.linalg.norm(np.asarray(snapshot.vel, dtype=float)[:, :3], axis=-1))
    joined = np.concatenate(speeds) if speeds else np.zeros(1)
    return float(np.percentile(joined, 99)) if len(joined) else 0.0


def run(spec: dict[str, Any], report: dict[str, Any]) -> None:
    probe = spec["probe"]
    if probe["id"] not in IMPLEMENTED:
        report.update(status="not_implemented", failure=f"PhysX runner has no {probe['id']} yet")
        return
    if probe["id"] == "pick" and not spec.get("grip"):
        report.update(status="failed", failure=f"{probe['id']} needs a target part (--target)")
        return
    if probe["id"] == "liquid_carry_pour":
        # Two copies, particle readback and a hand articulation: its own scene (_physx_liquid).
        from usdcraft.simulation.eval._physx_liquid import run_liquid

        run_liquid(spec, report)
        return
    video = spec.get("video")
    import carb
    import isaaclab.sim as sim_utils
    from isaaclab_physx.physics import PhysxCfg, PhysxManager

    from usdcraft.simulation.attachments import (
        apply_deformable_solver_iterations,
        setup_deformable_attachments,
    )

    # Isaac Lab manager-based environment settings; render cadence does not change physics.
    carb.settings.get_settings().set_bool("/physics/tensors/recursiveLeafPatternMatch", False)
    dt = float(spec["dt_s"])
    # joint_velocity_drive drives joints without gravity (as the bench does); every other probe
    # has standard gravity.
    weightless = probe["params"].get("gravity") is False
    gravity = (0.0, 0.0, 0.0) if weightless else (0.0, 0.0, -9.81)
    if spec.get("_new_stage"):
        # A later run in a shared Kit process starts from an empty stage, as Isaac Lab's
        # build_simulation_context does.
        sim_utils.create_new_stage()
    # Liquid particles reach USD only with readback on and without Fabric (Isaac Lab suppresses
    # readback on GPU), and the tensor API has no particle view: they are read from the Points.
    # With readback on, omni.physx 110.1 hands out a CPU tensor view, which has no deformable
    # views ("CpuSimulationView::getSimulationElementIndices is not implemented yet", a saucepan
    # with a silicone sleeve): with a deformable the liquid is simulated but not
    # tracked (the liquid_carry_pour probe tracks it in its own scene).
    liquids = list(spec["inventory"].get("liquids") or [])
    untracked = [q["particles"] for q in liquids] if spec["inventory"]["deformables"] else []
    if untracked:
        liquids = []
    sim = sim_utils.SimulationContext(
        sim_utils.SimulationCfg(
            dt=dt,
            render_interval=DECIMATION,
            device="cuda:0",
            physics=PhysxCfg(),
            gravity=gravity,
            **({"use_fabric": False} if liquids else {}),
        )
    )
    if liquids:
        carb.settings.get_settings().set_bool("/physics/suppressReadback", False)
    if probe["params"].get("physx_scene") == "schema_defaults":
        report["physx_scene_cleared"] = schema_default_scene(sim_utils.get_current_stage())
    # The shared workbench: table top at z = 0, floor, lights (usdcraft.simulation.eval.workcell).
    workcell = sim_utils.UsdFileCfg(usd_path=spec["workcell"])
    workcell.func("/World/Workcell", workcell)
    fixed = probe["id"] in FIXED_ROOT
    mounts = spec["inventory"].get("mounts") or []
    roots = spec["inventory"]["articulation_roots"]
    # An installed asset whose one articulation is rooted at its mount is held as a fixed base,
    # as gravity_hold holds it: a world weld on that root diverged against a chain of mimic
    # sliders (a shower curtain's 12 rail carriers).
    mounted_base = (
        probe["id"] in ("pick", "drop", "cloth_drape") and len(roots) == 1 and roots[0] in mounts
    )
    # fix_root_link cannot hold a root API on an ancestor Xform; those base bodies are welded to
    # the world after spawning instead.
    held_links = held_root_links(spec["inventory"]) if fixed else []
    if fixed and len(roots) > 1:
        # With two articulations (a kettle on its power base) fix_root_link left one root API on
        # their common Xform and the kettle went untracked: weld root bodies instead,
        # only the one whose articulation the operated joint is in when there is one (holding a
        # phone's handset too over-constrained its coiled cord to the base).
        bodies = set(spec["inventory"]["rigid_bodies"])
        base = ((spec.get("action") or {}).get("commanded") or {}).get("base")
        group = articulation_of(spec["inventory"], base) if base else None
        held_links = list(
            dict.fromkeys([*held_links, *(r for r in roots if r in bodies and group in (None, r))])
        )
    asset = sim_utils.UsdFileCfg(
        usd_path=spec["usd"],
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(fix_root_link=True)
        if (fixed and not held_links) or mounted_base
        else None,
    )
    orientation = spec["placement"].get("orientation_xyzw")
    asset.func(
        ASSET_ROOT,
        asset,
        translation=tuple(spec["placement"]["translation_m"]),
        orientation=tuple(orientation) if orientation else None,
    )
    if probe["id"] == "cloth_drape":
        params = probe["params"]
        ball = sim_utils.SphereCfg(
            radius=params["sphere_radius_m"],
            collision_props=sim_utils.CollisionPropertiesCfg(),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.35, 0.36, 0.38)),
        )
        ball.func("/World/Sphere", ball, translation=tuple(params["sphere_center_m"]))
    if probe["id"] == "insert_seat":
        fit = spec["fit"]
        receiver = sim_utils.UsdFileCfg(usd_path=fit["receiver_usd"])
        receiver.func("/World/Receiver", receiver, translation=tuple(fit["receiver_translation_m"]))
        report["fit"] = fit
    action = spec.get("action") or {}
    for prop in action.get("props", []):
        add_prop(sim_utils, prop)
    stage = sim_utils.get_current_stage()
    if fixed:
        # Fixing the root moves the articulation root API; read the roots from the stage.
        from pxr import Gf, Usd, UsdGeom, UsdPhysics

        prefix = spec["inventory"]["default_prim"]
        for i, link in enumerate(held_links):
            weld = UsdPhysics.FixedJoint.Define(stage, f"/World/RootHold_{i}")
            weld.CreateBody1Rel().SetTargets([ASSET_ROOT + link.removeprefix(prefix)])
            body = stage.GetPrimAtPath(ASSET_ROOT + link.removeprefix(prefix))
            pose = UsdGeom.Xformable(body).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
            pose = pose.RemoveScaleShear()
            weld.CreateLocalPos0Attr().Set(Gf.Vec3f(pose.ExtractTranslation()))
            weld.CreateLocalRot0Attr().Set(Gf.Quatf(pose.ExtractRotationQuat()))
        spec["inventory"]["articulation_roots"] = [
            prefix + str(p.GetPath()).removeprefix(ASSET_ROOT)
            for p in Usd.PrimRange(stage.GetPrimAtPath(ASSET_ROOT))
            if p.HasAPI(UsdPhysics.ArticulationRootAPI)
        ]
        report["fixed_root"] = spec["inventory"]["articulation_roots"]
        # open_close of a declared operation: the other hand also holds the body the operated joint
        # moves against (a phone cradle at the end of a gooseneck, not only the desk clamp).
        for i, link in enumerate(action.get("hold_bodies") or []):
            path = ASSET_ROOT + link.removeprefix(prefix)
            weld = UsdPhysics.FixedJoint.Define(stage, f"/World/BaseHold_{i}")
            weld.CreateBody1Rel().SetTargets([path])
            pose = UsdGeom.Xformable(stage.GetPrimAtPath(path)).ComputeLocalToWorldTransform(
                Usd.TimeCode.Default()
            )
            pose = pose.RemoveScaleShear()
            weld.CreateLocalPos0Attr().Set(Gf.Vec3f(pose.ExtractTranslation()))
            weld.CreateLocalRot0Attr().Set(Gf.Quatf(pose.ExtractRotationQuat()))
        if action.get("hold_bodies"):
            report["held_bodies"] = action["hold_bodies"]
    if probe["id"] in ("pick", "drop", "cloth_drape") and mounts:
        # Installed: the scene holds each mount where the placement put it.
        from pxr import Gf, Usd, UsdGeom, UsdPhysics

        prefix = spec["inventory"]["default_prim"]
        for i, link in enumerate(m for m in mounts if not mounted_base or m != roots[0]):
            path = ASSET_ROOT + link.removeprefix(prefix)
            weld = UsdPhysics.FixedJoint.Define(stage, f"/World/MountHold_{i}")
            weld.CreateBody1Rel().SetTargets([path])
            pose = UsdGeom.Xformable(stage.GetPrimAtPath(path)).ComputeLocalToWorldTransform(
                Usd.TimeCode.Default()
            )
            pose = pose.RemoveScaleShear()
            weld.CreateLocalPos0Attr().Set(Gf.Vec3f(pose.ExtractTranslation()))
            weld.CreateLocalRot0Attr().Set(Gf.Quatf(pose.ExtractRotationQuat()))
        report["mounted"] = mounts
    # stretch with both hands: the other end is held by a second grip that moves
    # along anchor_path; otherwise it is pinned where it rests.
    anchor_spec = (
        spec | {"grip": action["anchor"], "action": action | {"path": action["anchor_path"]}}
        if action.get("anchor") and action.get("anchor_path")
        else None
    )
    if action.get("anchor") and anchor_spec is None:
        report["anchor"] = action["anchor"] | {
            "mechanism": pin_anchor(stage, spec, action["anchor"])
        }
    for lock in action.get("unlock") or []:
        # open_close after opening a lock: the other hand slides it to its open end (a velocity drive
        # that then rests on the joint limit).
        from pxr import UsdPhysics

        root = spec["inventory"]["default_prim"]
        joint = stage.GetPrimAtPath(ASSET_ROOT + lock["joint"].removeprefix(root))
        drive = UsdPhysics.DriveAPI.Apply(joint, "linear")
        drive.CreateTypeAttr("force")
        drive.CreateStiffnessAttr(0.0)
        drive.CreateDampingAttr(UNLOCK_DAMPING)
        drive.CreateMaxForceAttr(UNLOCK_MAX_FORCE_N)
        drive.CreateTargetVelocityAttr(float(lock["velocity"]))
        report.setdefault("unlock", []).append(lock)
    held = probe["id"] == "pick" or bool(action.get("path") and spec.get("grip"))
    grip = PhysxGrip(stage, spec) if held else None
    anchor = PhysxGrip(stage, anchor_spec, "Anchor") if anchor_spec is not None else None
    if anchor is not None:
        report["anchor"] = action["anchor"] | {"mechanism": "a second grip along anchor_path"}
    press = None
    if probe["id"] == "squeeze" and spec.get("press"):
        from usdcraft.simulation.eval._physx_press import Press

        press = Press(stage, spec)
    attachments = setup_deformable_attachments(stage, ASSET_ROOT)
    solver_iterations = apply_deformable_solver_iterations(stage, ASSET_ROOT)
    if pace := spec["scene"].get("min_position_iterations"):
        report["scene_iteration_pacer"] = {"path": add_iteration_pacer(stage, pace), "count": pace}
    if (action.get("anchor") or {}).get("kind") == "deformable":
        attachments += setup_deformable_attachments(stage, ANCHOR_ATTACHMENT)
        if anchor is not None:
            anchor.hold_off()
    if grip is not None and spec["grip"]["kind"] == "deformable":
        attachments += setup_deformable_attachments(stage, "/World/GripAttachment")
        grip.hold_off()
    recorder_video = None
    if video:
        from usdcraft.simulation._video import VideoRecorder, frame_stride

        camera = spec["camera"]
        recorder_video = VideoRecorder(
            Path(video), tuple(camera["eye"]), tuple(camera["target"]), light=False
        )
        stride = frame_stride(dt)
    started = time.perf_counter()
    sim.reset()
    state = State(spec, PhysxManager.get_physics_sim_view())
    # The deformables' authored mass, for the grip's load and the trajectory; unknown (NaN)
    # when none is authored, so the asset mass is not reported low.
    prefix = spec["inventory"]["default_prim"]
    for meta in state.deformables:
        mass = stage.GetPrimAtPath(ASSET_ROOT + meta.name.removeprefix(prefix)).GetAttribute(
            "omniphysics:mass"
        )
        value = mass.Get() if mass else None
        meta.mass_kg = float(value) if value else float("nan")
    latest: dict[str, Snapshot] = {}
    asset_points = snapshot_points(
        spec, state.body_names, [meta.name for meta in state.deformables]
    )
    report["load"] = {
        "reset_s": time.perf_counter() - started,
        "engine_check": state.check,
        "rigid_bodies": len(state.body_names),
        "deformables": [
            {
                "path": meta.name,
                "simulation_nodes": int(view.max_simulation_nodes_per_body),
                "simulation_elements": len(meta.elements),
                "collision_nodes": int(view.max_collision_nodes_per_body),
            }
            for meta, view in zip(state.deformables, state.deformable_views, strict=True)
        ],
        "attachments_set_up": attachments,
        "deformable_solver_iterations": solver_iterations,
        "colliders_in_source": spec["inventory"]["collider_count"],
    }
    report["deformable_materials"] = read_materials(
        stage, spec, PhysxManager.get_physics_sim_view()
    )
    report["engine"] = {
        "solver": "PhysX TGS (Isaac Lab PhysxCfg defaults)",
        "dt_s": dt,
        "substeps": spec["substeps"],
        "decimation": DECIMATION,
        "device": "cuda:0",
        "carb": {"/physics/tensors/recursiveLeafPatternMatch": False},
        "physx_scene_cleared": report.pop("physx_scene_cleared", None),
    }
    report["backend_mapping"] = {"note": "Reference backend: the asset's PhysX layer as authored"}

    deformable_kg = sum(meta.mass_kg for meta in state.deformables if math.isfinite(meta.mass_kg))
    if grip is not None:
        grip.attach(
            PhysxManager.get_physics_sim_view(), state.body_names, state.mass, deformable_kg
        )
        report["grip"] = grip.report()
        if spec["grip"]["kind"] == "deformable":
            grip.region_shift = region_tracker(spec, state, latest)
        grip.asset_lowest = lambda: float(asset_points(latest["snapshot"])[:, 2].min())
        grip.asset_speed = lambda: asset_speed_p99(latest["snapshot"])
    if anchor is not None and anchor_spec is not None:
        anchor.attach(
            PhysxManager.get_physics_sim_view(), state.body_names, state.mass, deformable_kg
        )
        if anchor_spec["grip"]["kind"] == "deformable":
            anchor.region_shift = region_tracker(anchor_spec, state, latest)
    block = None
    if any(p["kind"] == "block" for p in action.get("props", [])):
        # place_in into a container: the dropped block's centre is recorded as the trajectory's grip.
        block = PhysxManager.get_physics_sim_view().create_rigid_body_view("/World/Block")
    if action:
        report["action"] = {k: v for k, v in action.items() if k != "gt"}

    if press is not None:
        press.attach(PhysxManager.get_physics_sim_view())
        report["press"] = press.report()
    sweep = None
    steps = int(probe["steps"])
    if probe["id"] in ("joint_sweep", "joint_velocity_drive"):
        from usdcraft.simulation.eval._physx_joints import JointDrive, JointSweep, sweepable_dofs

        sweep = JointSweep(state, spec) if probe["id"] == "joint_sweep" else JointDrive(state, spec)
        steps = max(1, round(sweep.duration / dt))
        report[probe["id"].lower()] = {
            "swept": [state.dof_names[i] for i in sweep.swept],
            "sweepable": len(sweepable_dofs(spec, state.dof_names)),
            "dofs": state.dof_names,
            "per_dof_s": sweep.duration / max(len(sweep.swept), 1),
            "closed_mechanisms": {
                state.dof_names[d]: [state.dof_names[f] for f in fs]
                for d, fs in getattr(sweep, "followers", {}).items()
            },
        }
    if recorder_video is not None:
        recorder_video.start(sim)
    recorder = Recorder(dt, spec["sample_hz"], steps)
    liquid_sampler = LiquidSampler(stage, spec, liquids) if liquids else None
    if liquid_sampler is not None:
        report["load"]["liquid_particles"] = liquid_sampler.counts()
        report["engine"]["use_fabric"] = False
        report["engine"]["carb"]["/physics/suppressReadback"] = False
    if untracked:
        report["load"]["liquids_untracked"] = untracked
    first = state.read()
    first.dof_target = sweep.target.copy() if sweep is not None else None
    if press is not None:
        first.grip, first.force = press.position(), 0.0
    if grip is not None:
        first.grip = grip.position()
    if anchor is not None:
        first.anchor = anchor.position()
    if block is not None:
        first.grip = block.get_transforms().numpy().reshape(-1, 7)[0, :3].astype(float)
    recorder.start(first)
    if liquid_sampler is not None:
        liquid_sampler.sample(0.0)
    rest_stop = (
        RestStop(
            probe["params"]["rest_stop"],
            state.mass,
            [meta.mass_kg for meta in state.deformables],
        )
        if probe["params"].get("rest_stop")
        else None
    )
    if rest_stop is not None:
        rest_stop.at_rest(0.0, first)
    step_ms: list[float] = []
    counter = {"index": 0}
    latest["snapshot"] = first

    def advance() -> bool:
        """One physics step, recorded; False at the first non-finite state or past the end."""
        index = counter["index"] + 1
        if index > recorder.steps or recorder.failure is not None:
            return False

        counter["index"] = index
        tick = time.perf_counter()
        if grip is not None:
            grip.before_step(index * dt)
        if anchor is not None:
            anchor.before_step(index * dt)
        target = (
            sweep.before_step(index * dt, latest["snapshot"].dof) if sweep is not None else None
        )
        if press is not None:
            if press.needs_plan(index * dt):
                # squeeze: plan the press on the asset as the settle left it.
                last = latest["snapshot"]
                # The plates close on the target and, for a pad on its cup, the part behind it.
                parts = action.get("press_parts") or [action.get("target_part")]
                pressed = np.concatenate([asset_points(last, p) for p in parts])
                press.plan(pressed, asset_points(last))
                report["press"]["planned"] = press.planned
            press.before_step(index * dt, dt)
        # Render only the steps that become video frames; physics is identical either way.
        frame = recorder_video is not None and index % stride == 0
        sim.step(render=frame)
        if frame and recorder_video is not None:
            recorder_video.capture(dt * stride)
        snapshot = state.read()
        snapshot.grip = grip.position() if grip is not None else None
        snapshot.anchor = anchor.position() if anchor is not None else None
        if block is not None:
            snapshot.grip = block.get_transforms().numpy().reshape(-1, 7)[0, :3].astype(float)
        snapshot.dof_target = None if target is None else target.copy()
        if press is not None:
            snapshot.grip, snapshot.force = press.position(), press.force()
        step_ms.append(1000 * (time.perf_counter() - tick))
        latest["snapshot"] = snapshot
        sampled = len(recorder.samples)
        if not recorder.record(index, snapshot):
            return False
        if liquid_sampler is not None and len(recorder.samples) > sampled:
            liquid_sampler.sample(index * dt)
        if rest_stop is not None and index % recorder.stride == 0:
            if rest_stop.at_rest(index * dt, snapshot):
                report["rest_stop_s"] = index * dt
                return False
        return True

    stepping_error = None
    try:
        while advance():
            pass
    except Exception as exc:  # keep the samples recorded so far (trajectory.py contract)
        traceback.print_exc()
        stepping_error = f"{type(exc).__name__}: {exc}"
    timed = step_ms[WARMUP_STEPS:] or step_ms
    report["load"]["step_ms_median"] = float(np.median(timed)) if timed else None
    if sweep is not None and getattr(sweep, "stalls", None):
        # A closed mechanism held where it would go no further (_physx_joints.LOOP_STALL_S).
        report[probe["id"].lower()]["stalls"] = [
            {**x, "dof": state.dof_names[x["dof"]]} for x in sweep.stalls
        ]
    report["load"]["gpu_memory_mib"] = gpu_memory_mib()
    held_body = (
        spec["grip"]["part"]
        if spec.get("grip")
        and spec["grip"]["kind"] == "body"
        and probe["id"]
        in (
            "pick",
            "open_close",
            "pull",
            "hang",
            "place_in",
            "fold",
            "stretch",
            "turn_page",
        )
        else None
    )
    offset = (spec.get("grip") or {}).get("local_offset_m")
    recorder.save(
        spec,
        state.body_names,
        state.mass,
        state.deformables,
        grip_body=held_body,
        grip_offset=offset,
        dofs=(state.dof_names, state.dof_kind, state.dof_limits),
        liquids=liquid_sampler.tracks() if liquid_sampler is not None else None,
    )
    if grip is not None:
        report["grip"]["released_at_s"] = grip.released_at
        if grip.drape:
            report["grip"]["drape"] = grip.drape
        report["grip"]["attachments"] = {
            "held_off_during_settle": grip.held_off,
            "enabled_at_engage": grip.engaged_attachments,
            "disabled_at_release": grip.disabled,
        }
    if recorder_video is not None:
        report["video"] = recorder_video.close()
    failure = recorder.failure or stepping_error
    report.update(status="completed" if failure is None else "failed", failure=failure)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        action="append",
        required=True,
        help="A run's input.json; repeat it to run several in one Kit process, one after another",
    )
    args = parser.parse_args()
    specs = [json.loads(path.read_text()) for path in args.input]
    exit_code = 0
    try:
        from isaaclab.app import AppLauncher

        enable_cameras = any(spec.get("video") for spec in specs)
        globals()["_APP"] = AppLauncher(headless=True, enable_cameras=enable_cameras).app
        for index, spec in enumerate(specs):
            code = run_one(spec | {"_new_stage": index > 0})
            exit_code = exit_code or code
            if index + 1 < len(specs):
                import isaaclab.sim as sim_utils

                # Release this run's physics and stage before the next one; a failure here
                # leaves the remaining runs without a report, and the launcher reruns them.
                sim_utils.SimulationContext.clear_instance()
    except Exception:
        traceback.print_exc()
        exit_code = 1
    finally:
        if "_APP" in globals():
            globals()["_APP"].close(exit_code=exit_code)
    return exit_code


def run_one(spec: dict[str, Any]) -> int:
    """Run one input and write its raw report; the run's exit code."""
    report: dict[str, Any] = {
        "status": "failed",
        "versions": versions(("isaacsim", "isaaclab", "isaaclab_physx", "warp-lang", "torch")),
    }
    try:
        run(spec, report)
    except Exception as exc:
        traceback.print_exc()
        report.update(status="failed", failure=f"{type(exc).__name__}: {exc}")
    exit_code = 0 if report["status"] in ("completed", "not_implemented") else 1
    try:
        Path(spec["raw_report"]).write_text(
            json.dumps(finite(report), indent=2, allow_nan=False) + "\n"
        )
    except Exception:
        # An unwritable report must still release Kit; the launcher records a missing report.
        traceback.print_exc()
        exit_code = 1
    print(f"RUN_DONE {spec['raw_report']} {report['status']}", flush=True)
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
