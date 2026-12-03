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

"""PhysX (Isaac Lab) run of liquid_carry_pour, the liquid probe (liquid.py): the reference backend.

The scene is on the eval workbench: copy A of the asset
under ``/World/AssetRest``, copy B under ``/World/Asset`` welded to a hidden hand, the tray, and
the asset's own particle systems, loaded as authored. Three Isaac Sim 6.0.1 facts shape it:

- Particles reach USD only with ``/physics/suppressReadback`` False and ``use_fabric=False``
  (Isaac Lab suppresses readback on GPU), and the tensor API has no particle view, so the
  particles are read from the ``Points`` prims. With readback on, the articulation view's
  tensors live on the host (hence the CPU targets below).
- Kinematic rigid bodies, and a dynamic body welded to one, do not collide with the particles at
  all; static colliders, free dynamic bodies and articulation links do. The hand is therefore a
  driven articulation (prismatic x, y, z and a revolute about y, from a root fixed to the world)
  and B's container is welded to its last link, which makes B's bodies links of the hand's
  articulation (an asset joint, a kettle's lid, adds a DOF that keeps its start target).
- GPU PhysX solves the particles at the scene's largest solver iteration count; the hand keeps
  the default.
"""

# mypy: disable-error-code="import-not-found,import-untyped"
from __future__ import annotations

import time
from typing import Any

import numpy as np

from usdcraft.simulation.eval import liquid
from usdcraft.simulation.eval._physx_grip import ASSET_ROOT
from usdcraft.simulation.eval._worker_common import (
    WARMUP_STEPS,
    Recorder,
    Snapshot,
    gpu_memory_mib,
)
from usdcraft.simulation.eval.trajectory import LiquidTrack

REST_ROOT = "/World/AssetRest"
HAND = "/World/LiquidHand"
# The hand: a 0.2 kg root and 50 g links, stiff position drives (the container's
# path is the protocol, not something it should lag).
HAND_ROOT_MASS_KG = 0.2
HAND_LINK_MASS_KG = 0.05
HAND_DRIVE = {
    "linear": {"stiffness": 2e4, "damping": 600.0},
    "angular": {"stiffness": 300.0, "damping": 8.0},
}


def _usd_pose(prim: Any) -> np.ndarray:
    """A prim's world pose (x, y, z, qx, qy, qz, qw), scale removed, from USD (readback)."""
    from pxr import Usd, UsdGeom

    matrix = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
    matrix = matrix.RemoveScaleShear()
    q = matrix.ExtractRotationQuat()
    return np.array([*matrix.ExtractTranslation(), *q.GetImaginary(), q.GetReal()], dtype=float)


def _world_points(prim: Any) -> np.ndarray:
    from pxr import Usd, UsdGeom

    points = np.asarray(UsdGeom.Points(prim).GetPointsAttr().Get(), dtype=float)
    xf = np.asarray(
        UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default()), dtype=float
    )
    return points @ xf[:3, :3] + xf[3, :3]


def _add_hand(stage: Any, hand: np.ndarray, link_b: str) -> None:
    """The hidden hand at ``hand``: a root fixed to the world, then prismatic x, y, z and a
    revolute about y, each driven to a position target; B's container welded to the last link
    in its rest pose."""
    from pxr import Gf, Usd, UsdGeom, UsdPhysics

    at = Gf.Vec3d(*map(float, hand))
    previous = f"{HAND}0"
    root = UsdGeom.Xform.Define(stage, previous)
    root.AddTranslateOp().Set(at)
    UsdPhysics.RigidBodyAPI.Apply(root.GetPrim())
    UsdPhysics.MassAPI.Apply(root.GetPrim()).CreateMassAttr(HAND_ROOT_MASS_KG)
    UsdPhysics.ArticulationRootAPI.Apply(root.GetPrim())
    anchor = UsdPhysics.FixedJoint.Define(stage, f"{HAND}Anchor")
    anchor.CreateBody1Rel().SetTargets([previous])
    anchor.CreateLocalPos0Attr(Gf.Vec3f(at))
    for k, (kind, axis) in enumerate((("P", "X"), ("P", "Y"), ("P", "Z"), ("R", "Y")), start=1):
        path = f"{HAND}{k}"
        link = UsdGeom.Xform.Define(stage, path)
        link.AddTranslateOp().Set(at)
        UsdPhysics.RigidBodyAPI.Apply(link.GetPrim())
        UsdPhysics.MassAPI.Apply(link.GetPrim()).CreateMassAttr(HAND_LINK_MASS_KG)
        joint_type = UsdPhysics.PrismaticJoint if kind == "P" else UsdPhysics.RevoluteJoint
        joint = joint_type.Define(stage, f"{HAND}J{k}")
        joint.CreateAxisAttr(axis)
        joint.CreateBody0Rel().SetTargets([previous])
        joint.CreateBody1Rel().SetTargets([path])
        drive_kind = "linear" if kind == "P" else "angular"
        drive = UsdPhysics.DriveAPI.Apply(joint.GetPrim(), drive_kind)
        drive.CreateStiffnessAttr(HAND_DRIVE[drive_kind]["stiffness"])
        drive.CreateDampingAttr(HAND_DRIVE[drive_kind]["damping"])
        drive.CreateTargetPositionAttr(0.0)
        previous = path
    container = UsdGeom.Xformable(stage.GetPrimAtPath(link_b)).ComputeLocalToWorldTransform(
        Usd.TimeCode.Default()
    )
    grip = UsdPhysics.FixedJoint.Define(stage, f"{HAND}Grip")
    grip.CreateBody0Rel().SetTargets([previous])
    grip.CreateBody1Rel().SetTargets([link_b])
    grip.CreateLocalPos0Attr(Gf.Vec3f(container.ExtractTranslation() - at))
    rotation = container.GetOrthonormalized().ExtractRotationQuat()
    grip.CreateLocalRot0Attr(Gf.Quatf(rotation.GetReal(), *rotation.GetImaginary()))


def _add_tray(stage: Any, tray: dict[str, Any]) -> None:
    from pxr import Gf, UsdGeom, UsdPhysics

    for k, (center, extent) in enumerate(tray["boxes"]):
        cube = UsdGeom.Cube.Define(stage, f"/World/LiquidTray{k}")
        cube.CreateSizeAttr(1.0)
        xform = UsdGeom.Xformable(cube)
        xform.AddTranslateOp().Set(Gf.Vec3d(*center))
        xform.AddScaleOp().Set(Gf.Vec3f(*extent))
        UsdPhysics.CollisionAPI.Apply(cube.GetPrim())


def run_liquid(spec: dict[str, Any], report: dict[str, Any]) -> None:
    import carb
    import isaaclab.sim as sim_utils
    import warp as wp
    from isaaclab_physx.physics import PhysxCfg, PhysxManager

    from usdcraft.simulation.attachments import (
        apply_deformable_solver_iterations,
        setup_deformable_attachments,
    )

    probe, action = spec["probe"], spec["action"]
    params = liquid.motion_params(spec)
    prefix = spec["inventory"]["default_prim"]
    dt = float(spec["dt_s"])
    roots = {"A": REST_ROOT, "B": ASSET_ROOT}

    def world(copy: str, path: str) -> str:
        return roots[copy] + path.removeprefix(prefix)

    carb.settings.get_settings().set_bool("/physics/tensors/recursiveLeafPatternMatch", False)
    if spec.get("_new_stage"):
        sim_utils.create_new_stage()
    sim = sim_utils.SimulationContext(
        sim_utils.SimulationCfg(dt=dt, device="cuda:0", use_fabric=False, physics=PhysxCfg())
    )
    carb.settings.get_settings().set_bool("/physics/suppressReadback", False)
    stage = sim_utils.get_current_stage()
    workcell = sim_utils.UsdFileCfg(usd_path=spec["workcell"])
    workcell.func("/World/Workcell", workcell)
    for copy, root in roots.items():
        placed = action["copies"][copy]
        asset = sim_utils.UsdFileCfg(usd_path=spec["usd"])
        asset.func(
            root,
            asset,
            translation=tuple(placed["translation_m"]),
            orientation=tuple(placed["orientation_xyzw"]),  # Isaac Lab 3: (x, y, z, w)
        )
    _add_tray(stage, action["tray"])
    liquids = action["liquids"]
    _add_hand(stage, np.asarray(action["hand_m"]), world("B", liquids[0]["container"]))
    attachments: list[str] = []
    iterations: dict[str, int] = {}
    for root in roots.values():
        attachments += setup_deformable_attachments(stage, root)
        iterations |= apply_deformable_solver_iterations(stage, root)
    started = time.perf_counter()
    sim.reset()
    sim_view = PhysxManager.get_physics_sim_view()
    view = sim_view.create_articulation_view(f"{HAND}0")
    links = list(view.link_paths[0])
    dof_paths = list(view.dof_paths[0])
    hand_dofs = [
        next(i for i, p in enumerate(dof_paths) if p.endswith(f"{HAND}J{k}")) for k in range(1, 5)
    ]
    dof_rest = view.get_dof_positions().numpy().reshape(-1).astype(np.float32)
    only = wp.array([0], dtype=wp.int32, device="cpu")
    link_mass = view.get_masses().numpy().reshape(-1)[: view.max_links].astype(float)

    # B's rigid bodies: links of the hand's articulation once welded to it; a separate piece
    # (a cap on a FLOATING edge) is read through its own rigid body view.
    names = list(spec["inventory"]["rigid_bodies"])
    in_hand = {n: links.index(world("B", n)) for n in names if world("B", n) in links}
    free = {n: sim_view.create_rigid_body_view(world("B", n)) for n in names if n not in in_hand}
    mass = np.array(
        [
            link_mass[in_hand[n]]
            if n in in_hand
            else float(free[n].get_masses().numpy().reshape(-1)[0])
            for n in names
        ]
    )
    hand_link = links.index(f"{HAND}4")

    def read() -> Snapshot:
        n = view.max_links
        poses = view.get_link_transforms().numpy().reshape(-1, n, 7)[0].astype(float)
        vels = view.get_link_velocities().numpy().reshape(-1, n, 6)[0].astype(float)
        pose = np.zeros((len(names), 7))
        vel = np.zeros((len(names), 6))
        for i, name in enumerate(names):
            if name in in_hand:
                pose[i], vel[i] = poses[in_hand[name]], vels[in_hand[name]]
            else:
                pose[i] = free[name].get_transforms().numpy().reshape(-1, 7)[0]
                vel[i] = free[name].get_velocities().numpy().reshape(-1, 6)[0]
        return Snapshot(pose=pose, vel=vel, grip=poses[hand_link, :3].copy())

    particle_prims = {
        (copy, q["particles"]): stage.GetPrimAtPath(world(copy, q["particles"]))
        for copy in roots
        for q in liquids
    }
    container_prims = {
        (copy, q["container"]): stage.GetPrimAtPath(world(copy, q["container"]))
        for copy in roots
        for q in liquids
    }
    liquid_t: list[float] = []
    liquid_points: dict[tuple[str, str], list[np.ndarray]] = {k: [] for k in particle_prims}
    container_pose: dict[tuple[str, str], list[np.ndarray]] = {k: [] for k in container_prims}

    def sample_liquids(t: float) -> bool:
        """Record every particle set and its container; False once a particle is non-finite."""
        liquid_t.append(t)
        finite = True
        for key, prim in particle_prims.items():
            points = _world_points(prim)
            finite = finite and bool(np.isfinite(points).all())
            liquid_points[key].append(points)
        for key, prim in container_prims.items():
            container_pose[key].append(_usd_pose(prim))
        return finite

    report["load"] = {
        "reset_s": time.perf_counter() - started,
        "engine_check": bool(sim_view.check()) and bool(view.check()),
        "rigid_bodies": len(names),
        "bodies_in_hand_articulation": sorted(in_hand),
        "hand_dofs": dof_paths,
        "attachments_set_up": attachments,
        "deformable_solver_iterations": iterations,
        "colliders_in_source": spec["inventory"]["collider_count"],
    }
    report["engine"] = {
        "solver": "PhysX TGS (Isaac Lab PhysxCfg defaults), PBD particles as authored",
        "dt_s": dt,
        "substeps": spec["substeps"],
        "device": "cuda:0",
        "use_fabric": False,
        "carb": {
            "/physics/tensors/recursiveLeafPatternMatch": False,
            "/physics/suppressReadback": False,
        },
        "hand": {
            "joints": "fixed root, prismatic x, y, z, revolute y; container welded to the last",
            "root_mass_kg": HAND_ROOT_MASS_KG,
            "link_mass_kg": HAND_LINK_MASS_KG,
            "drives": HAND_DRIVE,
        },
    }
    report["backend_mapping"] = {
        "note": "Reference backend: the asset's PhysX layer as authored, two copies",
        "particles": "read from the Points prims (USD readback), no tensor particle view",
    }
    report["action"] = action

    steps = int(probe["steps"])
    recorder = Recorder(dt, spec["sample_hz"], steps)
    liquid_stride = max(1, round(1 / (float(probe["params"]["liquid_sample_hz"]) * dt)))
    recorder.start(read())
    failure = None
    if not sample_liquids(0.0):
        failure = {"step": 0, "time_s": 0.0, "reason": "non-finite particles"}
    report["load"]["particles"] = {f"{c}:{p}": len(v[0]) for (c, p), v in liquid_points.items()}
    step_ms: list[float] = []
    index = 0
    while failure is None and index < steps:
        index += 1
        goal = dof_rest.copy()
        goal[hand_dofs] = liquid.hand_motion(params, index * dt)
        view.set_dof_position_targets(wp.array(goal[None], dtype=wp.float32, device="cpu"), only)
        tick = time.perf_counter()
        sim.step(render=False)
        step_ms.append(1000 * (time.perf_counter() - tick))
        if not recorder.record(index, read()):
            break
        if (index % liquid_stride == 0 or index == steps) and not sample_liquids(index * dt):
            failure = {"step": index, "time_s": index * dt, "reason": "non-finite particles"}
    timed = step_ms[WARMUP_STEPS:] or step_ms
    report["load"]["step_ms_median"] = float(np.median(timed)) if timed else None
    report["load"]["gpu_memory_mib"] = gpu_memory_mib()
    tracks = [
        LiquidTrack(
            name=q["particles"],
            copy=copy,
            container=q["container"],
            points=np.stack(liquid_points[(copy, q["particles"])]),
            container_pose=np.stack(container_pose[(copy, q["container"])]),
            container_box=np.asarray(q["box_m"], dtype=float),
        )
        for copy in sorted(roots)
        for q in liquids
    ]
    recorder.save(spec, names, mass, [], liquids=(np.asarray(liquid_t), tracks))
    failure = recorder.failure or failure
    report.update(status="completed" if failure is None else "failed", failure=failure)
