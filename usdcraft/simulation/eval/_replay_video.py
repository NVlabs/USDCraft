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

"""Render a saved eval trajectory with the PhysX worker's RTX camera, without simulating it.

    <engine python> _replay_video.py --input <run_dir>/input.json

Every eval video is rendered this way: run.py launches it after the PhysX simulation. The
asset's reference USD is
copied with every physics schema and joint removed, so Kit draws it as plain geometry; each
video frame poses the rigid bodies and deformable meshes from ``traj.npz``. liquid_carry_pour
also draws its resting copy, its tray and each liquid's particles as points from their own
samples (``liquid_time_s``), in place of the asset's authored particles. Returns the video report
entry on stdout as JSON.
"""

# mypy: disable-error-code="import-not-found,import-untyped"
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from usdcraft.simulation.eval.embedding import nearest_node_embedding, tetrahedral_embedding
from usdcraft.simulation.eval.trajectory import Trajectory

ASSET_ROOT = "/World/Asset"


def visual_copy(source: str, target: Path) -> None:
    """Flatten ``source`` into ``target`` with physics schemas, joints and physics scenes removed."""
    from pxr import Sdf, Usd

    stage = Usd.Stage.Open(source)
    layer = stage.Flatten()
    out = Usd.Stage.Open(layer)
    remove = []
    for prim in out.Traverse():
        name = prim.GetTypeName()
        if name.endswith("Joint") or name in ("PhysicsScene", "PhysicsAttachment"):
            remove.append(prim.GetPath())
            continue
        listop = prim.GetMetadata("apiSchemas")
        if not listop:
            continue
        keep = [
            s for s in listop.GetAddedOrExplicitItems() if "Physics" not in s and "Physx" not in s
        ]
        prim.SetMetadata("apiSchemas", Sdf.TokenListOp.CreateExplicit(keep))
    for path in remove:
        out.RemovePrim(path)
    out.GetRootLayer().Export(str(target))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    args = parser.parse_args()
    spec = json.loads(args.input.read_text())
    run_dir = args.input.parent
    traj = Trajectory.load(Path(spec["trajectory"]))
    from isaaclab.app import AppLauncher

    # Kit must start before anything imports pxr.
    app = AppLauncher(headless=True, enable_cameras=True).app
    visual = run_dir / "visual_replay.usdc"
    code = 1
    try:
        visual_copy(spec.get("reference_usd") or spec["usd"], visual)
        result = render(spec, traj, visual)
        print("REPLAY_VIDEO " + json.dumps(result), flush=True)
        code = 0
    except Exception:
        # app.close() ends the process with status 0 before a raised error is printed.
        import traceback

        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
    finally:
        visual.unlink(missing_ok=True)
        (run_dir / "visual_receiver.usdc").unlink(missing_ok=True)
        if code:
            os._exit(code)
        app.close()  # a failed render must not leave Kit running until the process timeout
    return 0


def embedding(points: np.ndarray, track: Any) -> tuple[np.ndarray, np.ndarray]:
    """Containing (or nearest) rest tetrahedron and barycentric weights of each point."""
    if track.tetrahedra is None:
        raise ValueError(f"{track.name}: render mesh differs from nodes and has no tetrahedra")
    return tetrahedral_embedding(points, track.points[0], track.tetrahedra)


def nearest_nodes(
    points: np.ndarray, track: Any, k: int = 4
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """A surface deformable's other mesh (no tetrahedra): each point's nearest rest nodes and
    inverse-distance weights, so it moves by their displacement."""
    near, weights = nearest_node_embedding(points, track.points[0], k)
    return near, weights, points


def fixtures(spec: dict[str, Any], sim_utils: Any) -> None:
    """The cloth_drape sphere, as the PhysX worker draws it."""

    probe = spec["probe"]
    params = probe["params"]
    grey = sim_utils.PreviewSurfaceCfg(diffuse_color=(0.35, 0.36, 0.38))
    if probe["id"] == "cloth_drape":
        ball = sim_utils.SphereCfg(radius=params["sphere_radius_m"], visual_material=grey)
        ball.func("/World/Sphere", ball, translation=tuple(params["sphere_center_m"]))


# Liquid particles are drawn as points this share of their spacing wide, so they read as a body
# of liquid rather than separate beads; without an authored colour they are water blue.
LIQUID_POINT_SHARE = 1.2
WATER_RGB = (0.25, 0.5, 0.85)
TRAY_RGB = (0.92, 0.92, 0.9)
REST_ROOT = "/World/AssetRest"


def liquid_color(prim: Any) -> tuple[float, float, float]:
    """A particle set's colour: the diffuse colour of the material bound to it (the SDK binds each
    liquid's look, wine dark red), else its display colour, else water blue."""
    from pxr import UsdGeom, UsdShade

    material, _ = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()
    if material:
        for shader in material.GetPrim().GetChildren():
            diffuse = UsdShade.Shader(shader).GetInput("diffuseColor")
            if diffuse and diffuse.Get() is not None:
                r, g, b = diffuse.Get()
                return (float(r), float(g), float(b))
    if prim.IsA(UsdGeom.Gprim):
        shown = UsdGeom.Gprim(prim).GetDisplayColorAttr().Get()
        if shown:
            r, g, b = shown[0]
            return (float(r), float(g), float(b))
    return WATER_RGB


def liquid_scene(spec: dict[str, Any], traj: Trajectory, visual: Path, stage: Any) -> Any:
    """A points prim per tracked liquid, in place of the asset's own particle prims, which stay
    where they were authored; liquid_carry_pour also draws copy A where the plan stood it and the
    tray. Returns a function that poses the particles (and A's containers) for a time, or None
    for a run without tracked liquid."""
    import isaaclab.sim as sim_utils
    from pxr import Gf, Sdf, UsdGeom, UsdShade, Vt

    action = spec.get("action") or {}
    if not traj.liquids:
        return None
    # Any other probe tracks the asset's own liquid (recorded as copy A) in the asset itself; a
    # pick showed the water left standing where it was authored while the jug was lifted.
    pour = action.get("kind") == "liquid"
    if pour:
        placed = action["copies"]["A"]
        rest = sim_utils.UsdFileCfg(usd_path=str(visual))
        rest.func(
            REST_ROOT,
            rest,
            translation=tuple(placed["translation_m"]),
            orientation=tuple(placed["orientation_xyzw"]),
        )
    for k, (center, extent) in enumerate(action["tray"]["boxes"] if pour else []):
        cube = UsdGeom.Cube.Define(stage, f"/World/LiquidTray{k}")
        cube.CreateSizeAttr(1.0)
        cube.CreateDisplayColorAttr([TRAY_RGB])
        cube.AddTranslateOp().Set(Gf.Vec3d(*map(float, center)))
        cube.AddScaleOp().Set(Gf.Vec3f(*map(float, extent)))
    prefix = spec["inventory"]["default_prim"]
    roots = {"A": REST_ROOT, "B": ASSET_ROOT} if pour else {}
    liquids = action["liquids"] if pour else spec["inventory"].get("liquids") or []
    spacing = {q["particles"]: float(q.get("spacing_m") or 0.006) for q in liquids}
    cache = UsdGeom.XformCache()
    drawn, containers = [], []
    for i, track in enumerate(traj.liquids):
        root = roots.get(track.copy, ASSET_ROOT)
        authored = stage.GetPrimAtPath(root + track.name.removeprefix(prefix))
        color = liquid_color(authored) if authored.IsValid() else WATER_RGB
        if authored.IsValid():
            UsdGeom.Imageable(authored).MakeInvisible()
        points = UsdGeom.Points.Define(stage, f"/World/Liquid{i}")
        points.CreateDisplayColorAttr([color])
        # Opaque, so the particles read as the liquid's colour whatever its authored opacity.
        look = UsdShade.Material.Define(stage, f"/World/LiquidLook{i}")
        shader = UsdShade.Shader.Define(stage, f"/World/LiquidLook{i}/Shader")
        shader.CreateIdAttr("UsdPreviewSurface")
        shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
        shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.3)
        look.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
        UsdShade.MaterialBindingAPI.Apply(points.GetPrim()).Bind(look)
        width = LIQUID_POINT_SHARE * spacing.get(track.name, 0.006)
        points.CreateWidthsAttr(Vt.FloatArray([width]))
        points.SetWidthsInterpolation(UsdGeom.Tokens.constant)
        drawn.append((points.GetPointsAttr(), track))
        if pour and track.copy == "A":
            prim = stage.GetPrimAtPath(REST_ROOT + track.container.removeprefix(prefix))
            if prim.IsValid():
                xformable = UsdGeom.Xformable(prim)
                parent = cache.GetLocalToWorldTransform(prim.GetParent())
                xformable.ClearXformOpOrder()
                op = xformable.AddTransformOp(UsdGeom.XformOp.PrecisionDouble)
                containers.append((op, parent, track))
    times = np.asarray(traj.liquid_time_s, dtype=float)

    def pose(t: float) -> None:
        k = int(np.searchsorted(times, t, side="right")) - 1
        k = min(max(k, 0), len(times) - 1)
        nxt = min(k + 1, len(times) - 1)
        share = 0.0 if nxt == k else float(np.clip((t - times[k]) / (times[nxt] - times[k]), 0, 1))
        for attr, track in drawn:
            now = (1 - share) * track.points[k] + share * track.points[nxt]
            # A particle that left the solver's range is not drawn at infinity.
            now = now[np.isfinite(now).all(axis=1)]
            attr.Set(Vt.Vec3fArray.FromNumpy(now.astype(np.float32)))
        for op, parent, track in containers:
            q = track.container_pose[k]
            matrix = Gf.Matrix4d().SetRotate(Gf.Quatd(q[6], *q[3:6]))
            matrix.SetTranslateOnly(Gf.Vec3d(*q[:3]))
            op.Set(matrix * parent.GetInverse())

    return pose


def receiver_track(spec: dict[str, Any], sim_utils: Any, run_dir: Path) -> Any:
    """insert_seat: the receiver as plain geometry, posed from ``receiver.npz`` when the backend saved
    its trajectory; returns (transform ops with parent transforms, poses per sample)."""
    from pxr import UsdGeom

    fit = spec.get("fit")
    if not fit:
        return None
    visual = run_dir / "visual_receiver.usdc"
    visual_copy(fit["receiver_usd"], visual)
    cfg = sim_utils.UsdFileCfg(usd_path=str(visual))
    cfg.func("/World/Receiver", cfg, translation=tuple(fit["receiver_translation_m"]))
    saved = run_dir / "receiver.npz"
    if not saved.is_file():
        return None
    data = np.load(saved)
    stage = sim_utils.get_current_stage()
    from pxr import Usd

    prefix = str(Usd.Stage.Open(fit["receiver_usd"]).GetDefaultPrim().GetPath())
    cache = UsdGeom.XformCache()
    ops = []
    for name in data["body_names"].tolist():
        prim = stage.GetPrimAtPath("/World/Receiver" + name.removeprefix(prefix))
        xformable = UsdGeom.Xformable(prim)
        parent = cache.GetLocalToWorldTransform(prim.GetParent())
        xformable.ClearXformOpOrder()
        ops.append((xformable.AddTransformOp(UsdGeom.XformOp.PrecisionDouble), parent))
    return ops, data["pose"]


def props(spec: dict[str, Any], stage: Any) -> Any:
    """A daily action's bar and plate as the PhysX worker draws them, without physics; returns
    the translate op of a dropped block (its centre is the trajectory's grip), or None."""
    from pxr import Gf, UsdGeom

    block = None
    for prop in (spec.get("action") or {}).get("props") or []:
        center = Gf.Vec3d(*map(float, prop["center_m"]))
        if prop["kind"] in ("bar", "plate"):
            path = "/World/Bar" if prop["kind"] == "bar" else "/World/PlaceOn"
            cylinder = UsdGeom.Cylinder.Define(stage, path)
            cylinder.CreateRadiusAttr(float(prop["radius_m"]))
            cylinder.CreateHeightAttr(float(prop.get("length_m") or prop["height_m"]))
            cylinder.CreateAxisAttr(prop.get("axis", "Y") if prop["kind"] == "bar" else "Z")
            grey = (0.35, 0.36, 0.38) if prop["kind"] == "bar" else (0.92, 0.92, 0.9)
            cylinder.CreateDisplayColorAttr([grey])
            cylinder.AddTranslateOp().Set(center)
        elif prop["kind"] == "block":
            cube = UsdGeom.Cube.Define(stage, "/World/Block")
            cube.CreateSizeAttr(float(prop["size_m"]))
            cube.CreateDisplayColorAttr([(0.8, 0.2, 0.15)])
            block = cube.AddTranslateOp(UsdGeom.XformOp.PrecisionDouble)
            block.Set(center)
    return block


# Press and squeeze plates are drawn see-through so the part under them stays visible in the
# video (the videos go to a VLM judge).
PLATE_OPACITY = 0.15


def _plate_look(stage: Any, color: tuple[float, float, float]) -> Any:
    from pxr import Gf, Sdf, UsdShade

    material = UsdShade.Material.Define(stage, "/World/PlateLook")
    shader = UsdShade.Shader.Define(stage, "/World/PlateLook/Shader")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
    shader.CreateInput("opacity", Sdf.ValueTypeNames.Float).Set(PLATE_OPACITY)
    # Smooth and without refraction: a rough or refracting plate blurs the part behind it.
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.0)
    shader.CreateInput("ior", Sdf.ValueTypeNames.Float).Set(1.0)
    material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    return material


def squeeze_plates(spec: dict[str, Any], stage: Any, run_dir: Path) -> Any:
    """squeeze's plates, authored where the PhysX worker authors them. The trajectory records the
    first plate's centre; a side pinch's second plate is placed by the same travel past its own
    planned approach (both drives share stiffness and force cap). Returns a function that poses
    them for a sample, or None."""
    from pxr import Gf, UsdGeom, UsdShade

    from usdcraft.simulation.eval._physx_press import (
        APPROACH_S,
        AXES,
        PLATE_THICKNESS_M,
        SCHEDULE,
        yaw_turn,
    )

    press = spec.get("press") or {}
    if spec["probe"]["id"] != "squeeze" or not press or str(press.get("axis", "z")) == "z":
        return None
    raw = run_dir / "raw.json"
    planned = (
        (json.loads(raw.read_text()).get("press") or {}).get("planned") if raw.is_file() else None
    )
    approach = (planned or {}).get("approach_m") or [0.0, 0.0]
    k = AXES[str(press["axis"])]
    yaw = float(press.get("frame_yaw_deg", 0.0))
    turn = yaw_turn(yaw)
    gap = float(press["gap_m"])
    size = list(press["size_m"])
    size[k] = PLATE_THICKNESS_M
    first, second = list(press["center_m"]), list(press["center_m"])
    first[k] = float(press["part_low_m"]) - gap - PLATE_THICKNESS_M / 2
    second[k] = float(press["part_high_m"]) + gap + PLATE_THICKNESS_M / 2
    ops = []
    for i in range(2):
        box = UsdGeom.Cube.Define(stage, f"/World/Plate{i}")
        box.CreateSizeAttr(1.0)
        box.CreateDisplayColorAttr([(0.85, 0.75, 0.35)])
        UsdShade.MaterialBindingAPI.Apply(box.GetPrim()).Bind(
            _plate_look(stage, (0.85, 0.75, 0.35))
        )
        ops.append(box.AddTranslateOp(UsdGeom.XformOp.PrecisionDouble))
        box.AddRotateZOp().Set(yaw)
        box.AddScaleOp().Set(Gf.Vec3f(*size))

    def pose(t: float, plate0: np.ndarray) -> None:
        # Placed in the pinch frame (turned with a perturbed asset), drawn in the world.
        ramp = float(np.clip((t - SCHEDULE[1][0]) / APPROACH_S, 0.0, 1.0))
        travel = float((plate0 @ turn)[k] - first[k])  # the first plate moves +axis inward
        other = np.array(second, dtype=float)
        other[k] = second[k] - (travel + (approach[1] - approach[0]) * ramp)
        ops[0].Set(Gf.Vec3d(*map(float, plate0)))
        ops[1].Set(Gf.Vec3d(*map(float, other @ turn.T)))

    return pose


def render(spec: dict[str, Any], traj: Trajectory, visual: Path) -> dict[str, Any]:
    run_dir = visual.parent
    import isaaclab.sim as sim_utils
    from pxr import Gf, Usd, UsdGeom, UsdShade, Vt

    from usdcraft.simulation._video import VIDEO_FPS, VideoRecorder

    sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=float(spec["dt_s"])))
    if spec.get("workcell"):
        # The shared workbench, with its own lights, as the PhysX worker renders it.
        workcell = sim_utils.UsdFileCfg(usd_path=spec["workcell"])
        workcell.func("/World/Workcell", workcell)
    else:
        sim_utils.GroundPlaneCfg().func("/World/Ground", sim_utils.GroundPlaneCfg())
    asset = sim_utils.UsdFileCfg(usd_path=str(visual))
    orientation = spec["placement"].get("orientation_xyzw")
    asset.func(
        ASSET_ROOT,
        asset,
        translation=tuple(spec["placement"]["translation_m"]),
        orientation=tuple(orientation) if orientation else None,
    )
    fixtures(spec, sim_utils)
    receiver = receiver_track(spec, sim_utils, run_dir)
    stage = sim_utils.get_current_stage()
    liquids = liquid_scene(spec, traj, visual, stage)
    camera = spec["camera"]
    recorder = VideoRecorder(
        Path(spec["video"]),
        tuple(camera["eye"]),
        tuple(camera["target"]),
        light=not spec.get("workcell"),
    )
    marker = second = None
    block = props(spec, stage)
    plates = squeeze_plates(spec, stage, run_dir)
    # A squeeze from above presses one plate; its track is the plate's centre.
    press = spec.get("press") or {}
    pressing = (
        spec["probe"]["id"] == "squeeze" and str(press.get("axis", "z")) == "z" and bool(press)
    )
    pouring = (spec.get("action") or {}).get("kind") == "liquid"
    if block is not None or plates is not None or (liquids is not None and pouring):
        # The grip track is the dropped block's centre, the first squeeze plate's, or the
        # liquid run's hidden hand.
        pass
    elif pressing and len(traj.grip_pos):
        # The press plate, drawn as the PhysX worker authors it, moved to its recorded centre.
        from usdcraft.simulation.eval._physx_press import PLATE_THICKNESS_M

        sx, sy = spec["press"]["size_xy_m"]
        box = UsdGeom.Cube.Define(stage, "/World/Plate")
        box.CreateSizeAttr(1.0)
        box.CreateDisplayColorAttr([(0.75, 0.55, 0.2)])
        UsdShade.MaterialBindingAPI.Apply(box.GetPrim()).Bind(_plate_look(stage, (0.75, 0.55, 0.2)))
        marker = box.AddTranslateOp(UsdGeom.XformOp.PrecisionDouble)
        box.AddScaleOp().Set(Gf.Vec3f(sx, sy, PLATE_THICKNESS_M))
    elif len(traj.grip_pos):
        from usdcraft.simulation.eval._physx_grip import MARKER_RADIUS_M, _red

        # One marker size for every grip: a deformable grip's attached region
        # (radius_m) drew a bigger ball than a rigid one, so methods with soft parts looked apart.
        sphere = UsdGeom.Sphere.Define(stage, "/World/GripMarker")
        sphere.CreateRadiusAttr(MARKER_RADIUS_M)
        UsdShade.MaterialBindingAPI.Apply(sphere.GetPrim()).Bind(_red(stage))
        marker = sphere.AddTranslateOp(UsdGeom.XformOp.PrecisionDouble)
        if len(traj.anchor_pos):
            # stretch's second hand at the other end.
            other = UsdGeom.Sphere.Define(stage, "/World/AnchorMarker")
            other.CreateRadiusAttr(MARKER_RADIUS_M)
            UsdShade.MaterialBindingAPI.Apply(other.GetPrim()).Bind(_red(stage))
            second = other.AddTranslateOp(UsdGeom.XformOp.PrecisionDouble)
    sim.reset()
    recorder.start(sim)
    prefix = spec["inventory"]["default_prim"]

    def world(path: str) -> str:
        return ASSET_ROOT + path.removeprefix(prefix)

    cache = UsdGeom.XformCache()
    bodies = []
    for name in traj.body_names:
        prim = stage.GetPrimAtPath(world(name))
        xformable = UsdGeom.Xformable(prim)
        parent = cache.GetLocalToWorldTransform(prim.GetParent())
        xformable.ClearXformOpOrder()
        bodies.append((xformable.AddTransformOp(UsdGeom.XformOp.PrecisionDouble), parent))
    # Every mesh under a deformable body moves with it: the simulated surface and any skinned
    # decoration (a converted part draws a textured surface over a guide-purpose cooking
    # source; moving only the first mesh left the visible surface on the table).
    meshes = []
    for track in traj.deformables:
        body = stage.GetPrimAtPath(world(track.name))
        for mesh in [p for p in Usd.PrimRange(body) if p.IsA(UsdGeom.Mesh)]:
            attr = UsdGeom.Mesh(mesh).GetPointsAttr()
            rest = np.asarray(attr.Get() or [], dtype=float)
            if not len(rest):
                continue
            to_world = np.array(cache.GetLocalToWorldTransform(mesh), dtype=float)
            to_local = np.linalg.inv(to_world)
            embed = None
            if len(rest) != track.points.shape[1]:
                # The mesh differs from the simulation nodes (a voxel or hexahedral volume, a
                # decoration, a cloth's display shell): embed it in the rest tetrahedra, or on a
                # surface without them follow its nearest nodes, and move it with them.
                world_rest = rest @ to_world[:3, :3] + to_world[3, :3]
                embed = (
                    embedding(world_rest, track)
                    if track.tetrahedra is not None
                    else nearest_nodes(world_rest, track)
                )
            meshes.append((attr, to_local, embed, track))

    frames = np.arange(0.0, traj.time_s[-1] + 1e-9, 1.0 / VIDEO_FPS)
    for t in frames:
        k = int(np.argmin(np.abs(traj.time_s - t)))
        for (op, parent), pos, quat in zip(
            bodies, traj.body_pos[k], traj.body_quat_xyzw[k], strict=True
        ):
            pose = Gf.Matrix4d().SetRotate(Gf.Quatd(quat[3], *quat[:3]))
            pose.SetTranslateOnly(Gf.Vec3d(*pos))
            op.Set(pose * parent.GetInverse())
        for attr, to_local, embed, track in meshes:
            nodes = track.points[k]
            if embed is not None and len(embed) == 3:
                # Rest point plus the weighted displacement of its nearest nodes.
                near, weights, rest_points = embed
                nodes = rest_points + np.einsum(
                    "ij,ijk->ik", weights, nodes[near] - track.points[0][near]
                )
            elif embed is not None:
                tet, weights = embed
                nodes = np.einsum("ij,ijk->ik", weights, nodes[tet])
            points = nodes @ to_local[:3, :3] + to_local[3, :3]
            attr.Set(Vt.Vec3fArray.FromNumpy(points.astype(np.float32)))
        if marker is not None:
            marker.Set(Gf.Vec3d(*map(float, traj.grip_pos[k])))
        if second is not None:
            second.Set(Gf.Vec3d(*map(float, traj.anchor_pos[k])))
        if block is not None and len(traj.grip_pos):
            block.Set(Gf.Vec3d(*map(float, traj.grip_pos[k])))
        if plates is not None and len(traj.grip_pos):
            plates(float(traj.time_s[k]), traj.grip_pos[k])
        if liquids is not None:
            liquids(float(t))
        if receiver is not None:
            for (op, parent), pose in zip(receiver[0], receiver[1][k], strict=True):
                matrix = Gf.Matrix4d().SetRotate(Gf.Quatd(pose[6], *pose[3:6]))
                matrix.SetTranslateOnly(Gf.Vec3d(*pose[:3]))
                op.Set(matrix * parent.GetInverse())
        sim.render()
        recorder.capture(1.0 / VIDEO_FPS)
    entry = recorder.close()
    entry["renderer"] = "Kit RTX replay of traj.npz (physics removed), PhysX worker camera"
    return entry


if __name__ == "__main__":
    sys.exit(main())
