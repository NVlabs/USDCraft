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

"""The eval workbench: a slotted aluminium table, as one USD layer.

The table is a 0.74 m high slotted-profile workbench with dome and directional lights, placed so
the table top sits at world z = 0: every probe's placement and ground measurements keep z = 0 as the
support. The slotted profiles are display only; one flat plate at the top surface collides, so
small parts cannot drop into the 4.5 mm slots and slot geometry stays out of the observations.
A floor under the table catches anything that falls off. Both backends load the same file.
"""

# mypy: disable-error-code="import-not-found,import-untyped"
from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np

from .protocol import GROUND_FRICTION, GROUND_RESTITUTION

# Table: 0.74 m top, profiles at 40 mm pitch, 2 m square so a long scarf or towel lies on it
# whole.
TABLE_HEIGHT_M = 0.74
TABLE_SIZE_M = 2.0
# An asset whose work area (its footprint as placed, the props a probe sets beside it) comes
# closer than TABLE_MARGIN_M to the 2 m table's edge gets a table that large plus the margin on
# every side: a 2.2 m tin-can telephone hung both cans past the 2 m table's edge, and its string
# went non-finite as they fell, in a lift that never meant to test hanging. Of 1503
# evaluated assets 121 were over 1.7 m across (mattresses, bounce houses, hammocks, ropes up to
# 9.3 m).
TABLE_MARGIN_M = 0.25
# The one colliding table plate: its top face at z = 0. It is invisible (guide purpose), so it is
# thick enough that a deformable node cannot cross its middle in one 1/120 s step: PhysX has no
# CCD for cloth, and a horse blanket dropped 0.6 m onto a 4 cm plate (4 m/s, 33 mm a step) fell
# through it whole, and a 1.8 m net collapsing onto it left 2000 nodes inside the plate; on a
# 20 cm plate both lay on the top (Isaac Sim 6.0.1).
TABLE_PLATE_THICKNESS_M = 0.2
# The floor under the table. Records reach 15 m (a tug-of-war rope); on an 8 m floor its ends
# fell past the floor edge, swung 5 m below the table top and hit the table leg at 13 m/s
# (non-finite); on a 40 m floor it lay still (Isaac Sim 6.0.1).
FLOOR_SIZE_M = 40.0
PROFILE_PITCH_M = 0.04
# Where assets stand on the table.
ASSET_XY_M = (0.0, 0.10)

# Profiles darker and rougher than bare aluminium (0.66, metallic 0.75, roughness 0.32), which
# washed out the assets on camera.
_PROFILE = ((0.34, 0.35, 0.37), 0.55, 0.55)
_SLOT_FLOOR = ((0.16, 0.17, 0.18), 0.4, 0.6)
_LEG = ((0.30, 0.31, 0.33), 0.55, 0.5)
_FLOOR = ((0.36, 0.36, 0.35), 0.0, 0.85)


def _z(z: float) -> float:
    return z - TABLE_HEIGHT_M


def table_size_for(points_xy: Any) -> float:
    """Side of the square table, centred at the origin, that holds ``points_xy`` (N, 2, world
    metres) TABLE_MARGIN_M inside its edge: TABLE_SIZE_M, or larger in 10 cm steps."""
    points = np.asarray(points_xy, dtype=float).reshape(-1, 2)
    if not len(points):
        return TABLE_SIZE_M
    need = 2 * (float(np.abs(points).max()) + TABLE_MARGIN_M)
    return TABLE_SIZE_M if need <= TABLE_SIZE_M else math.ceil(need * 10 - 1e-6) / 10


def _blocks(size: float) -> list[tuple[str, tuple, tuple, tuple, bool]]:
    """(name, size, center, look, collides) in the eval frame."""
    blocks = [("SlotFloor", (size, size, 0.043), (0.0, 0.0, _z(0.7115)), _SLOT_FLOOR, False)]
    for index in range(round(size / PROFILE_PITCH_M)):
        y = -size / 2 + PROFILE_PITCH_M / 2 + index * PROFILE_PITCH_M
        blocks.append(
            (f"Profile{index:02d}", (size, 0.0355, 0.007), (0.0, y, _z(0.7365)), _PROFILE, False)
        )
    leg = size / 2 - 0.05
    for i, (sx, sy) in enumerate(((1, 1), (1, -1), (-1, 1), (-1, -1))):
        blocks.append((f"Leg{i}", (0.06, 0.06, 0.69), (sx * leg, sy * leg, _z(0.345)), _LEG, True))
    return blocks


def _euler_xyz_deg_to_quat(rx: float, ry: float, rz: float) -> tuple[float, float, float, float]:
    """USD rotateXYZ (degrees) to (w, x, y z)."""
    hx, hy, hz = (math.radians(a) / 2.0 for a in (rx, ry, rz))
    cx, sx, cy, sy, cz, sz = (
        math.cos(hx),
        math.sin(hx),
        math.cos(hy),
        math.sin(hy),
        math.cos(hz),
        math.sin(hz),
    )
    w = cz * cy * cx + sz * sy * sx
    x = cz * cy * sx - sz * sy * cx
    y = cz * sy * cx + sz * cy * sx
    z = sz * cy * cx - cz * sy * sx
    return (w, x, y, z)


def write_workcell(path: Path, *, size_m: float = TABLE_SIZE_M) -> Path:
    """Write the workbench layer (default prim ``/Workcell``) with a ``size_m`` square table and
    return its path."""
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade

    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    root = UsdGeom.Xform.Define(stage, "/Workcell").GetPrim()
    stage.SetDefaultPrim(root)

    looks: dict[tuple, UsdShade.Material] = {}

    def look(spec: tuple) -> UsdShade.Material:
        if spec not in looks:
            (r, g, b), metallic, roughness = spec
            material = UsdShade.Material.Define(stage, f"/Workcell/Looks/Look{len(looks)}")
            shader = UsdShade.Shader.Define(stage, material.GetPath().AppendChild("Shader"))
            shader.CreateIdAttr("UsdPreviewSurface")
            shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(r, g, b))
            shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(metallic)
            shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(roughness)
            material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
            looks[spec] = material
        return looks[spec]

    contact = UsdShade.Material.Define(stage, "/Workcell/Looks/TableContact")
    physics = UsdPhysics.MaterialAPI.Apply(contact.GetPrim())
    physics.CreateStaticFrictionAttr(GROUND_FRICTION)
    physics.CreateDynamicFrictionAttr(GROUND_FRICTION)
    physics.CreateRestitutionAttr(GROUND_RESTITUTION)

    def box(name: str, size: tuple, center: tuple, spec: tuple | None, collides: bool) -> None:
        cube = UsdGeom.Cube.Define(stage, f"/Workcell/Table/{name}")
        cube.CreateSizeAttr(1.0)
        cube.AddTranslateOp().Set(Gf.Vec3d(*center))
        cube.AddScaleOp().Set(Gf.Vec3f(*size))
        if spec is None:
            cube.CreatePurposeAttr(UsdGeom.Tokens.guide)
        else:
            UsdShade.MaterialBindingAPI.Apply(cube.GetPrim()).Bind(look(spec))
        if collides:
            UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
            UsdShade.MaterialBindingAPI.Apply(cube.GetPrim()).Bind(
                contact, UsdShade.Tokens.weakerThanDescendants, "physics"
            )

    for name, size, center, spec, collides in _blocks(size_m):
        box(name, size, center, spec, collides)
    # The one colliding table surface: flat, its top face at z = 0.
    box(
        "TopPlate",
        (size_m, size_m, TABLE_PLATE_THICKNESS_M),
        (0.0, 0.0, -TABLE_PLATE_THICKNESS_M / 2),
        None,
        True,
    )
    floor_z = -TABLE_HEIGHT_M
    floor = UsdGeom.Cube.Define(stage, "/Workcell/Floor")
    floor.CreateSizeAttr(1.0)
    floor.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, floor_z - 0.01))
    floor.AddScaleOp().Set(Gf.Vec3f(FLOOR_SIZE_M, FLOOR_SIZE_M, 0.02))
    UsdShade.MaterialBindingAPI.Apply(floor.GetPrim()).Bind(look(_FLOOR))
    UsdPhysics.CollisionAPI.Apply(floor.GetPrim())
    UsdShade.MaterialBindingAPI.Apply(floor.GetPrim()).Bind(
        contact, UsdShade.Tokens.weakerThanDescendants, "physics"
    )

    _lights(stage)
    stage.GetRootLayer().Save()
    return path


def _lights(stage: Any) -> None:
    """The workbench lights: a warm dome and two directional lights."""
    from pxr import Gf, UsdLux

    dome = UsdLux.DomeLight.Define(stage, "/Workcell/Lights/Dome")
    dome.CreateIntensityAttr(650.0)
    dome.CreateColorAttr(Gf.Vec3f(0.98, 0.97, 0.94))
    for name, intensity, angle, color, euler in (
        ("Key", 450.0, 18.0, (1.0, 0.98, 0.94), (-40.0, 0.0, 30.0)),
        ("Fill", 200.0, 25.0, (1.0, 1.0, 1.0), (-20.0, 0.0, -120.0)),
    ):
        light = UsdLux.DistantLight.Define(stage, f"/Workcell/Lights/{name}")
        light.CreateIntensityAttr(intensity)
        light.CreateAngleAttr(angle)
        light.CreateColorAttr(Gf.Vec3f(*color))
        light.AddOrientOp().Set(Gf.Quatf(*_euler_xyz_deg_to_quat(*euler)))


# slope_drop's scene, SimReady Bench's slope_drop room (room.py add_slope, place_asset_on_slope): a ramp
# whose top face descends toward +y and ends 2 % of its half length below the floor at z = 0.
# The bench's ramp spans its room, at least 100 m wide.
SLOPE_MIN_WIDTH_M = 100.0
_RAMP = ((0.15, 0.6, 0.2), 0.0, 1.0)


def slope_ramp(rest: np.ndarray, params: dict[str, Any]) -> dict[str, float]:
    """The ramp for an asset whose rest points (its own world frame) are ``rest``. Its top face
    is z = center_z_m - y * tangent for |y| <= edge_y_m."""
    size = np.ptp(rest, axis=0) if len(rest) else np.zeros(3)
    extent = max(float(size.max()), 0.1)
    half = extent * float(params["slope_length_per_extent"]) / 2
    angle = math.radians(float(params["slope_angle_deg"]))
    sink = max(0.01, 0.02 * half)
    return {
        "angle_deg": float(params["slope_angle_deg"]),
        "tangent": math.tan(angle),
        "half_length_m": half,
        "edge_y_m": half * math.cos(angle),
        "center_z_m": half * math.sin(angle) - sink,
        "sink_m": sink,
        "thickness_m": max(0.02, 0.1 * extent),
        "width_m": max(SLOPE_MIN_WIDTH_M, math.ceil(10 * float(size[0]) / 100) * 100),
        "static_friction": float(params["slope_static_friction"]),
        "dynamic_friction": float(params["slope_dynamic_friction"]),
    }


def slope_placement(rest: np.ndarray, ramp: dict[str, float], params: dict[str, Any]) -> list:
    """Where slope_drop drops the asset: its footprint centred on x, start_inward of the way from the
    ramp's middle to its high edge (its whole footprint over the ramp), and its lowest point
    height_factor x max(height, 5 cm) - height / 2 (at least min_drop_m) above the highest ramp
    point under it."""
    low, high = rest.min(0), rest.max(0)
    half_y, height = (high[1] - low[1]) / 2, high[2] - low[2]
    edge = ramp["edge_y_m"]
    y = -edge * float(params["start_inward"])
    if half_y <= edge:
        y = min(max(y, -edge + half_y), edge - half_y)
    else:
        y = 0.0
    surface = ramp["center_z_m"] - (y - half_y) * ramp["tangent"]
    drop = float(params["height_factor"]) * max(height, 0.05) - height / 2
    drop = max(drop, float(params["min_drop_m"]))
    return [
        float(-(low[0] + high[0]) / 2),
        float(y - (low[1] + high[1]) / 2),
        float(surface + drop - low[2]),
    ]


def write_slope(path: Path, ramp: dict[str, float]) -> Path:
    """Write slope_drop's scene (default prim ``/Workcell``, as the workbench): the ramp and a floor at
    z = 0, both without restitution, and the workbench lights."""
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade

    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, "/Workcell").GetPrim())

    def block(
        name: str, size: tuple, center: tuple, quat_wxyz: tuple, spec: tuple, friction: tuple
    ):
        cube = UsdGeom.Cube.Define(stage, f"/Workcell/{name}")
        cube.CreateSizeAttr(1.0)
        cube.AddTranslateOp().Set(Gf.Vec3d(*center))
        cube.AddOrientOp().Set(Gf.Quatf(*quat_wxyz))
        cube.AddScaleOp().Set(Gf.Vec3f(*size))
        (r, g, b), metallic, roughness = spec
        look = UsdShade.Material.Define(stage, f"/Workcell/Looks/{name}")
        shader = UsdShade.Shader.Define(stage, look.GetPath().AppendChild("Shader"))
        shader.CreateIdAttr("UsdPreviewSurface")
        shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(r, g, b))
        shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(metallic)
        shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(roughness)
        look.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
        contact = UsdShade.Material.Define(stage, f"/Workcell/Looks/{name}Contact")
        physics = UsdPhysics.MaterialAPI.Apply(contact.GetPrim())
        physics.CreateStaticFrictionAttr(friction[0])
        physics.CreateDynamicFrictionAttr(friction[1])
        physics.CreateRestitutionAttr(0.0)
        UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
        binding = UsdShade.MaterialBindingAPI.Apply(cube.GetPrim())
        binding.Bind(look)
        binding.Bind(contact, UsdShade.Tokens.weakerThanDescendants, "physics")

    angle = math.radians(ramp["angle_deg"])
    # The top face's centre and normal; the box hangs half its thickness below the face.
    normal = np.array([0.0, math.sin(angle), math.cos(angle)])
    center = np.array([0.0, 0.0, ramp["center_z_m"]]) - normal * ramp["thickness_m"] / 2
    size = (ramp["width_m"], 2 * ramp["half_length_m"], ramp["thickness_m"])
    # Turning local +z onto the normal is a rotation of -angle about x.
    turn = (math.cos(angle / 2), -math.sin(angle / 2), 0.0, 0.0)
    friction = (ramp["static_friction"], ramp["dynamic_friction"])
    block("Ramp", size, tuple(center), turn, _RAMP, friction)
    floor = max(FLOOR_SIZE_M, 4 * ramp["half_length_m"], ramp["width_m"])
    block(
        "Floor",
        (floor, floor, 0.2),
        (0.0, 0.0, -0.1),
        (1.0, 0.0, 0.0, 0.0),
        _FLOOR,
        (GROUND_FRICTION, GROUND_FRICTION),
    )
    _lights(stage)
    stage.GetRootLayer().Save()
    return path
