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

"""A liquid held in a rigid container, simulated by PhysX as position-based fluid particles.

``ArticulatedObject.add_liquid`` declares the liquid; export samples the container's enclosed
cavity at the settled particle density up to the fill level and authors, in the PhysX layer only,
one particle system per liquid preset with its PBD material and isosurface, and one particle set
per liquid. The particle size, packing and solver settings below are the values that held water
in Author-built cups and mugs and poured it out in Isaac Sim 6.0.1. Newton and URDF receive no liquid.
"""

# mypy: disable-error-code="import-untyped"
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade, Vt

from ._usd_common import _apply_api_schema_token
from .errors import ValidationError

# Particle contact offset [m]. Particles squeeze between a convex-decomposed container's hulls,
# the more the deeper the liquid: 3 mm let a quarter of a held cup's water through in 2 s, and
# 4 mm, which held a cup, drained a third of a 16 cm column in a bottle or kettle through the
# floor (5 mm: a tenth of the kettle's); 6 mm held both.
PARTICLE_CONTACT_OFFSET = 0.006
# PhysX's fluid rest offset rule (0.6 of the contact offset). A larger ratio or more solver
# iterations made a cup of water erupt.
FLUID_REST_OFFSET = 0.99 * 0.6 * PARTICLE_CONTACT_OFFSET
SOLVER_ITERATIONS = 16
# GPU PhysX solves the whole scene at its largest solver iteration count, the liquid's particle
# system included. A fine-grid volume (128 iterations) or a self-supporting shell (128) in the same
# asset made the water erupt and throw its vessel: a foam koozie, a silicone boot and a silicone
# band on liquid-filled cups reached 20-35 m/s and passed without the liquid. With a
# liquid, the SDK's default iterations of every deformable stop here.
LIQUID_SCENE_MAX_DEFORMABLE_ITERATIONS = 32
MAX_VELOCITY_M_S = 3.0
# Volume a PBD fluid settles to relative to its rest grid (2 x fluid rest offset): sampling at
# this density starts the liquid at rest at its fill level. Denser sampling erupted.
SETTLED_PACKING = 0.62
# Bounds before allocation: the sampling grid over the container and the particles kept.
MAX_GRID_POINTS = 500_000
MAX_PARTICLES = 100_000

LIQUIDS_SCOPE = "Liquids"
# Particle sets sit in their own scope so no liquid name meets a system or material prim.
PARTICLES_SCOPE = "Particles"
LIQUID_MARKER = "usdcraft:liquid"
DOWN_AND_SIDEWAYS = np.array(
    [(0.0, 0.0, -1.0), (1.0, 0.0, 0.0), (-1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, -1.0, 0.0)]
)


@dataclass(frozen=True)
class LiquidPreset:
    """PBD fluid material of one liquid (SI units) and its display colour."""

    density_kg_m3: float
    friction: float
    cohesion: float
    viscosity: float
    surface_tension: float
    color: tuple[float, float, float]
    opacity: float


# PhysX's water material (omni.physx particleUtils.AddPBDMaterialWater) in meters. Every
# drink below moves as water: only its density and display colour differ.
_WATER = dict(friction=0.1, cohesion=0.01, viscosity=1.7e-6, surface_tension=0.0074, opacity=1.0)
PRESETS: dict[str, LiquidPreset] = {
    "water": LiquidPreset(density_kg_m3=1000.0, color=(0.30, 0.55, 0.90), **_WATER),
    "coffee": LiquidPreset(density_kg_m3=1000.0, color=(0.20, 0.11, 0.05), **_WATER),
    "tea": LiquidPreset(density_kg_m3=1000.0, color=(0.55, 0.30, 0.08), **_WATER),
    "milk": LiquidPreset(density_kg_m3=1030.0, color=(0.95, 0.94, 0.90), **_WATER),
    "juice": LiquidPreset(density_kg_m3=1045.0, color=(0.98, 0.60, 0.10), **_WATER),
    "wine": LiquidPreset(density_kg_m3=990.0, color=(0.42, 0.03, 0.10), **_WATER),
    "soup": LiquidPreset(density_kg_m3=1030.0, color=(0.80, 0.50, 0.20), **_WATER),
}


@dataclass(frozen=True)
class Liquid:
    """``fill`` of the cavity depth of RIGID Part ``container`` holds ``liquid``."""

    name: str
    container: str
    fill: float | None
    liquid: str = "water"
    # Liquid volume [m3]; set instead of ``fill`` it fills the cavity from the bottom.
    volume: float | None = None


def build_liquid(
    name: str,
    container: str,
    fill: float | None,
    liquid: str,
    volume: float | None = None,
) -> Liquid:
    name = str(name).strip()
    if not name:
        raise ValidationError("add_liquid requires a non-empty name")
    if liquid not in PRESETS:
        raise ValidationError(
            f"liquid {name!r}: unknown liquid {liquid!r}; choose one of {sorted(PRESETS)}"
        )
    if (fill is None) == (volume is None):
        raise ValidationError(
            f"liquid {name!r}: give exactly one of fill (share of the cavity depth) or volume [m3]"
        )
    if fill is not None:
        fill = float(fill)
        if not math.isfinite(fill) or not 0.0 < fill <= 0.95:
            raise ValidationError(
                f"liquid {name!r}: fill {fill} must be in (0, 0.95], the share of the "
                "container's cavity depth the liquid fills"
            )
    if volume is not None:
        volume = float(volume)
        if not math.isfinite(volume) or not 0.0 < volume <= 0.02:
            raise ValidationError(
                f"liquid {name!r}: volume {volume} m3 must be in (0, 0.02]: cubic metres "
                "(250 ml is 0.00025) of a hand-held container"
            )
    return Liquid(name=name, container=str(container), fill=fill, liquid=liquid, volume=volume)


def grid_spacing() -> float:
    """Distance between sampled particles [m]: the rest grid packed to the settled density."""

    return 2.0 * FLUID_REST_OFFSET * SETTLED_PACKING ** (1.0 / 3.0)


# Points per mesh query (rays, inside tests, nearest wall). trimesh's pure-numpy queries hold every
# candidate triangle of every point at once: a 5-6 L stock pot queried whole needed 30 GB and more
# (76 million nearest-wall candidates, the host was OOM-killed twice), and 2048-point
# chunks still peaked at 16 GB over its few large wall triangles. Chunks bound the peak.
QUERY_CHUNK = 256


def _chunked(query: Any, points: np.ndarray) -> np.ndarray:
    """``query(points)`` (one boolean per point) evaluated QUERY_CHUNK points at a time."""

    out = np.zeros(len(points), dtype=bool)
    for start in range(0, len(points), QUERY_CHUNK):
        chunk = points[start : start + QUERY_CHUNK]
        out[start : start + len(chunk)] = query(chunk)
    return out


def _clear_of_walls(mesh: Any, points: np.ndarray) -> np.ndarray:
    """The points more than 1.05 fluid rest offsets from every wall, in their given order."""

    import trimesh

    def clear(chunk: np.ndarray) -> np.ndarray:
        _, distance, _ = trimesh.proximity.closest_point(mesh, chunk)
        return np.asarray(distance > FLUID_REST_OFFSET * 1.05)

    return points[_chunked(clear, points)]


def _in_cavity(mesh: Any, points: np.ndarray) -> np.ndarray:
    """Which ``points`` lie in the cavity of container collision ``mesh``: the container lies
    below them and on all four sides of them, and they are outside every closed wall piece."""

    inside = np.ones(len(points), dtype=bool)
    for direction in DOWN_AND_SIDEWAYS:
        candidates = np.flatnonzero(inside)
        hit = _chunked(
            lambda chunk, d=direction: mesh.ray.intersects_any(chunk, np.tile(d, (len(chunk), 1))),
            points[candidates],
        )
        inside[candidates[~hit]] = False
    for piece in mesh.split(only_watertight=False):
        candidates = np.flatnonzero(inside)
        if piece.is_watertight and len(candidates):
            inside[candidates[_chunked(piece.contains, points[candidates])]] = False
    return inside


def container_mesh(vertices: np.ndarray, faces: np.ndarray) -> Any:
    """The container's collision triangles (asset frame, +Z up) as one trimesh."""

    import trimesh

    return trimesh.Trimesh(np.asarray(vertices, float), np.asarray(faces, np.int64), process=False)


def outside_cavity(vertices: np.ndarray, faces: np.ndarray, points: np.ndarray) -> bool:
    """Whether no point of ``points`` lies in the cavity of the container whose collision
    triangles are ``vertices``/``faces``, a fluid rest offset clear of its walls (as a particle
    would): a deformable bonded to the container there, such as a boot or sleeve on its outside,
    is out of the liquid's reach behind the wall. A boot's sole bonded flush to the floor's
    underside has vertices on the wall itself, which the cavity test cannot place."""

    mesh = container_mesh(vertices, faces)
    if len(mesh.faces) == 0:
        return True
    points = np.asarray(points, float)
    return not len(_clear_of_walls(mesh, points[_in_cavity(mesh, points)]))


def sample_cavity(
    vertices: np.ndarray, faces: np.ndarray, liquid: Liquid
) -> tuple[np.ndarray, dict[str, Any]]:
    """Particle positions filling ``liquid.fill`` of the container's enclosed cavity.

    ``vertices``/``faces`` are the container's collision triangles in the asset frame (+Z up). A
    point is in the cavity when the container lies below it and on all four sides of it, it is
    outside every closed wall piece, and it keeps a fluid rest offset from every wall; the space
    between a mug and its handle is open at the sides and stays empty.
    """

    mesh = container_mesh(vertices, faces)
    label = f"liquid {liquid.name!r} in {liquid.container!r}"
    if len(mesh.faces) == 0:
        raise ValidationError(f"{label}: the container has no mesh collision geometry")
    spacing = grid_spacing()
    low, high = mesh.bounds
    counts = np.maximum(np.ceil((high - low) / spacing).astype(int), 1)
    if int(np.prod(counts)) > MAX_GRID_POINTS:
        raise ValidationError(
            f"{label}: the container spans {np.prod(counts)} sampling cells of "
            f"{spacing * 1000:.1f} mm, more than {MAX_GRID_POINTS}; a liquid fills a hand-held "
            "container"
        )
    grid = low + (np.indices(counts).reshape(3, -1).T + 0.5) * spacing
    # Cavity cells measure the cavity's volume; particles take the cells a fluid rest offset clear
    # of the walls.
    cells = grid[_in_cavity(mesh, grid)]
    points = _clear_of_walls(mesh, cells)
    if not len(points):
        raise ValidationError(
            f"{label}: the container's collision encloses no cavity a {spacing * 1000:.1f} mm "
            "particle grid can fill; the liquid needs an open-top or closed container whose "
            "collision mesh keeps its hollow (convex decomposition, not a convex hull)"
        )
    cell_volume = spacing**3
    heights = np.sort(cells[:, 2])
    bottom = float(heights[0]) - spacing / 2
    top = float(heights[-1]) + spacing / 2
    if liquid.volume is not None:
        # The level at which the cavity holds the volume: the liquid is as high as in the real
        # vessel, though the particles keep a rest offset from its walls.
        wanted = max(int(round(liquid.volume / cell_volume)), 1)
        capacity = int(np.count_nonzero(heights < bottom + 0.95 * (top - bottom)))
        if wanted > capacity:
            raise ValidationError(
                f"{label}: volume {liquid.volume * 1e6:.0f} ml exceeds the "
                f"{capacity * cell_volume * 1e6:.0f} ml the cavity holds to 0.95 of its depth"
            )
        surface = float(heights[wanted - 1]) + spacing / 2
        volume = float(liquid.volume)
    else:
        assert liquid.fill is not None
        surface = bottom + liquid.fill * (top - bottom)
        volume = float(np.count_nonzero(heights < surface)) * cell_volume
    points = points[points[:, 2] < surface]
    if len(points) > MAX_PARTICLES:
        raise ValidationError(
            f"{label}: {len(points)} particles exceed {MAX_PARTICLES}; lower the fill or the "
            "container size"
        )
    if not len(points):
        raise ValidationError(f"{label}: the liquid's level holds no particle; raise it")
    preset = PRESETS[liquid.liquid]
    info = {
        "name": liquid.name,
        "liquid": liquid.liquid,
        "container": liquid.container,
        "fill": round((surface - bottom) / (top - bottom), 4),
        "particle_count": int(len(points)),
        "particle_spacing_m": round(spacing, 6),
        "volume_m3": round(volume, 9),
        "mass_kg": round(volume * preset.density_kg_m3, 6),
        "cavity_bottom_m": round(bottom, 6),
        "cavity_top_m": round(top, 6),
        "surface_height_m": round(surface, 6),
    }
    return points, info


def _float(prim: Usd.Prim, name: str, value: float) -> None:
    prim.CreateAttribute(name, Sdf.ValueTypeNames.Float, custom=False).Set(float(value))


def system_path(root_path: Sdf.Path, liquid: str) -> Sdf.Path:
    return root_path.AppendChild(LIQUIDS_SCOPE).AppendChild(f"{liquid}_system")


def particles_name(name: str) -> str:
    """The prim name of liquid ``name``'s particle set; two liquids must not share it."""

    from pxr import Tf

    return str(Tf.MakeValidIdentifier(name))


def particles_path(root_path: Sdf.Path, name: str) -> Sdf.Path:
    return (
        root_path.AppendChild(LIQUIDS_SCOPE)
        .AppendChild(PARTICLES_SCOPE)
        .AppendChild(particles_name(name))
    )


def author_liquids_physx(
    stage: Usd.Stage,
    root_path: Sdf.Path,
    sampled: list[tuple[Liquid, np.ndarray, float]],
    dry: dict[str, list[Sdf.Path]] | None = None,
) -> None:
    """Author the particle systems, materials and particle sets of ``sampled`` liquids, each with
    its particle positions and its mass [kg]. Each particle system filters contact with the
    volume deformables ``dry`` lists for its liquid's containers (liquid names map to prim
    paths)."""

    scope = root_path.AppendChild(LIQUIDS_SCOPE)
    UsdGeom.Scope.Define(stage, scope)
    UsdGeom.Scope.Define(stage, scope.AppendChild(PARTICLES_SCOPE))
    for kind in sorted({liquid.liquid for liquid, _, _ in sampled}):
        preset = PRESETS[kind]
        system = stage.DefinePrim(system_path(root_path, kind), "PhysxParticleSystem")
        _float(system, "particleContactOffset", PARTICLE_CONTACT_OFFSET)
        _float(system, "contactOffset", PARTICLE_CONTACT_OFFSET + 0.001)
        for name in ("restOffset", "fluidRestOffset", "solidRestOffset"):
            _float(system, name, FLUID_REST_OFFSET)
        system.CreateAttribute(
            "solverPositionIterationCount", Sdf.ValueTypeNames.Int, custom=False
        ).Set(SOLVER_ITERATIONS)
        _float(system, "maxVelocity", MAX_VELOCITY_M_S)
        # PhysX renders the fluid as a smoothed surface instead of separate spheres. It writes that
        # surface in world coordinates as a child Mesh of the system, so the system resets the
        # transform it inherits; otherwise the surface is drawn offset by the asset's placement.
        system.CreateAttribute("xformOpOrder", Sdf.ValueTypeNames.TokenArray, custom=False).Set(
            ["!resetXformStack!"]
        )
        _apply_api_schema_token(system, "PhysxParticleIsosurfaceAPI")
        system.CreateAttribute(
            "physxParticleIsosurface:isosurfaceEnabled", Sdf.ValueTypeNames.Bool, custom=False
        ).Set(True)
        physics = UsdShade.Material.Define(stage, scope.AppendChild(f"{kind}_physics"))
        _apply_api_schema_token(physics.GetPrim(), "PhysxPBDMaterialAPI")
        for name, value in (
            ("friction", preset.friction),
            ("cohesion", preset.cohesion),
            ("viscosity", preset.viscosity),
            ("surfaceTension", preset.surface_tension),
            ("damping", 0.0),
            ("density", preset.density_kg_m3),
        ):
            _float(physics.GetPrim(), f"physxPBDMaterial:{name}", value)
        look = UsdShade.Material.Define(stage, scope.AppendChild(f"{kind}_look"))
        shader = UsdShade.Shader.Define(stage, look.GetPath().AppendChild("Surface"))
        shader.CreateIdAttr("UsdPreviewSurface")
        shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*preset.color))
        shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.05)
        shader.CreateInput("opacity", Sdf.ValueTypeNames.Float).Set(preset.opacity)
        shader.CreateInput("ior", Sdf.ValueTypeNames.Float).Set(1.33)
        look.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
        binding = UsdShade.MaterialBindingAPI.Apply(system)
        binding.Bind(physics, materialPurpose="physics")
        binding.Bind(look)
        # A deformable bonded to the outside of a container sits within the particles' contact
        # offset of the water behind a thin wall, though no particle can reach it. PhysX's
        # particle-deformable contact does not conserve momentum: through the 3 mm steel floor of
        # a tumbler half full of water, its bonded silicone boot (10 mm contact offset) walked the
        # tumbler across the table at 10 mm/s with a 32-cell grid and tipped it over with a
        # 40-cell one, and a glass's bonded silicone band threw it at 1.8 m/s. Filtered, the
        # tumbler crept at 3-4 mm/s and the glass peaked at 0.05 m/s; with a rigid boot the
        # tumbler stood still (Isaac Sim 6.0.1).
        targets = sorted(
            {
                path
                for liquid, _, _ in sampled
                if liquid.liquid == kind
                for path in (dry or {}).get(liquid.name, ())
            },
            key=str,
        )
        if targets:
            UsdPhysics.FilteredPairsAPI.Apply(system).CreateFilteredPairsRel().SetTargets(targets)
    spacing = grid_spacing()
    for liquid, points, mass in sampled:
        particles = UsdGeom.Points.Define(stage, particles_path(root_path, liquid.name))
        particles.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(points.astype(np.float32)))
        particles.CreateVelocitiesAttr(Vt.Vec3fArray.FromNumpy(np.zeros_like(points, np.float32)))
        particles.CreateWidthsAttr(Vt.FloatArray([spacing] * len(points)))
        prim = particles.GetPrim()
        prim.SetCustomDataByKey(LIQUID_MARKER, liquid.name)
        _apply_api_schema_token(prim, "PhysxParticleSetAPI")
        prim.CreateRelationship("physxParticle:particleSystem", custom=False).SetTargets(
            [system_path(root_path, liquid.liquid)]
        )
        for name, value in (("fluid", True), ("selfCollision", True), ("particleEnabled", True)):
            prim.CreateAttribute(
                f"physxParticle:{name}", Sdf.ValueTypeNames.Bool, custom=False
            ).Set(value)
        prim.CreateAttribute(
            "physxParticle:particleGroup", Sdf.ValueTypeNames.Int, custom=False
        ).Set(0)
        UsdPhysics.MassAPI.Apply(prim).CreateMassAttr(float(mass))
        UsdShade.MaterialBindingAPI.Apply(prim).Bind(
            UsdShade.Material(stage.GetPrimAtPath(scope.AppendChild(f"{liquid.liquid}_look")))
        )


# Newton has no position-based fluid; its implicit MPM solver (SolverImplicitMPM) moves water as
# an inviscid, cohesionless material, as in Newton's water dam-break example: no internal
# friction, a tensile yield ratio of 1 and the liquid's dynamic viscosity (PhysX's PBD viscosity
# is per unit density). Newton imports MPM particles only under a PhysicsScene with
# NewtonMPMSceneAPI, which belongs to the consuming scene, so a consumer adds them itself.
NEWTON_LIQUID_MATERIAL = {
    "newton:mpm:internalFriction": 0.0,
    "newton:mpm:tensileYieldRatio": 1.0,
}


def newton_material_path(root_path: Sdf.Path, kind: str) -> Sdf.Path:
    return root_path.AppendChild(LIQUIDS_SCOPE).AppendChild(f"{kind}_newton")


def author_liquids_newton(
    stage: Usd.Stage, root_path: Sdf.Path, sampled: list[tuple[Liquid, np.ndarray, float]]
) -> None:
    """The Newton entry's liquids: the same particle sets as Newton MPM points (``Points`` with
    ``NewtonPointsDeformableSimAPI``) bound to an MPM water material, at the PhysX paths."""

    scope = root_path.AppendChild(LIQUIDS_SCOPE)
    UsdGeom.Scope.Define(stage, scope)
    UsdGeom.Scope.Define(stage, scope.AppendChild(PARTICLES_SCOPE))
    for kind in sorted({liquid.liquid for liquid, _, _ in sampled}):
        preset = PRESETS[kind]
        material = UsdShade.Material.Define(stage, newton_material_path(root_path, kind))
        _apply_api_schema_token(material.GetPrim(), "NewtonMPMMaterialAPI")
        _apply_api_schema_token(material.GetPrim(), "PhysicsMaterialAPI")
        _float(material.GetPrim(), "physics:density", preset.density_kg_m3)
        for name, value in {
            **NEWTON_LIQUID_MATERIAL,
            "newton:mpm:viscosity": preset.viscosity * preset.density_kg_m3,
        }.items():
            _float(material.GetPrim(), name, value)
    spacing = grid_spacing()
    for liquid, points, mass in sampled:
        particles = UsdGeom.Points.Define(stage, particles_path(root_path, liquid.name))
        particles.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(points.astype(np.float32)))
        particles.CreateVelocitiesAttr(Vt.Vec3fArray.FromNumpy(np.zeros_like(points, np.float32)))
        particles.CreateWidthsAttr(Vt.FloatArray([spacing] * len(points)))
        prim = particles.GetPrim()
        prim.SetCustomDataByKey(LIQUID_MARKER, liquid.name)
        _apply_api_schema_token(prim, "PhysicsDeformableBodyAPI")
        _apply_api_schema_token(prim, "NewtonPointsDeformableSimAPI")
        UsdPhysics.MassAPI.Apply(prim).CreateMassAttr(float(mass))
        UsdShade.MaterialBindingAPI.Apply(prim).Bind(
            UsdShade.Material(stage.GetPrimAtPath(newton_material_path(root_path, liquid.liquid))),
            materialPurpose="physics",
        )
