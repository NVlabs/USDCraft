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

"""Dynamic volume deformables: a squeezable solid simulated as a PhysX FEM body.

The Author gives one closed Mesh visual and ``VolumeDeformableProperties``. The exported USD
names that mesh as the cooking source of a PhysX auto volume deformable: at load PhysX builds a
regular hexahedral simulation grid covering the body and a collision mesh conforming to its
surface, and embeds the visual so the rendered surface follows the simulation (the hierarchy of
``omni.physx.scripts.deformableUtils.create_auto_volume_deformable_hierarchy``).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Any, Literal

import numpy as np

from .errors import ValidationError

# Hexahedral cells along the longest side. In Isaac Lab PhysX a 7 cm ball and a 26 cm stuffed bear
# settle cleanly at 10; finer grids keep a curved contact patch chattering for seconds.
DEFAULT_RESOLUTION = 10
# PhysX solver position iterations by grid resolution. A finer grid needs more iterations to reach
# its modulus: a hollow 15 cm rubber plunger cup at resolution 48 (73k tetrahedra) sagged to a third
# of its height under its own weight at 16 iterations for any Young's modulus from 1 MPa to 5 GPa,
# and kept 94 % of it at 128 (Isaac Lab PhysX, 120 Hz). A 13 cm stuffed bear at
# resolution 20 settles at 16.
DEFAULT_SOLVER_ITERATIONS = 16
FINE_GRID_RESOLUTION = 20
FINE_GRID_SOLVER_ITERATIONS = 128
# A volume pinned to a rigid Part other than a rod segment, whatever its grid. At 16 iterations a
# skewered dumpling of soft dough (1.6 mm cells) and a bunch of grapes on their stalk sagged out
# of shape at rest, and both kept it at 64. Among 25 assets whose volumes are pinned to rigid
# fittings, 17 of them on grids above 20 cells, 64 left 21 others' outcomes at rest and in a lift
# as they were at 16 or 128, with the pinned-mass floor of
# ``_usd_attachment.PINNED_GRID_MASS_RATIO`` (Isaac Sim 6.0.1). A rod's felt balls
# are excluded (``_pins_volume_cells``), and beside dynamic surfaces a pin only lowers the count
# (``_iterations.plan_iterations``): GPU PhysX runs them at it too.
PINNED_SOLVER_ITERATIONS = 64
# The hexahedral grid keeps every cell the surface touches, so it encloses more than the body.
# Solid figures, balls and stuffed toys measure 1.5 to 1.9 times their volume; a hollow plunger cup
# at 15 mm cells measured 3.8, its cavity half filled and simulating as a solid block.
MAX_GRID_VOLUME_RATIO = 2.5
# A dynamic volume this small is a few cells across at the MIN_CELL_SIZE floor, and PhysX's
# coarse tetrahedra invert at rest: an enoki bundle's sixteen 8 x 4 mm caps at 1.6 mm cells kept
# 1.2 % of their tetrahedra inverted and failed the rest check.
MIN_VOLUME_LONGEST_M = 0.015
# The finest simulation cell the SDK gives PhysX [m]. PhysX splits each hexahedral cell of side h
# into six tetrahedra whose edge-vector determinant is h**3, and PxDeformableVolumeExt::updateMass
# reports every tetrahedron with a determinant of 1e-9 m^3 or less as "degenerate or inverted":
# with cells of 1 mm or less, all of them. A 28 mm squeeze bulb at resolution 52 (0.54 mm cells)
# logged 539k such errors at load and fell 23 mm into the table. Cells just above 1 mm cook but do
# not come to rest at 128 iterations: the bulb at 1.01 mm cells sank 6.7 mm and tipped 41 degrees,
# and a gummy candy (1.04 mm), a silicone muffin cup (1.09 mm, still 5 mm/s at 1.21 mm) and a foam
# peanut (0.94 mm) crept 2.6 to 15 mm/s on the table. At 1.5 mm cells all four rested (drift at
# most 0.03 mm/s) and the bulb's grid still filled only 0.81 of its hull (Isaac Sim 6.0.1).
MIN_CELL_SIZE = 1.5e-3
# The finest grid PhysX is given, in cells along the longest side; Newton's tetrahedra keep the
# requested resolution. GPU PhysX runs every deformable at the scene's largest solver iteration
# count, and a fine grid at that count converges far softer than its modulus: a 19 cm rubber air
# spring bellows (9 mm walls, 1 kg steel end plates) at 64 cells was crushed flat at rest at 64
# and 128 iterations and at ten times its modulus, and held its height only at 255 iterations
# (three times slower) or at 32 cells or fewer. Capped at 32, four of 18 stored volumes with 33-64
# cells that lost their rest shape in the rest run kept it (two air spring bellows, an expansion joint's
# bellows, a plunger cup), a second plunger cup changed shape less, and the rest kept their rest
# and lift outcomes (Isaac Sim 6.0.1).
PHYSX_MAX_RESOLUTION = 32
# The finest grid PhysX is given for a volume pinned at ``PINNED_SOLVER_ITERATIONS``: at 64
# iterations a 32-cell grid still converges softer than its modulus. A 10 cm plunger cup (4 mm
# wall) under a 45 cm wooden handle squashed from 60 to 24 mm at rest on 32 cells and held 58 mm
# on 16; 128 iterations did not save it and 255 did, three to five times slower. Across 30 stored
# assets with pinned volumes on 20 to 32 cells, 16 cells kept every rest and lift outcome or
# improved it (two plunger cups kept their rest shape, a foam pad that was not lifted was), and
# of the 60 runs changed shape less in 39 and more in 3: by 0.3 and 0.5 mm, and a slime toy 5.5
# mm more in its lift after 14.6 mm less at rest (Isaac Sim 6.0.1). One further
# asset lost an outcome: a 40 kg punching bag on 24 cells, hung from a swivel, which a
# two-finger gripper lifted at 24 cells and did not at 16; it was not at rest on either.
PINNED_MAX_RESOLUTION = 16
# A pinned volume longer than 16 of these is given as many cells as keep them this size, up to
# ``PHYSX_MAX_RESOLUTION``: on 16 cells a 1.9 m foam mattress had 12 cm cells, its rigid side
# handle pinned 2.5 grid nodes and pulled out while the 9 kg body stayed down; on 32 cells (6 cm,
# 20 nodes) and 24 the handle lifted that side. Of 13 stored assets with pinned cells over 5 cm,
# both versions of that mattress were lifted, a 40 kg punching bag lifts at 24 cells and not at 16
# (above), and the rest kept their rest and lift outcomes; a queen mattress lifted by a 4 cm patch of
# its top, not lifted on either grid, ran away on the finer one (Isaac Sim 6.0.1).
PINNED_MAX_CELL_M = 0.05
# PhysX collision offsets of the collision mesh [m], as in the Isaac Lab Franka soft-lift task.
CONTACT_OFFSET = 0.01
REST_OFFSET = 0.0025

# Young's modulus the Newton entry authors, as a share of the PhysX one. PhysX's iterations
# leave a volume far softer than its modulus: a 7 cm 500 kPa stress ball compressed 20 % at 8.5 N
# in PhysX and 4 % at 30 N in Newton's VBD at the same modulus. At 1/4 and 20 VBD substeps the
# plate squeeze matched PhysX within the probe's spread (ball 0.175 vs 0.198, duck 0.187 vs 0.264,
# sloth 0.171 vs 0.175, bear 0.058 vs 0.071, bread slice 0.122 vs 0.082 of the size at up to
# 30 N); at 1/8 the sloth went past PhysX (a calibrated modulus is used).
NEWTON_MODULUS_SCALE = 0.25

# Material per preset: (Young's modulus [Pa], Poisson's ratio, friction, elasticity damping [s]).
# At PhysX's 16 solver iterations a volume's squeeze force barely follows Young's modulus (x20
# gives +10-25 %) but doubles from Poisson's ratio 0.3 to 0.45, so every solid preset keeps
# its volume at 0.45 and the moduli sit in the range of the PhysX and Isaac Lab examples.
# A FEM body touches a gripper pad at few nodes; below a friction of about 2 a pinched sphere
# slips out of a Franka grasp in Isaac Lab PhysX.
PRESETS: dict[str, tuple[float, float, float, float]] = {
    "soft_foam": (1.0e5, 0.45, 2.0, 0.005),
    "stuffed": (1.0e5, 0.45, 2.0, 0.005),
    "firm_foam": (5.0e5, 0.45, 2.0, 0.005),
    "dough": (1.0e5, 0.45, 2.0, 0.05),
    "rubber": (1.0e6, 0.45, 2.0, 0.005),
}

# Inflated and liquid-filled bodies (``VolumeDeformableProperties.inflated``). A sealed shell
# holds its shape through what it encloses; the SDK simulates it as a solid volume with the
# inflated shape at rest. Pressed by a flat plate, a pressurised membrane resists with about its
# gauge pressure times the flat contact patch. The moduli are calibrated against that membrane
# force on plate squeezes of inflated spheres in PhysX (120 Hz, 128 iterations, the default
# grid): at 12 times the gauge pressure an
# air-filled ball takes 1.0-1.5 times the constant-pressure membrane force at 5-10 % compression,
# below the isothermal upper bound; a liquid-filled one at 12 times was 4-5 times the membrane
# force and at 4 times 1.3-1.5 times, sagging under its weight as the membrane does. The floor
# stands for a slack fill (a hot water bottle) with no gauge pressure: its drawn shape already
# rests under its weight, and 8 kPa keeps a 4 cm deep bag of water within 5 % of it. The fill
# barely changes volume under a hand's squeeze, so the solid keeps its volume at Poisson's ratio
# 0.45 for air and 0.49 for a liquid (0.49 kept 99.4 % of the volume at a 27 % squeeze, 0.45
# 97.8 %, and was 1.2 times as stiff). A light or high-pressure body (a balloon, a football) is
# softer than its modulus says: PhysX's iterations, not the modulus, then limit its stiffness,
# which follows its mass (a 28 cm balloon at 17 g squeezed alike at 36 and 360 kPa). At PhysX's
# 16 iterations a light body also follows a grip poorly: a 28 cm balloon held by its knot passed
# 4 % of the lift to its centre of mass at 16 iterations and 53 % at 128, a 40 cm beach ball held
# on top 86 % and 98 %.
INFLATION_MODULUS_PER_PASCAL = {"air": 12.0, "liquid": 4.0}
INFLATION_MIN_MODULUS = 8.0e3
INFLATION_POISSONS_RATIO = {"air": 0.45, "liquid": 0.49}
INFLATION_SOLVER_ITERATIONS = 128
# A filled bag's film barely stretches, but the solid standing for it stretches under its own
# weight by about its density x g x its length / the modulus when it hangs from one end. The 8 kPa
# floor keeps a 4 cm bag within 5 % of that, but an 8 L water carrier lifted 10 cm by its handle
# stretched by those 10 cm on the table at 8 kPa (29 cm tall, 0.34 of the lift reached its centre
# of mass; 255 iterations did not change it) and rose with it at 80 kPa (0.95). An inflated
# body's PhysX modulus is therefore at least its density x g x its longest side over this strain.
# Over the 25 stored assets this raised (2-17 times; water balloons about 2, a 50 x 70 cm water
# pillow 17), no rest or lift outcome got worse, the median lift share rose from 0.69
# to 0.96 and the rest shape change fell, while the force to press them by 30 % (V1) rose 2-4
# times, all recovering their shape (Isaac Sim 6.0.1).
INFLATION_HANG_MAX_STRAIN = 0.05


@dataclass(frozen=True)
class Inflation:
    """What holds a sealed volume's shape: ``fill`` ``"air"`` or ``"liquid"`` at
    ``gauge_pressure`` [Pa] above the surrounding air (0 for a slack, unpressurised fill)."""

    fill: Literal["air", "liquid"]
    gauge_pressure: float

    def __post_init__(self) -> None:
        if self.fill not in INFLATION_POISSONS_RATIO:
            raise ValidationError("inflation fill must be 'air' or 'liquid'")
        pressure = float(self.gauge_pressure)
        if not math.isfinite(pressure) or pressure < 0:
            raise ValidationError("inflation gauge_pressure must be finite and >= 0 Pa")
        object.__setattr__(self, "gauge_pressure", pressure)

    @property
    def youngs_modulus(self) -> float:
        """The solid's Young's modulus [Pa] standing for this fill."""

        return max(
            INFLATION_MODULUS_PER_PASCAL[self.fill] * self.gauge_pressure, INFLATION_MIN_MODULUS
        )

    def describe(self) -> dict[str, Any]:
        return {"fill": self.fill, "gauge_pressure_pa": self.gauge_pressure}


@dataclass(frozen=True)
class VolumeDeformableProperties:
    """Dynamic squeezable solid simulated in PhysX with a tetrahedral FEM mesh.

    ``mass`` is the whole body's mass [kg]. ``youngs_modulus`` [Pa] and ``poissons_ratio`` are
    effective values at the default grid resolution; start from ``preset``. ``resolution``
    overrides the hexahedral cells along the longest side. ``elasticity_damping`` is in seconds.
    ``solver_iterations`` overrides the PhysX solver position iterations the SDK chooses from the
    resolution. ``inflation`` marks a sealed body whose shape is held by trapped air or a liquid;
    build it with ``inflated``.
    """

    mass: float
    youngs_modulus: float
    poissons_ratio: float
    provenance: Literal["assumed", "measured", "user_provided"]
    friction: float = 2.0
    elasticity_damping: float = 0.005
    resolution: int | None = None
    solver_iterations: int | None = None
    inflation: Inflation | None = None

    def __post_init__(self) -> None:
        for name in ("mass", "youngs_modulus", "poissons_ratio", "friction", "elasticity_damping"):
            value = float(getattr(self, name))
            if not math.isfinite(value):
                raise ValidationError(f"volume_deformable.{name} must be finite")
            object.__setattr__(self, name, value)
        if self.mass <= 0 or self.youngs_modulus <= 0:
            raise ValidationError("volume_deformable mass and youngs_modulus must be positive")
        if not 0 <= self.poissons_ratio < 0.5:
            raise ValidationError("volume_deformable.poissons_ratio must be in [0, 0.5)")
        if self.friction < 0 or self.elasticity_damping < 0:
            raise ValidationError("volume_deformable friction and damping must be >= 0")
        if self.resolution is not None and (
            type(self.resolution) is not int or not 2 <= self.resolution <= 64
        ):
            raise ValidationError("volume_deformable.resolution must be an integer in [2, 64]")
        if self.solver_iterations is not None and (
            type(self.solver_iterations) is not int or not 1 <= self.solver_iterations <= 255
        ):
            raise ValidationError(
                "volume_deformable.solver_iterations must be an integer in [1, 255]"
            )
        if self.provenance not in {"assumed", "measured", "user_provided"}:
            raise ValidationError("volume provenance must be assumed, measured or user_provided")
        if self.inflation is not None and not isinstance(self.inflation, Inflation):
            raise ValidationError("volume_deformable.inflation must be Inflation")

    @classmethod
    def preset(
        cls,
        name: str,
        *,
        mass: float,
        provenance: Literal["assumed", "measured", "user_provided"] = "assumed",
        **changes: Any,
    ) -> VolumeDeformableProperties:
        """Properties of a named material preset: one of ``PRESETS``."""

        # An older plush bear record names "stuffed" by its first name; it still rebuilds.
        name = {"plush": "stuffed"}.get(name, name)
        if name not in PRESETS:
            raise ValidationError(f"Unknown volume preset {name!r}; choose from {sorted(PRESETS)}")
        youngs, poisson, friction, damping = PRESETS[name]
        props = cls(
            mass=mass,
            youngs_modulus=youngs,
            poissons_ratio=poisson,
            provenance=provenance,
            friction=friction,
            elasticity_damping=damping,
        )
        return replace(props, **changes) if changes else props

    @classmethod
    def inflated(
        cls,
        *,
        mass: float,
        gauge_pressure: float,
        fill: Literal["air", "liquid"] = "air",
        provenance: Literal["assumed", "measured", "user_provided"] = "assumed",
        **changes: Any,
    ) -> VolumeDeformableProperties:
        """A sealed body held in shape by trapped ``fill`` (``"air"`` or ``"liquid"``) at
        ``gauge_pressure`` [Pa]: a solid volume whose rest shape is the inflated or filled shape,
        with Young's modulus, Poisson's ratio and solver iterations derived from the fill.
        ``mass`` [kg] is the whole body, wall and fill."""

        inflation = Inflation(fill=fill, gauge_pressure=gauge_pressure)
        props = cls(
            mass=mass,
            youngs_modulus=inflation.youngs_modulus,
            poissons_ratio=INFLATION_POISSONS_RATIO[fill],
            provenance=provenance,
            solver_iterations=INFLATION_SOLVER_ITERATIONS,
            inflation=inflation,
        )
        return replace(props, **changes) if changes else props


def solver_iterations(props: VolumeDeformableProperties, *, pinned: bool = False) -> int:
    """PhysX solver position iterations of one dynamic volume; ``pinned``: a rigid Part pins it."""

    if props.solver_iterations is not None:
        return props.solver_iterations
    if pinned:
        return PINNED_SOLVER_ITERATIONS
    resolution = props.resolution or DEFAULT_RESOLUTION
    if resolution > FINE_GRID_RESOLUTION:
        return FINE_GRID_SOLVER_ITERATIONS
    return DEFAULT_SOLVER_ITERATIONS


def cooked_resolution(
    longest: float, resolution: int, *, physx: bool = False, pinned: bool = False
) -> int:
    """The resolution PhysX is given for a body whose longest side is ``longest`` [m]: the
    requested one, lowered only as far as keeps its cells at least ``MIN_CELL_SIZE``; with
    ``physx``, also at most ``physx_max_resolution(pinned)``."""

    if physx:
        resolution = min(resolution, physx_max_resolution(pinned, longest))
    return max(2, min(resolution, math.floor(longest / MIN_CELL_SIZE)))


def physx_max_resolution(pinned: bool = False, longest: float = 0.0) -> int:
    """The finest grid PhysX is given a body whose longest side is ``longest`` [m]; ``pinned``:
    the volume runs at the pinned count (``_iterations.plan_iterations``), on
    ``PINNED_MAX_RESOLUTION`` cells or as many more as keep them ``PINNED_MAX_CELL_M``."""

    if not pinned:
        return PHYSX_MAX_RESOLUTION
    needed = math.ceil(longest / PINNED_MAX_CELL_M - 1e-9) if longest > 0 else 0
    return min(PHYSX_MAX_RESOLUTION, max(PINNED_MAX_RESOLUTION, needed))


def volume_diagnostics(
    vertices: np.ndarray,
    faces: np.ndarray,
    props: VolumeDeformableProperties,
    *,
    pinned: bool = False,
) -> dict[str, Any]:
    """Check the visual is closed and describe the simulation grid PhysX will cook from it;
    ``pinned``: the volume runs at the pinned count, on at most ``PINNED_MAX_RESOLUTION`` cells."""

    import trimesh

    mesh = trimesh.Trimesh(np.asarray(vertices, float), np.asarray(faces, np.int64), process=True)
    if not mesh.is_watertight or mesh.volume <= 0:
        raise ValidationError(
            "A dynamic volume needs one closed, outward-facing Mesh visual: repair holes, "
            "open edges or flipped faces (for example mesh it from an SDF)"
        )
    # PhysX will not cook a closed mesh whose faces disagree in winding ("Mesh is invalid,
    # creating tetrahedral meshes for deformable simulation failed"), though its signed volume
    # may still be positive: one inward end cap of a lofted sweet potato did this.
    if not mesh.is_winding_consistent:
        raise ValidationError(
            "A dynamic volume needs one closed, outward-facing Mesh visual, but its face winding "
            "is inconsistent (some faces point inward, for example a flipped end cap), so PhysX "
            "cannot tetrahedralize it: orient every face outward (for example mesh it from an SDF)"
        )
    extents = mesh.bounds[1] - mesh.bounds[0]
    requested = props.resolution or DEFAULT_RESOLUTION
    longest = float(np.ptp(np.asarray(vertices, float), axis=0).max())
    resolution = cooked_resolution(longest, requested, physx=True, pinned=pinned)
    cell = float(np.max(extents) / resolution)
    # The cells PhysX keeps: those the surface touches plus the enclosed interior.
    grid_volume = mesh.voxelized(cell).fill().points.shape[0] * cell**3
    diagnostics = {
        "resolution": resolution,
        "requested_resolution": requested,
        "max_resolution": physx_max_resolution(pinned, longest),
        "solver_iterations": solver_iterations(props),
        "cell_size_m": cell,
        "grid_volume_ratio": float(grid_volume / mesh.volume),
        "surface_volume_m3": float(mesh.volume),
        "extents_m": [float(v) for v in extents],
        "mass_kg": props.mass,
    }
    if props.inflation is not None:
        diagnostics["inflation"] = props.inflation.describe()
        diagnostics["youngs_modulus_pa"] = max(
            props.youngs_modulus,
            props.mass / float(mesh.volume) * 9.81 * longest / INFLATION_HANG_MAX_STRAIN,
        )
    return diagnostics


def simulated_properties(
    props: VolumeDeformableProperties, diagnostics: dict[str, Any]
) -> VolumeDeformableProperties:
    """``props`` with the Young's modulus the engines are given (``volume_diagnostics``): an
    inflated body's is raised so it does not stretch under its own weight
    (``INFLATION_HANG_MAX_STRAIN``)."""

    modulus = float(diagnostics.get("youngs_modulus_pa", props.youngs_modulus))
    return props if modulus == props.youngs_modulus else replace(props, youngs_modulus=modulus)


def volume_warnings(name: str, diagnostics: dict[str, Any]) -> list[str]:
    """Author-facing compile warnings for one dynamic volume's diagnostics."""

    warnings = []
    density = diagnostics["mass_kg"] / diagnostics["surface_volume_m3"]
    # An air-filled body (a balloon, a beach ball) weighs little more than its wall.
    low = 0.5 if (diagnostics.get("inflation") or {}).get("fill") == "air" else 5
    if not low <= density <= 3000:
        warnings.append(
            f"Dynamic volume {name!r}: bulk density {density:.3g} kg/m^3 is implausible; check "
            "mass is in kilograms and the mesh in metres."
        )
    requested = diagnostics.get("requested_resolution")
    capped = min(requested or 0, diagnostics.get("max_resolution", PHYSX_MAX_RESOLUTION))
    # Only the cell-size floor is the Author's concern; the PhysX cap is the engine's policy.
    if requested is not None and diagnostics["resolution"] < capped:
        warnings.append(
            f"Dynamic volume {name!r}: resolution {capped} would give cells of "
            f"{max(diagnostics['extents_m']) / capped * 1000:.2f} mm; PhysX bodies with cells "
            f"finer than {MIN_CELL_SIZE * 1000:.1f} mm sink, creep or report degenerate "
            f"elements, so the body is simulated at resolution {diagnostics['resolution']} "
            f"({diagnostics['cell_size_m'] * 1000:.2f} mm cells)."
        )
    if min(diagnostics["extents_m"]) < diagnostics["cell_size_m"]:
        warnings.append(
            f"Dynamic volume {name!r} is thinner than one simulation cell "
            f"({diagnostics['cell_size_m'] * 1000:.1f} mm): it will not bend through its "
            "thickness. Raise resolution, or author a thin sheet as a dynamic surface."
        )
    if max(diagnostics["extents_m"]) < MIN_VOLUME_LONGEST_M:
        warnings.append(
            f"Dynamic volume {name!r} is {max(diagnostics['extents_m']) * 1000:.0f} mm at its "
            f"longest, under {MIN_VOLUME_LONGEST_M * 1000:.0f} mm: with cells of at least "
            f"{MIN_CELL_SIZE * 1000:.1f} mm it is only a few cells across and its tetrahedra "
            "invert at rest. Make a soft part this small (a mushroom cap, a bead, a toy's nose) "
            "RIGID, with a compliant contact material if a grip should sink into it."
        )
    if diagnostics["grid_volume_ratio"] > MAX_GRID_VOLUME_RATIO:
        warnings.append(
            f"Dynamic volume {name!r}: its simulation grid of "
            f"{diagnostics['cell_size_m'] * 1000:.1f} mm cells fills "
            f"{diagnostics['grid_volume_ratio']:.1f} times the body's volume, so a cavity or thin "
            "wall simulates as solid material. "
            + (
                "Raise resolution until a cell is at most half the wall thickness; cells are at "
                f"least {MIN_CELL_SIZE * 1000:.1f} mm, so a thinner wall keeps its cavity only "
                "partly."
                if diagnostics["resolution"]
                < diagnostics.get("max_resolution", PHYSX_MAX_RESOLUTION)
                else f"PhysX is given at most {diagnostics['resolution']} cells here, the finest "
                "grid that converges at its solver count, so the cavity stays partly solid."
            )
        )
    return warnings
