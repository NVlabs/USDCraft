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

"""Explicit surface material intent; backend coefficients are deliberately independent."""

from __future__ import annotations

import math
from dataclasses import dataclass, fields
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

from .errors import ValidationError

if TYPE_CHECKING:
    from ._mesh.primitives import MeshGeometry


def _scalars(value: object) -> None:
    for item in fields(value):  # type: ignore[arg-type]
        if item.name in {
            "physx",
            "newton",
            "provenance",
            "initial_folds",
            "display_shell",
            "rest_wrinkles",
            "solver_iterations",
            "collision_pair_updates",
        }:
            continue
        try:
            number = float(getattr(value, item.name))
        except (ValueError, TypeError, OverflowError) as exc:
            raise ValidationError(f"{item.name} must be numeric") from exc
        if not math.isfinite(number) or number < 0:
            raise ValidationError(f"{item.name} must be finite and nonnegative")
        object.__setattr__(value, item.name, number)


# Self-collision pair rebuilds per PhysX step of a dynamic surface. PhysX builds the pairs once per
# step by default and solves every deformable at the scene's largest position iteration count, so a
# robot articulation at 64 iterations runs the cloth through 64 substeps on the step's stale pairs:
# a towel half dropped onto the other half ended with 28 of about 840 overlapping nodes through the
# lower layer (0 at 16 iterations) and lay folded over only a quarter of the area. Four rebuilds per
# step left none through at 64 and 16 iterations on two towels, and halved a pad-gripper fold's
# opening after release at 64 (Isaac Sim 6.0.1, 120 Hz); in a robot arm's
# fold at 64 the release stopped springing the fold open at no measurable step cost. Four left
# cloth striking cloth (a drop, a drape over a sphere) on stale pairs: on 53 Generation assets whose
# drop or drape crossed their own layers (Isaac Sim 6.2.0) a rebuild at every
# iteration up to 16 took the median share of crossed triangles from 5.03 % to 0.14 %, with no
# passing asset made worse, at a median 1.34 times the step cost (at most 1.60). So the SDK rebuilds
# the pairs min(SURFACE_COLLISION_PAIR_UPDATES_MAX, solver iterations) times per step unless the
# Author sets ``collision_pair_updates``; 0 lets PhysX choose when to rebuild.
SURFACE_COLLISION_PAIR_UPDATES_MAX = 16


def surface_collision_pair_updates(props: "SurfaceDeformableProperties", iterations: int) -> int:
    """The self-collision pair rebuilds per step a dynamic surface exports at ``iterations``
    solver iterations: the Author's ``collision_pair_updates``, else one per iteration up to
    SURFACE_COLLISION_PAIR_UPDATES_MAX."""
    if props.collision_pair_updates is not None:
        return props.collision_pair_updates
    return min(SURFACE_COLLISION_PAIR_UPDATES_MAX, iterations)


@dataclass(frozen=True, kw_only=True)
class PhysxSurfaceProperties:
    """PhysX surface parameters; offsets in metres, bend_stiffness in Pa.

    PhysX incorporates thickness cubed in bending. For an assumed homogeneous isotropic
    plate, use E / (12 * (1 - nu**2)), or D / thickness**3 for a supplied plate rigidity
    D in N*m. The exporter writes this value unchanged. Damping is independent of Newton.
    """

    bend_stiffness: float
    elasticity_damping: float
    bend_damping: float
    static_friction: float
    dynamic_friction: float
    rest_offset: float
    contact_offset: float

    def __post_init__(self) -> None:
        _scalars(self)
        if self.contact_offset <= self.rest_offset:
            raise ValidationError("contact_offset must exceed rest_offset")
        if self.static_friction < self.dynamic_friction:
            raise ValidationError("static_friction must be >= dynamic_friction")


@dataclass(frozen=True, kw_only=True)
class NewtonSurfaceProperties:
    """Explicit Newton 1.2.1 VBD coefficients, without an implicit elasticity conversion."""

    tri_ke: float
    tri_ka: float
    tri_kd: float
    edge_ke: float
    edge_kd: float
    particle_radius: float
    contact_ke: float
    contact_kd: float
    friction: float

    def __post_init__(self) -> None:
        _scalars(self)
        if self.particle_radius <= 0 or self.tri_ke <= 0 or self.contact_ke <= 0:
            raise ValidationError("particle_radius, tri_ke and contact_ke must be positive")


@dataclass(frozen=True)
class SurfaceFold:
    """One fold of the surface's initial state, in the Part frame (metres).

    The crease is the line through ``crease`` perpendicular to ``toward``, in the XY plane of
    the flat rest surface. The side ``toward`` points to is lifted over a crease of ``radius``
    and laid on top of the other side. Folds apply in order, so a second fold folds the stack.
    """

    crease: tuple[float, float]
    toward: tuple[float, float]
    radius: float

    def __post_init__(self) -> None:
        crease = tuple(float(v) for v in self.crease)
        toward = tuple(float(v) for v in self.toward)
        if len(crease) != 2 or len(toward) != 2:
            raise ValidationError("SurfaceFold crease and toward are XY pairs")
        length = math.hypot(*toward)
        if not all(math.isfinite(v) for v in (*crease, *toward)) or length < 1e-9:
            raise ValidationError("SurfaceFold needs a finite crease and a nonzero direction")
        radius = float(self.radius)
        if not math.isfinite(radius) or radius <= 0:
            raise ValidationError("SurfaceFold radius must be finite and positive")
        object.__setattr__(self, "crease", crease)
        object.__setattr__(self, "toward", (toward[0] / length, toward[1] / length))
        object.__setattr__(self, "radius", radius)


def fold_surface_points(points: Any, folds: tuple[SurfaceFold, ...]) -> np.ndarray:
    """Return the initial points: the rest points with each fold applied in turn.

    Each layer wraps the crease at its own distance from the crease axis, so a folded stack
    keeps its layers ``2 * radius`` apart where they meet. The stack turns as one, by the angle
    of its middle layer: layers sewn together (a garment's front and back) keep their relative
    positions, and only the crease arc stretches or compresses.
    """

    folded = np.array(points, dtype=float)
    for fold in folds:
        base = folded[:, 2].min()
        height = folded[:, 2] - base
        axis_height = fold.radius + height.max()
        wrap = axis_height - height.max() / 2
        u = np.array(fold.toward)
        along = (folded[:, :2] - np.array(fold.crease)) @ u
        lifted = along > 0
        distance = axis_height - height[lifted]
        angle = along[lifted] / wrap
        over = angle > math.pi
        offset = np.where(over, -(along[lifted] - math.pi * wrap), distance * np.sin(angle))
        z = np.where(over, distance, -distance * np.cos(angle))
        folded[lifted, :2] += np.outer(offset - along[lifted], u)
        folded[lifted, 2] = base + axis_height + z
    return folded


@dataclass(frozen=True, kw_only=True)
class SurfaceWrinkles:
    """Wrinkles a cloth keeps: a random corrugation of its rest shape, in metres.

    The flat authored surface is drawn in by the same factor along both axes and lifted by a
    smooth random height field, so the wrinkled surface keeps the flat surface's area and its
    lowest point stays on the authored plane. ``height`` is the typical crest height above
    the mean surface (99th percentile), ``wavelength`` the typical crest spacing, and ``seed``
    picks the pattern.
    """

    height: float = 0.006
    wavelength: float = 0.035
    seed: int = 0

    def __post_init__(self) -> None:
        height, wavelength = float(self.height), float(self.wavelength)
        if not (math.isfinite(height) and height > 0):
            raise ValidationError("SurfaceWrinkles height must be finite and positive")
        if not (math.isfinite(wavelength) and wavelength > 0):
            raise ValidationError("SurfaceWrinkles wavelength must be finite and positive")
        if height > wavelength / 3:
            raise ValidationError(
                "SurfaceWrinkles height must be at most a third of the wavelength"
            )
        if isinstance(self.seed, bool) or not isinstance(self.seed, int):
            raise ValidationError("SurfaceWrinkles seed must be an integer")
        object.__setattr__(self, "height", height)
        object.__setattr__(self, "wavelength", wavelength)


def wrinkle_surface_points(points: Any, faces: Any, wrinkles: SurfaceWrinkles) -> np.ndarray:
    """Return the wrinkled rest points of a flat surface lying in a plane of constant Z."""

    flat = np.asarray(points, dtype=float)
    triangles = np.asarray(faces, dtype=int).reshape(-1, 3)
    if np.ptp(flat[:, 2]) > 1e-6:
        raise ValidationError("rest_wrinkles need a flat surface in a plane of constant Z")
    edges = np.linalg.norm(flat[triangles] - flat[np.roll(triangles, -1, axis=1)], axis=2)
    if wrinkles.wavelength < 4 * float(np.median(edges)):
        raise ValidationError(
            "SurfaceWrinkles wavelength must be at least 4x the surface's median edge length"
        )
    rng = np.random.default_rng(wrinkles.seed)
    center = flat[:, :2].mean(axis=0)
    xy = flat[:, :2] - center
    height = np.zeros(len(flat))
    for _ in range(48):
        wavenumber = 2 * math.pi / (wrinkles.wavelength * rng.uniform(0.7, 1.4))
        angle = rng.uniform(0, math.pi)
        direction = np.array([math.cos(angle), math.sin(angle)])
        phase = rng.uniform(0, 2 * math.pi)
        height += rng.normal() * np.cos(wavenumber * (xy @ direction) + phase)
    height *= wrinkles.height / np.percentile(np.abs(height - height.mean()), 99)
    height -= height.min()

    def area(surface: np.ndarray) -> float:
        corners = surface[triangles]
        normal = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
        return float(0.5 * np.linalg.norm(normal, axis=1).sum())

    flat_area = area(flat)
    scale = 1.0
    for _ in range(30):
        scale *= math.sqrt(flat_area / area(np.column_stack([xy * scale, height])))
    wrinkled = flat.copy()
    wrinkled[:, :2] = center + xy * scale
    wrinkled[:, 2] = flat[:, 2] + height
    return wrinkled


@dataclass(frozen=True, kw_only=True)
class SurfaceShell:
    """Render a thick cloth (towel, blanket, felt) as a closed shell of its real thickness.

    The shell follows the simulation surface: its top and bottom sit half the thickness off it
    and a rounded rim closes the edge. ``edge`` is the shell's edge length in metres; each
    simulation triangle is split to reach it, so the shell can carry detail the simulation
    mesh cannot. ``pile`` (metres, below half the thickness) sinks the shell by up to that depth
    between random tufts about 3 mm across, so a terry towel looks fluffy at its surface and
    edges; 0 keeps the shell smooth. ``seed`` picks the tuft pattern.
    """

    edge: float = 0.002
    pile: float = 0.0
    seed: int = 0

    def __post_init__(self) -> None:
        edge, pile = float(self.edge), float(self.pile)
        if not (math.isfinite(edge) and edge >= 0.0005):
            raise ValidationError("SurfaceShell edge must be at least 0.0005 m")
        if not (math.isfinite(pile) and pile >= 0):
            raise ValidationError("SurfaceShell pile must be finite and nonnegative")
        if isinstance(self.seed, bool) or not isinstance(self.seed, int):
            raise ValidationError("SurfaceShell seed must be an integer")
        object.__setattr__(self, "edge", edge)
        object.__setattr__(self, "pile", pile)


@dataclass(frozen=True, kw_only=True)
class SurfaceDeformableProperties:
    """Dynamic free surface using the Part's single Mesh visual as its simulation mesh.

    Geometry is authored in metres. Density is kg/m³, thickness metres, Young's modulus Pa.
    Backend parameters must be explicit; their constitutive responses are not equivalent.
    The visual mesh is the rest shape; ``rest_wrinkles`` wrinkles a flat one for good, and
    ``initial_folds`` fold the simulation's start state. ``display_shell`` renders the surface as a closed shell of its thickness that follows the
    simulation (a towel or blanket), instead of the bare middle sheet (paper, thin fabric).
    ``True`` means a smooth ``SurfaceShell()``. ``solver_iterations`` overrides the PhysX solver
    position iterations the SDK chooses (see :func:`surface_solver_iterations`).
    ``collision_pair_updates`` is how many times per step PhysX rebuilds the self-collision pairs
    (None: one per solver iteration up to 16, see ``surface_collision_pair_updates``; 0 lets
    PhysX choose); it may not exceed the solver iterations.
    """

    thickness: float
    density: float
    youngs_modulus: float
    poissons_ratio: float
    physx: PhysxSurfaceProperties
    newton: NewtonSurfaceProperties
    provenance: Literal["assumed", "measured", "user_provided"]
    initial_folds: tuple[SurfaceFold, ...] = ()
    display_shell: SurfaceShell | bool | None = None
    rest_wrinkles: SurfaceWrinkles | None = None
    solver_iterations: int | None = None
    collision_pair_updates: int | None = None

    def __post_init__(self) -> None:
        _scalars(self)
        if self.collision_pair_updates is not None and (
            type(self.collision_pair_updates) is not int
            or not 0 <= self.collision_pair_updates <= 255
        ):
            raise ValidationError(
                "surface_deformable.collision_pair_updates must be an integer in [0, 255]"
            )
        if self.solver_iterations is not None and (
            type(self.solver_iterations) is not int or not 1 <= self.solver_iterations <= 255
        ):
            raise ValidationError(
                "surface_deformable.solver_iterations must be an integer in [1, 255]"
            )
        if self.rest_wrinkles is not None and not isinstance(self.rest_wrinkles, SurfaceWrinkles):
            raise ValidationError("rest_wrinkles must be a SurfaceWrinkles or None")
        if self.display_shell is True:
            object.__setattr__(self, "display_shell", SurfaceShell())
        elif self.display_shell is False:
            object.__setattr__(self, "display_shell", None)
        if self.display_shell is not None and not isinstance(self.display_shell, SurfaceShell):
            raise ValidationError("display_shell must be a SurfaceShell, True or None")
        object.__setattr__(self, "initial_folds", tuple(self.initial_folds))
        if not all(isinstance(fold, SurfaceFold) for fold in self.initial_folds):
            raise ValidationError("initial_folds must be SurfaceFold values")
        if min(self.thickness, self.density, self.youngs_modulus) <= 0:
            raise ValidationError("thickness, density and youngs_modulus must be positive")
        if self.display_shell is not None and self.display_shell.pile >= self.thickness / 2:
            raise ValidationError("display_shell pile must be below half the thickness")
        if not 0 <= self.poissons_ratio < 0.5:
            raise ValidationError("poissons_ratio must be in [0, 0.5)")
        if not isinstance(self.physx, PhysxSurfaceProperties) or not isinstance(
            self.newton, NewtonSurfaceProperties
        ):
            raise ValidationError("surface requires typed PhysX and Newton properties")
        if self.provenance not in {"assumed", "measured", "user_provided"}:
            raise ValidationError("surface provenance must be assumed, measured or user_provided")

    @property
    def area_density(self) -> float:
        return self.density * self.thickness

    @property
    def gravity_bending_length(self) -> float:
        """(D / (area density * g))^(1/3) [m] with the PhysX plate rigidity D."""
        rigidity = self.physx.bend_stiffness * self.thickness**3
        return float((rigidity / (self.area_density * 9.81)) ** (1 / 3))


# PhysX solver position iterations of a dynamic surface. A self-supporting shell needs many more to
# reach its bending stiffness: squeezing a 0.8 mm LDPE bottle by a fifth of its width took 0.2 N at
# PhysX's default 16 iterations for any bending stiffness up to 10x, 2.2 N at 64 and 4.5 N at 128,
# against about 3 N for an elastic ring (Isaac Lab PhysX, 120 Hz). PhysX's own default
# is 16; cloth gets 32: at 16 a cloth striking the table or a sphere let its upper
# layer through its lower one (a pillow cover's nodes reached 7.8 m/s on a 25 cm drop), and 32
# cleared 7 of 8 such runs on regenerated assets with no passing run made worse, at 1.2-1.45 times
# the step cost.
DEFAULT_SURFACE_SOLVER_ITERATIONS = 16
CLOTH_SOLVER_ITERATIONS = 32
SHELL_SOLVER_ITERATIONS = 128
# A surface whose gravity-bending length reaches this fraction of its largest extent holds its own
# shape (a bottle, a carton, a cup); a towel is about 0.04, a paper bag about 0.26.
SELF_SUPPORTING_BENDING_LENGTH = 0.3
# A surface standing at rest taller than this many gravity-bending lengths stands by its curved
# shape (a hat crown, a boot shaft, a bag or basket wall) and needs the shell iterations too,
# though its bending length is under 0.3 of its extent. Of 598 stored deformable assets, those
# under 2 bending lengths kept their rest shape at 16 iterations (3 of 270 lost it), those at
# 2-8 lost it in 37 of 134 (none warned) and those over 8 in 69 of 124. Re-run at 128, 14 of 20
# that had folded flat stood within 5 % of their size (a rain boot, baseball and knit caps, a
# backpack, a play tunnel, a pop-up hamper, a coffee filter: 0.11-0.32 down to 0.00-0.05), while
# 6 whose material was too soft for their shape still sagged (Isaac Sim 6.0.1).
STANDING_SHELL_HEIGHT_TO_BENDING_LENGTH = 2.0
# ... and at least this share of its largest extent: a sheet lying flat with wrinkles or folds is
# not standing (of those standing over 2 bending lengths, 5 of 69 under 0.2 lost their shape,
# 101 of 189 above).
STANDING_SHELL_MIN_HEIGHT_TO_EXTENT = 0.2


def surface_extent(points: Any) -> float:
    """Largest side of the axis-aligned bounds of a surface's rest points [m]."""
    vertices = np.asarray(points, dtype=float).reshape(-1, 3)
    return float(np.ptp(vertices, axis=0).max())


def surface_standing(bending_length: float, extent: float, rest_height: float) -> bool:
    """Whether a surface stands at rest by its curved shape: taller than
    STANDING_SHELL_HEIGHT_TO_BENDING_LENGTH gravity-bending lengths and than
    STANDING_SHELL_MIN_HEIGHT_TO_EXTENT of its largest extent."""
    return (
        rest_height >= STANDING_SHELL_MIN_HEIGHT_TO_EXTENT * extent
        and rest_height >= STANDING_SHELL_HEIGHT_TO_BENDING_LENGTH * bending_length
        and rest_height > 0
    )


def surface_solver_iterations(
    props: SurfaceDeformableProperties, extent: float, rest_height: float | None = None
) -> int:
    """PhysX solver position iterations of a dynamic surface whose rest shape spans ``extent``
    and stands ``rest_height`` tall (+Z) where it is authored."""
    if props.solver_iterations is not None:
        return props.solver_iterations
    bending = props.gravity_bending_length
    if bending >= SELF_SUPPORTING_BENDING_LENGTH * extent:
        return SHELL_SOLVER_ITERATIONS
    if rest_height is not None and surface_standing(bending, extent, rest_height):
        return SHELL_SOLVER_ITERATIONS
    return CLOTH_SOLVER_ITERATIONS


# PhysX simulates no air: the edges of a 0.23 kg/m^2 LDPE sheet hanging 0.5 m over a table swung at
# 1 m/s for the whole 5 s rest run, and neither 10x elasticity nor bend damping slowed them. Air drag
# per unit mass falls with areal density (about rho_air * C_d * v / (2 * areal density), 3 /s for
# that sheet at 1 m/s), so a light dynamic surface's PhysX nodes get a linear velocity damping:
# MAX_AIR_DAMPING up to FULL_AIR_DAMPING_AREA_DENSITY, falling linearly to none at
# NO_AIR_DAMPING_AREA_DENSITY. The sheet still drifted 12 mm/s at 0.5 /s, 8 mm/s at 0.75 /s and
# 1.2 mm/s at 1 /s; 1 /s delays a 1 m free fall by 8 %. A linear damping also slows the slow
# slump of a standing bag that real (quadratic) drag barely touches: a 0.41 kg/m^2 canvas tote
# damped at 0.61 /s slumped 1.5 s later and was still moving at the end of the rest run in 4 of
# 5 runs (0 of 5 undamped), so heavier cloth gets none (Isaac Sim 6.0.1).
MAX_AIR_DAMPING = 1.0  # 1/s
FULL_AIR_DAMPING_AREA_DENSITY = 0.25  # kg/m^2
NO_AIR_DAMPING_AREA_DENSITY = 0.4  # kg/m^2


def surface_air_damping(props: SurfaceDeformableProperties) -> float:
    """PhysX ``linearDamping`` [1/s] standing in for air drag on a dynamic surface (0: none)."""
    full, none = FULL_AIR_DAMPING_AREA_DENSITY, NO_AIR_DAMPING_AREA_DENSITY
    share = (none - props.area_density) / (none - full)
    return MAX_AIR_DAMPING * min(1.0, max(0.0, share))


def surface_grid(width: float, depth: float, *, rows: int = 16, columns: int = 16) -> MeshGeometry:
    """Return a centred XY triangle middle surface with UVs and +Z winding (metres)."""
    from ._mesh.primitives import MeshGeometry

    if not all(math.isfinite(v) and v > 0 for v in (width, depth)):
        raise ValidationError("surface_grid dimensions must be finite and positive")
    if any(type(n) is not int or not 1 <= n <= 255 for n in (rows, columns)):
        raise ValidationError("surface_grid rows and columns must be integers in [1, 255]")
    vertices = [
        (width * (i / columns - 0.5), depth * (j / rows - 0.5), 0.0)
        for j in range(rows + 1)
        for i in range(columns + 1)
    ]
    uvs = [(i / columns, j / rows) for j in range(rows + 1) for i in range(columns + 1)]
    faces = []
    for j in range(rows):
        for i in range(columns):
            a = j * (columns + 1) + i
            b, d = a + 1, a + columns + 1
            faces.extend([(a, b, d + 1), (a, d + 1, d)])
    return MeshGeometry(vertices=vertices, faces=faces, uvs=uvs)
