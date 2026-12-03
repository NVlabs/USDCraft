---
title: 'Glass of Water'
description: 'Rigid drinking glass holding 250 ml of water: a hollow lathe shell with a closed floor, the empty glass mass, receive and pour interactions, and model.add_liquid for the water.'
tags:
  - sdk
  - base sdk
  - simulator ready
  - kitchen
  - glass
  - tumbler
  - cup
  - mug
  - container
  - vessel
  - drink
  - liquid
  - water
  - coffee
  - fill
  - pour
  - add_liquid
---
# Glass of Water

The reference for a container holding a liquid. The glass is one `RIGID` Part whose collision
keeps its hollow (a lathe shell with 2.5 mm walls and a 6 mm floor). The water is declared with
`model.add_liquid`; export fills the cavity with PhysX fluid particles, so the water is neither a
visual nor part of the glass's mass. A mug of coffee or a bowl of soup follows the same pattern
with `liquid="coffee"` or `"soup"`, and `fill=` when only the level is described. `run_tests`
checks the cavity's capacity against a real tumbler's, since the liquid's volume follows from it.

```python
"""A drinking glass holding 250 ml of water. Its action tests leave out place_in: nothing is
dropped into a full glass."""

from __future__ import annotations

import math

from sdk import (
    ArticulatedObject,
    BaseMode,
    Cylinder,
    Extent,
    Inertial,
    LatheGeometry,
    Origin,
    TestContext,
    TestReport,
    estimate_mass_from_density,
    mesh_from_geometry,
)

HEIGHT = 0.120
R_BASE = 0.030  # outer radius at the base [m]
R_RIM = 0.036  # outer radius at the rim [m]
WALL = 0.0025
FLOOR = 0.006
GLASS_DENSITY = 2500.0  # soda-lime glass [kg/m3]
WATER_ML = 250.0


def shell_profile() -> list[tuple[float, float]]:
    """Outer wall up, over the rim, inner wall down to the closed floor."""

    return [
        (0.0, 0.0),
        (R_BASE, 0.0),
        (R_RIM, HEIGHT),
        (R_RIM - WALL, HEIGHT),
        (R_BASE - WALL, FLOOR),
        (0.0, FLOOR),
    ]


# Glass fills about 16 % of its Cylinder(R_RIM, HEIGHT) envelope: the 2.5 mm wall around a
# 32 mm mean radius over the full height, plus the 6 mm floor.
GLASS_FILL = 0.16


def cavity_capacity() -> float:
    """Inner volume [m3] from the floor to the rim: a frustum between the inner wall's radii."""

    r_floor, r_rim, depth = R_BASE - WALL, R_RIM - WALL, HEIGHT - FLOOR
    return math.pi * depth / 3 * (r_floor**2 + r_floor * r_rim + r_rim**2)


def glass_mass() -> float:
    return estimate_mass_from_density(Cylinder(R_RIM, HEIGHT), GLASS_DENSITY, GLASS_FILL)


def build_object_model() -> ArticulatedObject:
    model = ArticulatedObject(name="glass_of_water", base_mode=BaseMode.FLOATING)
    clear = model.material(
        "soda_lime_glass", rgba=(0.92, 0.96, 0.98, 1.0), roughness=0.03, transmission=0.95, ior=1.52
    )
    glass = model.part(
        "glass",
        # The empty glass: the water's particles carry their own mass.
        inertial=Inertial.from_geometry(
            Cylinder(R_RIM, HEIGHT), mass=glass_mass(), origin=Origin(xyz=(0, 0, HEIGHT / 2))
        ),
    )
    shell = LatheGeometry(shell_profile(), segments=64, closed=True)
    glass.visual(mesh_from_geometry(shell, "glass_shell"), material=clear, name="glass_shell")

    model.interaction(
        "fill_glass", "receive", "glass", point=(0, 0, HEIGHT), approach=(0, 0, -1),
        extent=Extent.disk(R_RIM - WALL), depth=HEIGHT - FLOOR,
    )
    model.interaction(
        "pour_from_rim", "pour", "glass", point=(R_RIM, 0, HEIGHT), approach=(1, 0, 0),
        extent=Extent.segment(0.03, axis=(0, 1, 0)), tilt_axis=(0, 1, 0), tilt_angle=1.9,
    )
    model.interaction(
        "pick_up", "pick", "glass", point=(0, -(R_BASE + R_RIM) / 2, HEIGHT / 2),
        approach=(0, 1, 0),
    )
    model.add_liquid("water", "glass", volume=WATER_ML * 1e-6)
    # The water stays in while the glass is carried and pours out when it tips.
    model.action_tests("liquid_carry_pour")
    model.rotational_symmetry("continuous")
    return model


def run_tests() -> TestReport:
    ctx = TestContext(object_model)
    glass = object_model.get_part("glass")
    (water,) = object_model.liquids
    ctx.check("water_in_glass", water.container == "glass" and water.volume == WATER_ML * 1e-6)
    aabb = ctx.part_world_aabb(glass)
    ctx.check("glass_height", aabb is not None and abs(aabb[1][2] - HEIGHT) < 1e-3, f"{aabb!r}")
    # A tumbler holds 300-400 ml; 250 ml leaves the surface well below the rim.
    capacity_ml = cavity_capacity() * 1e6
    ctx.check("tumbler_capacity", 300 < capacity_ml < 400, f"{capacity_ml:.0f} ml")
    ctx.check("water_below_rim", WATER_ML < 0.8 * capacity_ml)
    ctx.check("empty_glass_mass", 0.15 < glass_mass() < 0.40, f"{glass_mass():.3f} kg")
    return ctx.report()


object_model = build_object_model()
```
