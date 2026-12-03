---
title: 'Storage Chest with Gas Strut Lid'
description: 'Closed rigid mechanism: a lid hinged to a chest and held by a gas strut whose cylinder pivots on the chest wall, rod slides in the cylinder and rod eye is pinned to the lid with close_loop.'
tags:
  - sdk
  - base sdk
  - simulator ready
  - closed loop
  - close_loop
  - linkage
  - four-bar
  - gas strut
  - gas spring
  - hydraulic ram
  - piston
  - lid stay
  - toggle clamp
  - locking pliers
  - scissor
  - scissor lift
  - push rod
  - pedal bin lid
  - connecting rod
  - crank
  - rocker
  - chest
  - revolute joint
  - prismatic joint
---
# Storage Chest with Gas Strut Lid

A closed rigid mechanism keeps its links in the Part tree and closes the loop with one
`close_loop` joint. Here the tree is chest -> lid (the hinge the user operates), chest ->
cylinder (its wall pivot) and cylinder -> rod (the slide); `close_loop` pins the rod eye to the
lid bracket. Four bodies and four one-axis joints in one plane leave one motion: opening the lid
swings the cylinder and extends the rod. The same pattern closes a four-bar, a toggle clamp's
link or a scissor pair.

The strut's travel and the cylinder's swing are derived from the lid's opening angle, so the
rest pose is a pose of the real mechanism and every joint's range covers the motion the loop
asks of it. The lid hinge carries the range, friction and hold; the strut adds its damping.

```python
from __future__ import annotations

import math

from sdk import (
    ArticulatedObject,
    ArticulationType,
    BaseMode,
    Box,
    Cylinder,
    Inertial,
    MotionLimits,
    MotionProperties,
    Origin,
    PhysxJointFriction,
    RigidBodyProperties,
    TestContext,
    TestReport,
    estimate_mass_from_density,
)

LENGTH, WIDTH, HEIGHT, WALL = 0.60, 0.40, 0.40, 0.012
LID_THICKNESS = 0.015
LID_OPEN = math.radians(80.0)
WOOD = 600.0
STEEL = 7800.0
STRUT_Y = WIDTH / 2 - WALL - 0.02  # in front of the right wall's inner face
HINGE = (-LENGTH / 2, 0.0, HEIGHT)  # back top edge; the lid extends along +x
CYLINDER_PIVOT = (-0.20, STRUT_Y, 0.12)  # bracket on the right wall
LID_PIN = (0.18, STRUT_Y, -0.02)  # lid bracket below the lid, in the lid frame


def lid_point(angle: float, point: tuple[float, float, float]) -> tuple[float, float, float]:
    """A lid-frame point in the chest frame with the lid opened ``angle`` about -y."""

    x, y, z = point
    c, s = math.cos(angle), math.sin(angle)
    return (HINGE[0] + c * x - s * z, HINGE[1] + y, HINGE[2] + s * x + c * z)


def strut(angle: float) -> tuple[float, float]:
    """Strut length and pitch from +z (about +y) with the lid opened ``angle``."""

    pin = lid_point(angle, LID_PIN)
    dx, dz = pin[0] - CYLINDER_PIVOT[0], pin[2] - CYLINDER_PIVOT[2]
    return math.hypot(dx, dz), math.atan2(dx, dz)


REST_LENGTH, REST_PITCH = strut(0.0)
OPEN_LENGTH, OPEN_PITCH = strut(LID_OPEN)
ROD_AXIS = (math.sin(REST_PITCH), 0.0, math.cos(REST_PITCH))  # cylinder frame, at rest
CYLINDER_LENGTH = 0.16


def build_object_model() -> ArticulatedObject:
    model = ArticulatedObject("storage_chest_with_gas_strut_lid", base_mode=BaseMode.FLOATING)
    model.meta["mode"] = "articulated"
    wood = model.material("oak", rgba=(0.62, 0.45, 0.28, 1.0), roughness=0.6)
    steel = model.material("zinc_steel", rgba=(0.72, 0.73, 0.75, 1.0), metallic=0.9, roughness=0.35)
    model.physics_material("oak_contact", static_friction=0.5, dynamic_friction=0.4, density=WOOD)
    model.physics_material(
        "steel_contact", static_friction=0.4, dynamic_friction=0.3, density=STEEL
    )
    oak_body = RigidBodyProperties(physics_material="oak_contact")
    steel_body = RigidBodyProperties(physics_material="steel_contact")

    walls = [
        (Box((LENGTH, WALL, HEIGHT)), (0.0, -WIDTH / 2 + WALL / 2, HEIGHT / 2)),
        (Box((LENGTH, WALL, HEIGHT)), (0.0, WIDTH / 2 - WALL / 2, HEIGHT / 2)),
        (Box((WALL, WIDTH - 2 * WALL, HEIGHT)), (-LENGTH / 2 + WALL / 2, 0.0, HEIGHT / 2)),
        (Box((WALL, WIDTH - 2 * WALL, HEIGHT)), (LENGTH / 2 - WALL / 2, 0.0, HEIGHT / 2)),
        (Box((LENGTH - 2 * WALL, WIDTH - 2 * WALL, WALL)), (0.0, 0.0, WALL / 2)),
    ]
    chest_mass = sum(estimate_mass_from_density(box, WOOD) for box, _ in walls)
    chest = model.part(
        "chest",
        inertial=Inertial.from_geometry(
            Box((LENGTH, WIDTH, HEIGHT)), mass=chest_mass, origin=Origin(xyz=(0, 0, HEIGHT / 2))
        ),
        rigid_body=oak_body,
    )
    for i, (box, xyz) in enumerate(walls):
        chest.visual(box, origin=Origin(xyz=xyz), material=wood, name=f"panel_{i}")
    # The cylinder's pivot bracket, from the right wall to the pivot.
    bracket_depth = WIDTH / 2 - WALL - CYLINDER_PIVOT[1]
    chest.visual(
        Box((0.03, bracket_depth, 0.03)),
        origin=Origin(
            xyz=(CYLINDER_PIVOT[0], CYLINDER_PIVOT[1] + bracket_depth / 2, CYLINDER_PIVOT[2])
        ),
        material=steel,
        name="cylinder_bracket",
    )

    lid_box = Box((LENGTH, WIDTH, LID_THICKNESS))
    lid = model.part(
        "lid",
        inertial=Inertial.from_geometry(
            lid_box,
            mass=estimate_mass_from_density(lid_box, WOOD),
            origin=Origin(xyz=(LENGTH / 2, 0.0, LID_THICKNESS / 2)),
        ),
        rigid_body=oak_body,
    )
    lid.visual(
        lid_box,
        origin=Origin(xyz=(LENGTH / 2, 0.0, LID_THICKNESS / 2)),
        material=wood,
        name="lid_panel",
    )
    lid.visual(
        Box((0.03, 0.012, abs(LID_PIN[2]) + 0.012)),
        origin=Origin(xyz=(LID_PIN[0], LID_PIN[1] + 0.016, LID_PIN[2] / 2)),
        material=steel,
        name="lid_bracket",
    )

    # Cylinder and rod frames sit on the wall pivot; their visuals lie along the strut at rest.
    along = Origin(rpy=(0.0, REST_PITCH, 0.0))
    cylinder_tube = Cylinder(radius=0.011, length=CYLINDER_LENGTH)
    cylinder = model.part(
        "strut_cylinder",
        inertial=Inertial.from_geometry(
            cylinder_tube,
            # A 1 mm steel wall: about a fifth of the solid tube.
            mass=estimate_mass_from_density(cylinder_tube, STEEL, fill_fraction=0.2),
            origin=along,
        ),
        rigid_body=steel_body,
    )
    cylinder.visual(
        cylinder_tube,
        origin=Origin(xyz=tuple(v * CYLINDER_LENGTH / 2 for v in ROD_AXIS), rpy=along.rpy),
        material=steel,
        name="cylinder_tube",
    )
    # The rod runs from inside the cylinder, near the pivot, to its eye.
    rod_length = REST_LENGTH - 0.01
    rod_shape = Cylinder(radius=0.004, length=rod_length)
    rod = model.part(
        "strut_rod",
        inertial=Inertial.from_geometry(
            rod_shape, mass=estimate_mass_from_density(rod_shape, STEEL), origin=along
        ),
        rigid_body=steel_body,
    )
    rod.visual(
        rod_shape,
        origin=Origin(xyz=tuple(v * (0.01 + rod_length / 2) for v in ROD_AXIS), rpy=along.rpy),
        material=steel,
        name="rod",
    )
    rod.visual(
        Cylinder(radius=0.008, length=0.01),
        origin=Origin(xyz=tuple(v * REST_LENGTH for v in ROD_AXIS), rpy=(math.pi / 2, 0.0, 0.0)),
        material=steel,
        name="rod_eye",
    )

    hold = PhysxJointFriction.from_breakaway_effort(1.5, dynamic_ratio=0.8)
    hinge = model.articulation(
        "lid_hinge",
        ArticulationType.REVOLUTE,
        chest,
        lid,
        origin=Origin(xyz=HINGE),
        axis=(0.0, -1.0, 0.0),
        motion_limits=MotionLimits(effort=20.0, velocity=2.0, lower=0.0, upper=LID_OPEN),
        motion_properties=MotionProperties(damping=0.2, friction=0.5),
        physx_joint_resistance=hold,
    )
    # Closed, the lid rests on the walls; let go open, it settles shut, slowed by the strut.
    hinge.meta["gravity_hold"] = False
    # The loop moves these two joints; their ranges cover what the lid's range asks of them.
    swing = OPEN_PITCH - REST_PITCH
    model.articulation(
        "cylinder_pivot",
        ArticulationType.REVOLUTE,
        chest,
        cylinder,
        origin=Origin(xyz=CYLINDER_PIVOT),
        axis=(0.0, 1.0, 0.0),
        motion_limits=MotionLimits(
            effort=10.0, velocity=3.0, lower=min(0.0, swing) - 0.05, upper=max(0.0, swing) + 0.05
        ),
        motion_properties=MotionProperties(damping=0.01, friction=0.01),
        physx_joint_resistance=PhysxJointFriction.from_breakaway_effort(0.01),
        # A light cylinder in a heavy chest: armature at 1/100 of the chest's inertia.
        physx_armature=0.003,
    )
    model.articulation(
        "strut_slide",
        ArticulationType.PRISMATIC,
        cylinder,
        rod,
        axis=ROD_AXIS,
        motion_limits=MotionLimits(
            effort=200.0, velocity=0.5, lower=-0.005, upper=OPEN_LENGTH - REST_LENGTH + 0.005
        ),
        motion_properties=MotionProperties(damping=40.0, friction=1.0),
        physx_joint_resistance=PhysxJointFriction.from_breakaway_effort(1.0),
    )
    model.close_loop(
        "rod_eye_pin",
        ArticulationType.REVOLUTE,
        rod,
        lid,
        origin=Origin(xyz=tuple(v * REST_LENGTH for v in ROD_AXIS)),
        axis=(0.0, 1.0, 0.0),
    )
    # The lid holds its pose on the strut and swings through its range.
    model.action_tests("gravity_hold", "joint_sweep")
    return model


def run_tests() -> TestReport:
    ctx = TestContext(object_model)
    # Posing the lid hinge moves the strut with it: the rod eye stays on the lid bracket.
    with ctx.pose({"lid_hinge": LID_OPEN}):
        eye = ctx.part_element_world_aabb("strut_rod", elem="rod_eye")
        bracket = ctx.part_element_world_aabb("lid", elem="lid_bracket")
        lid_top = ctx.part_world_aabb("lid")
    pin = lid_point(LID_OPEN, LID_PIN)
    eye_center = tuple((eye[0][i] + eye[1][i]) / 2 for i in range(3))
    ctx.check(
        "rod_eye_follows_the_open_lid",
        all(abs(eye_center[i] - pin[i]) < 0.002 for i in (0, 2)),
        f"eye={eye_center!r} pin={pin!r}",
    )
    ctx.check(
        "lid_bracket_reaches_the_eye",
        bracket[0][2] <= pin[2] + 0.01 and bracket[1][2] >= pin[2] - 0.01,
        f"bracket={bracket!r}",
    )
    ctx.check(
        "lid_opens_upward",
        lid_top[1][2] > HEIGHT + 0.4 * LENGTH,
        f"lid_top={lid_top!r}",
    )
    ctx.allow_overlap(
        "strut_rod",
        "lid",
        reason="The rod eye is pinned through the lid bracket by the loop-closing pin.",
    )
    ctx.allow_overlap(
        "strut_cylinder",
        "chest",
        reason="The cylinder's pivot eye sits on the wall bracket's pin.",
    )
    ctx.allow_overlap("strut_rod", "strut_cylinder", reason="The rod slides inside the cylinder.")
    return ctx.report()


object_model = build_object_model()
```

A four-bar uses the same steps: crank and rocker on their ground pins, the coupler on the
crank, and `close_loop` from the coupler to the rocker at their shared pin. Keep every pin axis
of a planar linkage parallel and at the place the two links meet at rest.
