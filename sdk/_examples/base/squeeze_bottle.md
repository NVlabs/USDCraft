---
title: 'Squeeze Bottle'
description: 'A 250 ml LDPE sauce bottle as a dynamic surface shell of its 0.8 mm wall with a rigid flip cap: a gripper squeezes it and it springs back.'
tags:
  - sdk
  - base sdk
  - dynamic
  - surface deformable
  - shell
  - hollow
  - container
  - bottle
  - squeeze
  - carton
---
# Squeeze bottle

A squeeze bottle is a thin wall around air. Its wall is one dynamic surface at the wall's
thickness and material, bending as a plate, and its flip cap is a rigid Part sleeved over the
neck and fixed to the wall. The SDK sees that the wall holds its own shape and gives it the PhysX
solver iterations a stiff shell needs.

```python
import math

from sdk import (
    ArticulatedObject, ArticulationType, BaseMode, BodyModel, Cylinder, Inertial, MeshGeometry,
    NewtonSurfaceProperties, Origin, PhysxSurfaceProperties, RigidBodyProperties,
    SurfaceDeformableProperties, TestContext, TestReport, TextureCanvas, mesh_from_geometry,
)

RADIUS, BODY_TOP, SHOULDER_TOP, NECK_RADIUS, NECK_TOP = 0.028, 0.135, 0.155, 0.012, 0.168  # m
WALL = 0.0008  # m, blow-moulded LDPE
LDPE_E, LDPE_NU, LDPE_DENSITY = 2.5e8, 0.42, 920.0  # Pa, -, kg/m3
EDGE = 0.005  # m, simulation edge length
CAP_RADIUS, CAP_HEIGHT = 0.0155, 0.024  # m


def wall_surface():
    """Middle surface of the wall: flat base, straight side, shoulder cone, neck open at the top."""
    profile = [(RADIUS * i / 6, 0.0) for i in range(1, 7)]
    profile += [(RADIUS, BODY_TOP * i / 27) for i in range(1, 28)]
    profile += [(RADIUS + (NECK_RADIUS - RADIUS) * i / 5,
                 BODY_TOP + (SHOULDER_TOP - BODY_TOP) * i / 5) for i in range(1, 6)]
    profile += [(NECK_RADIUS, SHOULDER_TOP + (NECK_TOP - SHOULDER_TOP) * i / 3)
                for i in range(1, 4)]
    sides = round(2 * math.pi * RADIUS / EDGE)
    vertices, rings = [(0.0, 0.0, 0.0)], []
    for r, z in profile:
        rings.append(list(range(len(vertices), len(vertices) + sides)))
        angles = [2 * math.pi * k / sides for k in range(sides)]
        vertices += [(r * math.cos(a), r * math.sin(a), z) for a in angles]
    faces = [(0, rings[0][(k + 1) % sides], rings[0][k]) for k in range(sides)]  # base, facing -Z
    for low, high in zip(rings[:-1], rings[1:]):
        for k in range(sides):
            a, b, c, d = low[k], low[(k + 1) % sides], high[(k + 1) % sides], high[k]
            faces += [(a, b, c), (a, c, d)]
    return MeshGeometry(vertices=vertices, faces=faces)


def build_object_model():
    model = ArticulatedObject("squeeze_bottle", base_mode=BaseMode.FLOATING)
    model.meta["mode"] = "articulated"
    rigidity = LDPE_E * WALL**3 / (12 * (1 - LDPE_NU**2))  # N*m, a solid wall bends as a plate
    wall = model.part(
        "wall", body_model=BodyModel.SURFACE_DEFORMABLE,
        surface_deformable=SurfaceDeformableProperties(
            thickness=WALL, density=LDPE_DENSITY, youngs_modulus=LDPE_E, poissons_ratio=LDPE_NU,
            provenance="assumed",
            physx=PhysxSurfaceProperties(
                bend_stiffness=rigidity / WALL**3, elasticity_damping=0.005, bend_damping=0.0,
                static_friction=0.4, dynamic_friction=0.4,
                rest_offset=0.25 * EDGE, contact_offset=0.35 * EDGE),
            newton=NewtonSurfaceProperties(
                tri_ke=LDPE_E * WALL / (2 * (1 + LDPE_NU)),
                tri_ka=LDPE_E * WALL * LDPE_NU / (1 - LDPE_NU**2), tri_kd=0.0,
                edge_ke=3 * rigidity / EDGE, edge_kd=0.001, particle_radius=0.25 * EDGE,
                contact_ke=1000.0, contact_kd=0.1, friction=0.4),
        ),
    )
    wall.visual(mesh_from_geometry(wall_surface(), "bottle_wall"),
                material=model.material("yellow_ldpe", rgba=(0.92, 0.82, 0.18, 1.0),
                                        roughness=0.45))
    # The printed label is a decal of the wall itself, so it bends with the squeezed wall.
    label = TextureCanvas(512, 256, background=(0.97, 0.95, 0.9, 1.0))
    label.rect((0.08, 0.3, 0.84, 0.4), fill=(0.75, 0.1, 0.1, 1.0))
    wall.decal(label, width=2 * math.pi * RADIUS * 0.6, height=0.06, curvature_radius=RADIUS,
               origin=Origin(xyz=(0.0, 0.0, 0.07)), name="label")

    # The cap sleeves the neck's top and closes 4 mm above the opening.
    model.physics_material("pp", static_friction=0.4, dynamic_friction=0.3, restitution=0.05)
    shell = Cylinder(radius=CAP_RADIUS, length=CAP_HEIGHT)
    centre = Origin(xyz=(0.0, 0.0, NECK_TOP + 0.004 - CAP_HEIGHT / 2))
    cap = model.part("cap", inertial=Inertial.from_geometry(shell, mass=0.008, origin=centre),
                     rigid_body=RigidBodyProperties(physics_material="pp"))
    cap.visual(shell, origin=centre, name="cap",
               material=model.material("red_pp", rgba=(0.8, 0.1, 0.1, 1.0), roughness=0.5))
    model.articulation("cap_on_neck", ArticulationType.FIXED, wall, cap)
    model.interaction("pick_up", "pick", wall, point=(0.0, -RADIUS, BODY_TOP / 2),
                      approach=(0.0, 1.0, 0.0))
    return model


object_model = build_object_model()


def run_tests() -> TestReport:
    ctx = TestContext(object_model)
    ctx.allow_overlap("wall", "cap", reason="the cap is sleeved over the neck")
    low, high = ctx.part_world_aabb("wall")
    ctx.check("bottle about 17 cm tall", 0.15 < high[2] - low[2] < 0.19)
    return ctx.report()
```

The label, like any print, sticker or patch on the wall, is a `collidable=False` Mesh visual of
the wall Part (`decal` makes one): it is skinned onto the simulated wall and dents with it. On the
cap or a collar it would stay rigid while the wall under it is squeezed, and the compile warns
about such a visual. The wall is open at the neck and the cap closes it; a carton is a closed box surface with welded
edges and no cap. `compile_report.json` → `metrics.surface_deformables[].diagnostics.physx_solver`
shows the wall's gravity-bending length (about 120 mm here) against its 168 mm height and the
128 solver iterations chosen for it. Squeezed by a fifth of its width in Isaac Sim, this bottle
pushes back with about 4.5 N and springs back to its shape when released.

A pump or trigger head goes on the same wall through a rigid collar: the collar is the Part
sleeved over the neck's top and `FIXED` to the wall, exactly like the cap above, and the moving
head is an ordinary rigid child of the collar. A pump's stem and actuator is a `PRISMATIC` child
along the neck axis, its stroke as limits and its return spring as a `PassiveJointSpring`; a
spray trigger is a `REVOLUTE` child about its pivot pin, with the nozzle on the collar or the
shroud. Joints between rigid Parts behave as on any rigid asset; only the collar touches the
dynamic wall.

```python
collar = model.part("collar", inertial=..., rigid_body=...)  # sleeved over the neck's top
model.articulation("collar_on_neck", ArticulationType.FIXED, wall, collar)
model.articulation("pump_stroke", ArticulationType.PRISMATIC, collar, pump,
                   origin=Origin(xyz=(0.0, 0.0, NECK_TOP + 0.004)), axis=(0.0, 0.0, 1.0),
                   motion_limits=MotionLimits(effort=20.0, velocity=0.2, lower=-0.006, upper=0.0),
                   motion_properties=MotionProperties(damping=2.0, friction=0.0),
                   passive_spring=PassiveJointSpring(stiffness=300.0, reference=0.0))
```
