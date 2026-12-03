---
title: 'Dynamic Volume Stress Ball'
description: 'A 7 cm foam stress ball simulated as a squeezable PhysX volume: one closed SDF mesh, a material preset, mass from density, and a body feature.'
tags:
  - sdk
  - base sdk
  - dynamic
  - deformable
  - volume
  - soft body
  - foam
  - stress ball
  - sponge
  - sdf
---
# Dynamic volume stress ball

A 70 mm foam stress ball is squeezed in normal use, so it is a dynamic volume: one
`VOLUME_DEFORMABLE` Part whose one collidable closed Mesh visual is both the rendered surface and
the source PhysX builds the simulation from. The material comes from the `firm_foam` preset; the
mass follows from an assumed foam density.

```python
import math

from sdk import (
    ArticulatedObject, BaseMode, BodyModel, VolumeDeformableProperties,
    mesh_from_geometry, mesh_from_sdf, sdf_sphere, TestContext, TestReport,
)

RADIUS = 0.035  # m, a 70 mm stress ball
FOAM_DENSITY = 300.0  # kg/m3, assumed polyurethane foam


def build_object_model():
    model = ArticulatedObject("stress_ball", base_mode=BaseMode.FLOATING)
    mass = FOAM_DENSITY * 4.0 / 3.0 * math.pi * RADIUS**3  # about 54 g
    ball = model.part(
        "ball", body_model=BodyModel.VOLUME_DEFORMABLE,
        volume_deformable=VolumeDeformableProperties.preset("firm_foam", mass=mass),
    )
    foam = model.material("blue_foam", rgba=(0.12, 0.42, 0.85, 1.0), roughness=0.9)
    # An SDF mesh is closed and outward-facing, as a dynamic volume requires. Keep it dense
    # enough to look round: it is what renders while the ball deforms.
    surface = mesh_from_sdf(sdf_sphere(RADIUS), edge_length=0.002)
    ball.visual(mesh_from_geometry(surface, "stress_ball_surface"), material=foam, name="ball")
    model.interaction("pick_up", "pick", "ball", point=(0.0, 0.0, RADIUS),
                      approach=(0.0, 0.0, -1.0))
    model.feature("ball_body", "body", "ball", visuals="ball",
                  description="The whole foam ball, squeezed in one hand.")
    model.action_tests("squeeze")
    return model


object_model = build_object_model()


def run_tests() -> TestReport:
    ctx = TestContext(object_model)
    props = object_model.parts[0].volume_deformable
    ctx.check("firm foam preset", props.youngs_modulus == 5.0e5 and props.poissons_ratio == 0.45)
    ctx.check("assumed foam mass is about 54 g", abs(props.mass - 0.0539) < 0.001)
    return ctx.report()
```

PhysX builds a hexahedral grid of `resolution` cells along the longest side (default 10, here
7 mm) and a collision mesh that follows the surface, and the rendered mesh deforms with them.
Keep the default resolution: finer grids settle slowly on a curved contact. The ball is free;
the feature marks what a hand holds, not an attachment. Choose the
preset by material (`soft_foam` for a kitchen sponge block, `firm_foam` for a stress ball,
`dough`, `rubber`, `stuffed` for a stuffed toy, plush doll or cushion) and change a single
field only for a stated reason. A printed logo or seam on the ball would be a further `collidable=False`
Mesh visual lying on the surface: it deforms with the ball and adds no contact. Newton and URDF keep the ball's rest shape.
