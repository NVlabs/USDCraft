---
title: 'Rubber Band'
description: 'A #33 office rubber band as a narrow dynamic surface strip of natural rubber: it drops, and grips an object it is stretched around.'
tags:
  - sdk
  - base sdk
  - dynamic
  - surface deformable
  - elastic
  - band
  - loop
  - rubber band
  - hair tie
---
# Rubber band

A rubber band is a closed strip of rubber, 3 mm wide and 0.8 mm thick. It is one dynamic surface:
a cylindrical strip at the band's width around its rest circumference, two rows of triangles
across and about 1.5 mm around, at the rubber's thickness and material, bending as a plate.

```python
import math

from sdk import (
    ArticulatedObject, BaseMode, BodyModel, MeshGeometry, NewtonSurfaceProperties,
    PhysxSurfaceProperties, SurfaceDeformableProperties, TestContext, TestReport,
    mesh_from_geometry,
)

CIRCUMFERENCE, WIDTH, THICKNESS = 0.178, 0.003, 0.0008  # m, a #33 band laid flat is 89 mm
RUBBER_E, RUBBER_NU, RUBBER_DENSITY = 1.5e6, 0.45, 1100.0  # Pa, -, kg/m3, natural rubber
SIDES, ROWS = 120, 2  # triangles around and rows across the width
EDGE = max(CIRCUMFERENCE / SIDES, WIDTH / ROWS)  # m, longest simulation edge


def band_surface():
    """Middle surface: rings from the lower to the upper edge around +Z, open at both edges."""
    radius = CIRCUMFERENCE / (2 * math.pi)
    vertices = [
        (radius * math.cos(2 * math.pi * k / SIDES), radius * math.sin(2 * math.pi * k / SIDES),
         WIDTH * j / ROWS)
        for j in range(ROWS + 1) for k in range(SIDES)
    ]
    faces = []
    for j in range(ROWS):
        for k in range(SIDES):
            a, b = j * SIDES + k, j * SIDES + (k + 1) % SIDES
            faces += [(a, b, b + SIDES), (a, b + SIDES, a + SIDES)]
    return MeshGeometry(vertices=vertices, faces=faces)


def build_object_model():
    model = ArticulatedObject("rubber_band", base_mode=BaseMode.FLOATING)
    model.meta["mode"] = "static"
    rigidity = RUBBER_E * THICKNESS**3 / (12 * (1 - RUBBER_NU**2))  # N*m, plate bending
    band = model.part(
        "band", body_model=BodyModel.SURFACE_DEFORMABLE,
        surface_deformable=SurfaceDeformableProperties(
            thickness=THICKNESS, density=RUBBER_DENSITY, youngs_modulus=RUBBER_E,
            poissons_ratio=RUBBER_NU, provenance="assumed",
            physx=PhysxSurfaceProperties(
                bend_stiffness=rigidity / THICKNESS**3, elasticity_damping=0.005,
                bend_damping=0.0, static_friction=0.8, dynamic_friction=0.8,
                rest_offset=0.25 * EDGE, contact_offset=0.35 * EDGE),
            newton=NewtonSurfaceProperties(
                tri_ke=RUBBER_E * THICKNESS / (2 * (1 + RUBBER_NU)),
                tri_ka=RUBBER_E * THICKNESS * RUBBER_NU / (1 - RUBBER_NU**2), tri_kd=0.0,
                edge_ke=3 * rigidity / EDGE, edge_kd=0.001, particle_radius=0.25 * EDGE,
                contact_ke=1000.0, contact_kd=0.1, friction=0.8),
        ),
    )
    band.visual(mesh_from_geometry(band_surface(), "band_surface"),
                material=model.material("natural_rubber", rgba=(0.75, 0.45, 0.25, 1.0),
                                        roughness=0.8))
    model.interaction("pick_up", "pick", "band",
                      point=(CIRCUMFERENCE / (2 * math.pi), 0.0, WIDTH / 2),
                      approach=(0.0, 0.0, -1.0))
    model.interaction("stretch_band", "stretch", "band",
                      point=(CIRCUMFERENCE / (2 * math.pi), 0.0, WIDTH / 2),
                      approach=(-1.0, 0.0, 0.0))
    model.action_tests("stretch")
    return model


object_model = build_object_model()


def run_tests() -> TestReport:
    ctx = TestContext(object_model)
    low, high = ctx.part_world_aabb("band")
    ctx.check("band about 57 mm across", 0.05 < high[0] - low[0] < 0.064)
    ctx.check("band 3 mm wide", abs(high[2] - low[2] - WIDTH) < 1e-4)
    return ctx.report()
```

A hair tie is the same strip, 4 mm wide and 2 mm thick at about 0.5 MPa. `compile_report.json` →
`metrics.surface_deformables[].diagnostics.physx_solver` shows the 128 solver iterations chosen
for the strip. In Isaac Sim this band drops and settles at its length without twisting, and
stretched to 1.5 times its length around a post it grips and holds its height; stretched further
between two thin pins it can slip off both.
