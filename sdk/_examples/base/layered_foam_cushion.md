---
title: 'Layered Foam Seat Cushion'
description: 'A 30 cm chair pad of soft memory foam glued onto a firmer base foam: two dynamic volumes of different presets joined by a FIXED deformable attachment.'
tags:
  - sdk
  - base sdk
  - dynamic
  - deformable
  - volume
  - attachment
  - foam
  - cushion
  - layered
  - soft body
---
# Layered foam seat cushion

A chair pad is squashed whenever someone sits on it or a gripper picks it up, and its two foams
give differently: a soft memory-foam top on a firmer base. Each foam is its own
`VOLUME_DEFORMABLE` Part with its own preset, and a `FIXED` articulation glues them. The top
layer is sunk 4 mm into the base where the glue line is, so the attachment pins the nodes on
both sides of it. Masses follow from assumed foam densities.

```python
from sdk import (
    ArticulatedObject, ArticulationType, BaseMode, BodyModel, Origin, RoundedBoxGeometry,
    VolumeDeformableProperties, mesh_from_geometry, TestContext, TestReport,
)

SIDE = 0.30  # m, square pad
TOP_THICKNESS, BASE_THICKNESS = 0.045, 0.025  # m
SUNK = 0.004  # m, top layer sunk into the base along the glue line
CORNER = 0.03  # m, rounded corners seen from above
MEMORY_FOAM_DENSITY, BASE_FOAM_DENSITY = 50.0, 35.0  # kg/m3, assumed polyurethane foams
# 20 cells along the 30 cm side give 15 mm cells: the 25 mm base keeps two cells through its
# thickness, so it bends instead of acting as one stiff slab.
RESOLUTION = 20


def build_object_model():
    model = ArticulatedObject("layered_foam_seat_cushion", base_mode=BaseMode.FLOATING)
    base = model.part(
        "base_foam", body_model=BodyModel.VOLUME_DEFORMABLE,
        volume_deformable=VolumeDeformableProperties.preset(
            "firm_foam", mass=BASE_FOAM_DENSITY * SIDE**2 * BASE_THICKNESS,  # about 79 g
            resolution=RESOLUTION),
    )
    base.visual(
        mesh_from_geometry(RoundedBoxGeometry((SIDE, SIDE, BASE_THICKNESS), CORNER),
                           "base_foam"),
        origin=Origin(xyz=(0.0, 0.0, BASE_THICKNESS / 2)),
        material=model.material("grey_base_foam", rgba=(0.55, 0.56, 0.58, 1.0), roughness=0.95),
        name="base_foam",
    )
    top = model.part(
        "memory_foam", body_model=BodyModel.VOLUME_DEFORMABLE,
        volume_deformable=VolumeDeformableProperties.preset(
            "soft_foam", mass=MEMORY_FOAM_DENSITY * SIDE**2 * TOP_THICKNESS,  # about 0.2 kg
            resolution=RESOLUTION),
    )
    top.visual(
        mesh_from_geometry(RoundedBoxGeometry((SIDE, SIDE, TOP_THICKNESS), CORNER),
                           "memory_foam"),
        origin=Origin(xyz=(0.0, 0.0, BASE_THICKNESS - SUNK + TOP_THICKNESS / 2)),
        material=model.material("cream_memory_foam", rgba=(0.93, 0.89, 0.78, 1.0),
                                roughness=0.95),
        name="memory_foam",
    )
    model.articulation("glue_line", ArticulationType.FIXED, base, top)
    model.interaction("pick_up", "pick", top,
                      point=(SIDE / 2, 0.0, BASE_THICKNESS - SUNK + TOP_THICKNESS / 2),
                      approach=(-1.0, 0.0, 0.0))
    model.feature("cushion_body", "body", "memory_foam", visuals="memory_foam",
                  description="The top foam a hand or seat presses into.")
    return model


object_model = build_object_model()


def run_tests() -> TestReport:
    ctx = TestContext(object_model)
    ctx.allow_overlap("base_foam", "memory_foam", reason="the layers are glued along a 4 mm band")
    base, top = (part.volume_deformable for part in object_model.parts)
    ctx.check("the top foam is softer than the base",
              top.youngs_modulus < base.youngs_modulus)
    ctx.check("assumed masses", abs(base.mass - 0.0788) < 0.001 and abs(top.mass - 0.2025) < 0.001)
    return ctx.report()
```

PhysX pins each layer's simulation nodes that lie within 4 mm of the other layer and switches
off contact between them, so the two foams move as one glued pad while each keeps its own
stiffness. `compile_report.json` → `metrics.deformable_attachments[]` reports the overlapping
vertices. The same pattern joins any two solid soft materials bonded along a face: the scrub
layer of a sponge, the gel layer of an insole, the filling and crust of soft bread. A thin
layer that should bend through its thickness needs at least two simulation cells across it;
make a layer thinner than that a dynamic surface sheet attached to the volume instead.
