---
title: 'Dynamic Volume Keychain Figure'
description: 'A 9 cm squeezable silicone figure with a metal key ring: a dynamic volume and a rigid fitting joined by a FIXED deformable attachment whose stem is sunk into the head.'
tags:
  - sdk
  - base sdk
  - dynamic
  - deformable
  - volume
  - attachment
  - keychain
  - key ring
  - bag charm
  - silicone
  - sdf
---
# Dynamic volume keychain figure

A 9 cm silicone figure on a key ring is squeezed in the hand and hung from a hook, so the figure
is a dynamic volume and the key ring a rigid Part. A `FIXED` articulation joins them; the ring's
stem is sunk 10 mm into the head, where the real ring is moulded in, so the attachment pins the
silicone around it. The figure's mass follows from an assumed silicone density.

```python
import math

from sdk import (
    ArticulatedObject, ArticulationType, BaseMode, BodyModel, Box, Inertial, Origin,
    RigidBodyProperties, TorusGeometry, VolumeDeformableProperties, estimate_mass_from_density,
    mesh_from_geometry, mesh_from_sdf, sdf_capsule, sdf_ellipsoid, sdf_sphere,
    TestContext, TestReport,
)

SILICONE_DENSITY = 1100.0  # kg/m3, assumed solid silicone rubber
STEEL_DENSITY = 7800.0  # kg/m3, plated steel ring
RING_RADIUS, WIRE_RADIUS = 0.012, 0.0018  # m, ring centre line and wire
STEM = (0.008, 0.008, 0.014)  # m; 10 mm of it is sunk into the head
SUNK = 0.010


def figure_surface():
    torso = sdf_ellipsoid((0.025, 0.020, 0.030)).translate(0, 0, 0.034)
    head = sdf_sphere(0.024).translate(0, 0, 0.068)
    arms = sdf_capsule(0.016, 0.007).rotate_y(0.5).translate(0.026, 0, 0.046).union(
        sdf_capsule(0.016, 0.007).rotate_y(-0.5).translate(-0.026, 0, 0.046))
    legs = sdf_capsule(0.012, 0.009).translate(0.013, 0, 0.010).union(
        sdf_capsule(0.012, 0.009).translate(-0.013, 0, 0.010))
    body = torso.smooth_union(head, 0.010).smooth_union(arms, 0.005).smooth_union(legs, 0.005)
    # A closed SDF mesh, dense enough to look smooth while it deforms.
    return mesh_from_sdf(body, edge_length=0.003)


def build_object_model():
    model = ArticulatedObject("silicone_keychain_figure", base_mode=BaseMode.FLOATING)
    model.meta["mode"] = "static"
    surface = figure_surface()
    top = max(vertex[2] for vertex in surface.vertices)
    # Torso and head ellipsoids; the limbs add about as much as the smooth unions remove.
    volume = 4.0 / 3.0 * math.pi * (0.025 * 0.020 * 0.030 + 0.024**3)
    figure = model.part(
        "figure", body_model=BodyModel.VOLUME_DEFORMABLE,
        volume_deformable=VolumeDeformableProperties.preset(
            "rubber", mass=SILICONE_DENSITY * volume),  # about 0.13 kg
    )
    silicone = model.material("silicone_yellow", rgba=(0.86, 0.64, 0.05, 1.0), roughness=0.6)
    plating = model.material("gold_plating", rgba=(0.75, 0.6, 0.2, 1.0), metallic=0.8,
                             roughness=0.3)
    figure.visual(mesh_from_geometry(surface, "figure_surface"), material=silicone,
                  name="figure")

    model.physics_material("plated_steel", static_friction=0.25, dynamic_friction=0.18,
                           restitution=0.02)
    ring_z = top + (STEM[2] - SUNK) + RING_RADIUS + WIRE_RADIUS
    stem = Box(STEM)
    ring_mass = STEEL_DENSITY * 2 * math.pi**2 * RING_RADIUS * WIRE_RADIUS**2
    key_ring = model.part(
        "key_ring",
        inertial=Inertial.from_geometry(
            Box((2 * RING_RADIUS, 2 * WIRE_RADIUS, 2 * RING_RADIUS + STEM[2])),
            mass=ring_mass + estimate_mass_from_density(stem, STEEL_DENSITY),
            origin=Origin(xyz=(0.0, 0.0, ring_z - STEM[2] / 2)),
        ),
        rigid_body=RigidBodyProperties(physics_material="plated_steel"),
    )
    # The ring stands in the XZ plane so a hook along Y passes through it.
    key_ring.visual(
        mesh_from_geometry(TorusGeometry(RING_RADIUS, WIRE_RADIUS, radial_segments=12,
                                         tubular_segments=48), "key_ring"),
        origin=Origin(xyz=(0.0, 0.0, ring_z), rpy=(math.pi / 2, 0.0, 0.0)),
        material=plating, name="ring",
    )
    key_ring.visual(stem, origin=Origin(xyz=(0.0, 0.0, top - SUNK + STEM[2] / 2)),
                    material=plating, name="stem")
    model.articulation("ring_mount", ArticulationType.FIXED, figure, key_ring)

    model.interaction("pick_up", "pick", figure, point=(0.0, -0.020, 0.034),
                      approach=(0.0, 1.0, 0.0))
    model.interaction("hang", "hang", key_ring,
                      point=(0.0, 0.0, ring_z + RING_RADIUS - WIRE_RADIUS),
                      approach=(0.0, 1.0, 0.0))
    model.feature("figure_body", "body", figure, visuals="figure",
                  description="The squeezable silicone figure, held in one hand.")
    return model


object_model = build_object_model()


def run_tests() -> TestReport:
    ctx = TestContext(object_model)
    ctx.allow_overlap("figure", "key_ring", reason="the ring's stem is moulded into the head")
    props = object_model.parts[0].volume_deformable
    ctx.check("rubber preset", props.youngs_modulus == 1.0e6)
    ctx.check("assumed silicone mass is about 0.13 kg", abs(props.mass - 0.133) < 0.005)
    return ctx.report()
```

The figure pins to the ring at every simulation node within 4 mm of the stem;
`compile_report.json` → `metrics.deformable_attachments[]` reports the overlapping vertices.
Keep the stem sunk well into the volume: a ring that only rests on the head pins a handful of
nodes and the figure stretches away from it when hung. The ring and figure do not collide with
each other. A clip on a cloth edge is joined the same way, with the jaw closed around the edge.
