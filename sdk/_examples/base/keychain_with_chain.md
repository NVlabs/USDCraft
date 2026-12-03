---
title: 'Keychain With Chain'
description: 'A 9 cm vinyl figure on a short chain with a clasp and key ring: the chain is an add_rod whose end fitting is the clasp, so the hardware falls with gravity.'
tags:
  - sdk
  - base sdk
  - dynamic
  - rod
  - chain
  - keychain
  - key ring
  - bag charm
  - pendant
  - hang
---
# Keychain with chain

A keychain's hardware hangs from the figure on a short chain and falls to one side when the
figure stands or lies down. The chain is an `add_rod` leaving the figure's eyelet; the clasp is
its end fitting and the key ring a rigid Part fixed to the clasp, so the chain's joints and the
hardware move together. The rod's physics stands in for the chain; `RodLinks` only draws it. The
figure is one rigid body.

```python
import math

from sdk import (
    ArticulatedObject, ArticulationType, BaseMode, Box, Inertial, Origin, RigidBodyProperties,
    RodEnd, RodLinks, RodProperties, TorusGeometry, add_rod, estimate_mass_from_density,
    mesh_from_geometry, mesh_from_sdf, sdf_capsule, sdf_ellipsoid, sdf_sphere,
    TestContext, TestReport,
)

VINYL_DENSITY = 1100.0  # kg/m3, assumed moulded vinyl
STEEL_DENSITY = 7800.0  # kg/m3, plated steel hardware
CHAIN_LENGTH = 0.025  # m, eyelet to clasp
CHAIN_RADIUS = 0.0015  # m, half the links' outer width
LINK_PITCH, LINK_WIRE = 0.004, 0.0005  # m, link spacing and wire radius
RING_RADIUS, RING_WIRE = 0.011, 0.00105  # m, key ring centre line and wire
CLASP_RADIUS, CLASP_WIRE = 0.009, 0.0012  # m, clasp loop


def figure_surface():
    torso = sdf_ellipsoid((0.025, 0.020, 0.030)).translate(0, 0, 0.034)
    head = sdf_sphere(0.024).translate(0, 0, 0.068)
    arms = sdf_capsule(0.016, 0.007).rotate_y(0.5).translate(0.026, 0, 0.046).union(
        sdf_capsule(0.016, 0.007).rotate_y(-0.5).translate(-0.026, 0, 0.046))
    legs = sdf_capsule(0.012, 0.009).translate(0.013, 0, 0.010).union(
        sdf_capsule(0.012, 0.009).translate(-0.013, 0, 0.010))
    body = torso.smooth_union(head, 0.010).smooth_union(arms, 0.005).smooth_union(legs, 0.005)
    return mesh_from_sdf(body, edge_length=0.003)


def ring_mass(radius, wire):
    return STEEL_DENSITY * 2 * math.pi**2 * radius * wire**2  # torus volume times density


def build_object_model():
    model = ArticulatedObject("keychain_with_chain", base_mode=BaseMode.FLOATING)
    model.meta["mode"] = "articulated"
    model.physics_material("vinyl", static_friction=0.5, dynamic_friction=0.35, restitution=0.03)
    model.physics_material("plated_steel", static_friction=0.25, dynamic_friction=0.18,
                           restitution=0.02)
    vinyl = model.material("yellow_vinyl", rgba=(0.86, 0.64, 0.05, 1.0), roughness=0.6)
    plating = model.material("gold_plating", rgba=(0.75, 0.6, 0.2, 1.0), metallic=0.8,
                             roughness=0.3)

    surface = figure_surface()
    top = max(vertex[2] for vertex in surface.vertices)
    envelope = Box((0.05, 0.04, top))
    figure = model.part(
        "figure",
        inertial=Inertial.from_geometry(
            envelope, mass=estimate_mass_from_density(envelope, VINYL_DENSITY, fill_fraction=0.35),
            origin=Origin(xyz=(0.0, 0.0, top / 2))),
        rigid_body=RigidBodyProperties(physics_material="vinyl"),
    )
    figure.visual(mesh_from_geometry(surface, "figure_surface"), material=vinyl, name="figure")

    # The clasp is the chain's end fitting: its frame has the origin where the chain enters and
    # +Z pointing back along the chain, so the clasp loop lies along -Z.
    clasp = model.part(
        "clasp",
        inertial=Inertial.from_geometry(
            Box((2 * CLASP_RADIUS, 2 * CLASP_WIRE, 2 * CLASP_RADIUS)),
            mass=ring_mass(CLASP_RADIUS, CLASP_WIRE), origin=Origin(xyz=(0.0, 0.0, -CLASP_RADIUS))),
        rigid_body=RigidBodyProperties(physics_material="plated_steel"),
    )
    clasp.visual(mesh_from_geometry(TorusGeometry(CLASP_RADIUS, CLASP_WIRE), "clasp_loop"),
                 origin=Origin(xyz=(0.0, 0.0, -CLASP_RADIUS), rpy=(math.pi / 2, 0.0, 0.0)),
                 material=plating, name="clasp_loop")
    # The key ring runs through the clasp loop, fixed to it.
    ring_centre = (RING_RADIUS, 0.0, -2 * CLASP_RADIUS)
    key_ring = model.part(
        "key_ring",
        inertial=Inertial.from_geometry(
            Box((2 * RING_RADIUS, 2 * RING_WIRE, 2 * RING_RADIUS)),
            mass=ring_mass(RING_RADIUS, RING_WIRE), origin=Origin(xyz=ring_centre)),
        rigid_body=RigidBodyProperties(physics_material="plated_steel"),
    )
    key_ring.visual(mesh_from_geometry(TorusGeometry(RING_RADIUS, RING_WIRE), "key_ring"),
                    origin=Origin(xyz=ring_centre, rpy=(math.pi / 2, 0.0, 0.0)),
                    material=plating, name="key_ring")
    model.articulation("ring_through_clasp", ArticulationType.FIXED, clasp, key_ring)

    # A curb chain bends freely: a limp rod of the chain's mass per metre.
    eyelet = Origin(xyz=(0.0, 0.0, top - 0.001))  # moulded 1 mm into the head
    chain = RodProperties(
        radius=CHAIN_RADIUS,
        # kg/m: one oval link of 1 mm steel wire, about 11 mm long, per 4 mm pitch
        linear_density=STEEL_DENSITY * math.pi * LINK_WIRE**2 * 0.011 / LINK_PITCH,
        bending_stiffness=1.0e6 * math.pi * CHAIN_RADIUS**4 / 4,  # EI for an assumed E of 1 MPa
        provenance="assumed",
    )
    add_rod(model, "chain", centerline=[eyelet.xyz, (0.0, 0.0, top - 0.001 + CHAIN_LENGTH)],
            props=chain, start=RodEnd(figure, exit=eyelet), end=RodEnd(clasp),
            material=plating, physics_material="plated_steel",
            links=RodLinks(pitch=LINK_PITCH, wire_radius=LINK_WIRE))

    model.interaction("pick_up", "pick", figure, point=(0.0, -0.020, 0.034),
                      approach=(0.0, 1.0, 0.0))
    model.feature("figure_body", "body", figure, visuals="figure")
    return model


object_model = build_object_model()


def run_tests() -> TestReport:
    ctx = TestContext(object_model)
    ctx.allow_overlap("clasp", "key_ring", reason="the key ring runs through the clasp loop")
    ctx.check("chain is a rod", any(p.name.startswith("chain_segment") for p in object_model.parts))
    return ctx.report()
```

`RodLinks` renders the rod as interlocking oval links, each moving with the segment under it;
without it the rod renders as a smooth tube. The key ring declares no `hang`: hung from a hook by
that ring, the figure would hang on the rod, which falls or diverges within seconds in PhysX at
120 Hz. A ring on the figure itself declares `hang` (`dynamic_volume_keychain.md`). A figure made squeezable as a dynamic volume cannot be a rod's start fitting: give it
a rigid eyelet joined by a `FIXED` deformable attachment (`dynamic_volume_keychain.md`) and start
the rod there.
