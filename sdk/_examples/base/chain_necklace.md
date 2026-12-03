---
title: 'Chain Necklace'
description: 'A 45 cm curb chain necklace closed through its clasp: a closed add_rod whose end is its own start Part, so the loop hangs on a hook and lies on a table.'
tags:
  - sdk
  - base sdk
  - dynamic
  - rod
  - chain
  - necklace
  - bracelet
  - closed loop
  - jewellery
  - hang
---
# Chain necklace

A necklace is a closed rod: the chain leaves one side of the clasp, runs around the loop and
returns into the clasp's other side. `add_rod` closes it when `end` names the start Part; `end.exit`
is where the chain returns, in the clasp's frame, with +Z pointing out of the clasp back along the
chain. The rod's physics stands in for the chain and `RodLinks` draws its links.

```python
import math

from sdk import (
    ArticulatedObject, BaseMode, Box, Inertial, Origin, RigidBodyProperties, RodEnd, RodLinks,
    RodProperties, TestContext, TestReport, add_rod,
)

STEEL_DENSITY = 7800.0  # kg/m3, plated steel
LENGTH = 0.45  # m, around the loop including the clasp
CLASP_LENGTH = 0.012  # m, lobster clasp and its jump ring
CHAIN_RADIUS = 0.0015  # m, half the links' outer width
LINK_PITCH, LINK_WIRE = 0.004, 0.0005  # m, link spacing and wire radius
RADIUS = LENGTH / (2 * math.pi)  # m, the loop laid out as a circle
THETA = (CLASP_LENGTH / 2) / RADIUS  # rad, half the arc the clasp takes


def on_loop(theta):
    """The loop in the XZ plane: the clasp at the origin (theta = 0), the centre at +X."""
    return (RADIUS * (1 - math.cos(theta)), 0.0, RADIUS * math.sin(theta))


def build_object_model():
    model = ArticulatedObject("chain_necklace", base_mode=BaseMode.FLOATING)
    model.meta["mode"] = "articulated"
    model.physics_material("plated_steel", static_friction=0.3, dynamic_friction=0.2,
                           restitution=0.02)
    gold = model.material("gold_plating", rgba=(0.78, 0.62, 0.25, 1.0), metallic=0.85,
                          roughness=0.3)

    body = Box((0.004, 0.003, CLASP_LENGTH))
    centre = Origin(xyz=(on_loop(THETA)[0], 0.0, 0.0))
    clasp = model.part(
        "clasp",
        inertial=Inertial.from_geometry(body, mass=0.0006, origin=centre),
        rigid_body=RigidBodyProperties(physics_material="plated_steel"),
    )
    clasp.visual(body, origin=centre, material=gold, name="clasp")
    model.interaction("pick_up", "pick", clasp, point=centre.xyz, approach=(1.0, 0.0, 0.0),
                      closing=(0.0, 1.0, 0.0), width=0.003)

    # The chain leaves the clasp's top along the loop and returns into its bottom.
    steps = 96
    points = [on_loop(THETA + (2 * math.pi - 2 * THETA) * i / steps) for i in range(steps + 1)]
    chain = RodProperties(
        radius=CHAIN_RADIUS,
        # kg/m: one oval link of 1 mm steel wire, about 11 mm long, per 4 mm pitch
        linear_density=STEEL_DENSITY * math.pi * LINK_WIRE**2 * 0.011 / LINK_PITCH,
        bending_stiffness=1.0e6 * math.pi * CHAIN_RADIUS**4 / 4,  # a chain's links pivot: 1 MPa
        provenance="assumed",
    )
    add_rod(model, "chain", centerline=points, props=chain,
            start=RodEnd(clasp, exit=Origin(xyz=points[0], rpy=(0.0, THETA, 0.0))),
            end=RodEnd(clasp, exit=Origin(xyz=points[-1], rpy=(0.0, math.pi - THETA, 0.0))),
            material=gold, physics_material="plated_steel",
            links=RodLinks(pitch=LINK_PITCH, wire_radius=LINK_WIRE))
    return model


object_model = build_object_model()


def run_tests() -> TestReport:
    ctx = TestContext(object_model)
    ctx.check("chain is a rod", any(p.name.startswith("chain_segment") for p in object_model.parts))
    return ctx.report()
```

`start.exit` turns +Z by `THETA` about Y so the chain leaves along the loop's tangent; `end.exit`
turns it by `pi - THETA`, pointing back along the chain where it arrives. A cord necklace or a
beaded bracelet is written the same way without `links`, with its knot or one bead as the start
Part and the cord's stiffness from the Dynamic rods table.
