# Dynamic USB hub with an attached cable

A four-port USB-A hub: a rigid aluminium body with four port openings on its front face, a short
strain-relief boss at one end, and a 0.2 m attached cable ending in a USB-A plug. The hub body is
the asset root and the rod's start fitting; `add_rod` places the plug at the end of the cable's
rest shape. The cable values are assumptions for a 4 mm shielded USB hub lead (effective
modulus 200 MPa for jacket, conductors and braid; 30 g/m).

```python
import math

from sdk import (
    ArticulatedObject, BaseMode, Box, Cylinder, Extent, Inertial, Origin, RigidBodyProperties,
    RodEnd, RodProperties, TestContext, TestReport, add_rod,
)

LENGTH, DEPTH, HEIGHT = 0.100, 0.032, 0.012  # hub body, X x Y x Z; ports on the -Y face
PORT_W, PORT_H, PORT_DEPTH = 0.0125, 0.0046, 0.013  # USB-A receptacle opening
PORT_XS = (-0.030, -0.010, 0.010, 0.030)
PORT_Z = HEIGHT / 2
FRONT_Y = -DEPTH / 2
BOSS_R, BOSS_L = 0.004, 0.008  # strain relief on the +X end, along +X
EXIT = Origin(xyz=(LENGTH / 2 + BOSS_L, 0.0, PORT_Z), rpy=(0.0, math.pi / 2, 0.0))  # +Z along +X
RADIUS = 0.002
# The plug frame has its origin where the cable enters it and +Z pointing out of it along the
# cable; the overmold and the connector shell extend along -Z.
OVERMOLD = Box(size=(0.016, 0.008, 0.024))
SHELL = Box(size=(0.012, 0.0045, 0.012))
SHELL_TIP_Z = -0.036


def add_hub(model, aluminium):
    hub = model.part(
        "hub",
        inertial=Inertial.from_geometry(Box((LENGTH, DEPTH, HEIGHT)), mass=0.060,
                                        origin=Origin(xyz=(0.0, 0.0, HEIGHT / 2))),
        rigid_body=RigidBodyProperties(physics_material="aluminium"),
    )
    # Solid behind the ports, then slabs and pillars that leave four open sockets in front.
    back = DEPTH - PORT_DEPTH
    hub.visual(Box((LENGTH, back, HEIGHT)), material=aluminium, name="body_back",
               origin=Origin(xyz=(0.0, DEPTH / 2 - back / 2, HEIGHT / 2)))
    slab = PORT_Z - PORT_H / 2
    for name, z in (("body_floor", slab / 2), ("body_roof", HEIGHT - slab / 2)):
        hub.visual(Box((LENGTH, PORT_DEPTH, slab)), material=aluminium, name=name,
                   origin=Origin(xyz=(0.0, FRONT_Y + PORT_DEPTH / 2, z)))
    edges = [-LENGTH / 2] + [x for c in PORT_XS for x in (c - PORT_W / 2, c + PORT_W / 2)]
    edges.append(LENGTH / 2)
    for index in range(0, len(edges), 2):
        left, right = edges[index], edges[index + 1]
        hub.visual(Box((right - left, PORT_DEPTH, PORT_H)), material=aluminium,
                   name=f"pillar_{index // 2}",
                   origin=Origin(xyz=((left + right) / 2, FRONT_Y + PORT_DEPTH / 2, PORT_Z)))
    hub.visual(Cylinder(radius=BOSS_R, length=BOSS_L), material=aluminium, name="boss",
               origin=Origin(xyz=(LENGTH / 2 + BOSS_L / 2, 0.0, PORT_Z),
                             rpy=(0.0, math.pi / 2, 0.0)))
    for index, x in enumerate(PORT_XS):
        model.interaction(f"port_{index}", "receive", "hub", point=(x, FRONT_Y, PORT_Z),
                          approach=(0.0, 1.0, 0.0),
                          extent=Extent.rect((PORT_W, PORT_H), axis=(1.0, 0.0, 0.0)))
    model.feature("hub_body", "body", "hub", visuals="body_back")
    return hub


def add_plug(model, jacket, metal):
    plug = model.part(
        "plug",
        inertial=Inertial.from_geometry(OVERMOLD, mass=0.006, origin=Origin(xyz=(0, 0, -0.012))),
        rigid_body=RigidBodyProperties(physics_material="pvc"),
    )
    plug.visual(OVERMOLD, origin=Origin(xyz=(0.0, 0.0, -0.012)), material=jacket, name="overmold")
    plug.visual(SHELL, origin=Origin(xyz=(0.0, 0.0, -0.030)), material=metal, name="shell")
    model.interaction("insert_plug", "insert", "plug", point=(0.0, 0.0, SHELL_TIP_Z),
                      approach=(0.0, 0.0, -1.0),
                      extent=Extent.rect((0.012, 0.0045), axis=(1.0, 0.0, 0.0)))
    model.feature("plug_grip", "grip", "plug", visuals="overmold", serves="insert_plug")
    return plug


def build_object_model():
    model = ArticulatedObject("usb_hub", base_mode=BaseMode.FLOATING)
    aluminium = model.material("space_gray", rgba=(0.36, 0.37, 0.39, 1.0), metallic=0.8,
                               roughness=0.35)
    jacket = model.material("black_jacket", rgba=(0.05, 0.05, 0.05, 1.0), roughness=0.8)
    metal = model.material("nickel", rgba=(0.75, 0.75, 0.76, 1.0), metallic=1.0, roughness=0.3)
    model.physics_material("aluminium", static_friction=0.5, dynamic_friction=0.4)
    model.physics_material("pvc", static_friction=0.8, dynamic_friction=0.6)
    add_hub(model, aluminium)
    model.interaction("pick_up", "pick", "hub", point=(0.0, 0.0, HEIGHT),
                      approach=(0.0, 0.0, -1.0), closing=(0.0, 1.0, 0.0), width=DEPTH)
    add_plug(model, jacket, metal)
    # The centerline is in the hub frame: it leaves the boss along +X and curves aside on the desk.
    cable = add_rod(
        model, "cable",
        centerline=[EXIT.xyz, (0.11, 0.0, PORT_Z), (0.17, 0.03, PORT_Z), (0.21, 0.09, PORT_Z)],
        props=RodProperties(radius=RADIUS, linear_density=0.03,
                            bending_stiffness=200.0e6 * math.pi * RADIUS**4 / 4,
                            provenance="assumed"),
        start=RodEnd("hub", exit=EXIT),
        end=RodEnd("plug"),
        material=jacket,
        physics_material="pvc",
    )
    # The stretch of cable a hand takes to route it or plug it in.
    model.feature("cable", "grip", cable, span=(0.02, cable.length - 0.02))
    return model


object_model = build_object_model()


def run_tests() -> TestReport:
    ctx = TestContext(object_model)
    segments = [p for p in object_model.parts if p.name.startswith("cable_segment_")]
    ctx.check("the cable is a few dynamic segments", 3 <= len(segments) <= 16)
    return ctx.report()
```

The hub's port openings are real gaps between its body boxes, so a plug declared as `insert`
can enter a port declared as `receive`. The cable leaves the boss along `EXIT`'s +Z (here the
hub's +X); its first centerline point is that exit point. Author the plug in its own frame with
the origin where the cable enters it: `RodEnd("plug")` puts it at the cable's end.
