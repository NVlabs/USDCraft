# Dynamic USB-C cable

A 0.3 m USB-C charging cable with a rigid plug at each end. The first plug is the asset root and
the rod's start fitting; `add_rod` places the second plug at the end of the rest shape. All
material values are assumptions for a 4 mm PVC-jacketed charging cable: an effective modulus of
200 MPa for jacket, stranded copper and shield gives EI = E·π·r⁴/4 ≈ 2.5e-3 N·m², and 30 g/m is a
typical mass per metre.

```python
import math

from sdk import (
    ArticulatedObject, BaseMode, Box, Extent, Inertial, Origin, RigidBodyProperties, RodEnd,
    RodProperties, TestContext, TestReport, add_rod,
)

RADIUS = 0.002  # m, 4 mm jacket
EFFECTIVE_MODULUS = 200.0e6  # Pa, assumed for an ordinary charging cable: jacket, copper, shield
# Each plug frame has its origin where the cable enters the plug and +Z pointing out along the
# cable; the overmold and the connector shell extend along -Z.
OVERMOLD = Box(size=(0.011, 0.0065, 0.020))
OVERMOLD_CENTER = Origin(xyz=(0.0, 0.0, -0.010))
SHELL = Box(size=(0.0084, 0.0026, 0.0065))  # USB-C receptacle-sized metal shell
SHELL_CENTER = Origin(xyz=(0.0, 0.0, -0.02325))
SHELL_TIP_Z = -0.0265


def add_plug(model, name, jacket, metal):
    plug = model.part(
        name,
        inertial=Inertial.from_geometry(OVERMOLD, mass=0.004, origin=OVERMOLD_CENTER),
        rigid_body=RigidBodyProperties(physics_material="pvc"),
    )
    plug.visual(OVERMOLD, origin=OVERMOLD_CENTER, material=jacket, name=f"{name}_overmold")
    plug.visual(SHELL, origin=SHELL_CENTER, material=metal, name=f"{name}_shell")
    # The plug goes into a port along its -Z axis.
    model.interaction(f"insert_{name}", "insert", name, point=(0.0, 0.0, SHELL_TIP_Z),
                      approach=(0.0, 0.0, -1.0), extent=Extent.rect((0.0084, 0.0026), axis=(1.0, 0.0, 0.0)))
    model.feature(f"{name}_overmold", "grip", name, visuals=f"{name}_overmold",
                  serves=f"insert_{name}")
    return plug


def build_object_model():
    model = ArticulatedObject("usb_c_cable", base_mode=BaseMode.FLOATING)
    jacket = model.material("black_jacket", rgba=(0.05, 0.05, 0.05, 1.0), roughness=0.8)
    metal = model.material("nickel", rgba=(0.75, 0.75, 0.76, 1.0), metallic=1.0, roughness=0.3)
    model.physics_material("pvc", static_friction=0.8, dynamic_friction=0.6)
    add_plug(model, "plug_a", jacket, metal)
    add_plug(model, "plug_b", jacket, metal)
    model.interaction("pick_up", "pick", "plug_a", point=OVERMOLD_CENTER.xyz,
                      approach=(1.0, 0.0, 0.0), closing=(0.0, 1.0, 0.0), width=0.0065)
    # The centerline is in plug_a's frame and starts where the cable leaves it.
    cable = add_rod(
        model, "cable",
        centerline=[(0, 0, 0), (0.03, 0, 0.08), (-0.03, 0, 0.16), (0.02, 0, 0.24), (0, 0, 0.30)],
        props=RodProperties(
            radius=RADIUS,
            linear_density=0.03,  # kg/m
            bending_stiffness=EFFECTIVE_MODULUS * math.pi * RADIUS**4 / 4,  # EI, N*m^2
            provenance="assumed",
        ),
        start=RodEnd("plug_a"),
        end=RodEnd("plug_b"),
        material=jacket,
        physics_material="pvc",
    )
    # The cord a hand takes: `span` is meters from the cable start.
    model.feature("cord", "grip", cable, span=(0.02, cable.length - 0.02))
    # A cable is held by one plug and droops and hangs from it.
    model.action_tests("rod_root_hold")
    return model


object_model = build_object_model()


def run_tests() -> TestReport:
    ctx = TestContext(object_model)
    segments = [p for p in object_model.parts if p.name.startswith("cable_segment_")]
    # Segments of a few radii follow the rest curve's tight bends.
    ctx.check("the SDK resolves the cable into segments", 6 <= len(segments) <= 32)
    cable_mass = sum(p.inertial.mass for p in segments)
    ctx.check("cable mass near 30 g/m over about 0.35 m", 0.009 < cable_mass < 0.012)
    return ctx.report()
```

`add_rod` chooses the number of segments from the cable's stiffness, weight and length, and
gives each joint its bending and twisting springs, so the cable sags, drapes and springs back
towards its rest shape. The second plug is not attached by hand: `RodEnd("plug_b")` places it at
the cable's end facing back along the cable, which is why its frame origin is where the cable
enters it. The S-curve rest shape is longer than the 0.3 m between the plugs.
