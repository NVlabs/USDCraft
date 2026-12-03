---
title: 'Six-Panel Baseball Cap'
description: 'A washed cotton baseball cap: the crown a dynamic surface of its fabric middle surface, warped so the front stands taller and holding its dome through fabric bending stiffness, with a rigid curved brim board stitched in rows and attached to the crown front.'
tags:
  - sdk
  - base sdk
  - dynamic
  - deformable
  - surface deformable
  - attachment
  - soft goods
  - headwear
  - cap
  - baseball cap
  - hat
  - visor
  - fabric
  - rounded_slab_geometry
  - warp_geometry
  - project_uvs
  - fabric_textures
---
# Six-panel baseball cap

A cap's crown is fabric that a hand dents and that springs back, while its brim holds a stiffened
board. The crown is one dynamic surface: the middle surface of its fabric, a dome of rings of
points about 8 mm apart from the button to the band, warped so the front panels stand up and the
top leans forward. That curved rest shape and the fabric's bending stiffness keep the dome. A
display shell renders the crown at its real thickness with a twill texture. The brim is a rigid
Part: a plan outline whose back edge follows the crown's base ellipse 12 mm inside it, given
4 mm of thickness, curved down at the sides and stitched in rows. A `FIXED` articulation attaches
it to the crown, which pins the crown's front edge where the brim is sewn in.

```python
import math

from sdk import (
    ArticulatedObject, ArticulationType, BaseMode, BodyModel, Box, Inertial, MeshGeometry,
    NewtonSurfaceProperties, Origin, PhysxSurfaceProperties, RigidBodyProperties, SurfaceShell,
    SurfaceDeformableProperties, TestContext, TestReport, fabric_textures, mesh_from_geometry,
    project_uvs, rounded_slab_geometry, tube_from_spline_points, warp_geometry,
)

# A 58 cm head: crown semi-axes front-back, side-side and height; +X is the front.
RX, RY, RZ = 0.095, 0.080, 0.100
WALL = 0.0025  # m, crown fabric with lining
EDGE = 0.008  # m, crown simulation edge length
BRIM_DEPTH = 0.075  # m, brim reach in front of the crown
# Assumed washed twill with lining and fused interlining (a structured crown): about 0.45 kg/m2,
# a membrane modulus of 2 MPa at the wall thickness, and a bending rigidity of about three times
# a plain canvas (Kawabata B about 4.5 gf*cm2/cm).
DENSITY, YOUNGS, POISSON = 180.0, 2.0e6, 0.3  # kg/m3, Pa, -
RIGIDITY = 4.5e-4  # N*m


def crown_shape(x, y, z):
    """Stand the front panels up (10 % taller) and lean the top forward."""
    return x + 0.12 * z * (1.0 - z / (2 * RZ)), y, z * (1.0 + 0.10 * x / RX)


def brim_shape(x, y, z):
    """The brim's sides fall away and its front pitches down."""
    return x, y, z - 1.4 * y * y - 0.18 * max(0.0, x - 0.8 * RX)


def crown_surface():
    """Middle surface of the crown: rings from the button down to the band, open at the band."""
    a, b, c = RX - WALL / 2, RY - WALL / 2, RZ - WALL / 2
    count = round(math.pi / 2 * (a + b + c) / 3 / EDGE)
    vertices, rings = [(0.0, 0.0, c)], [[0]]
    for i in range(1, count + 1):
        polar = math.pi / 2 * i / count
        n = max(6, round(2 * math.pi * (a + b) / 2 * math.sin(polar) / EDGE))
        rings.append(list(range(len(vertices), len(vertices) + n)))
        vertices += [(a * math.sin(polar) * math.cos(2 * math.pi * k / n),
                      b * math.sin(polar) * math.sin(2 * math.pi * k / n),
                      c * math.cos(polar)) for k in range(n)]
    faces = []
    for upper, lower in zip(rings[:-1], rings[1:]):
        # Walk both rings around by angle, always closing the triangle that advances least.
        i, j, nu, nl = (0 if len(upper) > 1 else 1), 0, len(upper), len(lower)
        while i < nu or j < nl:
            if j < nl and (i >= nu or (j + 1) / nl <= (i + 1) / nu):
                faces.append((upper[i % nu], lower[j], lower[(j + 1) % nl]))
                j += 1
            else:
                faces.append((upper[i], lower[j % nl], upper[(i + 1) % nu]))
                i += 1
    return MeshGeometry(vertices=vertices, faces=faces)


def build_object_model():
    model = ArticulatedObject("washed_six_panel_cap", base_mode=BaseMode.FLOATING)
    model.meta["mode"] = "static"
    weave = fabric_textures(model.assets, "washed_twill", size=(0.2, 0.2),
                            color=(0.26, 0.26, 0.27), weave="twill", relief=0.5, seed=3)
    twill = model.material("washed_black_twill", rgba=(0.26, 0.26, 0.27, 1.0), roughness=0.95,
                           base_color_texture=weave.base_color, normal_texture=weave.normal,
                           roughness_texture=weave.roughness)
    thread = model.material("tonal_thread", rgba=(0.16, 0.16, 0.17, 1.0), roughness=0.9)

    crown = model.part(
        "crown", body_model=BodyModel.SURFACE_DEFORMABLE,
        surface_deformable=SurfaceDeformableProperties(
            thickness=WALL, density=DENSITY, youngs_modulus=YOUNGS, poissons_ratio=POISSON,
            provenance="assumed",
            physx=PhysxSurfaceProperties(
                # Pa; PhysX multiplies by thickness cubed, so pass D / thickness**3.
                bend_stiffness=RIGIDITY / WALL**3, elasticity_damping=0.005, bend_damping=0.0,
                static_friction=0.5, dynamic_friction=0.5,
                rest_offset=0.35 * EDGE, contact_offset=0.45 * EDGE),
            newton=NewtonSurfaceProperties(
                tri_ke=YOUNGS * WALL / (2 * (1 + POISSON)),
                tri_ka=YOUNGS * WALL * POISSON / (1 - POISSON**2), tri_kd=0.0,
                edge_ke=3 * RIGIDITY / EDGE, edge_kd=0.001, particle_radius=0.25 * EDGE,
                contact_ke=1000.0, contact_kd=0.1, friction=0.5),
            display_shell=SurfaceShell(edge=0.003),
        ),
    )
    surface = project_uvs(warp_geometry(crown_surface(), crown_shape), mode="box")
    crown.visual(mesh_from_geometry(surface, "crown"), material=twill, name="crown")

    # The brim board: twill over a polyethylene stiffener, about 25 g.
    model.physics_material("brim_twill", static_friction=0.6, dynamic_friction=0.45,
                           restitution=0.02)
    back_edge = [(RX * math.sqrt(max(0.0, 1.0 - (y / RY) ** 2)) - 0.012, y)
                 for y in [0.078 - 0.0156 * i for i in range(11)]]
    front_edge = [(RX + BRIM_DEPTH * math.cos(a), 0.080 * math.sin(a))
                  for a in [-1.25 + 0.25 * i for i in range(11)]]
    board = rounded_slab_geometry(back_edge + front_edge, 0.004, edge_radius=0.0015)
    board = project_uvs(warp_geometry(board.translate(0.0, 0.0, 0.002), brim_shape),
                        mode="planar", axis="z")
    brim = model.part(
        "brim",
        inertial=Inertial.from_geometry(Box((0.09, 0.16, 0.012)), mass=0.025,
                                        origin=Origin(xyz=(0.125, 0.0, -0.002))),
        rigid_body=RigidBodyProperties(physics_material="brim_twill"),
    )
    brim.visual(mesh_from_geometry(board, "brim"), material=twill, name="brim")
    for k, inset in enumerate((0.006, 0.011, 0.016, 0.021)):
        row = [(RX + BRIM_DEPTH * math.cos(a) - inset, (0.080 - inset) * math.sin(a), 0.0045)
               for a in [-1.05 + 0.105 * i for i in range(21)]]
        stitching = warp_geometry(tube_from_spline_points(row, radius=0.0006, radial_segments=6),
                                  brim_shape)
        brim.visual(mesh_from_geometry(stitching, f"brim_stitching_{k}"), material=thread,
                    name=f"brim_stitching_{k}", collidable=False)
    # The brim is sewn into the crown's front edge: the crown nodes lying on the board are pinned.
    model.articulation("brim_seam", ArticulationType.FIXED, crown, brim)

    # The brim's front edge, pinched across the board.
    model.interaction("pick_by_brim", "pick", brim,
                      point=brim_shape(RX + BRIM_DEPTH - 0.01, 0.0, 0.002),
                      approach=(-1.0, 0.0, 0.0), closing=(0.0, 0.0, 1.0), width=0.004)
    model.feature("brim", "edge", brim, visuals="brim")
    model.feature("crown", "body", crown, visuals="crown",
                  description="The fabric crown, squeezed or dented by a hand.")
    return model


object_model = build_object_model()


def run_tests() -> TestReport:
    ctx = TestContext(object_model)
    ctx.allow_overlap("crown", "brim", reason="the brim is sewn into the crown's front edge")
    low, high = ctx.part_world_aabb("crown")
    ctx.check("crown about 11 cm tall", 0.09 < high[2] - low[2] < 0.13)
    low, high = ctx.part_world_aabb("brim")
    ctx.check("brim reaches forward of the crown", high[0] > RX + 0.06)
    return ctx.report()
```

Shape the crown as a whole with a warp before simulating it: the warped mesh is the rest shape the
surface keeps. Keep its triangles near-equilateral and about one size; the rings above grow their
point count with the circumference for that reason. The crown's seams are drawn into its twill
texture, which with the display shell gives it its fabric, and the brim, a rigid Part, keeps its
stitching rows as `collidable=False` visuals. A button or eyelet that must show is its own small rigid Part
attached where it is sewn. At about three times a plain canvas's bending rigidity, this
structured crown keeps its dome on a table, dents under a squeeze and springs back, including
after a drop; at a plain canvas's value a drop leaves it dented. An unstructured, slouching crown
takes a soft cotton value and folds.
