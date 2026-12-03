---
title: 'Toddler Sneaker'
description: 'A 15 cm child trainer: a suede upper simulated as a dynamic surface of its middle surface, built as rings of points along a lofted last, attached to a rigid rubber cupsole that carries the toe cap and heel counter; the fabric strap and the laces are drawn into the upper''s texture, and the two lace ends hang from the knot as add_rod laces.'
tags:
  - sdk
  - base sdk
  - dynamic
  - deformable
  - surface deformable
  - attachment
  - add_rod
  - shoelace
  - soft goods
  - footwear
  - shoe
  - sneaker
  - trainer
  - boot
  - slipper
  - resample_side_sections
  - superellipse_side_loft
  - rounded_slab_geometry
  - warp_geometry
  - boolean_difference
  - boolean_intersection
  - fabric_textures
  - TextureCanvas
---
# Toddler sneaker

A shoe's upper is leather or knit that a hand or gripper squeezes and that springs back; its
cupsole is rubber that keeps its shape. The upper is one dynamic surface: the middle surface of
its wall, rings of superellipse points along the last about 6 mm apart, closed at heel and toe by
shrinking rings and opened at the foot opening. Lined suede is a homogeneous sheet, so it bends
as a plate. The cupsole is a rigid Part: the traced footprint as a rounded slab, plus the toe cap
and heel counter, whose stiffeners are bonded to it in a real shoe. They are thin skins over the
lofted last, cut to outlines seen from the side, so they follow the upper without placement. The
`FIXED` articulation between sole and upper pins every upper node within 4 mm of those pieces:
the lasted bottom, the toe and the heel. The hook-and-loop strap and the laces are fabric, softer
than the suede they lie on, so they are not rigid Parts: a rigid piece would pin the instep stiff
and take every press from above. They are drawn into the upper's texture, which a ring-by-ring
unwrap of the upper maps without overlap. The two lace ends that hang are `add_rod` laces leaving
the knot, a 7 mm rigid Part attached on top of the instep: a rod needs a rigid start, and the
knot is small enough to pin only the few nodes under it. One warp curves the whole shoe into its
worn rocker.

```python
import math

import numpy as np

from sdk import (
    ArticulatedObject, ArticulationType, BaseMode, BodyModel, Box, CylinderGeometry,
    FeatureRegion, Inertial, MeshGeometry, NewtonSurfaceProperties, Origin,
    PhysxSurfaceProperties, RigidBodyProperties, RodEnd, RodProperties, SphereGeometry,
    SurfaceDeformableProperties, SurfaceShell, TestContext, TestReport, TextureCanvas,
    add_rod, boolean_difference, boolean_intersection, fabric_textures, mesh_from_geometry,
    resample_side_sections, rounded_slab_geometry, superellipse_side_loft, warp_geometry,
)

LENGTH = 0.150  # m, outsole length of a toddler trainer (EU 25)
SOLE_HEIGHT = 0.020  # m, cupsole sidewall
WALL = 0.003  # m, suede with foam lining
EDGE = 0.006  # m, upper simulation edge length
# Assumed lined suede: about 1.5 kg/m2; the 1.2 mm leather layer (E about 25 MPa) carries the
# stretch (E * WALL) and the bending as a plate, D = E t^3 / (12 (1 - nu^2)).
DENSITY, YOUNGS, POISSON = 500.0, 1.0e7, 0.4  # kg/m3, Pa over WALL, -
RIGIDITY = 2.5e7 * 0.0012**3 / (12 * (1 - POISSON**2))  # N*m, about 4e-3
TEXTURE = 0.20  # m, side of the upper's texture: U runs along the shoe, V around each ring
LACE = 0.0015  # m, radius of a round cotton lace
KNOT = (0.100, 0.0634)  # x and height of the lace knot on the instep's top line

# Top-view footprint, heel at x = 0 and toe at x = LENGTH, inner side +Y; a few points,
# smoothed by rounded_slab_geometry.
FOOTPRINT = [
    (0.000, 0.000), (0.008, 0.024), (0.035, 0.029), (0.075, 0.029), (0.110, 0.033),
    (0.138, 0.030), (0.150, 0.010), (0.148, -0.012), (0.130, -0.030), (0.095, -0.031),
    (0.055, -0.027), (0.020, -0.027), (0.006, -0.020),
]

# The last: cross-sections (x, z_bottom, z_top, width) along the length. The top line falls from
# the heel collar to the toe, and the sections shrink quickly at both ends so heel and toe are
# round rather than cut off.
LAST = [
    (0.000, 0.020, 0.060, 0.020),
    (0.004, 0.016, 0.070, 0.040),
    (0.012, 0.016, 0.076, 0.050),
    (0.030, 0.016, 0.077, 0.054),
    (0.055, 0.016, 0.077, 0.055),
    (0.080, 0.016, 0.073, 0.057),
    (0.102, 0.016, 0.064, 0.059),
    (0.122, 0.016, 0.056, 0.058),
    (0.137, 0.016, 0.051, 0.053),
    (0.146, 0.018, 0.046, 0.043),
    (0.151, 0.023, 0.039, 0.022),
]
OPENING = (0.036, 0.032, 0.021, 0.056)  # foot opening: plan ellipse centre x, half-axes, height


def cut(a, b):
    return boolean_difference(a, b, merge_planar_faces=False)


def keep(a, b):
    return boolean_intersection(a, b, merge_planar_faces=False)


def rocker(x, y, z):
    """A worn shoe curves up: 8 mm at the toe, 2 mm at the heel."""
    toe = max(0.0, (x - 0.62 * LENGTH) / (0.38 * LENGTH))
    heel = max(0.0, (0.10 * LENGTH - x) / (0.10 * LENGTH))
    return x, y, z + 0.008 * toe * toe + 0.002 * heel * heel


def loft(sections):
    """The last along +X (superellipse_side_loft lofts along +Y)."""
    return superellipse_side_loft(sections, exponents=2.2, segments=72).rotate_z(-math.pi / 2)


def offset(sections, d):
    """Sections grown by d all round."""
    out = [(x, z0 - d, z1 + d, w + 2 * d) for x, z0, z1, w in sections]
    out[0] = (out[0][0] - d,) + out[0][1:]
    out[-1] = (out[-1][0] + d,) + out[-1][1:]
    return out


def skin(inner, outer):
    """A layer from ``inner`` to ``outer`` metres outside the last."""
    return cut(loft(offset(LAST, outer)), loft(offset(LAST, inner)))


def side_region(outline):
    """Everything inside a closed (x, z) outline seen from the side."""
    slab = rounded_slab_geometry(outline, 0.2, edge_radius=0.0, smooth=False)
    return warp_geometry(slab, lambda x, y, z: (x, z, y))


def strip(upper, lower):
    """Triangles joining two rings of point indices, walking both around by fraction of a turn."""
    faces, nu, nl = [], len(upper), len(lower)
    i, j = (0 if nu > 1 else 1), (0 if nl > 1 else 1)
    while i < nu or j < nl:
        if j < nl and (i >= nu or (j + 1) / nl <= (i + 1) / nu):
            faces.append((lower[(j + 1) % nl], lower[j], upper[i % nu]))
            j += 1
        else:
            faces.append((upper[(i + 1) % nu], lower[j % nl], upper[i]))
            i += 1
    return faces


def uv_at(x, s):
    """Texture coordinates of the point ``s`` metres around the ring at ``x`` from the top line
    (positive towards the outer side, -Y): U along the shoe, V around it, at real scale."""
    return (x + 0.02) / TEXTURE, 0.5 + s / TEXTURE


def upper_surface():
    """Middle surface of the upper: superellipse rings along the last about EDGE apart, closed
    at heel and toe by shrinking rings, with the foot opening cut from the top. Each point's UV
    unwraps its ring around the shoe; the texture's seam runs under the sole."""
    h = WALL / 2
    mid = np.array(resample_side_sections(
        [(x, z0 + h, z1 - h, w - 2 * h) for x, z0, z1, w in LAST], samples_per_span=8))
    # Space the rings about EDGE apart along the surface, closer where the section changes fast.
    fine = np.linspace(mid[0, 0], mid[-1, 0], 600)
    dense = np.column_stack([fine] + [np.interp(fine, mid[:, 0], mid[:, k]) for k in (1, 2, 3)])
    step = np.diff(dense, axis=0)
    run = np.concatenate([[0.0], np.cumsum(np.hypot(
        step[:, 0], np.maximum(np.abs(step[:, 1:3]).max(1), np.abs(step[:, 3]) / 2)))])
    at = np.interp(np.linspace(0.0, run[-1], round(run[-1] / EDGE) + 1), run, fine)
    sections = [(x, *(float(np.interp(x, mid[:, 0], mid[:, k])) for k in (1, 2, 3)))
                for x in at]

    def close(section, sign, depth=0.002):
        """Shrinking sections that round off one end, and the pole point."""
        x, z0, z1, w = section
        zc = (z0 + z1) / 2
        out = [(x + sign * depth * math.cos(t), zc - (zc - z0) * math.sin(t),
                zc + (z1 - zc) * math.sin(t), w * math.sin(t))
               for t in (3 * math.pi / 8, math.pi / 4, math.pi / 8)]
        return out, (x + sign * depth, 0.0, zc)

    heel, heel_pole = close(sections[0], -1)
    toe, toe_pole = close(sections[-1], 1)
    vertices, rings = [heel_pole], [[0]]
    uvs = [uv_at(heel_pole[0], 0.0)]
    for x, z0, z1, w in heel[::-1] + sections + toe:
        a, b, zc = w / 2, (z1 - z0) / 2, (z0 + z1) / 2
        n = max(6, round(math.pi * (1.5 * (a + b) - math.sqrt(a * b)) / EDGE))
        rings.append(list(range(len(vertices), len(vertices) + n)))
        ring = []
        for k in range(n):  # from the bottom, up the inner side (+Y), over the top
            t = 2 * math.pi * k / n - math.pi / 2
            c, s = math.cos(t), math.sin(t)
            ring.append((x, a * math.copysign(abs(c) ** (2 / 2.2), c),
                         zc + b * math.copysign(abs(s) ** (2 / 2.2), s)))
        around = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(
            np.array(ring + ring[:1]), axis=0), axis=1))])
        vertices += ring
        uvs += [uv_at(x, d - around[-1] / 2) for d in around[:-1]]
    rings.append([len(vertices)])
    vertices.append(toe_pole)
    uvs.append(uv_at(toe_pole[0], 0.0))
    faces = [f for upper, lower in zip(rings[:-1], rings[1:]) for f in strip(upper, lower)]
    # The foot opening: drop the top faces inside its plan ellipse, then move the points along
    # the cut onto the ellipse so the collar edge runs smoothly.
    cx, rx, ry, z_cut = OPENING

    def in_opening(face):
        x, y, z = (sum(vertices[i][k] for i in face) / 3 for k in range(3))
        return z > z_cut and ((x - cx) / rx) ** 2 + (y / ry) ** 2 < 1.0

    kept = [f for f in faces if not in_opening(f)]
    used = sorted({i for f in kept for i in f})
    for i in {i for f in faces if in_opening(f) for i in f}.intersection(used):
        x, y, z = vertices[i]
        r = math.sqrt(((x - cx) / rx) ** 2 + (y / ry) ** 2)
        vertices[i] = (cx + (x - cx) / r, y / r, z)
    faces = kept
    index = {old: new for new, old in enumerate(used)}
    return MeshGeometry(vertices=[vertices[i] for i in used],
                        faces=[tuple(index[i] for i in f) for f in faces],
                        uvs=[uvs[i] for i in used])


def trims():
    """The strap and laces lying on the upper, drawn in its texture (canvas x is U, canvas y
    runs down from V = 1)."""
    canvas = TextureCanvas(2048, 2048)

    def at(x, s):
        u, v = uv_at(x, s)
        return u, 1.0 - v

    brown, cream, dark = (0.60, 0.45, 0.36, 1.0), (0.93, 0.89, 0.80, 1.0), (0.35, 0.26, 0.21, 1.0)
    # Hook-and-loop strap over the instep, from side to side, with its stitched edges.
    canvas.polygon([at(0.072, -0.040), at(0.094, -0.040), at(0.097, 0.0), at(0.094, 0.040),
                    at(0.072, 0.040), at(0.069, 0.0)], fill=brown)
    for x in (0.0735, 0.0925):
        canvas.line([at(x, -0.038), at(x, 0.038)], fill=cream, width=0.002)
    # Laces crossing between two eyelet rows on the vamp, then the bow's loops by the knot.
    rows = (0.104, 0.113, 0.122)
    for x0, x1 in zip(rows[:-1], rows[1:]):
        canvas.line([at(x0, -0.011), at(x1, 0.011)], fill=cream, width=0.015)
        canvas.line([at(x0, 0.011), at(x1, -0.011)], fill=cream, width=0.015)
    for x in rows:
        for side in (-0.012, 0.012):
            u, v = at(x, side)
            canvas.ellipse((u - 0.012, v - 0.012, 0.024, 0.024), fill=dark)
    canvas.line([at(rows[-1], -0.011), at(rows[-1], 0.011)], fill=cream, width=0.015)
    canvas.line([at(rows[0], -0.011), at(KNOT[0], 0.0), at(rows[0], 0.011)], fill=cream,
                width=0.015)
    for side in (-1, 1):
        u, v = at(KNOT[0] - 0.001, side * 0.011)
        canvas.ellipse((u - 0.03, v - 0.025, 0.06, 0.05), outline=cream, width=0.014)
    return canvas


def build_object_model():
    model = ArticulatedObject("toddler_sneaker", base_mode=BaseMode.FLOATING)
    model.meta["mode"] = "static"
    model.physics_material("gum_rubber", static_friction=0.9, dynamic_friction=0.7,
                           restitution=0.05)
    model.physics_material("webbing", static_friction=0.6, dynamic_friction=0.45,
                           restitution=0.02)
    nap = fabric_textures(model.assets, "tan_suede", size=(TEXTURE, TEXTURE),
                          color=(0.82, 0.66, 0.57), weave="suede", relief=0.4, seed=2,
                          marks=trims())
    suede = model.material("tan_suede", rgba=(0.82, 0.66, 0.57, 1.0), roughness=0.95,
                           base_color_texture=nap.base_color, normal_texture=nap.normal,
                           roughness_texture=nap.roughness)
    overlay = model.material("brown_suede", rgba=(0.60, 0.45, 0.36, 1.0), roughness=0.95)
    gum = model.material("gum_sole", rgba=(0.80, 0.62, 0.54, 1.0), roughness=0.7)
    cotton = model.material("cream_lace", rgba=(0.93, 0.89, 0.80, 1.0), roughness=0.9)

    upper = model.part(
        "upper", body_model=BodyModel.SURFACE_DEFORMABLE,
        surface_deformable=SurfaceDeformableProperties(
            thickness=WALL, density=DENSITY, youngs_modulus=YOUNGS, poissons_ratio=POISSON,
            provenance="assumed",
            physx=PhysxSurfaceProperties(
                bend_stiffness=RIGIDITY / WALL**3, elasticity_damping=0.005, bend_damping=0.0,
                static_friction=0.6, dynamic_friction=0.6,
                rest_offset=0.25 * EDGE, contact_offset=0.35 * EDGE),
            newton=NewtonSurfaceProperties(
                tri_ke=YOUNGS * WALL / (2 * (1 + POISSON)),
                tri_ka=YOUNGS * WALL * POISSON / (1 - POISSON**2), tri_kd=0.0,
                edge_ke=3 * RIGIDITY / EDGE, edge_kd=0.001, particle_radius=0.25 * EDGE,
                contact_ke=1000.0, contact_kd=0.1, friction=0.6),
            display_shell=SurfaceShell(edge=0.003),
        ),
    )
    shell = warp_geometry(upper_surface(), rocker)
    upper.visual(mesh_from_geometry(shell, "upper"), material=suede, name="upper")

    # The cupsole with the toe cap and heel counter bonded to it, about 90 g of rubber and board.
    sole = rounded_slab_geometry(FOOTPRINT, SOLE_HEIGHT, edge_radius=0.003)
    sole = sole.translate(0.0, 0.0, SOLE_HEIGHT / 2)
    cx, rx, ry, z_cut = OPENING
    opening = CylinderGeometry(1.0, 0.1, radial_segments=64).scale(rx, ry, 1.0)
    suede_skin = cut(skin(0.0, 0.0015), opening.translate(cx, 0.0, z_cut + 0.05))
    toe_cap = keep(suede_skin, side_region([
        (0.095, 0.0), (0.16, 0.0), (0.16, 0.07), (0.142, 0.050), (0.128, 0.042),
        (0.118, 0.033), (0.108, 0.030), (0.100, 0.024),
    ]))
    heel_counter = keep(suede_skin, side_region([
        (-0.01, 0.0), (0.058, 0.0), (0.062, 0.022), (0.045, 0.034), (0.025, 0.048),
        (-0.01, 0.054),
    ]))
    # The pull tab: a flat outline given thickness, placed by a warp (its x, y become width and
    # height).
    tab = rounded_slab_geometry(
        [(-0.007, 0.0), (0.007, 0.0), (0.006, 0.020), (-0.006, 0.020)], 0.003, edge_radius=0.001
    )
    tab = warp_geometry(tab, lambda x, y, z: (0.001 - z - 0.1 * y, x, 0.062 + y))
    cupsole = model.part(
        "cupsole",
        inertial=Inertial.from_geometry(Box((LENGTH, 0.062, 0.05)), mass=0.09,
                                        origin=Origin(xyz=(LENGTH / 2, 0.0, 0.02))),
        rigid_body=RigidBodyProperties(physics_material="gum_rubber"),
    )
    for name, (geometry, material) in {
        "cupsole": (sole, gum), "toe_cap": (toe_cap, overlay),
        "heel_counter": (heel_counter, overlay), "pull_tab": (tab, overlay),
    }.items():
        cupsole.visual(mesh_from_geometry(warp_geometry(geometry, rocker), name),
                       material=material, name=name)
    model.articulation("upper_lasted", ArticulationType.FIXED, cupsole, upper)

    # The knot: the lace ends' rigid start, a 7 mm lump sunk into the instep's top line.
    x, _, z = rocker(KNOT[0], 0.0, KNOT[1])
    knot = model.part(
        "knot",
        inertial=Inertial.from_geometry(Box((0.007, 0.006, 0.004)), mass=0.001,
                                        origin=Origin(xyz=(x, 0.0, z + 0.0015))),
        rigid_body=RigidBodyProperties(physics_material="webbing"),
    )
    knot.visual(mesh_from_geometry(
        SphereGeometry(1.0).scale(0.0035, 0.003, 0.002).translate(x, 0.0, z + 0.0015), "knot"),
        material=cotton, name="knot")
    model.articulation("knot_tied", ArticulationType.FIXED, upper, knot)
    # Each end leaves the knot sideways, runs over the top line and hangs off the side.
    lace = RodProperties(
        radius=LACE, linear_density=0.003,  # kg/m, cotton
        bending_stiffness=2.0e7 * math.pi * LACE**4 / 4,  # EI, N*m^2: E 20 MPa, a limp lace
        provenance="assumed",
    )
    for side, name in ((1, "lace_end_inner"), (-1, "lace_end_outer")):
        exit_ = Origin(xyz=(x, side * 0.003, z + 0.003), rpy=(-side * 1.35, 0.0, 0.0))
        add_rod(model, name,
                centerline=[exit_.xyz, (x + 0.002, side * 0.028, z + 0.004),
                            (x + 0.004, side * 0.040, z - 0.008),
                            (x + 0.005, side * 0.043, z - 0.022)],
                props=lace, start=RodEnd(knot, exit=exit_), material=cotton,
                physics_material="webbing")

    model.feature("collar", "grip", upper,
                  regions=FeatureRegion.box((0.036, 0.0, 0.068), (0.075, 0.06, 0.025)))
    model.feature("pull_tab", "handle", cupsole, visuals="pull_tab")
    # The heel's pull tab, pinched across its 3 mm board from above.
    model.interaction("pick_by_tab", "pick", cupsole, point=rocker(0.0, 0.0, 0.072),
                      approach=(0.0, 0.0, -1.0), closing=(1.0, 0.0, 0.0), width=0.003)
    return model


object_model = build_object_model()


def run_tests() -> TestReport:
    ctx = TestContext(object_model)
    ctx.allow_overlap("cupsole", "upper", reason="the upper is lasted into the cupsole")
    ctx.allow_overlap("upper", "knot", reason="the knot is tied into the laces on the upper")
    low, high = ctx.part_world_aabb("cupsole")
    ctx.check("sole rests on the ground", abs(low[2]) < 1e-3)
    ctx.check("about 15 cm long", 0.148 < high[0] - low[0] < 0.162)
    ends = [p for p in object_model.parts if p.name.startswith("lace_end_")]
    ctx.check("both lace ends are rods", len(ends) >= 12)
    return ctx.report()
```

The last's sections set the silhouette: fix them from the shoe's side and top views (height of
the top line, width across the ball) before adding detail. The rigid pieces are skins over the
lofted last, so a toe cap traced as a wavy side outline wraps around the toe by itself, and the
upper's middle surface, built from the same sections half a wall inside, lies under them. Booleans
on curved meshes pass `merge_planar_faces=False`. Panels and trims sewn into the upper (eyestay,
side panels, a padded collar, the tongue, a fabric strap, laces, piping) bend with it as part of
the sheet: the example draws them into the suede texture with `fabric_textures(marks=...)`, renders the wall with its display shell, and puts
only the stiff pieces on rigid Parts. The texture needs UVs that do not overlap; `project_uvs`
box mode reuses one square for every side, so a lofted upper unwraps its own rings instead,
measuring each point's distance around its ring from the top line. A lace end that hangs is an
`add_rod` from the knot; a hard buckle, D-ring or aglet would be its own small rigid Part.
