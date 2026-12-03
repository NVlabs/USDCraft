# Canvas tote bag with sewn straps

A canvas tote lying flat: the bag body is a two-layer `flat_garment` open at its mouth, and each
handle is sewn onto the mouth edge of one layer with `sew_panels`. Each handle is three strips
(two legs and a top) modelled separately at their own resolution; `sew_panels` matches their
nodes along every seam, and flips the back handle to the winding of the back layer. Bag body and
handles are the same canvas, so they are one dynamic surface with one material. All material
values are assumptions for a 400 g/m2 cotton canvas.

```python
from sdk import (
    ArticulatedObject, BaseMode, BodyModel, FeatureRegion, NewtonSurfaceProperties, Origin,
    PhysxSurfaceProperties, SurfaceDeformableProperties, TestContext, TestReport,
    fabric_textures, flat_garment, mesh_from_geometry, sew_panels, surface_grid,
)

WIDTH, HEIGHT = 0.38, 0.40  # bag body laid flat [m]; the mouth is the top edge
EDGE = 0.012
REST_OFFSET = 0.3 * EDGE  # self-collision keeps layers apart at >= 0.3 x the edge length
LAYER_GAP = 3 * REST_OFFSET  # above 2 x rest_offset, or PhysX skips self-collision between layers
STRAP_WIDTH, LEG, SPAN = 0.03, 0.15, 0.19  # handle strip width, leg length, leg centre spacing


def canvas_uvs(panel):
    """UVs at the body's scale, so the canvas weave keeps its size across the seams."""
    panel.uvs = [((x + WIDTH / 2) / WIDTH, y / HEIGHT) for x, y, _ in panel.vertices]
    return panel


def handle(z):
    """One handle lying flat beyond the mouth, in the plane of the layer it is sewn to."""
    top_y = HEIGHT + LEG + STRAP_WIDTH / 2
    legs = [
        surface_grid(STRAP_WIDTH, LEG, rows=12, columns=3).translate(x, HEIGHT + LEG / 2, z)
        for x in (-SPAN / 2, SPAN / 2)
    ]
    top = surface_grid(SPAN + STRAP_WIDTH, STRAP_WIDTH, rows=3, columns=18).translate(0, top_y, z)
    return [canvas_uvs(piece) for piece in (*legs, top)]


def build_tote():
    body = flat_garment(
        [(-WIDTH / 2, 0.0), (WIDTH / 2, 0.0), (WIDTH / 2, HEIGHT), (-WIDTH / 2, HEIGHT)],
        layer_gap=LAYER_GAP, openings=[(2, 3)], edge=EDGE,
    )
    front, back = handle(LAYER_GAP / 2), handle(-LAYER_GAP / 2)
    names = ("left", "right", "top")
    return sew_panels({
        "body": body,
        **{f"front_{name}": piece for name, piece in zip(names, front)},
        **{f"back_{name}": piece for name, piece in zip(names, back)},
    })


def build_object_model():
    model = ArticulatedObject("canvas_tote_bag", base_mode=BaseMode.FLOATING)
    thickness, area_density, youngs, poisson = 0.0008, 0.40, 5.0e6, 0.3
    # Canvas bending rigidity D [N*m] (Kawabata B about 0.8 gf*cm2/cm).
    bending_rigidity = 8e-5
    tote = model.part(
        "tote", body_model=BodyModel.SURFACE_DEFORMABLE,
        surface_deformable=SurfaceDeformableProperties(
            thickness=thickness, density=area_density / thickness, youngs_modulus=youngs,
            poissons_ratio=poisson, provenance="assumed",
            physx=PhysxSurfaceProperties(
                bend_stiffness=bending_rigidity / thickness**3,
                elasticity_damping=0.005, bend_damping=0.0,
                static_friction=0.5, dynamic_friction=0.5,
                rest_offset=REST_OFFSET, contact_offset=REST_OFFSET + 0.001,
            ),
            newton=NewtonSurfaceProperties(
                tri_ke=youngs * thickness / (2 * (1 + poisson)),
                tri_ka=youngs * thickness * poisson / (1 - poisson**2),
                tri_kd=0.0, edge_ke=3 * bending_rigidity / EDGE, edge_kd=0.001,
                particle_radius=REST_OFFSET, contact_ke=1000.0, contact_kd=0.1, friction=0.5,
            ),
        ),
    )
    maps = fabric_textures(model.assets, "canvas", size=(WIDTH, HEIGHT),
                           color=(0.86, 0.80, 0.68), weave="plain")
    canvas = model.material("natural_canvas", base_color_texture=maps.base_color,
                            normal_texture=maps.normal, roughness_texture=maps.roughness)
    # Raised by half the layer gap, so the back layer lies on the table at z = 0.
    lift = LAYER_GAP / 2
    tote.visual(mesh_from_geometry(build_tote(), "tote_surface"),
                origin=Origin(xyz=(0.0, 0.0, lift)), material=canvas)
    # Both handles' tops, where a hand carries the bag.
    model.feature("handles", "handle", "tote",
                  regions=FeatureRegion.box((0.0, HEIGHT + LEG + STRAP_WIDTH / 2, lift),
                                            (SPAN, STRAP_WIDTH, 0.02)))
    model.feature("mouth", "opening", "tote",
                  regions=FeatureRegion.box((0.0, HEIGHT - 0.01, lift), (WIDTH, 0.02, 0.02)))
    model.interaction("pick_up", "pick", "tote",
                      point=(0.0, HEIGHT + LEG + STRAP_WIDTH / 2, 2 * lift),
                      approach=(0.0, 0.0, -1.0))
    # The empty bag is folded flat for storage; drop and pick always run.
    model.action_tests("fold")
    return model


object_model = build_object_model()


def run_tests() -> TestReport:
    ctx = TestContext(object_model)
    tote = build_tote()
    for layer in ("front", "back"):
        for leg in ("left", "right"):
            to_mouth = tote.seams.get(("body", f"{layer}_{leg}"), 0)
            to_top = tote.seams.get((f"{layer}_{leg}", f"{layer}_top"), 0)
            ctx.check(f"{layer} {leg} leg sewn to the mouth", to_mouth >= 4)
            ctx.check(f"{layer} {leg} leg sewn to its top", to_top >= 4)
    back = {"back_left", "back_right", "back_top"}
    ctx.check("back handle turned to face out", set(tote.flipped) == back)
    # The open edge round the mouth and the outside of both handles, and the inside of each handle.
    ctx.check("three open edges", len(tote.boundary_loops) == 3)
    return ctx.report()
```

The handles join the mouth edge, not the middle of a layer: `sew_panels` welds only open edges
that meet. A handle that is sewn onto the face of a bag is modelled ending at an edge of a panel
cut to meet it, or as a `RIGID` fitting on a `FIXED` deformable attachment. `tote.inserted` shows
the nodes added where the legs (10 mm cells) meet the mouth (about 12 mm) and the top strip.
