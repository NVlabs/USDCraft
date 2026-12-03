# Flat-lying T-shirt

A cotton jersey T-shirt lying flat, as on a table or a shelf: its front and back are one dynamic
surface cut from the same outline by `flat_garment`, sewn along the shoulders, sides and sleeve
seams and left open at the hem, neckline and sleeve ends. The two layers lie `layer_gap` apart,
so PhysX self-collision keeps them apart when the shirt is lifted, hung or folded. All material
values are assumptions for a 150 g/m2 jersey.

```python
from sdk import (
    ArticulatedObject, BaseMode, BodyModel, FeatureRegion, NewtonSurfaceProperties, Origin,
    PhysxSurfaceProperties, SurfaceDeformableProperties, TestContext, TestReport,
    fabric_textures, flat_garment, mesh_from_geometry,
)

# Outline of the laid-flat shirt in metres, hem on y = 0, counter-clockwise from the hem's
# left corner: side, underarm, sleeve end, shoulder, neckline, and back down the other side.
OUTLINE = [
    (-0.25, 0.0), (0.25, 0.0), (0.25, 0.45), (0.42, 0.38), (0.50, 0.52), (0.30, 0.66),
    (0.09, 0.70), (0.0, 0.64), (-0.09, 0.70), (-0.30, 0.66), (-0.50, 0.52), (-0.42, 0.38),
    (-0.25, 0.45),
]
# Unsewn runs of the outline (start, end point index): hem, right sleeve end, neckline, left
# sleeve end.
OPENINGS = [(0, 1), (3, 4), (6, 8), (10, 11)]
EDGE = 0.012
# Self-collision keeps layers apart at rest_offset >= 0.3 x the edge; the layer gap must exceed
# twice the rest offset, or PhysX filters the two layers out of self-collision.
REST_OFFSET = 0.3 * EDGE
LAYER_GAP = 3 * REST_OFFSET


def build_object_model():
    model = ArticulatedObject("flat_t_shirt", base_mode=BaseMode.FLOATING)
    thickness, area_density, youngs, poisson = 0.0006, 0.15, 500000.0, 0.3
    # Jersey bending rigidity D [N*m] (Kawabata B about 0.05 gf*cm2/cm); a solid plate of this
    # thickness would be far stiffer.
    bending_rigidity = 5e-6
    shirt = flat_garment(OUTLINE, layer_gap=LAYER_GAP, openings=OPENINGS, edge=EDGE)
    part = model.part(
        "shirt", body_model=BodyModel.SURFACE_DEFORMABLE,
        surface_deformable=SurfaceDeformableProperties(
            thickness=thickness, density=area_density / thickness, youngs_modulus=youngs,
            poissons_ratio=poisson, provenance="assumed",
            physx=PhysxSurfaceProperties(
                # Pa; PhysX multiplies by thickness cubed internally.
                bend_stiffness=bending_rigidity / thickness**3,
                elasticity_damping=0.005, bend_damping=0.0,
                static_friction=0.4, dynamic_friction=0.4,
                rest_offset=REST_OFFSET, contact_offset=REST_OFFSET + 0.001,
            ),
            newton=NewtonSurfaceProperties(
                tri_ke=youngs * thickness / (2 * (1 + poisson)),
                tri_ka=youngs * thickness * poisson / (1 - poisson**2),
                tri_kd=0.0, edge_ke=3 * bending_rigidity / EDGE, edge_kd=0.001,
                particle_radius=REST_OFFSET, contact_ke=1000.0, contact_kd=0.1, friction=0.4,
            ),
        ),
    )
    # flat_garment UVs span the outline's bounds: 1.0 m wide, 0.70 m long.
    maps = fabric_textures(model.assets, "jersey", size=(1.0, 0.70), color=(0.80, 0.16, 0.16),
                           weave="knit")
    jersey = model.material("red_jersey", base_color_texture=maps.base_color,
                            normal_texture=maps.normal, roughness_texture=maps.roughness)
    # Raised by half the layer gap, so the back layer lies on the table at z = 0.
    lift = LAYER_GAP / 2
    part.visual(mesh_from_geometry(shirt, "t_shirt_surface"), origin=Origin(xyz=(0.0, 0.0, lift)),
                material=jersey)
    # Where a hand or hanger takes the shirt: both layers at each shoulder seam.
    model.feature("shoulders", "grip", "shirt",
                  regions=[FeatureRegion.box((-0.2, 0.675, lift), (0.06, 0.05, 0.02)),
                           FeatureRegion.box((0.2, 0.675, lift), (0.06, 0.05, 0.02))])
    model.interaction("pick_shoulder", "pick", "shirt", point=(-0.2, 0.675, 2 * lift),
                      approach=(0.0, 0.0, -1.0))
    # A garment is folded in use; drop and pick always run.
    model.action_tests("fold")
    return model


object_model = build_object_model()


def run_tests() -> TestReport:
    ctx = TestContext(object_model)
    shirt = flat_garment(OUTLINE, layer_gap=LAYER_GAP, openings=OPENINGS, edge=EDGE)
    ctx.check("front and back are sewn", shirt.seams.get(("front", "back"), 0) > 100)
    # Hem, neckline and two sleeve ends stay open.
    ctx.check("four openings", len(shirt.boundary_loops) == 4)
    ctx.check("hem is open on both layers", abs(shirt.boundary_loops[0] - 1.0) < 0.01)
    return ctx.report()
```

`flat_garment` returns a `SewnSurface`: `seams` counts the nodes welded per panel pair and
`boundary_loops` lists the open edges' lengths, longest first, so a test can confirm that the
openings are where they belong (here the 1.0 m hem round both layers, the neckline and the two
sleeve ends). The shirt is authored in its resting pose; a shirt standing upright collapses at
load. To start it folded, add `initial_folds=(SurfaceFold(crease=(0.0, 0.0), toward=(1.0, 0.0),
radius=REST_OFFSET),)`, which lays the right half over the left; the sewn layers turn together.
A fitting on the shirt (a button, a hanger clip) is a `FIXED` deformable attachment.
