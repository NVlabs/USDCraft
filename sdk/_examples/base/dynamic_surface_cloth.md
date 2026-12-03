# Dynamic surface cloth

A free 30 × 28 cm cloth uses one UV-mapped middle surface for simulation, collision and
display. Its mass is area × thickness × volumetric density. All material values below are
assumptions; the Newton membrane coefficients are approximate plane-stress starting values,
not a calibration against PhysX. Bending uses an assumed medium-cotton bending rigidity D,
not a solid-plate value; neither backend is a measured fabric model.

```python
from sdk import (
    ArticulatedObject, BaseMode, BodyModel, SurfaceDeformableProperties,
    PhysxSurfaceProperties, NewtonSurfaceProperties, surface_grid, mesh_from_geometry,
    FeatureRegion, TestContext, TestReport,
)


def build_object_model():
    model = ArticulatedObject("cloth", base_mode=BaseMode.FLOATING)
    thickness, density, youngs, poisson = 0.002, 250.0, 100000.0, 0.3
    # Bending rigidity D [N*m] of a medium cotton (Kawabata B about 0.1 gf*cm2/cm); a solid
    # plate of this thickness would be about 5x stiffer.
    bending_rigidity = 1.5e-5
    cloth = model.part(
        "cloth", body_model=BodyModel.SURFACE_DEFORMABLE,
        surface_deformable=SurfaceDeformableProperties(
            thickness=thickness, density=density, youngs_modulus=youngs,
            poissons_ratio=poisson, provenance="assumed",
            physx=PhysxSurfaceProperties(
                # Pa; PhysX multiplies by thickness cubed internally, so pass D / thickness**3.
                bend_stiffness=bending_rigidity / thickness**3,
                elasticity_damping=0.005, bend_damping=0.0,
                static_friction=0.25, dynamic_friction=0.25,
                # At least 0.3x the 9.4 mm grid edge so folded layers stay apart.
                rest_offset=0.003, contact_offset=0.004,
            ),
            newton=NewtonSurfaceProperties(
                tri_ke=youngs * thickness / (2 * (1 + poisson)),
                tri_ka=youngs * thickness * poisson / (1 - poisson**2),
                # Independent Newton VBD starting coefficients; no backend equivalence claim.
                # Membrane damping stays 0 (see Author docs). Bending matches the PhysX
                # rigidity D via edge_ke ~ 3 * D / cell size.
                tri_kd=0.0,
                edge_ke=3 * bending_rigidity / (0.28 / 32),
                edge_kd=0.001, particle_radius=0.0015,
                contact_ke=1000.0, contact_kd=0.1, friction=0.25,
            ),
        ),
    )
    material = model.material("blue_cloth", rgba=(0.08, 0.45, 0.65, 1.0), roughness=0.95)
    grid = surface_grid(0.3, 0.28, rows=32, columns=32)
    cloth.visual(mesh_from_geometry(grid, "cloth_middle_surface"), material=material)
    # The hem a hand takes: the faces of the edge row, selected on the one mesh.
    model.feature("hem", "edge", "cloth",
                  regions=FeatureRegion.box((0, -0.13, 0), (0.3, 0.02, 0.01)))
    model.interaction("pick_corner", "pick", "cloth", point=(-0.14, -0.13, 0.0),
                      approach=(0.0, 0.0, -1.0))
    # A cloth drapes over what it is laid on and is folded.
    model.action_tests("cloth_drape", "fold")
    return model


object_model = build_object_model()


def run_tests() -> TestReport:
    ctx = TestContext(object_model)
    props = object_model.parts[0].surface_deformable
    ctx.check("cloth area density is 0.5 kg/m2", abs(props.area_density - 0.5) < 1e-9)
    ctx.check("cloth assumed mass is 42 g", abs(0.3 * 0.28 * props.area_density - 0.042) < 1e-9)
    return ctx.report()
```

Wrinkles a cloth keeps belong to its rest shape: pass `rest_wrinkles=SurfaceWrinkles(...)` or
author the mesh's vertex positions before materialization. Keep one connected
triangle surface with consistent winding; an open boundary is valid. Coincident vertices become
one simulation node, and UV seams are exported as face-varying UVs.
`surface_grid` bounds each subdivision count to 1–255. Arbitrary surfaces support at most 65,536
nodes and 131,072 triangles. Self-intersection is a separate authoring concern.

The cloth is free: the hem feature marks where a hand takes it, not a simulated attachment; a
consumer grips the surface nodes in that region. Supports and other objects are separate assets placed by
the scene. In PhysX the cloth collides with itself, so folded layers stack while `rest_offset` is at
least 0.3x the grid edge length; below that, a cloth folded by hand tangles into a pile. To start folded, add `initial_folds=(SurfaceFold(...),)` to the
properties; `fabric_textures` gives the material a pile or weave, and
`display_shell=SurfaceShell(pile=...)` renders a thick cloth such as a towel with its real thickness
and a fluffy pile. A clip, hanger hook or brim fixed to the cloth is a `FIXED` deformable attachment
(`24_deformable_attachments.md`); cloth panels sewn together are one surface made
with `sew_panels` or `flat_garment` (`flat_t_shirt.md`, `canvas_tote_bag.md`).
URDF represents this surface in its static rest pose.
