---
title: 'Plush Bear Bag Clip'
description: 'A 12 cm plush bear on a lobster clasp: one squeezable stuffed volume given towel-like pile with pile_geometry and a terry texture, felt eyes and nose, badge and ear tag as decorations that deform with it, and the clasp as a rigid hang fitting attached to the head.'
tags:
  - sdk
  - base sdk
  - dynamic
  - deformable
  - volume
  - attachment
  - soft goods
  - plush
  - plush toy
  - teddy bear
  - stuffed animal
  - soft toy
  - cushion
  - keychain
  - bag charm
  - fur
  - pile
  - pile_geometry
  - fabric_textures
  - mesh_from_sdf
---
# Plush bear bag clip

A stuffed toy gives under any grip, so the bear is one dynamic volume with the `stuffed` preset:
a hand or gripper squeezes it and it springs back. Its arms, legs and ears are part of that one
body, not jointed Parts; the stuffing bends them. The fur is cloth pile, the same as a terry
towel's: model the body as one smooth form, then `pile_geometry` refines it to about 1.5 mm
triangles and sinks the surface up to 1.2 mm between tufts a few millimetres across, and
`project_uvs` with a `terry` `fabric_textures` shades it like towel cloth. Do not model fur as
tufts or strands. The felt eyes and nose, the chest badge and the ear tag are `collidable=False`
Mesh decorations that deform with the body. The clasp is a rigid Part with the `hang`
interaction, joined to the head by a `FIXED` attachment through the ribbon loop sewn into it.

```python
import math

from sdk import (
    ArticulatedObject, ArticulationType, BaseMode, BodyModel, Box, BoxGeometry, CylinderGeometry,
    Inertial, Origin, RigidBodyProperties, SphereGeometry, TestContext, TestReport, TorusGeometry,
    VolumeDeformableProperties, fabric_textures, mesh_from_geometry, mesh_from_sdf,
    pile_geometry, project_uvs, sdf_capsule, sdf_ellipsoid, sdf_sphere, tube_from_spline_points,
)

# A 12 cm plush bear on a bag clip; +Z up, the face looks toward -Y.
HEAD_Z = 0.086
HEAD_TOP = HEAD_Z + 0.023
LOOP_SUNK = 0.008  # m of the ribbon loop sewn into the head


def bear_body():
    head = sdf_sphere(0.023).translate(0.0, 0.0, HEAD_Z)
    muzzle = sdf_ellipsoid((0.011, 0.009, 0.0085)).translate(0.0, -0.019, HEAD_Z - 0.006)
    ears = sdf_ellipsoid((0.0085, 0.0045, 0.0085)).translate(0.019, 0.001, HEAD_Z + 0.017).union(
        sdf_ellipsoid((0.0085, 0.0045, 0.0085)).translate(-0.019, 0.001, HEAD_Z + 0.017))
    torso = sdf_ellipsoid((0.0185, 0.016, 0.026)).translate(0.0, 0.0, 0.048)
    # Arms hang out to the sides from the shoulders.
    arms = (sdf_capsule(0.026, 0.0072).rotate_y(-0.95).translate(0.027, -0.004, 0.050)
            .union(sdf_capsule(0.026, 0.0072).rotate_y(0.75).translate(-0.025, -0.004, 0.048)))
    legs = (sdf_capsule(0.024, 0.0088).translate(0.011, -0.002, 0.016)
            .union(sdf_capsule(0.024, 0.0088).translate(-0.011, -0.002, 0.016)))
    feet = (sdf_ellipsoid((0.009, 0.011, 0.006)).translate(0.011, -0.004, 0.006)
            .union(sdf_ellipsoid((0.009, 0.011, 0.006)).translate(-0.011, -0.004, 0.006)))
    body = (torso.smooth_union(head, 0.006).smooth_union(muzzle, 0.004)
            .smooth_union(ears, 0.003).smooth_union(arms, 0.005)
            .smooth_union(legs, 0.005).smooth_union(feet, 0.004))
    return mesh_from_sdf(body, edge_length=0.0015)


def build_object_model():
    model = ArticulatedObject("plush_bear_bag_clip", base_mode=BaseMode.FLOATING)
    model.meta["mode"] = "static"
    terry = fabric_textures(model.assets, "cream_pile", size=(0.12, 0.12),
                            color=(0.98, 0.97, 0.93), weave="terry", seed=5)
    fur = model.material("cream_plush", rgba=(0.98, 0.97, 0.93, 1.0), roughness=0.95,
                         base_color_texture=terry.base_color, normal_texture=terry.normal,
                         roughness_texture=terry.roughness)
    black = model.material("black_felt", rgba=(0.04, 0.04, 0.045, 1.0), roughness=0.85)
    white = model.material("white_badge", rgba=(0.97, 0.97, 0.96, 1.0), roughness=0.5)
    yellow = model.material("yellow_tag", rgba=(0.98, 0.72, 0.08, 1.0), roughness=0.7)
    nickel = model.material("nickel", rgba=(0.78, 0.78, 0.80, 1.0), metallic=0.9, roughness=0.25)
    ribbon = model.material("cream_ribbon", rgba=(0.93, 0.90, 0.82, 1.0), roughness=0.8)

    # Polyester fibre fill and pile fabric: about 35 g for a 12 cm bear. Its arms and legs are
    # about 15 mm thick, so 16 cells along its height (7 mm) let them bend on their own.
    bear = model.part(
        "bear", body_model=BodyModel.VOLUME_DEFORMABLE,
        volume_deformable=VolumeDeformableProperties.preset("stuffed", mass=0.035,
                                                            resolution=16),
    )
    # Towel-like pile on the whole body: the surface sinks up to 1.2 mm between tufts. This one
    # closed mesh is the body the simulation is built from.
    plush = project_uvs(pile_geometry(bear_body(), pile=0.0012, edge=0.0015, seed=3), mode="box")
    bear.visual(mesh_from_geometry(plush, "plush_body"), material=fur, name="plush_body")

    # Decorations lie on the body, deform with it and take no part in contact.
    def decoration(geometry, name, material):
        bear.visual(mesh_from_geometry(geometry, name), material=material, name=name,
                    collidable=False)

    for side, label in ((1, "left"), (-1, "right")):
        decoration(SphereGeometry(0.0022).translate(0.0085 * side, -0.0205, HEAD_Z + 0.004),
                   f"eye_{label}", black)
    decoration(project_uvs(mesh_from_sdf(sdf_ellipsoid((0.0048, 0.0032, 0.0036)),
                                         edge_length=0.0006), mode="box")
               .translate(0.0, -0.0272, HEAD_Z - 0.005), "nose", black)
    decoration(CylinderGeometry(0.0075, 0.0012).rotate_x(math.pi / 2)
               .translate(0.0, -0.0165, 0.064), "chest_badge", white)
    # A woven tag sewn into the right ear's seam, with its rivet button.
    decoration(BoxGeometry((0.014, 0.0006, 0.008)).rotate_y(-0.35)
               .translate(0.029, -0.004, HEAD_Z + 0.019), "ear_tag", yellow)
    decoration(CylinderGeometry(0.0024, 0.0016).rotate_x(math.pi / 2)
               .translate(0.021, -0.006, HEAD_Z + 0.016), "ear_button", nickel)

    # Bag clip: a ribbon loop sewn into the head, a swivel ring through it, a lobster clasp.
    model.physics_material("nickel", static_friction=0.3, dynamic_friction=0.2, restitution=0.05)
    loop = Box((0.008, 0.003, 0.012))
    clasp = model.part(
        "clasp",
        inertial=Inertial.from_geometry(Box((0.016, 0.004, 0.044)), mass=0.006,
                                        origin=Origin(xyz=(0.0, 0.0, 0.017))),
        rigid_body=RigidBodyProperties(physics_material="nickel"),
    )
    clasp.visual(loop, origin=Origin(xyz=(0.0, 0.0, 0.006 - LOOP_SUNK)), material=ribbon,
                 name="ribbon_loop")
    clasp.visual(mesh_from_geometry(TorusGeometry(0.0045, 0.0011), "swivel_ring"),
                 origin=Origin(xyz=(0.0, 0.0, 0.006), rpy=(math.pi / 2, 0.0, 0.0)),
                 material=nickel, name="swivel_ring")
    hook = [(0.0, 0.0, 0.012), (0.006, 0.0, 0.019), (0.007, 0.0, 0.029), (0.003, 0.0, 0.036),
            (-0.003, 0.0, 0.036), (-0.007, 0.0, 0.029), (-0.006, 0.0, 0.019), (0.0, 0.0, 0.012)]
    clasp.visual(mesh_from_geometry(tube_from_spline_points(hook, radius=0.0014), "lobster_hook"),
                 material=nickel, name="lobster_hook")
    # The clasp frame sits on the top of the head; the loop reaches LOOP_SUNK into it.
    model.articulation("clip_mount", ArticulationType.FIXED, bear, clasp,
                       origin=Origin(xyz=(0.0, 0.0, HEAD_TOP)))

    model.interaction("pick_up", "pick", bear, point=(0.0, 0.016, 0.048),
                      approach=(0.0, -1.0, 0.0))
    model.interaction("hang_from_clasp", "hang", clasp, point=(0.0, 0.0, 0.034),
                      approach=(0.0, 1.0, 0.0))
    model.feature("plush_body", "body", bear, visuals="plush_body",
                  description="The stuffed bear, squeezed in one hand.")
    return model


object_model = build_object_model()


def run_tests() -> TestReport:
    ctx = TestContext(object_model)
    ctx.allow_overlap("bear", "clasp", reason="the ribbon loop is sewn into the head")
    props = object_model.parts[0].volume_deformable
    ctx.check("stuffed preset", props.youngs_modulus == 1.0e5 and props.poissons_ratio == 0.45)
    low, high = ctx.part_world_aabb("bear")
    ctx.check("bear about 12 cm tall", 0.10 < high[2] - low[2] < 0.13)
    return ctx.report()
```

The body is a handful of SDF ellipsoids and capsules blended with `smooth_union`, meshed once
and given its pile; the pile stays within 1.2 mm of the body, so the piled mesh is the body PhysX
builds the simulation from. Features with their own material (eyes, nose, badge, tag) are
decorations set onto the pile, which keeps them crisp while they move with the stuffing. The
ribbon loop reaches 8 mm into the head, so the attachment pins the stuffing around it and the
bear hangs from its clasp; `compile_report.json` → `metrics.deformable_attachments[]` reports the
overlap. When a chain or cord carries the hardware, that chain is an `add_rod` with the clasp as
its end fitting (`sdk/_examples/base/keychain_with_chain.md`). A cushion or pillow is built the
same way: one `stuffed` volume, its piping and buttons as decorations, a hang loop as a rigid
attached Part.
