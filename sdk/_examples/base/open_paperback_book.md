---
title: 'Open Paperback Book'
description: 'An open paperback whose top right leaf turns: a rigid text block with a gutter strip and one bound paper leaf as a dynamic surface that dips into the gutter.'
tags:
  - sdk
  - base sdk
  - dynamic
  - surface deformable
  - book
  - page
  - page turning
  - paper
  - notebook
  - magazine
---
# Open paperback book

A 15 x 21 cm paperback lies open in the middle. The pages nobody turns are one `RIGID` text block:
both page stacks and the cover. A thin `gutter` strip down the middle, `FIXED` to the block, is
where the pages are glued. The top right leaf, the one a hand turns, is a dynamic surface of
80 g/m² paper bound to the gutter strip. It lies flat over its stack and curves down into a
30 mm gutter valley to its glued edge, as a bound page does; turned over, it bends through that
valley instead of creasing at the strip, so its weight holds it down on the left stack.

The block looks like the pages it stands for. The top of each stack is drawn as a page of the
same shape as the leaf, curving into the valley, in the same printed paper. The stack's fore
edge shows the layered page edges, and its head and tail ends show them running on into the
gutter strip, as every page of a bound book does. Turning the leaf uncovers a page that looks
like the one turned. These are visuals only (`collidable=False`); the stacks collide as boxes
that stop at the valley.

```python
from sdk import (
    ArticulatedObject, ArticulationType, BaseMode, BodyModel, Box, FeatureRegion, Inertial,
    MeshGeometry, NewtonSurfaceProperties, Origin, PhysxSurfaceProperties, RigidBodyProperties,
    SurfaceDeformableProperties, TestContext, TestReport, TextureCanvas, fabric_textures,
    mesh_from_geometry, surface_grid,
)

LEAF_W, LEAF_H = 0.145, 0.206  # m, a leaf from its glued edge to the fore edge, and its height
COVER, STACK = 0.0006, 0.006  # m, card cover and the untouched page stack on each side
GUTTER = 0.003  # m, width of the glued strip between the two stacks
VALLEY = 0.03  # m, how far from the strip a leaf curves down into the gutter
COLUMNS = 20  # cells across the leaf: 7 mm edges
EDGE = LEAF_W / COLUMNS
ROWS = round(COLUMNS * LEAF_H / LEAF_W)
INNER = GUTTER / 2 - 0.001  # m, the glued edge lies 1 mm inside the gutter strip
LOW = COVER + 0.0015  # m, height of the glued edge
# 80 g/m2 book paper: 0.14 mm at 570 kg/m3, bending as a plate with an effective 0.5 GPa,
# D = E t^3 / (12 (1 - nu^2)), about 1.2e-4 N*m.
PAPER_T, PAPER_E, PAPER_NU = 0.00014, 0.5e9, 0.3
PAPER_DENSITY = 0.080 / PAPER_T
REST_OFFSET = 0.32 * EDGE  # m, the leaf rests this far above its stack


def leaf_properties() -> SurfaceDeformableProperties:
    rigidity = PAPER_E * PAPER_T**3 / (12 * (1 - PAPER_NU**2))
    return SurfaceDeformableProperties(
        thickness=PAPER_T, density=PAPER_DENSITY, youngs_modulus=PAPER_E,
        poissons_ratio=PAPER_NU, provenance="assumed",
        physx=PhysxSurfaceProperties(
            bend_stiffness=rigidity / PAPER_T**3, elasticity_damping=0.005, bend_damping=0.001,
            static_friction=0.4, dynamic_friction=0.3,
            rest_offset=REST_OFFSET, contact_offset=1.5 * REST_OFFSET),
        newton=NewtonSurfaceProperties(
            tri_ke=PAPER_E * PAPER_T / (2 * (1 + PAPER_NU)),
            tri_ka=PAPER_E * PAPER_T * PAPER_NU / (1 - PAPER_NU**2), tri_kd=0.0,
            edge_ke=3 * rigidity / EDGE, edge_kd=0.001, particle_radius=REST_OFFSET,
            contact_ke=100.0, contact_kd=0.001, friction=0.3),
    )


def page_surface(side: int, height: float, low: float = LOW) -> MeshGeometry:
    """A page flat at ``height`` over its stack, curving down across the valley to its glued
    edge at ``low`` in the gutter strip. The leaf and the drawn stack tops share it."""
    flat = surface_grid(LEAF_W, LEAF_H, rows=ROWS, columns=COLUMNS).translate(
        side * (INNER + LEAF_W / 2), 0.0, height)

    def into_gutter(v):
        u = min(1.0, max(0.0, (abs(v[0]) - INNER) / VALLEY))
        return (v[0], v[1], low + (v[2] - low) * u * u * (3 - 2 * u))

    return MeshGeometry(vertices=[into_gutter(v) for v in flat.vertices], faces=flat.faces,
                        uvs=flat.uvs)


def quad(corners) -> MeshGeometry:
    """A textured rectangle through four corners, counter-clockwise seen from outside."""
    return MeshGeometry(vertices=list(corners), faces=[(0, 1, 2), (0, 2, 3)],
                        uvs=[(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)])


def stack_end(side: int, y: float, top: float, outward: float) -> MeshGeometry:
    """The head or tail end of one stack: its pages seen edge-on, from the cover up to the top
    page, running into the gutter as the pages do (the same curve as ``page_surface``)."""
    inner, far = INNER, GUTTER / 2 + LEAF_W
    xs = [inner + (far - inner) * i / 40 for i in range(41)]
    vertices, uvs, faces = [], [], []
    for i, x in enumerate(xs):
        u = min(1.0, max(0.0, (x - inner) / VALLEY))
        height = LOW + (top - LOW) * u * u * (3 - 2 * u)
        bottom = min(COVER, height)
        vertices += [(side * x, y, bottom), (side * x, y, height)]
        share = i / (len(xs) - 1)
        uvs += [(share, 0.0), (share, 1.0)]
        if i:
            a, b, c, d = 2 * i - 2, 2 * i - 1, 2 * i, 2 * i + 1
            faces += [(a, d, c), (a, b, d)] if side * outward > 0 else [(a, c, d), (a, d, b)]
    return MeshGeometry(vertices=vertices, faces=faces, uvs=uvs)


def printed_paper(model):
    """Cream paper with rows of grey type, the same on every page."""
    marks = TextureCanvas(512, 728)
    for row in range(30):
        y = 0.08 + row * 0.028
        end = 0.62 if row % 7 == 6 else 0.9
        marks.line([(0.1, y), (end, y)], fill=(0.45, 0.45, 0.43, 1.0), line_width=0.004)
    texture = fabric_textures(model.assets, "book_page", size=(LEAF_W, LEAF_H),
                              color=(0.93, 0.91, 0.84), weave="plain", relief=0.0, marks=marks)
    return model.material("book_paper", base_color_texture=texture.base_color, roughness=0.95)


def page_edges(model):
    """The stack's edges: fine lines of the pages' layers along the edge."""
    marks = TextureCanvas(512, 64)
    for k in range(1, 16):
        y = k / 16
        marks.line([(0.0, y), (1.0, y)], fill=(0.78, 0.76, 0.69, 1.0), line_width=0.02)
    texture = fabric_textures(model.assets, "page_edges", size=(LEAF_H, STACK),
                              color=(0.91, 0.89, 0.82), weave="plain", relief=0.0, marks=marks)
    return model.material("page_edges", base_color_texture=texture.base_color, roughness=0.95)


def build_object_model():
    model = ArticulatedObject("open_paperback", base_mode=BaseMode.FLOATING)
    model.meta["mode"] = "static"
    card = model.material("teal_card", rgba=(0.06, 0.24, 0.27, 1.0), roughness=0.88)
    paper = printed_paper(model)
    edges = page_edges(model)
    model.physics_material("paper_contact", static_friction=0.4, dynamic_friction=0.3,
                           restitution=0.0)
    top = COVER + STACK
    width = 2 * LEAF_W + GUTTER
    # The untouched pages and the cover: 0.2 kg of paper and card.
    block = model.part(
        "text_block",
        inertial=Inertial.from_geometry(Box((width, LEAF_H, top)), 0.2,
                                        origin=Origin(xyz=(0.0, 0.0, top / 2))),
        rigid_body=RigidBodyProperties(physics_material="paper_contact"))
    block.visual(Box((width + 0.004, LEAF_H + 0.004, COVER)),
                 origin=Origin(xyz=(0.0, 0.0, COVER / 2)), material=card, name="cover")
    for side, name in ((-1, "left"), (1, "right")):
        near, far = GUTTER / 2 + VALLEY, GUTTER / 2 + LEAF_W
        # The stack collides as a box that stops at the valley, so a leaf curving into the
        # gutter stays clear of it.
        block.visual(Box((far - near, LEAF_H, STACK)),
                     origin=Origin(xyz=(side * (near + far) / 2, 0.0, COVER + STACK / 2)),
                     material=edges, name=f"{name}_pages")
        # What the stack shows: its top page, shaped and printed as the leaf...
        block.visual(mesh_from_geometry(page_surface(side, top + 0.0002, LOW - 0.0003),
                                        f"{name}_top_page"),
                     material=paper, name=f"{name}_top_page", collidable=False)
        # ...its fore edge, just outside the box...
        x1 = side * (far + 0.0002)
        y1 = side * (LEAF_H / 2 + 0.0002)
        fore = [(x1, -y1, COVER), (x1, y1, COVER), (x1, y1, top), (x1, -y1, top)]
        block.visual(mesh_from_geometry(quad(fore), f"{name}_fore_edge"), material=edges,
                     name=f"{name}_fore_edge", collidable=False)
        # ...and its head and tail ends, whose pages run on into the gutter strip.
        for end, y in (("head", 1.0), ("tail", -1.0)):
            block.visual(
                mesh_from_geometry(stack_end(side, y * (LEAF_H / 2 + 0.0002), top + 0.0002, y),
                                   f"{name}_{end}_end"),
                material=edges, name=f"{name}_{end}_end", collidable=False)
    strip = Box((GUTTER, LEAF_H, 0.003))
    gutter = model.part(
        "gutter",
        inertial=Inertial.from_geometry(strip, 0.005,
                                        origin=Origin(xyz=(0.0, 0.0, COVER + 0.0015))),
        rigid_body=RigidBodyProperties(physics_material="paper_contact"))
    gutter.visual(strip, origin=Origin(xyz=(0.0, 0.0, COVER + 0.0015)), material=edges,
                  name="glued_spine")
    model.articulation("bound", ArticulationType.FIXED, block, gutter)
    # Pinch the text block's right fore edge, cover and pages together.
    model.interaction("pick_up", "pick", block, point=(GUTTER / 2 + LEAF_W, 0.0, top / 2),
                      approach=(-1.0, 0.0, 0.0), closing=(0.0, 0.0, 1.0), width=top)
    leaf = model.part("leaf", body_model=BodyModel.SURFACE_DEFORMABLE,
                      surface_deformable=leaf_properties())
    leaf.visual(mesh_from_geometry(page_surface(1, top + REST_OFFSET), "leaf_surface"),
                material=paper, name="sheet")
    # The gutter strip pins the glued edge: the nodes within 4 mm of it.
    model.articulation("glued_leaf", ArticulationType.FIXED, gutter, leaf)
    corner = (GUTTER / 2 + LEAF_W - 0.006, LEAF_H / 2 - 0.006, top + REST_OFFSET)
    model.feature("leaf_corner", "grip", "leaf",
                  regions=FeatureRegion.box(corner, (0.012, 0.012, 0.004)),
                  description="Pinch the free corner to turn the leaf over the gutter.")
    model.interaction("turn_leaf", "turn_page", "leaf", point=corner, approach=(0.0, 0.0, -1.0))
    # Its one dynamic leaf is turned, not folded or draped.
    model.action_tests("turn_page")
    return model


object_model = build_object_model()


def run_tests() -> TestReport:
    ctx = TestContext(object_model)
    ctx.allow_overlap("gutter", "leaf", elem_a="glued_spine", elem_b="sheet",
                      reason="The leaf's glued edge lies in the gutter strip.")
    low, high = ctx.part_world_aabb("leaf")
    ctx.check("leaf spans gutter to fore edge", high[0] - low[0] > LEAF_W - 0.002)
    return ctx.report()
```

The `turn_page` interaction declares the leaf a hand turns, pinched at its free corner and
swung over the gutter.
`compile_report.json` → `metrics.deformable_attachments` shows the leaf's glued nodes, and
`diagnostics.physx_solver` the 128 solver iterations the SDK gives a sheet as stiff as paper.
In Isaac Sim 6.0 PhysX the leaf rests still, turns over the gutter as a smooth stiff arc and lies
down on the left stack, also with the book turned 15° either way and the corner taken 1 cm off.
The paper is elastic and rests flat on its own stack, so a turned leaf springs back unless its
weight beats the bend in the gutter: with a 15 mm valley or a 1 GPa sheet it sprang back in two
of three such turns. Keep one dynamic leaf: two leaves in contact (stacked, or meeting in the
gutter) do not come to rest at 128 iterations, and at fewer the paper bends like cloth. Keep its
edges near 7 mm: with 6 mm edges the turned leaf sprang back, and with 3.6 mm it diverged.
