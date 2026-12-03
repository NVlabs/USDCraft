# Soft Goods: Shoes, Caps and Bags

## Purpose

Footwear, headwear, bags and other sewn goods are made of a few smooth main forms with panels,
seams and trims lying on them. Build them the way they are made: shape the main form from
cross-sections or an outline, hollow it, then cut each panel from a thin layer over that form
so it follows the surface. Do not stitch vertex rows by hand; the helpers below give smooth,
watertight meshes that booleans and smoothing accept.

Executable examples: `sdk/_examples/base/toddler_sneaker.md` (lofted last, dynamic suede upper,
rigid cupsole with toe cap and heel counter, strap and laces drawn into the upper's texture, lace
ends as rods),
`sdk/_examples/base/six_panel_cap.md` (warped dynamic crown, rigid stitched brim) and
`sdk/_examples/base/plush_bear_bag_clip.md` (stuffed volume with pile, decorations and clasp).

## Set the proportions first

Fix the main form's proportions before modelling: overall length, width and height, and the
height of its top line at a few stations along it (heel collar, instep, toe). Give the outlines
you need as short point lists in metres: a footprint or brim seen from above, a panel edge seen
from the side. Six to fifteen points are enough; the helpers smooth them. Settle the main form's
silhouette before adding any detail.

## Main forms

| Form | Construction |
| --- | --- |
| Shoe upper, bag body, cushion | `superellipse_side_loft(sections)`: cross-sections `(y, z_bottom, z_top, width)` along one axis, each a superellipse; shrink the end sections so the ends are round |
| Crown, dome, toe box | an ellipsoid (`SphereGeometry(1).scale(rx, ry, rz)`) or SDF ellipsoid, reshaped with `warp_geometry` |
| Sole, brim, strap, tab, tongue, bag panel | `rounded_slab_geometry(outline, thickness, edge_radius=...)`: a traced outline with thickness and rounded rims |
| Body whose parts flow into each other | SDF smooth unions (`53_sdf_organic_blending.md`) |
| Varying section along a curved path | `sweep_profile_along_spline(..., sections=[SweepSection(...)])` (`45_wires.md`) |
| Fabric or leather sheet that bends in use (cap crown, shoe upper, bag body and straps) | the sheet's middle surface as rings of points about 5–8 mm apart, simulated as a dynamic surface whose display shell gives it thickness (Physics below) |
| Static sheet piece with a wall (a panel on a rigid body, a moulded trim) | an open surface mesh given thickness by `solidify_geometry(surface, thickness)` |
| Symmetric object | model one half, then `mirror_geometry(half, axis=...)` |
| Rows or rings of identical trims (eyelets, studs, stitches) | `array_geometry` / `radial_array_geometry` |

`superellipse_side_loft` lofts along +Y; rotate the result to the axis you need.

## Hollow forms and openings

Subtract a smaller copy of the form for the wall, then subtract the opening:

```python
upper = boolean_difference(outer, inner, merge_planar_faces=False)
upper = boolean_difference(upper, opening_prism, merge_planar_faces=False)
```

For a loft, the inner form is the same sections shrunk by the wall thickness, with the end
sections dropped so the ends stay closed. A foot opening, bag mouth or cap band is a prism
(an elliptical cylinder, or an extruded outline) that cuts the form from above or below.

Pass `merge_planar_faces=False` to `boolean_union`, `boolean_difference` and
`boolean_intersection` on curved meshes: the default merges coplanar triangles, which suits flat
CAD faces but is slow on, and can fail for, lofted, ellipsoid or SDF meshes.

## Panels, trims and seams on the surface

A panel is a thin skin over the form, kept inside a region:

```python
skin = boolean_difference(grown_by_1_5_mm, form, merge_planar_faces=False)
toe_cap = boolean_intersection(skin, region, merge_planar_faces=False)
```

The grown form is the same construction with sections (or radii) 1 to 2 mm larger. The region
is any solid: a box for a strap band, an elliptical prism around an opening for a collar, or an
outline traced from the side view given depth through the whole object
(`rounded_slab_geometry(outline, 0.2, edge_radius=0.0, smooth=False)` warped into the XZ plane).
Thicker skins make padded collars and straps; a skin 2 mm out and 3 mm thick sits on top of the
panels under it. Seams and stitch rows are `tube_from_spline_points` along points computed on the
form's surface, and small trims (buttons, eyelets) are primitives placed on it.

## Bending and warping

```python
warp_geometry(geometry, fn)  # fn(x, y, z) -> (x, y, z) for every vertex
```

Warp after shaping: a toe spring lifts the front of a shoe, a brim curves down at its sides, a
crown's front stands taller than its back. For a local bulge or dent use
`push_geometry(geometry, center=..., radius=..., offset=...)`. Apply the same warp to the form
and to every panel and trim on it so they stay together. Keep the function smooth; it moves
vertices without changing faces, so do not warp sharply over a few triangles.

## Fabric texture

```python
fabric = fabric_textures(model.assets, "twill", size=(0.2, 0.2), color=(...), weave="twill")
crown = project_uvs(crown, mode="box")
```

`project_uvs` gives a copy with UVs spanning the bounding box's longest side, so pass that side
as `fabric_textures(size=...)`. `mode="box"` projects each vertex along its normal's main axis
(seams stretch slightly where it changes); `mode="planar", axis="z"` suits flat pieces such as a
brim. Meshes without UVs render their material color.

Plush fur, terry and fleece are pile, as on a towel: model the body as one smooth form, then
`pile_geometry(body, pile=0.0012, edge=0.0015)` sinks its surface between tufts a few millimetres
across, and `project_uvs` with `fabric_textures(weave="terry")` shades it as towel cloth
(`sdk/_examples/base/plush_bear_bag_clip.md`). Never model fur as tuft or strand meshes: hundreds
of small pieces multiply collision work and slow every check, compile and render, and still do
not read as pile.

Pick the weave from the material: `twill` for caps and denim, `knit` for knit uppers and
beanies, `mesh` for sports mesh, `suede` and `leather` for shoe overlays and bags, `plain` for
canvas.

Trims that lie on the cloth (laces, a fabric strap, ribbon, piping, a sewn label, stitching) are
drawn into the cloth's own maps: pass a `TextureCanvas` as `fabric_textures(..., marks=canvas)`.
The canvas spans the same 0-1 UVs as the fabric (canvas x along U, its top edge at V = 1); its
opaque strokes replace the weave's color and stand slightly proud in the normal map. Marks need
UVs that put each point of the surface at its own place in the texture. `project_uvs` box mode
maps every side onto the same square, so a mark drawn for the top would repeat on the sides; a
surface built as rings of points gets its own unwrap instead: U the distance along the form, V
the distance around each ring from the top line, both divided by the texture's side, with the
seam where it is hidden (under a sole, inside a fold) (`toddler_sneaker.md`).

## Physics

Choose each part's body model from its material and from what hands and grippers do to it every
day, whatever the request says it is for. A part that a normal grip visibly deforms is a dynamic
surface or volume, not a rigid body:

| Object | Body model |
| --- | --- |
| Stuffed toy, plush doll, cushion, pillow | one `VOLUME_DEFORMABLE` Part with the `stuffed` preset; limbs, ears and tail are part of that body, not jointed Parts. A hang loop, tag or clasp is a `RIGID` Part whose loop or stem is sunk several millimetres into the body (`plush_bear_bag_clip.md`); a carry handle, strap or loop it is lifted by is a `RIGID` Part FIXED through tabs sunk into the body (Carry handles on a soft body in `24_deformable_attachments.md`) |
| Cap | crown: `SURFACE_DEFORMABLE` fabric middle surface whose curved rest shape and bending stiffness hold the dome; brim: `RIGID` stiffened board overlapping the crown's front edge (`six_panel_cap.md`) |
| Shoe | upper: `SURFACE_DEFORMABLE` leather or knit sheet; sole: `RIGID` cupsole, which may carry a compliant-contact material, overlapping the upper's lasted bottom, with the stiffened toe cap and heel counter on it (`toddler_sneaker.md`) |
| Sandal, slide | sole: `RIGID`, or a `RIGID` outsole with a `VOLUME_DEFORMABLE` footbed FIXED on it; each strap: a `SURFACE_DEFORMABLE` webbing or leather band whose ends are sunk into the sole, standing as an arch by its own bending stiffness (webbing values below); a buckle or slider on a strap is drawn into the strap's texture, or is a small `RIGID` Part that pins only a few node rows of the band |
| Bag, tote, pouch | body and the straps sewn to it: one connected `SURFACE_DEFORMABLE` mesh; buckles, D-rings, zipper pulls and handle fittings: `RIGID` Parts |

Join every rigid piece to its sheet or volume with a `FIXED` articulation and make their geometry
overlap where they are sewn, bonded or lasted (`24_deformable_attachments.md`): the
attachment pins every simulation node within 4 mm of the rigid piece, and the two no longer
collide. A rigid piece therefore stiffens all of the sheet it covers, takes every press or grip
that reaches it first, and drags the whole object when pulled; keep rigid only what is hard in
the real object, such as a brim board, a cupsole, a heel counter, a buckle, a D-ring or an aglet.
A trim softer than the surface it sits on is not a `RIGID` Part: laces tied or lying across an
instep, a fabric or hook-and-loop strap, a ribbon, a fabric label and piping are drawn into the
surface's texture (Fabric texture above). Only what hangs free moves on its own: a lace end or
ribbon tail is an `add_rod` whose start is the nearest small rigid fitting it leaves, such as the
knot of a bow as a Part a few millimetres across sunk into the surface, which pins only the nodes
under it (`toddler_sneaker.md`). `RIGID` with a compliant-contact material serves only a thin soft
layer or skin on a hard body: the felt pad of an eraser, the rubber grip of a tool, a soft-vinyl
figure.

Take a sheet's material values from the material: a woven or knitted fabric bends with a fabric
bending rigidity (a structured cap crown with fused interlining about 4.5e-4 N·m, a slouching
cotton crown 1e-5–3e-5 N·m); leather, rubber and film bend as plates, D = E·t³ / (12·(1 − ν²)).
Dense woven webbing (sandal and bag straps, seat-belt-like nylon or polyester bands 1.5–2 mm
thick) is far stiffer than canvas: take about 5e-4–3e-3 N·m. A sandal's strap is an open band
standing as an arch with only its ends held, so it gets none of the stiffening a closed curved
shell such as a cap crown has: with the canvas value 8e-5 N·m the three straps of a hiking
sandal folded onto the footbed (shape change 24–35 % of their size) at 128 solver iterations,
and at 8e-4 N·m they held within 1.5 %. A rigid buckle fixed across the middle of such a band,
pinning 13 of its 49 node rows while the sewn ends pinned 8 more, made the sandal run away at
any strap stiffness and at twenty times the buckle's mass; with a single bar pinning 5 rows, or
with the buckle drawn into the texture, it rested (PhysX).
A structured bag keeps its box shape when empty (a travel or school backpack, a laptop bag, a
camera bag, a hard case) because its walls are fabric laminated over foam or board. Its sheet
bends as that lined wall, a plate of the lining: a 3–5 mm closed-cell foam panel (E 1–3 MPa)
gives about 2e-3–3e-2 N·m. With plain canvas values (about 1.5e-4 N·m) a 0.5 m backpack folds
into a heap under its own weight. Such a wall stands by the bag's box shape; the SDK gives a
surface authored standing (taller than twice its gravity-bending length and than 0.2 of its
extent) 128 solver iterations, without which PhysX bends it several times more easily than its
material (a 0.57 m backpack with a 1.2e-2 N·m wall sagged 8 cm and stayed on the table when lifted
by its handle at 16, and sagged 2 cm and lifted clear at 128). A bag authored lying flat keeps 16;
set `solver_iterations=128` for a structured one, stating that reason. A slouchy tote, drawstring bag or pouch keeps the fabric value
and is authored as it rests. A soft bag carried full by its handles (a duffel or tote packed to
several kilograms) also takes `solver_iterations=128`: at 16 its canvas stretched up to double
beside the handles of a 6 kg duffel, at 128 under 2 %.
Build the middle surface with near-equilateral triangles about 5–8 mm across: rings of points
around the form, with a count that grows with each ring's circumference, joined into strips. Give
it its thickness with `display_shell` and its look with `project_uvs` and `fabric_textures`.

A dynamic surface simulates one mesh. Panels, seams and soft trims sewn into it are drawn into its
one fabric texture as `marks`; a print, label or patch lying on it is a `collidable=False` Mesh
decoration of the surface Part (a `decal`), which bends with it; stiff panels go on the rigid
Parts, and a hard button or rivet that must show is its own small attached rigid Part. A dynamic
volume carries eyes, badges, prints and stitching as `collidable=False` Mesh decorations that
deform with it.
