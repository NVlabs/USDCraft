# Deformable attachments

Import these types from `sdk`. Units, frames, materials and the choice of body model are in
`sdk/_docs/common/20_core_types.md`.

A dynamic surface or volume can carry rigid fittings that are moulded, sewn or clipped onto it
(a key ring in a silicone figure, a handle in a rubber plunger cup, a cap's brim, a clip on a
towel, a shoe's cupsole under its upper, a plush toy's clasp); a dynamic surface can be joined to a dynamic volume (a cape on a squeezable toy), and
two dynamic volumes to each other (foam layers of different firmness glued together, see
`sdk/_examples/base/layered_foam_cushion.md`). Join each pair with a `FIXED` articulation; either Part may be the parent. Besides
`FIXED`, a dynamic Part takes only a `FLOATING` edge, which joins nothing (Independent deformable
bodies below), and two dynamic surfaces cannot be attached to each other: PhysX
holds nothing between them, so cloth joined along a seam is one surface sewn with `sew_panels`
or `flat_garment` (Sewn panels and garments in `22_dynamic_surfaces.md`). Rigid fittings keep their own `Inertial` and `RigidBodyProperties`
and may carry further joints among rigid Parts, on either side of the deformable: a clasp gate
on the key ring, or a carrier that swings on a `SPHERICAL` joint with a punching bag's volume
`FIXED` to it, which the volume rides.
A deformable fastened to a second Part that already has its place in the tree (a folding stool's
seat sewn to both crossed frames, which are joined by their hinge) takes that second fastening
with `model.attach(name, deformable, other)`: the same FIXED attachment, kept outside the Part
tree, so neither frame needs two parents.

In PhysX the attachment pins the deformable's simulation nodes that lie inside, or within 4 mm
of, the other body (between a dynamic volume and another dynamic surface or volume, only the nodes
inside each other), and switches off contact between the two. Two deformables fastened to the
same rigid fitting that start within contact reach of each other (a belt lying on a coat, both
sewn to one buckle) do not collide with each other either, and a deformable does not collide
with another rigid Part its pinned edge is sunk into (a leaf sewn to one stem segment reaching
into the next), so keep such layers where they rest. A rigid Part fastened to a cover that is
bonded onto a dynamic volume does not collide with that volume when it is sunk into it at rest (a
tablet stand's ledge sewn to the cover and set 10 mm into the foam, an eye mask's cable anchor
sewn to the cover inside the batting; with that contact both diverged in PhysX), so sew such a
fitting to the cover or to the volume, whichever the real part is joined to. Keep a sheet that
must rest on a neighbouring part (a cover on its text block) at least its `rest_offset` from it at rest,
and so from every rigid part of the asset it lies against without being attached there (a leaf
under a hinged cover, a lining inside its frame, a garment under its buttons): nodes closer than
`rest_offset` are pushed out from the first step and pressed into the part when the asset is
dropped, squeezed or draped, and the compile report warns when a rigid part holds 1 % of a
surface's nodes that close. Where the sheet really is joined to the part, attach it. Make the geometry overlap where
the real parts are joined: sink a stem, tab or rivet of the fitting several millimetres into the
volume, or close the clip's jaw around the cloth edge. A fitting that only touches the surface
pins few nodes and pulls away under load. A rigid fitting `FIXED` to a dynamic volume holds
only the volume's simulation-grid nodes inside it (cells of the volume's longest side /
`resolution`), not the vertices of its drawn mesh: sink a stem, washer or tab at least one cell
across into the volume, or raise `resolution` until the cells are smaller than the fitting. A
small hard bead, eye, zipper pull or valve that cannot fill a cell is drawn as a
`collidable=False` Mesh visual of the volume, which deforms with it. A plush brachiosaurus's
rigid eyes filled 0.06 of a 35 mm cell and fell 32 cm when the toy was picked up, and a bean-bag
chair's zipper slider, a bolster's zipper pull and a boat fender's valve under one cell came away
too; with the eyes drawn as visuals of the body the pick held. A cloth joined to a volume holds only where its nodes
lie inside the volume or within 1.5 mm of its surface: lay the sewn edge on the volume or sink it
in, and keep the rest of the cloth farther away so it can hang. A cover or skin drawn 2 mm or
more off the body it wraps holds nowhere, and since the attachment switches off their contact it
falls through that body; draw it on the body, at most 1.5 mm off. The same switch applies to a
cloth `FIXED` to a rigid Part: the cloth no longer collides with any of that Part, pinned or
not. Pin it only where it lies on the Part and keep the rest of it off that Part: a wall map
rolled back around the rod it is pinned to, a canopy draped over the frame its corners are tied
to, a calendar sheet pushed against its clip bar and a strip curtain folded over its header all
passed into the Part, while the map hung flat from its rod dropped and was lifted without
penetration. Separate sheets sewn together through a rigid stay (an organizer's divider between
two stiffeners) stay at least `3 * rest_offset` from each other and from other cloth except at
the pinned seam: a divider 2 mm from the box wall at 3.4 mm rest offsets fought its pins until
the box diverged, and the box alone rested. A dynamic rod does not run through a rigid ring,
eyelet or grommet (a roman shade's cord through its slat rings diverged at the first contact);
end the rod at the ring or draw the threaded run as a visual. A calyx or leaf bonded to a
fruit holds over its whole bonded disc, sunk into the fruit or within 1.5 mm of it, not at a
point: a strawberry calyx resting in its stem dimple held one node, and lifting it stretched the
calyx 1.36-fold. Keep the bonded region of a leaf a gripper may take away from its tip. A calyx,
stem or leaf tuft that a hand picks the body up by carries the whole body, hundreds of times its
own mass: make it a `RIGID` Part (`collidable=False` on the thin leaf visual, a small block sunk
into the fruit as its collider) `FIXED` to the volume, as for a carry handle below. Two
strawberries lifted by 0.04-0.05 g calyx surfaces carrying 12-29 g of flesh tore them 2 to 11
times their area at any calyx modulus; the same calyx as a 0.4 g `RIGID` Part lifted the fruit
with 0.99 of the hand's rise.
Declare the overlap in `run_tests` with `ctx.allow_overlap`. `compile_report.json` →
`metrics.deformable_attachments[]` gives each attachment's `holding_vertices`, the vertices of
the deformable's mesh it holds, and for a rigid Part on a dynamic volume `volume_grid_nodes`, about
how many simulation-grid nodes it holds, with the cell size `volume_cell_m`; below 1 it pulls out.
`usdcraft check` fails an attachment that holds no node, and warns when one joining two
deformables holds only one or two, which is a point or a line, not a bond. A deformable
pinned to two or more rigid Parts needs a free span between the pinned regions: when half or more
of its nodes are pinned (a short tab or webbing loop joining a buckle and a ring), PhysX drives
it as a stiff over-constrained link and the asset blows up, and the compile warns
(`metrics.over_pinned_deformables`). Join such Parts directly with a `FIXED` articulation and
make the short strip a visual of one of them, or leave a span several mesh edges long free to
bend. A small fitting that pins three or fewer nodes and carries a Part on a moving joint (a
zipper slider with a hinged pull tab) swings about those nodes like a pendulum and keeps
pushing the soft body: a 3.9 g slider on three leather nodes with a 4.8 g tab rocked a standing
briefcase over within 5 s, and it stood without the tab or with the slider pinning six nodes.
`usdcraft check` warns (`check_generation_jointed_accessory_pins`); sink or widen the fitting
so it pins more nodes, or make a part that only hangs at rest part of the fitting. Newton and URDF keep only the rest-pose relation. See `sdk/_examples/base/dynamic_volume_keychain.md`.

## Carry handles on a soft body

A handle, strap or loop by which a hand carries a dynamic volume (a cushion, pillow, pouf,
sandbag or pet bed with a fabric or webbing handle) is not a dynamic surface FIXED to the volume:
lifted by it, PhysX tears the surface's triangles next to its sewn ends and the grip, at any
modulus, and the body stays down. A knee pillow lifted by the free arc of its fabric strap rose
0.4 % of the hand's rise with the strap at E 8e6, 1e9 or 3e9 Pa alike; a 1.9 kg pouf by its loop
0.2 %, a 15 kg sandbag by its top handle 0.4 %. Make the carry handle a `RIGID` Part drawn with
the fabric's texture (webbing barely stretches under a carried load), with a tab at each end sunk
into the volume where it is sewn and `FIXED` to it. The handle holds only the volume's
simulation-grid nodes inside its tabs (cells of the volume's longest side / `resolution`), so make
each tab a block at least one cell across in every direction, not a thin strip of webbing: about
30 mm for a body under 1 kg, about 70 mm for a heavy one on soft foam (with a 15 kg sandbag the
foam round 3 mm tabs gave way and the body rose 0.77 of the hand's rise; with 70 mm blocks 0.94),
or raise `resolution` until the cells are smaller than the tabs. A body over about 5 kg needs
tabs two cells across in every direction: a 12 kg tackle bag on 72 mm tabs in 50 mm cells slid
13 mm off its strap when lifted. The same holds for any rigid fitting sunk into a
volume: a flange sunk less than a cell pins one layer of nodes, which turns as a hinge (a bath
pillow's suction cup 11 mm into 20 mm cells spun 180 degrees in the foam). A pouf's loop with 3 mm thick
tabs in 45 mm cells filled half a cell and pulled out. Fix the handle to the part that carries
the load when the asset has a rigid one: a lap desk's strap belongs on its rigid tray, not on the
foam pad beneath it. A handle the hand lifts the asset by is `RIGID` even when it is rubber: a
water bottle's rubber bail drawn as a dynamic volume carrying the steel bottle tore when the
bottle was lifted by it, so make the bail a `RIGID` Part jointed to the cap. `usdcraft check` warns about a handle whose
tabs fill less than one grid cell (`check_generation_handle_anchor`). A rigid Part fixed to a
dynamic volume always collides through convex pieces, even when it receives a hand or another
part: PhysX's attachment to an SDF collider let a 15 kg sandbag's handle pull out. A handle meant to flex can be
an `add_rod` whose `start` and `end` are two small `RIGID` tabs, each sunk into the volume and
`FIXED` to it (0.94); a rod cannot be attached to a deformable directly. Draw the handle where the real one is, standing up as it rests if it does: lifted by a
handle at one end or side, the body pivots about its far edge before it leaves the floor. A
handle that is part of a bag's own sewn surface (Sewn panels and garments in
`22_dynamic_surfaces.md`) stays in that surface. `usdcraft check` warns about a dynamic surface
held by a dynamic volume over less than half of its nodes
(`check_generation_surface_strap_on_volume`); a part that only hangs (a cape, a tag, a chin strap)
stays a surface.

## Layered soft bodies

One cushion, pillow or mattress is one dynamic volume; a topper, crown or core of another foam is
its texture or a stiffer material over the whole body, not a second volume bonded to it. A cloth
cover attaches to the outermost body only, and attachments among dynamic bodies never close a
loop (cover to bladder, cover to crown, crown to bladder): a water pillow built so threw itself
off the table at 78 m/s when dropped, and without either inner layer it settled.

## Slats on soft strips

A mat, rack or blind made of a row of rigid slats or bars joined by soft strips, cords or a
fabric backing (a roll-up dish rack, a bamboo cooling or sushi mat, a roller or roman shade) is
either one dynamic sheet whose bending stiffness is the assembly's, with the slats drawn on it as
visuals, or a chain of `RIGID` slats on `REVOLUTE` hinges (see the armature floor for a run of
hinged links in `30_articulated_object.md`). Never attach each slat to a cloth: lifted at one
end, the strips carry every slat, and the attachments tear or the solve diverges. A roll-up dish
rack of steel bars on silicone strips tore 18 mm at its attachments and reached 45 m/s when
picked up, at any damping; roman shades with slat rods and a bamboo roller shade built so
diverged in most of their tests, while a bamboo cooling mat drawn as one sheet passed every test.

## Independent deformable bodies

A request for several separate soft pieces (a pair of socks or gloves, a pair of ear plugs, the
two halves of a split bun, a handful of foam peanuts or loose leaves, a muffin in its paper cup)
makes each piece its own `SURFACE_DEFORMABLE` or `VOLUME_DEFORMABLE` Part. The first piece is the
root and each other piece hangs from it on a `FLOATING` articulation whose `Origin` places it;
a loose rigid piece among them (a clip lying on a towel) takes a `FLOATING` edge the same way.
A `FLOATING` edge joins nothing: the pieces are separate bodies that meet only by contact,
friction and gravity. Mirror a left and right piece in the geometry itself, since an `Origin`
cannot mirror. Keep neighbouring pieces at least twice their `rest_offset` apart and flat
sheets stacked on each other (newspaper pages, gauze pads) at least twice their `contact_offset`
apart: four sheets laid 2.1 rest offsets apart flew off each other, 6 mm apart they rested. Two
stacked volumes rest about 5 mm apart (twice their fixed rest offset); start them that far apart,
since touching volumes push each other off at the first step. Declare every piece that rests on
the table or on another piece with `ctx.allow_isolated_part`. Keep the default solver iterations
for a stack of sheets: 128 iterations, right for a single book leaf, made a folded multi-sheet
newspaper explode. A stack of more than a few sheets that is handled as a block (a pad of gauze,
a ream) keeps two dynamic sheets on top of a `RIGID` block of the rest, as a book does.
Pieces that are sewn, moulded or glued together stay on `FIXED` attachments. Each piece is a
separate PhysX deformable, so the simulation cost grows with the number of pieces; above about
16, model the pile with fewer representative pieces. Newton and URDF keep each piece's rest
shape and the floating edge.
