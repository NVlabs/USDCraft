# Dynamic surfaces

Import these types from `sdk`. Units, frames, materials and the choice of body model are in
`sdk/_docs/common/20_core_types.md`.

Pass `surface_deformable=SurfaceDeformableProperties(...)` to `model.part` or `model.link`
with `body_model=BodyModel.SURFACE_DEFORMABLE`. Use exactly one collidable `Mesh` visual: this
is the explicit simulation middle surface and also the display/collision mesh. A print, label,
sticker or patch that lies on the surface is a further `Mesh` visual of the same Part with
`collidable=False` (`decal` makes one): it follows the surface triangle under it as the surface
bends and takes no part in contact. A visual-only visual of another Part lying on the surface
stays rigid with that Part while the surface under it bends, and the compile warns about it.
Author thickness as material data, and use `Origin` to position the visual. A dynamic surface uses
`BaseMode.FLOATING`, no rigid inertia and no rigid body settings. Fittings sewn or clipped onto
it are Parts joined by a `FIXED` attachment (see `24_deformable_attachments.md`); a separate loose
piece of the same request (the second sock of a pair) is its own Part on a `FLOATING` edge (see
Independent deformable bodies in `24_deformable_attachments.md`); tables, rails, hangers and other objects the cloth only rests
on or hangs from are separate assets placed by the consuming scene.

Required `SurfaceDeformableProperties` fields:

- `thickness` [m], `density` [kg/m³], `youngs_modulus` [Pa], `poissons_ratio` in [0, 0.5).
- `provenance`: `assumed`, `measured`, or `user_provided`.
- `physx=PhysxSurfaceProperties(bend_stiffness=..., elasticity_damping=..., bend_damping=...,
  static_friction=..., dynamic_friction=..., rest_offset=..., contact_offset=...)`.
- `newton=NewtonSurfaceProperties(tri_ke=..., tri_ka=..., tri_kd=..., edge_ke=..., edge_kd=...,
  particle_radius=..., contact_ke=..., contact_kd=..., friction=...)`.

All coefficients are finite and nonnegative; thickness, density, modulus, Newton `tri_ke`,
`particle_radius`, and `contact_ke` are positive. PhysX contact offset exceeds rest offset;
static friction is at least dynamic friction. PhysX 6 surface contacts use dynamic friction;
static friction is stored but has no separate solver effect. Offsets and radius are metres. Newton coefficients
are independent from PhysX coefficients; no implicit stiffness/damping conversion is performed.
`area_density` is density × thickness [kg/m²]; mass uses the middle-surface area. PBR properties
only control appearance.

PhysX `bend_stiffness` is **Pa**, not plate rigidity D [N·m]. PhysX incorporates thickness³,
so pass `D / thickness**3`. The exporter writes the coefficient unchanged. Zero deliberately
disables bending resistance. Describe the assumption and units beside the parameter derivation.

Woven and knitted fabric bends far more easily than a solid plate of the same thickness,
because its yarns slide: take D from fabric bending rigidity (Kawabata B; 1 gf·cm²/cm ≈
1e-4 N·m), about 2e-6–1e-5 N·m for thin cotton, silk or jersey, 1e-5–3e-5 N·m for a terry towel
and 3e-5–1.5e-4 N·m for denim, canvas or felt. Dense webbing and strapping (a nylon or
polyester band 1.5–2 mm thick: sandal and bag straps, belts, harness and seat-belt webbing) is
woven so tightly that it bends at about 5e-4–3e-3 N·m, five to twenty times canvas; the canvas
range already allows for its yarn slip. A sandal's webbing straps authored at 8e-5–1.2e-4 N·m
folded onto its footbed, at 8e-4 they stood (`56_soft_goods.md`). A homogeneous sheet (paper, film, rubber) is a
plate: D = `E * thickness**3 / (12 * (1 - nu**2))`, i.e. `bend_stiffness = E / (12 * (1 -
nu**2))`. On a cloth, the plate formula gives a D many times too high, and a folded cloth
springs open at its crease.
Fabric barely stretches along its yarns, so its in-plane stiffness, `youngs_modulus` x `thickness`
[N/m], is far higher than its softness in bending suggests. Textile tensile tests (KES-FB1) load a
strip to 490 N/m, where woven cotton, linen, canvas, satin or burlap extend a few percent: take
about 5-20 kN/m for a woven fabric and about 1-5 kN/m for a knit or jersey, and divide by the
thickness (a 0.45 mm cotton at 10 kN/m is about 22 MPa). Well below that the cloth stretches like
a rubber sheet where it carries weight: a 0.45 mm cotton case at 1 MPa (450 N/m) around a 12 kg
water pillow stretched 10 cm when pinched at its edge and lifted, the pillow staying on the table,
and lifted the pillow's edge with it from 9 kN/m. Over eleven stored cloth assets authored at 9-900
N/m, 10 kN/m kept a burlap sack's and a mesh hamper's shape at rest that had slumped, and calmed a
stage curtain's and a canopy's fast nodes; a satin swag gathered on two rings swayed on at rest
instead. A stretch fabric's elastic band or a rubber sheet is not a fabric: keep its own modulus.
Newton membrane, damping and contact coefficients belong to its own discretization; derive or
select them independently and document their source. Equal numeric coefficients do not
establish equivalent backend response. Distinguish assumed starting values from tested solver
settings and from measured material properties.

Set Newton `edge_ke` from the same plate rigidity as PhysX, D = `bend_stiffness`·thickness³
[N·m]. Newton scales `edge_ke` by edge length, so the matching value is about 3·D·|e|/(A₁+A₂)
for an edge |e| shared by triangles of areas A₁ and A₂, which is about 3·D/h on a regular grid
of cell size h. `diagnostics.newton_bending` reports this reference and the authored ratio;
the compile report warns outside 0.3–3×. A much softer `edge_ke` lets the Newton surface
crumple where PhysX stays flat.

Choose simulation resolution for the dimensions and expected bending/contact features. Start
with a modest grid (the example uses 32 × 32 cells) and refine only where bending or contact
features need it. Use textures for sub-grid weave rather than dense simulation geometry.
Inspect `compile_report.json` → `metrics.surface_deformables[].diagnostics` for edge-length
distribution, triangle quality, thickness/radius ratios and backend coefficients with units.
Review the PhysX coefficient and plate-reference ratio for unit mistakes, without treating the
reference as a required material value. Repair mistakes in `model.py` and compile again.
Newton `tri_kd`, `edge_kd` and `contact_kd` are stiffness-proportional damping times [s];
compare them with the solver step through `diagnostics.newton_per_node`. Keep `tri_kd` at 0:
Newton's membrane damping acts along the current strain direction, which is ill-defined near
rest, and gives the surface net momentum; damp with `edge_kd` and `contact_kd` instead. Newton `contact_ke` and
`contact_kd` act on each particle, so the same values become stiffer and more strongly damped
relative to node mass as the grid is refined or area density falls. After changing resolution
or area density, recheck `newton_per_node` against the executable example.

`surface_grid(width, depth, rows=16, columns=16)` returns a bounded, centred XY `MeshGeometry`
with +Z triangle winding and UVs. See `sdk/_examples/base/dynamic_surface_cloth.md` for an executable
example. Author a single middle surface, avoiding degenerate/duplicate faces, inconsistent
winding and nonmanifold edges. A sliver triangle (three nearly collinear corners) can make PhysX
go non-finite on the first step, so a hand-made triangulation of a concave outline keeps only
triangles whose edge midpoints lie inside the outline. Coincident vertices become one simulation node and UV seams are
exported as face-varying UVs, so keep a small gap where two edges must stay unconnected. Open
boundaries are allowed. In PhysX the surface collides with itself node by node, so a cloth folded
or bunched by hand keeps its layers apart when `rest_offset` is at least 0.3× the edge length;
below that, layers pass through each other between nodes and tangle, and the compile report
warns. Folded layers settle about twice `rest_offset` apart. Separate surfaces stacked at rest
(the tulle layers of a tutu, a lining under a shell) stay apart by contact only when their rest
spacing is at least the sum of their `rest_offset` values plus 1 mm; where layers lie closer, set
`rest_offset` to at most a third of their spacing, below 0.3× the edge length if need be, since the
self-collision advice above does not override this. The same holds for layers of one surface
(a pouch's front and back, a pocket, a flap, the layers `flat_garment` builds): nodes within twice
`rest_offset` of each other in the rest shape are left out of self-collision and pass through each
other, so keep such layers at least `3 * rest_offset` apart (a shielding pouch drawn with its
layers 2.05 mm apart at a 1.4 mm `rest_offset` crossed 4.9 % of its triangles in a drop). Layers
drawn apart also need room to move before their contact shells meet: keep them at least
`2 * rest_offset + 1.5 mm` apart as well, which decides on a small item with a rest offset near
1 mm (a glove, a purse, a small pouch), and keep that gap up to the seam rather than letting the
layers narrow towards it. Gloves whose layers lay 3 rest offsets (2.5-4.2 mm) apart crossed
themselves in nearly every drape, and a coin purse whose panels narrowed towards their seams
crossed 4.4 % in a drop; the compile report warns about both. Layers folded by `initial_folds`
start in contact, about twice `rest_offset` apart, and need no more room.
Separate surfaces (feathers, leaves, petals, strands of a net) must not touch or overlap in the
authored pose: keep each at least the sum of their `rest_offset` values plus 1 mm from its
neighbours, or join them into one surface (a duster of 20 overlapping plume surfaces crossed 22 %
of its triangles just settling). Do not draw a sheet folded into many
stacked layers (a space blanket in its pack): `usdcraft check` fails
(`check_generation_surface_stacked_layers`) a surface whose `rest_offset` is under 0.1× its
median edge while many of its nodes lie within twice `rest_offset` of another layer's nodes,
since PhysX self-collision then overflows its contact buffer and the simulation fails. A mylar
blanket drawn folded six times into 64 layers 0.12 mm apart, at a `rest_offset` 0.0068× its
edge, ended in a CUDA error; folded twice, at 0.32× a 12.5 mm edge with layers 8 mm apart, it
rested. Fold a sheet into a few layers at most, at `rest_offset` at least 0.3× the edge and the
layers at least twice `rest_offset` apart, and show a tightly folded pack as a rigid body or a
texture. Six tulle layers 2–8 mm apart at a 4 mm
`rest_offset` were thrown through the table at the first step and rested at 1 mm. Cut an
opening (a coat's front, a neckline) along the mesh's own edges or with `flat_garment`
`openings` rather than clipping triangles afterwards, and lay a collar, lapel or flap at least
twice `rest_offset` off the layer under it: a coat with 1.6 mm edges left by clipping its front
and a collar 2.3 mm above its neckline, at a 3.6 mm `rest_offset`, was blown apart by its own
self-collision at load and rested once that was switched off. Cloth sewn
from several panels is one surface built with `sew_panels` or `flat_garment` (Sewn panels and garments below).
Pinned or grasped nodes are outside this surface capability.

The visual mesh is the surface's rest shape: both backends keep its lengths and bend toward its
angles, so a curved rest mesh keeps its curve and a flat one lies flat. A cloth whose wrinkles
stay, such as a used towel or a crumpled napkin, passes
`rest_wrinkles=SurfaceWrinkles(height=0.006, wavelength=0.035, seed=0)` on a flat surface in a
plane of constant Z: the rest shape becomes a smooth random corrugation with crests about
`height` metres above the mean surface and `wavelength` metres apart, drawn in so it keeps the
flat area. The footprint therefore shrinks a few percent (about 5% at the defaults); size the
flat surface for the unwrinkled cloth. Seen by a camera about a metre away, crests below about
5 mm barely show; 6–8 mm read as a used towel's wrinkles. Lying on a table, wrinkles keep their
crests only while `wavelength` stays within about 2.5x the gravity-bending length
(D / (area density · 9.81))^(1/3), about 17 mm for a 2e-5 N·m, 0.4 kg/m² towel: there a 35 mm
wavelength keeps crests of 6–8 mm, while 60 mm keeps a third of them and 100 mm lies flat. The
compile report gives the ratio in `diagnostics.rest_wrinkles` and warns above 2.5x. Keep
`wavelength` at least 4x the grid edge, refining the grid if needed.
Interactions and feature regions address the authored flat surface.

A cloth that starts folded passes
`initial_folds=(SurfaceFold(crease=(x, y), toward=(dx, dy), radius=r), ...)`: the side of the
crease line that `toward` points to is laid over the other side around a crease of radius `r`,
and later folds fold the stack again. Use `r = rest_offset`: the folded layer then starts resting
on the one below; a larger radius starts it in the air and a loose crease loop can spring open. The simulation starts from the
folded points, its rest shape and bending stay those of the unfolded cloth, and interactions and
feature regions address the unfolded rest shape. A stack of layers turns together, so the front
and back of a sewn garment stay matched along their seams.

The middle surface has no thickness of its own. A thick cloth such as a towel, blanket or felt
passes `display_shell=SurfaceShell(edge=0.002, pile=0.0, seed=0)` (or `True` for the defaults):
the asset then renders a closed shell of `thickness` with a rounded rim that follows the
simulation (PhysX skins it; the Newton adapter updates it), while the middle surface stays the
hidden simulation and collision mesh. Each simulation triangle is split into shell triangles of
about `edge` metres. `pile` (below `thickness / 2`) sinks the shell by up to that depth between
random tufts about 3 mm across, so a terry towel's surface and edges look fluffy; about 0.3x the
thickness suits terry, 0 keeps the shell smooth. Set `rest_offset = thickness / 2` so stacked
layers of the shell touch. Give a terry towel, blanket or felt its loft rather than its woven
base: a bath or hand towel is about 4–5 mm thick, and below about 3 mm a towel reads as paper;
keep the area density (`density * thickness`) at the cloth's real weight per square metre.
Leave the shell off for paper and thin fabric. A 60 x 50 cm towel shell at 2 mm has about 300k
triangles.

`fabric_textures(model.assets, name, size=(width, length), color=(r, g, b), weave="terry",
border=0.0, border_color=None, relief=1.0, seed=0, marks=None)` writes base-color, normal and roughness
maps at their real scale over a surface whose UVs span `size`, with an optional flat-woven hem
band. `weave` is `"terry"` (towel pile), `"plain"` (shirting, canvas), `"twill"` (denim, cap
cotton), `"knit"` (jersey, beanies, knit uppers), `"mesh"` (sports mesh), `"suede"` (suede,
felt) or `"leather"` (pebble grain). Any mesh with UVs can use them; `project_uvs` adds UVs to
lofted, boolean and SDF meshes. Pass its `base_color`, `normal` and `roughness` to
`model.material(base_color_texture=..., normal_texture=..., roughness_texture=...)`. The maps
are written under the model's mesh directory; with `model.assets` unset they go to the active
managed asset session, as `mesh_from_geometry` meshes do. `marks`, a `TextureCanvas` over the same 0-1 UVs
(canvas x along U, its top edge at V = 1, as on a decal), draws trims that lie on the cloth
(laces, a fabric strap, ribbon, piping, a label) into the maps: their color replaces the weave's
and they stand slightly proud in the normal map. Marks need UVs that give each point of the
surface its own place; `project_uvs` box mode reuses one square for every side.

PhysX does not simulate air. Export gives a light dynamic surface PhysX's per-node velocity
damping `physxDeformableBody:linearDamping` as a stand-in for air drag: 1 /s at an areal density
up to 0.25 kg/m² (films, paper, tissue, most shirts and sheets), falling linearly to 0 at
0.4 kg/m²; heavier cloth and every volume get none. A light film hanging off a table then settles
within seconds, and a free fall slows by only a few percent. There is nothing to set: give the
real areal density, and do not change thickness or density to steady a sheet, since the damping
follows the areal density.

URDF retains a static-rest representation even when the USD surface is dynamic: the authored
surface, without `rest_wrinkles`.

## Hollow containers

A plastic cup or tumbler, a PET water or soft-drink bottle and a drink can are `RIGID`: they are
picked up, placed, stacked, filled and poured from, which a rigid wall carries, and a dynamic wall
that thin cannot reliably hold its standing shape in the simulator. Author the wall with its real
thickness around an open cavity, and declare `receive` on an open mouth so the cavity stays usable
in contact (a cap is its own Part on the neck). A liquid shown in such a container is
`model.add_liquid` (Liquids in `30_articulated_object.md`).

A container whose use is squeezing it (an LDPE squeeze bottle, an HDPE shampoo bottle, a juice
carton) is one dynamic surface: its wall's middle surface, at the
wall thickness and the wall material's density, Young's modulus and Poisson's ratio. A solid
wall bends as a plate, so `bend_stiffness = E / (12 * (1 - nu**2))`. Take E from the wall
material, never lower it to make the container easier to squeeze: the wall thickness sets how
much it gives, and a modulus far below the material's lets the wall buckle into a dent that
stays.

| Wall material | E [GPa] | Poisson's ratio | Density [kg/m3] | Typical wall [mm] |
| --- | --- | --- | --- | --- |
| LDPE (squeeze bottles, tubes) | 0.2–0.3 | 0.45 | 920 | 0.6–1.0 |
| HDPE (milk jugs, detergent and shampoo bottles) | 0.8–1.2 | 0.42 | 950 | 0.5–1.5 |
| Coated paperboard (milk and juice cartons) | 3–5 (effective) | 0.3 | 750–800 | 0.4–0.6 |

Author the wall as one
connected triangle mesh with consistent outward winding: a revolved profile from the base centre
up to the neck for a bottle (open at the neck), or a closed box with welded edges for a carton.
Keep its edges near 5 mm and `rest_offset` at a quarter of the edge length; the compile report
warns below 0.2× for a surface that holds its own shape (0.3× for one that drapes, as above).
A cap, pump or spout
is a `RIGID` Part `FIXED` to the wall (`24_deformable_attachments.md`): sleeve it over the neck's
top 15–25 mm so the attachment pins the neck. A screw or flip cap with its collar is one `RIGID`
Part; only a pump or trigger head needs the separate collar below. A pump or trigger head sits on such a rigid
collar: the collar is `FIXED` to the wall over the neck, the pump stem a `PRISMATIC` child of the
collar (stroke as limits, return spring as a `PassiveJointSpring`) and a trigger a `REVOLUTE`
child about its pivot; only the collar touches the wall (`sdk/_examples/base/squeeze_bottle.md`).

The SDK gives a surface that holds its own shape more PhysX solver iterations: when its
gravity-bending length (D / (area density · 9.81))^(1/3) reaches 0.3 of its largest extent
(about 0.5–2 for bottles and cartons, 0.04 for a towel), `solver_iterations` becomes 128 instead of
the cloth default of 32, without which PhysX bends the wall several times more easily than its material. A
softer wall that stands at rest by its curved shape gets 128 as well: one authored taller than
twice its gravity-bending length and than 0.2 of its largest extent (a cap crown, a boot shaft, a
bag, basket or lamp-shade wall), which at 16 folds flat under its own weight. A sheet lying flat,
folded or wrinkled keeps 16.
`metrics.surface_deformables[].diagnostics.physx_solver` reports the lengths, `standing_shell`, the choice and
`boundary_edges` (0 for a closed shell). Leave `solver_iterations` unset unless a stated reason
requires it. Such a shell costs several times the simulation time of a cloth.

PhysX rebuilds a surface's self-collision pairs `collision_pair_updates` times per step (by
default once per solver iteration, up to 16; 0 lets PhysX choose), so its layers stay apart when
cloth strikes cloth or the scene runs many solver iterations. It may not exceed the surface's
solver iterations. Keep the default unless a stated reason requires another value.

The wall carries no pressure: a container squeezed with its cap open springs back through its
wall, and contents (liquid, sauce) are not simulated; author the squeezed container empty. A sealed body
whose shape is held by the air or liquid it encloses (a balloon, a ball, an inflatable, a filled
hot water bottle or IV bag) is an inflated volume instead (see Inflated and filled bodies in `23_dynamic_volumes.md`).
See `sdk/_examples/base/squeeze_bottle.md`.

## Elastic bands

A rubber band or hair tie is one dynamic surface: a cylindrical strip of the band's width around
its rest circumference, at the band's thickness and the rubber's density, Young's modulus and
Poisson's ratio (about 1–2 MPa and 0.45 for natural rubber, 0.5 MPa for a fabric-covered hair
tie), with plate bending `bend_stiffness = E / (12 * (1 - nu**2))`. Make the strip two rows of
triangles across its width and about 1.5 mm around, with `rest_offset` at a quarter of the longest
edge. Such a strip is stiff for its weight: the SDK gives it 128 solver iterations when its
gravity-bending length reaches 0.3 of its largest extent (Hollow containers above), as a natural
rubber band does. A softer band (a 0.5 MPa fabric-covered hair tie) can fall below that and keep
the cloth default of 32; set `solver_iterations=128` for it, stating that reason.

It suits a band that is dropped, picked up, or put around an object up to about 1.5 times its
length, where it grips and holds. Stretched further between two narrow supports, it can slip off
both at once, and it pulls back several times more weakly than its modulus implies; report a
required behavior of that kind (shooting a band, stretching it to twice its length) rather than
claiming it. Declare `stretch` on a band a hand pulls long (a rubber band, hair tie,
headband or wristband). See `sdk/_examples/base/rubber_band.md`.

## Books and turnable pages

A book, notebook or magazine whose page is turned keeps its untouched pages and cover as one
`RIGID` text block, with a narrow `gutter` strip `FIXED` to it down the middle where the pages are
glued. A cover the request opens or bends back is a `RIGID` card on a `REVOLUTE` at the spine
crease, not a second dynamic sheet, which would touch the leaf. The page a hand turns is one
dynamic surface of paper, `FIXED` to the gutter strip: 80 g/m²
book paper is 0.14 mm thick with an effective 0.5 GPa and Poisson's ratio 0.3, bending as a plate.
Its glued edge lies in the strip, and the leaf curves down from its stack into a gutter valley
about 30 mm wide on each side; stop the stacks at the valley so the curve stays clear of them.
The paper is elastic and rests flat on its own side, so a turned leaf lies down on the other side
only while its weight beats the bend through the valley: a 15 mm valley or a 1 GPa sheet springs
back. Keep its edges near 7 mm, `rest_offset` at about 0.3x the edge (not a container wall's 0.25x) and `solver_iterations`
unset: paper is stiff for its weight and takes the SDK's 128. Lay the leaf at least its
`rest_offset` above the stack and below a closed cover: a leaf drawn 0.75 mm under its cover at a
1.05 mm `rest_offset` was pressed into the block when the notebook was dropped.

The valley works only where the turned leaf comes to rest on a stack at its own height, as in an
open book. A leaf turned over the edge of a closed block (a top-bound, glued or spiral pad, a
notebook lying closed) bends 180 degrees at its glue line, and elastic paper keeps no crease: it
springs back onto the block or lies in a loop at the binding (a pad, a sketchbook and a closed
notebook all failed so). Bind such a leaf through a hinge instead: its glued or
punched margin is a narrow `RIGID` strip of a few grams on a `REVOLUTE` from 0 to pi about the
bound edge (a spiral's coil axis), and the leaf is `FIXED` to that strip, clear of the binding's
own colliders (a coil or spine card the leaf runs through pushes it off the strip; draw the coil
`collidable=False` over a collision box). State the hinge in `simulation_limitations`. Do not lay
a turnable leaf under a closed cover: the turn starts from the rest pose.

Make only one leaf dynamic. Two leaves in contact, stacked or meeting in the gutter, do not come
to rest at 128 iterations, and at fewer the paper bends like cloth. A book's thickness and its
other pages belong to the rigid block, and the block looks like those pages: draw the top of
each stack as a page of the leaf's shape, curving into the valley, in the leaf's material and
print; draw the stack's fore edge as layered page edges, and its head and tail ends as page
edges running from the cover up to that top page and on down into the gutter strip, since
every page of a bound book reaches the spine. All of these are `collidable=False` over the
collision boxes. Turning the leaf then uncovers a page like the one turned, and the untouched
pages read as bound into the spine, not as a box beside it. Declare `turn_page` on the leaf, with
`point` at the free corner a hand pinches. See `sdk/_examples/base/open_paperback_book.md`.

## Sewn panels and garments

A padded, quilted or down garment, comforter or sleeping bag that hangs or folds is one cloth
body carrying the fill's mass (its `density`), with the loft drawn in its visual; a stuffed
volume bonded across its whole area makes it a board: a puffer jacket's 23 mm fill neither
draped over the bar nor folded. An elastic strap that ties two parts of the asset
together and carries one of them when it is lifted (a headset's crown strap, a pouch's keeper
strap) is rigid or a rod unless it is at least about 2 MPa: PhysX's narrow soft strips pull far
less than their modulus, and a 0.6 MPa crown strap stretched to 1.6 times its length under a
14 g frame.

PhysX holds nothing between two dynamic surfaces, so cloth sewn together (a garment's front,
back and sleeves, a bag body and its handles, a gusset, a strap) is one dynamic surface: one Part
with one connected mesh and one material. Sew only panels of the same fabric; a part of another
material is its own Part, joined by a `FIXED` deformable attachment when it is rigid or a volume.

```text
sew_panels(panels, *, tolerance=0.001) -> SewnSurface
flat_garment(outline, *, layer_gap, openings=(), edge=0.01) -> SewnSurface
SewnSurface: MeshGeometry with .seams, .flipped, .inserted, .boundary_loops
```

`sew_panels` takes a dict of named open triangle panels (`MeshGeometry`, metres, each one
connected piece) modelled where they meet, and welds them along their open edges. A boundary
node of one panel within `tolerance` of another panel's open edge becomes a seam node: it merges
with a node there, or first splits that edge, so panels of different resolution share every seam
node and the seam has no gaps. A panel may also be sewn to its own far edge (a sleeve rolled into
a tube). Panels are flipped to the first panel's winding; a surface that cannot be wound one way
(sewn with a twist) raises. A panel that joins nothing, panels touching only at a corner, an edge
shared by three panels, or a tolerance that merges a panel's neighbouring nodes raise a
`ValidationError` naming the panels. Keep `tolerance` below half the shortest seam edge, and
model panels so that only the edges to be sewn come that close. Each panel keeps its UVs; where
two panels' UVs differ along a seam, export writes them as face-varying UVs. Use one UV scale
across panels so a fabric texture keeps its size.

The result reports its seams for `run_tests`: `seams[("front", "back")]` is the number of nodes
welded between two panels, `flipped` names the panels turned over, `inserted` counts the nodes
added on each panel's seams, and `boundary_loops` lists the lengths [m] of the open edges left (a
hem, a neckline, a bag mouth), longest first. Check that each intended seam has nodes and that
the openings are the ones you meant.

`flat_garment` builds a garment or bag in its resting pose, laid flat on a table: front and back
layers cut from one simple closed `outline` of (x, y) points in metres, sewn all round except
the `openings`, each `(i, j)` leaving the outline from point `i` forward to point `j` unsewn (the
hem, neckline and sleeve ends of a T-shirt, a bag's mouth). The front lies `layer_gap / 2` above
z = 0 facing +Z, the back as far below facing -Z, with the sewn edge on z = 0; place the
visual at `Origin(xyz=(0, 0, layer_gap / 2))` so a garment lying on a table has its back layer
on z = 0, above the ground. Triangles have
edges near `edge` and UVs span the outline's bounds (pass that width and length to
`fabric_textures`). In PhysX the two layers collide with each other only when `layer_gap` is
more than twice `rest_offset`: closer in the rest shape, PhysX leaves them out of self-collision
and they pass through each other. Use `rest_offset = 0.3 * edge` and `layer_gap = 3 * rest_offset`,
and at least `2 * rest_offset + 1.5 mm`; when that is more than `edge` (a glove or purse on a
fine mesh), build with `layer_gap=edge` and scale the result in z, `.scale(1, 1, gap / edge)`,
which keeps the seam on z = 0. The layers settle
about `2 * rest_offset` apart. Author a garment lying flat rather than upright
or as worn, where it collapses at load: the compile report warns when a free surface (not
holding its own shape, attached to no rigid Part or dynamic volume at least half as large as it
is tall, such as a frame, hanger or foam core, and not hung over a mounted rod it touches) stands at least 0.1 m and more than 8 gravity-bending lengths tall. A soft bag drawn standing
open with loose contents inside (produce on `FLOATING` edges) slumps and spills them, and a round
piece rolls off the table; `usdcraft check` warns about it
(`check_generation_soft_bag_loose_contents`). Draw such a bag slumped round its contents with its
mouth gathered smaller than they are where a drawstring or toggle closes it, give a structured
bag its lined wall's rigidity, or keep the contents to one layer the slumped bag still holds. `initial_folds` fold it (a stack turns together, so its
seams stay matched); `rest_wrinkles` need a single flat sheet and do not apply. Sew handles onto its open edges
with `sew_panels`, passing the garment as one panel. A weight or trim sewn into cloth (a curtain's
hem weights, a bag's base board) is texture, or a rigid Part sunk into the cloth over at least
three of its nodes: a 16 g hem weight pinning one 0.1 g node of a shower curtain tore it out
when the curtain moved, and the compile warns. Draw pockets, a collar, a placket, cuffs, a
hood and a lining as texture or decal visuals for now, not as more cloth layers: a
work shirt, lab coat, bathrobe and blazer with such layers passed through themselves in nearly
every test. A net, mesh bag or open weave is likewise one
continuous sheet with the mesh as its texture, and a cloth over about 2 m across carries no
sewn-in rods, battens or stays (a 3 m stage curtain and a roman shade with them diverged). Draw
a rug, mat, towel, napkin, blanket or scarf sold rolled, folded or stacked as one flat open sheet,
never rolled or folded into layers: a rolled runner rug kept unrolling across the table through
the whole drop and never came to rest, and a napkin drawn quarter-folded, a rag folded in half
and a bedspread folded into a stack opened when picked up and could not be folded again. A bag, pouch, carrier or cover is likewise one cloth body for now:
draw its pockets, flaps, liner and padded hip belt as texture or decal visuals and sew its straps
and handles onto it as one panel with `sew_panels`, not as further cloth Parts, and draw a shoe's
laces and ties as texture. A messenger bag's pocket, a backpack's hip belt, a
bassinet's liner and an espadrille's ties passed through the cloth they were attached to. Only
cloth, leather, textile and paper sheet is a dynamic surface: a thin soft food (a crepe, pancake
or tortilla), a watch or fitness band strap and a shoe insole are `RIGID`, and a thicker soft food
(a peeled banana, bread) a dynamic volume; drawn as cloth, a crepe sprang open when folded and a
peeled banana and an insole sank through the drape sphere. See
`sdk/_examples/base/flat_t_shirt.md` and `sdk/_examples/base/canvas_tote_bag.md`.
