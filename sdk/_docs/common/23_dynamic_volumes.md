# Dynamic volumes

Import these types from `sdk`. Units, frames, materials and the choice of body model are in
`sdk/_docs/common/20_core_types.md`.

A squeezable solid whose deformation matters to its use (a stress ball, a sponge block that is
squeezed, dough, a foam block) can be a dynamic volume: pass
`volume_deformable=VolumeDeformableProperties.preset(name, mass=...)` to `model.part` with
`body_model=BodyModel.VOLUME_DEFORMABLE`. Give exactly one collidable, closed, outward-facing
`Mesh` visual (for example meshed from an SDF): it is the body's rendered surface, and PhysX builds
the simulation from it at load, a hexahedral grid of `resolution` cells along the longest side
(default 10) with a collision mesh that follows the surface, so the visual deforms with the body.
Appearance carried on the body (a cream stripe or crumbs on a bun, printed patches, stitching)
goes in further `Mesh` visuals with `collidable=False`: they deform with the body and take no part
in its contact or simulation grid. Keep each on or just above the body surface, inside the grid,
so it follows the cells around it; it need not be closed. A dynamic volume uses
`BaseMode.FLOATING`, no `inertial` and no `rigid_body`. Fittings moulded or sewn into it are Parts
joined by a `FIXED` attachment (see `24_deformable_attachments.md`); separate loose pieces (the
halves of a split bun, a handful of foam peanuts) are Parts on `FLOATING` edges (see Independent
deformable bodies in `24_deformable_attachments.md`).

```text
VolumeDeformableProperties.preset(name, *, mass, provenance="assumed", **changes)
VolumeDeformableProperties(mass, youngs_modulus, poissons_ratio, provenance, friction=2.0,
                           elasticity_damping=0.005, resolution=None, solver_iterations=None)
```

Presets (Young's modulus, Poisson's ratio): `soft_foam` (100 kPa, 0.45) for kitchen sponges, soft
foam and soft bread, buns and pastries, `stuffed` (100 kPa, 0.45) for stuffed toys, cushions and
pillows (and, with its real mass, a heavy filled bag such as a punching bag; `firm_foam` when the
request calls the filling firm or packed), `firm_foam` (500 kPa, 0.45) for stress balls and firm foam, `dough` (100 kPa, 0.45,
more damping) and `rubber` (1 MPa, 0.45). In PhysX a volume's firmness under a squeeze follows its
Poisson's ratio and solver iterations far more than its Young's modulus: below about 0.45 the
body gives way like jelly, and raising the modulus does not firm it up. Start from the preset
closest to the material and change one field with `**changes` only for a stated reason. `mass` is the whole
body [kg]; `friction` defaults to 2 so a two-finger gripper can hold the body. `resolution`
overrides the cells along the longest side (2 to 64); finer grids settle more slowly on contact, so
change it only for a stated reason. PhysX is given at most 32 cells (`PHYSX_MAX_RESOLUTION`):
GPU PhysX runs every deformable at the scene's largest iteration count, and a finer grid at that
count simulates far softer than its modulus, so a rubber bellows at 64 cells was crushed flat at
rest while at 32 it held. A volume a rigid Part pins runs at 64 iterations and is given at most
16 cells (`PINNED_MAX_RESOLUTION`), or as many more as keep its cells at most 5 cm
(`PINNED_MAX_CELL_M`), up to 32: a rubber plunger cup on 32 cells squashed to under half its
height under its handle and held on 16, while a 1.9 m foam mattress on 16 cells (12 cm) let its
side handle pull out and lifted on 32. The compile report's `resolution` and `cell_size_m` are
the PhysX grid. In PhysX a body with cells finer than 1.5 mm sinks into or
creeps across the surface it rests on, so the SDK lowers a resolution that would make them, and the
compile report warns. Cells of about 2.5 mm can still creep slowly; no setting avoids it yet. A bread, bun or pastry takes `resolution=16`: at the default
grid its height spans only three or four cells and a gripper squeezes it too far; its mass follows
from a crumb density of about 200–250 kg/m³. Raise the resolution of a stuffed toy whose limbs are
thinner than about two cells. Features thinner than one cell (ears, tags) move with their
neighbourhood rather than bending on their own; the compile report lists the cell size and warns
about an implausible density or a body thinner than one cell. PhysX simulates the volume; Newton
receives no volume adapter, and URDF keeps the static rest shape. See
`sdk/_examples/base/dynamic_volume_stress_ball.md` for an executable example.

A hollow or thin-walled body (a rubber plunger cup, a squeeze bulb) keeps its cavity only when a
cell is at most half the wall thickness: the grid keeps every cell the surface touches, so coarser
cells fill the cavity and the body simulates as a solid block. For a wall of 3 mm or more, set
`resolution` from the wall, for example 48 for a 15 cm cup with 6 mm walls; PhysX still gets 32
cells (4.7 mm), whose grid fills part of the cavity but holds the cup's shape better than a finer
grid. A thinner wall cannot get cells that fine: a 28 mm dropper bulb with 1.2 mm walls gets
resolution 18 (1.6 mm cells), and
its grid fills about four fifths of its outline, so part of the cavity remains. The SDK raises the solver iterations of a grid
finer than 20 cells to 128 (32 in an asset with a liquid), and gives a volume that a rigid Part
other than a rod segment pins 64 whatever its grid, or in an asset with dynamic surfaces only
where that lowers it; set `solver_iterations` (1 to 255) only for a stated reason. On a fine
grid the solver iterations, not `youngs_modulus`, limit how stiff the body acts, so take the
modulus from the material rather than raising it to stiffen the body. The compile report gives
`grid_volume_ratio`, the grid's volume over the body's (1.5 to 1.9 for solid bodies), and warns
above 2.5.

A dynamic volume under about 1.5 cm at its longest is only a few 1.5 mm cells across and its
tetrahedra invert at rest (an enoki bundle's 8 mm caps); the compile warns. Make a
soft part that small (a mushroom cap, a bead, a toy's nose) `RIGID`, with a compliant contact
material if a grip should sink into it.

## Inflated and filled bodies

A sealed body that keeps its shape because of the air or liquid it encloses (a balloon, a beach
ball, a sports or exercise ball, an inflatable ring, cushion, mattress or toy, a water balloon, a
filled hot water bottle, IV or drink bag) is one dynamic volume whose rest shape is the inflated or
filled shape:

```text
VolumeDeformableProperties.inflated(*, mass, gauge_pressure, fill="air", provenance="assumed",
                                    **changes)
```

`fill` is `"air"` or `"liquid"`; `gauge_pressure` is the pressure above the surrounding air [Pa]
(about 2-4 kPa for a latex balloon, 1-2 kPa for a beach ball or pool ring, 3-10 kPa for an exercise
ball, 50-90 kPa for a basketball or football, 0 for a slack bag of liquid). `mass` is the whole
body, wall and fill [kg]. The SDK simulates the body as a solid that keeps its volume, with a
Young's modulus of 12 times the gauge pressure for air and 4 times for liquid (at least 8 kPa, and
at least its density x 9.81 x its longest side / 0.05 so that it does not stretch under its own
weight when held by one end: an 8 L water carrier lifted by its handle stretched by the whole lift
at 8 kPa), Poisson's ratio 0.45 for air and 0.49 for liquid, and 128 PhysX solver iterations;
`**changes` adjusts `friction` or `resolution` for a stated reason. The trapped fill is not
simulated: the body does not deflate, burst, slosh, flow between chambers or change pressure when
squeezed, and has no air drag.

Give one closed, outward-facing visual of the outer skin, with no inner wall or separate wall
thickness: the solid stands for wall and fill together. Seal any opening in the mesh; a rigid
valve, cap, port or neck insert is its own Part joined by a `FIXED` attachment. A flat bag or
mattress needs at least two cells through its thickness: raise `resolution` until the compile
report's `cell_size_m` is at most half the thickness and `grid_volume_ratio` stays under 2.5.
Author a container or bag that is used empty or being emptied as a dynamic surface instead.
When the request does not say whether the body is full, take an inflatable product (one with air
chambers, a valve or the word inflatable) as inflated, and a bag, pouch or bottle of liquid that
stands, bulges or holds its shape as filled with `fill="liquid"`; author a flat, folded or
deflated description as a dynamic surface. Nine pillows, cushions and water bags left ambiguous
came out as slack surfaces that jittered or sank, and all nine stood once given this rest state.

A weight sealed inside an inflatable (the water or sand base of a bop bag or punching toy) is a
rigid Part with the weight's mass and shape, joined to the inflated volume by a `FIXED` attachment
and lying within 3 mm of the skin it sits on, not a second dynamic volume: 5.9 kg of water as a
volume bonded inside the 0.55 kg air volume of a 90 cm bop bag slid 31 mm sideways as the bag
leaned, and the bag rolled over from standing at rest; as a rigid Part 3 mm above the skin's lowest
point it stood. A weight 10 mm in from the skin is too far to be pinned.

A squeeze bulb that pushes its air out through an opening when pressed (a dropper bulb, an ear or
nasal syringe bulb, a bulb pump) is not sealed and is not inflated: it is a hollow rubber volume
with its cavity and wall resolved as above, so a grip can squash it flat; `inflated` would make it
a solid that keeps its volume.
