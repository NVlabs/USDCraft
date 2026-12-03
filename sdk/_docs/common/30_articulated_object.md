# ArticulatedObject

Use `ArticulatedObject` to assemble Parts, visuals, materials and physical relationships.
Import public names from `sdk`. Type details and joint-physics calculations are in
`20_core_types.md`; diagnostics and exact relationship checks are in `80_testing.md`.

## Assembly and physical ownership

Choose the relationship from the target's normal use:

| Relationship | Representation |
| --- | --- |
| Rigidly attached detail with no independent motion | Named visuals in the same rigid Part |
| Distinct rigid bodies that are permanently attached | Separate Parts joined by `FIXED` when that body boundary is useful |
| Hinge, slide, axle or supported constrained motion | Separate Parts with the corresponding articulation |
| Freely separable/contact-supported object | Its own Part (rigid, or a dynamic surface or volume for a soft piece) and a `FLOATING` placement edge |
| Free cloth or membrane with dynamic bending/contact | One `SURFACE_DEFORMABLE` Part per separate piece, with explicit `SurfaceDeformableProperties` |
| Cable, lead, hose or rope leaving a rigid fitting | Rigid fitting Parts joined by `add_rod` with explicit `RodProperties` |
| Member that runs along a body and never moves on its own | One static-rest `FLEXIBLE_1D` Part, welded to its parent with `FIXED` |

Material changes, decorative seams and separate mesh constructors do not require separate bodies.
Keep required independent motion; do not merge a movable lid or drawer into its parent to avoid
checks. Conversely, do not add FIXED bodies solely to represent every fastener, material or surface.
One rigid Part may have several named visuals and materials.

Each rigid Part needs explicit mass, inertia proxy and contact-material binding. A Part containing
several fixed visual details uses one coherent mass estimate. A static non-rigid Part is welded
to its `FIXED` parent and moves with it, so it also carries its own mass and contact material;
only a dynamic surface omits them. Keep rigid fittings in separate rigid Parts.

Use one root in the authoring graph. Give a standalone asset explicit `BaseMode.FLOATING`.
Build only the object the request names. A table, shelf, tray, plate, rack, wall, door or chair
that the object only rests on, leans against or hangs from belongs to the scene, not to the asset:
model it only when the request names it as the object or as part of it (an ironing board, a
towel rail, a calendar's stand, a slime's tub).

An object installed hanging (a curtain on its rod, a shower curtain on its rings and rod, a shoe
organizer on its door hooks, a roman shade on its headrail) keeps its root `FLOATING` and declares
the rigid part a scene fixes with `model.mount(part, reason="...")`, the reason naming what it is
mounted on. The scene then holds that part where it was authored and the rest hangs from it; an
undeclared rod falls with its cloth. A portable object that is only sometimes hung (a bag, an
apron) rests on the ground plane instead, with a `hang` interaction for where it hangs from.
`model.meta["mode"]="static"` means no constrained motion axes, not a fixed or kinematic root;
use `"articulated"` for an object with constrained moving parts. FLOATING placement edges remain
compatible with static mode.
When the asset simulates a requested behaviour in a simpler way than the real object, or leaves it
out, declare it: `model.meta["simulation_fidelity"] = "reduced_order"` (`"full"` when omitted)
and `model.meta["simulation_limitations"] = ["zipper authored closed; it does not open", ...]`,
one short string per behaviour the asset substitutes, simplifies or leaves out. The declaration
travels with the asset (compile report, record and the USD default prim) so a consumer knows
what the asset does not simulate.

## Construction

Dynamic surface Parts accept `surface_deformable=SurfaceDeformableProperties(...)` on `part()`
and `link()`. Their single Mesh visual is the shared simulation/render surface. A dynamic
surface joins other Parts only through `FIXED` deformable attachments; see `22_dynamic_surfaces.md`,
`24_deformable_attachments.md` and
`sdk/_examples/base/dynamic_surface_cloth.md` for the complete parameters and limitations.

```text
ArticulatedObject(name, parts=[], articulations=[], materials=[], physics_materials=[],
                  base_mode=BaseMode.FLOATING, meta={}, assets=None)
model.part(name, *, visuals=None, inertial=None, rigid_body=None,
           body_model=BodyModel.RIGID, surface_deformable=None, meta=None) -> Part
part.visual(geometry, *, origin=None, material=None, color=None, name=None,
            collidable=True) -> Visual
part.get_visual(name) -> Visual
```

The model owns its registered Parts and materials. Runtime-managed assets are available to newly
created Parts. Use `mesh_from_geometry`, `mesh_from_input` or `mesh_from_cadquery` for permitted
mesh assets; a `MeshGeometry` constructor result is not itself a `Part.visual` descriptor.
Name visuals that need a distinct material, local measurement or exact test.

```text
model.articulation(name, articulation_type, parent, child, *, origin=None, axis=None,
                   cone_deg=None, motion_limits=None, motion_properties=None,
                   newton_joint_solver_tuning=None, passive_spring=None,
                   physx_joint_resistance=None, physx_armature=None, drive=None,
                   mimic=None, meta=None) -> Articulation
```

`parent` and `child` accept registered Part objects or their names. `origin=None` means `Origin()`;
`axis=None` resolves to local +Z for joints that use an axis. Give moving joints an explicit unit
axis so direction is clear. The method appends the articulation and returns it.

### Joint selection

| Type | Required motion declaration | Meaning |
| --- | --- | --- |
| `REVOLUTE` | Unit axis; positive effort/velocity; finite lower/upper containing 0 | Bounded hinge |
| `CONTINUOUS` | Unit axis; positive effort/velocity; no lower/upper | Unlimited rotation |
| `PRISMATIC` | Unit axis; positive effort/velocity; finite lower/upper containing 0 | Bounded translation |
| `SPHERICAL` | Nonzero rest axis and `cone_deg` in (0, 180] | Three rotational degrees; swing cone, free twist |
| `FIXED` | No scalar limits | Permanent rigid attachment or non-rigid rest-pose attachment |
| `FLOATING` | No axis, scalar limits or motion properties | Unconstrained placement of a separate rigid or dynamic body |

Spherical joints do not take scalar damping/friction, drives or mimic. In PhysX each gets an
armature floor of 1 × child inertia about the pivot (the largest principal moment of the rigid
child subtree about the joint origin, on all three rotational axes) up to 1e-5 kg·m², which
steadies a light charm or tag swinging freely on a spherical eye; an explicit `physx_armature`
(kg·m²) replaces it.
FIXED/FLOATING edges do not take scalar motion physics. Any edge touching a non-rigid Part must be FIXED, except that a
dynamic surface or volume that is a separate loose piece takes FLOATING. A closed rigid mechanism
closes its loops with `close_loop` (Closed mechanisms below). D6 and a Part with two parents are
unsupported; use a clearly stated meaningful reduced model only when it preserves the requested
behavior.

Every scalar joint needs explicit `MotionProperties(damping=..., friction=...)`, separate
`physx_joint_resistance`, and positive effort/velocity limits. The friction value remains required
when PhysX resistance is declared. Use `PhysxJointFriction` for absolute effort or
`PhysxJointFrictionCoefficient` for an intentional load-proportional bearing.
Use `meta["gravity_hold"]` to state pose-hold intent and
follow the load/tuning calculation in core types.

A passive spring and active drive are mutually exclusive. With a drive, set
`MotionProperties.damping=0.0` and put active damping in `JointDrive.damping`.
`JointDrive.max_force` is finite, non-negative and <= `MotionLimits.effort`; `None` uses that
limit. Omit a drive for a hand-operated passive mechanism. `physx_armature` is optional PhysX
joint-space inertia, not a generic friction or pose-hold parameter. A passive REVOLUTE or
CONTINUOUS joint without a drive whose rigid child subtree holds two or more further hinges (a
slat or sushi mat, a run of hinged links) gets a PhysX armature floor of 1 × that subtree's
inertia about the joint axis, up to 1e-5 kg·m²; an explicit `physx_armature` replaces it. A door,
lid or latch carries at most one further hinge and keeps zero.

On such a chain of folding panels or links (a folding mat, a tri-fold screen) declare the
operation on the end hinge, the one a hand turns, not on the inner ones: turning an inner hinge
swings the free panels beyond it, which fall to the floor or under the turned panel and are
trapped there as the hand brings it back. A four-panel foam play mat failed open_close on both
inner hinges (a panel pressed 10 mm into the floor, and a panel thrown open at 6 m/s when let go)
and passed on its end hinge.

## Frames and motion direction

1. An articulation `origin` maps its joint frame into the parent Part frame.
2. At q=0, the child Part frame coincides with that joint frame.
3. The child's visual origins are local to its own frame; avoid applying the parent-to-joint
   translation a second time to child geometry.
4. `axis` is expressed in the joint frame. `origin.rpy` rotates it relative to the parent.
5. Positive angular q follows the right-hand rule around +axis; positive prismatic q translates
   along +axis. SDK angular values are radians, linear values metres.

Choose axis sign from the required positive motion. If a lid extends along local +X from its
hinge, axis `(0, -1, 0)` lifts its free edge toward +Z. A mirrored lid extending along local -X
uses `(0, 1, 0)` for the same upward opening. A drawer extending along world +X uses local
`(1, 0, 0)` only when its joint frame is aligned with the world. Set coherent limits and verify
the intended pose; swapping lower/upper is not a repair for a wrong axis.

This fragment assumes existing `cabinet` and `drawer` Parts with authored visuals and physics,
an aligned horizontal joint frame, and geometry that retains insertion over 0.28 m of travel:

```python
from sdk import ArticulationType, MotionLimits, MotionProperties, Origin, PhysxJointFriction
slide = model.articulation(
    "cabinet_to_drawer", ArticulationType.PRISMATIC, cabinet, drawer,
    origin=Origin(xyz=(0.0, 0.0, 0.12)), axis=(1.0, 0.0, 0.0),
    motion_limits=MotionLimits(effort=40.0, velocity=0.25, lower=0.0, upper=0.28),
    motion_properties=MotionProperties(damping=5.0, friction=4.5),  # Newton/URDF slide drag, N
    physx_joint_resistance=PhysxJointFriction.from_breakaway_effort(
        6.0, dynamic_ratio=0.75,
    ),
    meta={"gravity_hold": False},  # horizontal slide; gravity acts perpendicular to the axis
)
```

The effort and travel here are example design inputs. Derive them from the actual mechanism and
available evidence; do not copy the values into a different object without checking the fit.

### Mounted geometry

Place a mechanical joint where real parent and child geometry meet. A hinge pin/barrel, rigid
neck or bracket can supply the mount when the major surfaces are separated. Add a bridge only
when such a structural member is justified; do not invent a rod to satisfy a numeric diagnostic.

A pin, rivet, axle or pivot boss that joins two Parts is one piece: draw it once, on the Part it
is fixed in, and let the other Part's bore or face meet it. A copy on each Part at the same place
renders as one surface fighting itself, and USD validators reject coincident identical meshes.
`usdcraft check` warns (`check_generation_repeated_visual`) about two visuals with the same
geometry at the same place at rest.

Exact contact is preferable to artificial penetration. If a simplified mount intentionally
interpenetrates, declare only that named interface with `allow_overlap(...)` and test its decisive
clearance/contact. A joint-origin distance heuristic uses an absolute tolerance and is not a
universal mount-distance rule; inspect the actual geometry before moving a valid joint.

PhysX filters a link's contacts with its own parent and children only. Two links of one
articulation that are not parent and child, each moving on a joint of its own, collide wherever
they touch: two headband halves each hinged to the crown and drawn meeting end to end at its
centre pushed each other past their joint limits from the first step. Leave such siblings a few
millimetres apart at rest, or let them meet only through the part they both hang from.
`usdcraft check` warns (`check_generation_sibling_link_contact`) about such a pair whose
colliders touch or overlap at rest, even when `allow_overlap` declares it.

### Retained insertion

A slider's hidden member must remain engaged at maximum travel:

`member length >= exposed length at full extension + retained insertion`.

Place the joint at a meaningful sleeve entry or seating plane, extend child geometry into the
hidden direction when needed, and set travel from the remaining engagement. Check transverse fit
and longitudinal retained overlap at rest and extension. A projected overlap is not proof of a
clear cavity or absence of collisions; use the exact named interface and its intended free space.

### Contact-supported and separable objects

A product on a shelf or one chair beside a table remains independently manipulable. Use one
rigid Part per separable object and FLOATING edges to maintain the single-root authoring tree.
Those edges emit no native USD joint; URDF uses floating joints to preserve the hierarchy.
Do not weld separable items to their supports with FIXED.

At q=0, put each contact surface against its actual support without penetration. A floor-less
reusable arrangement can reference the external ground plane; justify only genuinely independent
members with `allow_isolated_part`. That allowance does not supply a missing shelf or suspend an
unsupported prop.

### Flexible members and reduced mechanisms

A cable, lead, hose or rope that leaves a fitting and moves is a rod (`add_rod`). A strap,
chain or tether that only displays a rest shape is one static-rest flexible Part, with separate
rigid fittings where necessary: it moves rigidly with the Part it is welded to and does not bend
under tension, gravity or contact.
One parent articulation per Part excludes loops or a payload constrained by two branches.
A second visual tether supplies appearance, not a second physical constraint.

For a reduced swing mechanism, a meaningful carrier joint may move the rigid seat relative to
its support; displayed flexible tethers retain their declared static-rest status. Do not segment
them into a rigid-body joint stack or claim independent chain dynamics.

## Interactions

`model.interaction(name, kind, part, *, point, approach, ...)` declares one normal-use operation
or functional feature of the asset and its pose. It changes no geometry or physics; the
declaration is exported on the USD root (`usdcraft:interactions`). Name it for what it does.
Every vector is in the frame of `part`, in meters:

- `point`: where the operation acts (the handle or knob a hand takes, the button face); for a
  feature, the center of its region;
- `approach`: the direction an end effector or another object travels toward `point` at contact
  (into an opening or onto a face; for `pour`, the outflow direction; for `insert`, the direction
  the inserted part moves into its mate);
- `extent`: the size of the region in the plane across `approach`: `Extent.disk(radius)`,
  `Extent.rect((along, across), axis=...)` with `axis` the in-plane direction of the first side,
  or `Extent.segment(length, axis=...)` for an edge or bar.

| `InteractionKind` | Operation or feature | Also requires | Optional |
| --- | --- | --- | --- |
| `pick` | where a hand takes the asset to lift and carry it | | `closing`, `width` |
| `pull` | hold a handle and pull a slide open | prismatic `joint`, `target` | `start` |
| `pull` (no joint) | take a part and draw it away freely: a leash's handle, a slack cord's end | | `drags_body`, `closing`, `width` |
| `rotate` | hold a handle and swing a door or lid | revolute `joint`, `target` | `start` |
| `turn` | hold a knob and turn it about its axis | revolute/continuous `joint`, `target` | `start` |
| `press` | push a button or plunger | prismatic `joint`, `target` | `start` |
| `push` | push a slide closed | prismatic `joint`, `start`, `target` | |
| `toggle` | tip a rocker or lever by pushing one end | revolute `joint`, `target` | `start` |
| `receive` | an opening or socket that accepts contents or an inserted object | | `extent` |
| `pour` | the outlet contents leave by | `extent` | `tilt_axis`, `tilt_angle` |
| `support` | a face other objects rest on | `extent` | |
| `insert` | the part that moves into its mate: a peg, a key, a ring dropped over a post | `extent` | |
| `hang` | where the asset hangs from a hook, peg or rail | | |
| `stretch` | pull an elastic part long by its two ends | | `retracts` |
| `turn_page` | turn a dynamic paper leaf over the edge it is bound by | | |

For joint kinds `part` is the part the joint moves (the joint's child); `start` (default 0, the
q=0 rest pose) and `target` are joint values in meters or radians and must differ. For `pour`,
`tilt_axis` (part frame) and `tilt_angle` (radians, right-hand rule) are a rotation of the part
that pours. A liquid's pour test tilts the vessel to the declared `tilt_angle` and holds it there
to pour through the outlet, so give the angle a person pours at; without one it is tipped 115
degrees. An `insert` and the `receive` it fits should have matching extents: a ring tossed
onto a post is the `insert` (its inner `Extent.disk`), and the post is the `receive` (its outer
`Extent.disk`).

A `pull` with no `joint`, `start` or `target` is a free pull: a hand takes `part` at `point` and
draws it away. It annotates the use and runs no action test (the pick test
already holds the asset by its parts). `drags_body` may say whether the rest of the asset follows
the pulled part (`True` for a dog leash by its handle, `False` for a slack cord's end). A blade or
cord that pays out of a housing (a tape measure, a badge reel) slides: model its prismatic joint
and declare a joint pull, which the `open_close` test operates.
Declare `stretch` on an elastic part a hand pulls long by both ends: a dynamic surface or volume
(a rubber band, hair tie, headband, wristband, resistance band) or a rod (a coil spring, a
bungee cord; pass the `Rod` with `at=`). The stretch test draws the part 30 % longer whatever
force that takes, holds it and eases it back before letting go, so declare it only on a part that is elastic in normal use, never on a whole
garment, bag or sheet: a garment's elastic waistband or cuff takes `stretch` only when it is built
as its own part. The compile report warns when lengthening a surface or volume 30 % across its
middle takes more than 100 N (Young's modulus x thickness x the cut's length for a surface,
Young's modulus x the section for a volume, x 0.3); jogger pants that declared it on the whole
garment needed about 600 N and were thrown off the table. `retracts` (default `True`) says it springs back to its
length; pass `False` for a part that is not expected to (a beaded stretch bracelet). Declare
`turn_page` on a dynamic surface leaf bound along one edge to a rigid part, with `point` at the
corner a hand pinches (Books and turnable pages in `22_dynamic_surfaces.md`).

Declare one `pick` for every asset a hand lifts or carries: the hold a person uses to pick it up,
on the part that carries the rest of the asset when lifted. Simulation tests grip the asset at
that `point` and lift it, so put the point on the part's surface or a handle bar's axis, with
`approach` the direction a hand travels onto it and, for a two-finger pinch, `closing` the axis
the fingers close along and `width` the span they close on. Take a mug by its handle, a pot or
bucket by its handle (a hinged bail lifts once it swings up), a bag by its strap, a towel or
garment by a corner or collar, a stuffed toy, cushion or bread by its body, a ball or inflatable
by its top, a mattress or a large soft body by its handle or edge. A thin dynamic surface (a leaf, a
tag) tears under a body hundreds of times its mass: pick the body, or make that hold a rigid Part
(`24_deformable_attachments.md`). Declare the main hold first: tests use the first `pick`.

Declare every feature the asset's normal use relies on, whatever task may use it: a container's
`receive`, a pouring vessel's `pour`, a top that holds placed objects as `support`, the
`insert`/`receive` pair of parts that fit together, the `hang` of an asset that hangs, the free
`pull` of a part drawn out or by which the asset is towed, the `stretch` of an elastic part and
the `turn_page` of a turnable leaf. Give every operable joint an operation. Several candidates
for one function are separate declarations.

```python
from sdk import Extent

model.interaction("pick_up", "pick", "mug",
                  point=(HANDLE_X, 0.0, HANDLE_MID_Z), approach=(1.0, 0.0, 0.0),
                  closing=(0.0, 1.0, 0.0), width=HANDLE_T)
model.interaction("press_power", "press", "power_button",
                  point=(0.0, 0.0, BUTTON_TOP_Z), approach=(0.0, 0.0, -1.0),
                  joint="button_travel", target=BUTTON_TRAVEL)
model.interaction("pour_from_spout", "pour", "body",
                  point=(SPOUT_TIP_X, 0.0, SPOUT_TIP_Z), approach=(0.8, 0.0, -0.6),
                  extent=Extent.disk(SPOUT_BORE_R),
                  tilt_axis=(0.0, -1.0, 0.0), tilt_angle=1.2)
model.interaction("fill", "receive", "body",
                  point=(0.0, 0.0, RIM_Z), approach=(0.0, 0.0, -1.0),
                  extent=Extent.disk(RIM_INNER_R))
model.interaction("open_lid", "rotate", "lid",
                  point=(0.0, -LID_TAB_Y, LID_TOP_Z), approach=(0.0, 0.0, -1.0),
                  joint="lid_hinge", target=1.4)
model.interaction("close_drawer", "push", "drawer",
                  point=(0.0, FRONT_Y, FRONT_MID_Z), approach=(0.0, 1.0, 0.0),
                  joint="drawer_slide", start=DRAWER_TRAVEL, target=0.0)
model.interaction("place_on_top", "support", "block",
                  point=(0.0, 0.0, BLOCK_SIZE), approach=(0.0, 0.0, -1.0),
                  extent=Extent.rect((BLOCK_SIZE, BLOCK_SIZE), axis=(1.0, 0.0, 0.0)))
model.interaction("pull_out_badge", "pull", "clip",
                  point=(0.0, 0.0, -CLIP_H / 2), approach=(0.0, 0.0, 1.0), drags_body=False)
model.interaction("stretch_band", "stretch", "band",
                  point=(BAND_R, 0.0, BAND_W / 2), approach=(-1.0, 0.0, 0.0))
```

`check` and compile report declarations that do not resolve: unknown parts or joints, a kind
whose joint type does not match, a part the joint does not move, a `stretch` on a rigid part, a
`turn_page` on anything but a dynamic surface fastened to a rigid part, `start`/`target` outside the
joint limits, operable joints that no interaction operates and a missing `pick`. Compile also
reports a `pick` point more than 2 cm from its part's surface and a `pick` on a dynamic surface
that carries over 100 times its own mass.

## Features

`model.feature(name, function, part, *, visuals=None, regions=None, serves=None,
description="")` declares a functional piece of one part's geometry: a handle, a spout, a rim. A
consuming robot plans its own holds on this geometry, so declare every piece a hand would hold or
keep clear of. It changes no geometry or physics; the declaration is exported on the USD root
(`usdcraft:features`).

- `function`: a `FeatureFunction`: `handle`, `knob`, `rim`, `opening`, `spout`, `lid`, `body`,
  `base`, `button`, `blade`, `grip`, `edge`, or `other` with a `description`.
- `visuals`: the names of the part's visuals the feature consists of; their derived colliders
  follow. Building a handle or spout as its own visual is the clearest way to declare it.
- `regions`: on a fused mesh, `FeatureRegion.box(center, size)`,
  `FeatureRegion.cylinder(center, axis, radius, length)` or `FeatureRegion.sphere(center,
  radius)` in the part frame. The faces whose centers lie inside any region belong to the
  feature (within `visuals` when both are given, else within every visual of the part); the
  export marks them as a face subset. Draw each region tightly around the piece so it does not
  catch the neighboring wall.
- `description`: one sentence on the piece. For a piece a hand should not hold (a liquid
  outlet, a hot surface, a blade, a fragile spout), say so there and why.
- `serves`: the interactions the piece is used for, such as the handle used to pour.

```python
from sdk import FeatureRegion

model.feature("rear_handle", "handle", "pot",
              regions=FeatureRegion.box((0.0, HANDLE_Y, HANDLE_Z), (HANDLE_T, HANDLE_D, HANDLE_H)),
              serves="pour_from_spout")
model.feature("spout", "spout", "pot",
              regions=FeatureRegion.cylinder(SPOUT_MID, SPOUT_AXIS, SPOUT_R_MAX, SPOUT_LENGTH),
              description="Thin liquid outlet; not a place to hold the pot.")
model.feature("handle", "handle", "cup", visuals="handle")
```

`check` and compile report a feature whose part, visuals or served interactions do not exist, and
a feature that selects no visual face.

### Rods and cloth

A rod from `add_rod` is one member made of many segment parts. Pass the `Rod` (or its name) as
`part`. A rod feature covers `span=(start, end)` meters along the rod from its start, without
`visuals` or `regions`; give the stretch a hand takes a `grip` feature. An interaction on the rod
itself takes `at=` meters along the rod instead of `point`, with `approach` in the frame of the
rod's start Part. Declare the fittings' interactions and features on the fittings themselves
(a plug's `insert`, its shell's `grip`).

A `SURFACE_DEFORMABLE` cloth is one part: declare its features in its part frame as on any part,
selected by `regions` on its one mesh, and place any interaction `point` on its rest surface.

```python
cord = add_rod(model, "cord", centerline=CENTERLINE, props=CORD, start=RodEnd("plug_a"))
model.feature("cord", "grip", cord, span=(STRAIN_RELIEF, CORD_LENGTH - STRAIN_RELIEF))
model.feature("hem", "edge", "towel",
              regions=FeatureRegion.box((0.0, -HALF_DEPTH + HEM / 2, 0.0), (WIDTH, HEM, 0.01)))
```

## Liquids

When the request or image shows a liquid in a rigid open container (a glass of water, a mug of
coffee, a bowl of soup, a kettle or jug filled with water), declare it with
`model.add_liquid(name, container, *, fill=None, volume=None, liquid="water")`. Export fills the
container's enclosed cavity with PhysX fluid particles that slosh and pour out when it tips.
Without a requested or shown liquid, author the container empty.

- `container` is the `RIGID` Part whose collision holds the liquid. A squeezed bottle, bag or
  pouch with liquid inside is an inflated volume instead (`23_dynamic_volumes.md`), and a closed
  can or bottle whose liquid is never seen or poured is authored empty with its filled mass.
- Give exactly one of `volume` in cubic metres (250 ml is `0.00025`), when the amount is stated,
  or `fill`, the share of the cavity depth from its floor to its rim (0 to 0.95), when only the
  level is described ("half full" is 0.5, "full" about 0.8). Keep the surface at least 1 cm below
  the rim and below a spout's opening.
- Size the cavity to the real vessel's inner capacity, since `fill` takes the liquid's volume from
  it: compute the capacity from the cavity profile and check it in `run_tests` against the
  product's (an oversized kettle or bowl filled to 0.8 carries an implausible amount).
- `liquid` is `"water"`, `"coffee"`, `"tea"`, `"milk"`, `"juice"`, `"wine"` or `"soup"`. All move
  as water; the name sets the density and colour.
- The liquid is the particles alone: do not add a visual, rigid plug or fill mesh for it, and do
  not add its mass to the container's `Inertial`, which stays the empty container's.
- Keep the cavity in the container's collision: a hollow mesh with walls at least 2 mm thick and
  a closed floor, colliding with the default convex decomposition (not a convex hull). Box,
  cylinder and sphere walls also hold it. A container holds one liquid.
- A container with several wells (an ice cube tray, a muffin tin, a divided dish) is still one
  `RIGID` Part with one `add_liquid`: export fills every well to the same level, and `fill` and
  `volume` count all wells together. Do not split it into welded parts to give each well a liquid.
- A soft sleeve, boot or band on the container (a koozie, a silicone grip) is a dynamic volume or
  surface beside the liquid; leave its `solver_iterations` unset: with a liquid the SDK keeps
  every deformable at 32 iterations or fewer, since more made the water erupt.
- Declare `receive` on the mouth and, for a vessel poured from, `pour` on its rim or spout, as for
  an empty one. PhysX alone simulates the liquid; Newton and URDF receive the empty container.
- A spout, beak or narrow lip the liquid leaves by keeps a bore at least 24 mm across along its
  whole length, four particle sizes: the 6 mm particles jam in a real 10-15 mm teapot or kettle
  spout and nothing comes out of it (a teapot tilted 63 degrees poured nothing through a 12 mm
  spout and steadily through a 24 mm one). Draw a narrower outlet at 24 mm inside and say so in
  the asset description; give its `pour` `extent` the outlet's inner size and its `tilt_angle`.
  A spouted vessel (teapot, jug, kettle, watering can) declared without a `tilt_angle` is tipped
  115 degrees and must empty within seconds, which a spout cannot: a watering can tipped so
  poured 15 percent through its spout before the test ended.

```python
model.add_liquid("water", "glass", volume=0.00025)
model.add_liquid("coffee", "mug", fill=0.8, liquid="coffee")
```

## Action tests

`model.action_tests(*names)` declares, once, which simulation action tests the asset is meant to
pass. Simulation runs `drop` and `pick` for every asset, listed or not, and then exactly the
listed tests; an interaction declares an operation but runs no test unless its test is listed.
List every test the asset's normal use calls for:

- `gravity_hold`: a movable joint that should hold its pose under gravity (a lid, door, arm).
- `joint_sweep`: a movable joint that is moved through its range in use.
- `rod_root_hold`: a cord, cable, hose or rope from `add_rod` held by its root (a plug, a
  handle), where it droops and hangs.
- `cloth_drape`: a cloth that drapes over things (a towel, a tablecloth, a blanket).
- `fold`: a sheet that lies open and flat on the table as authored and is folded in use (a
  garment, towel or blanket, a bag or cover laid flat). Leave it out for a standing bag, a cover
  shaped over an object, a tube or bellows, or a sheet resting on another body: the test takes one
  edge, lays the sheet over itself and expects it about half as long. A sheet listed for fold is
  drawn open, not with `initial_folds`, whose open bending springs the fold back.
- `squeeze`: a soft body squeezed in use (a sponge, a stress ball, a cushion, a squeeze bottle).
- `liquid_carry_pour`: a liquid in a container (`add_liquid`), carried and poured; a `pour`
  interaction sets the outlet.
- `open_close`: a joint operation (`pull`, `push`, `rotate`, `turn`, `press`, `toggle` with
  `joint`) carried out and brought back.
- `hang`: hung on a bar by its `hang` interaction.
- `place_in`: a 40 mm block dropped into its `receive` opening. The test applies only to an
  opening that faces up (approach within 30 degrees of straight down), is at least 77 mm across
  at its narrowest (`extent`) and is open at rest: list it for a container a hand drops things
  into, not for small cells, pockets, slots or an opening its lid covers. Never enlarge an
  opening or its `extent` to make the test apply; leave the test out instead.
- `stretch`: an elastic part pulled long by its `stretch` interaction.
- `turn_page`: a leaf turned by its `turn_page` interaction.
- `drop`, `pick`: dropped onto the table, and lifted at the first `pick`; always run.

A listed test needs what it acts on: `open_close`, `hang`, `place_in`, `stretch` and
`turn_page` their interaction, `liquid_carry_pour` a liquid, `squeeze` a dynamic volume or
surface, `fold` and `cloth_drape` a dynamic surface, `rod_root_hold` a rod, `gravity_hold` and
`joint_sweep` a movable joint. `check` and compile reject an unknown name or a listed test
without what it needs. They warn when the plan leaves out the usual test for what the asset has:
a movable joint without `gravity_hold` or `joint_sweep`, a flat dynamic surface lying on the
table without `fold` or `cloth_drape`, a liquid without `liquid_carry_pour`, a soft dynamic volume
without `squeeze`, a rod at least as long as the largest rigid part without `rod_root_hold`, and a
`hang`, `receive`, `stretch`, `turn_page` or joint operation whose test is not
listed. When a test is left out on purpose (a notebook's one paper leaf is turned, not draped; a
picnic basket's short rope handle is not held by its root), say why in the asset description,
the `model.py` docstring. The plan is exported on the USD root (`usdcraft:actionTests`).

```python
model.action_tests("fold")                         # a T-shirt
model.action_tests("turn_page")                    # a paperback with one turnable leaf
model.action_tests("gravity_hold", "joint_sweep", "open_close")  # a chest with a lid
```

## Rotational symmetry

`model.rotational_symmetry(order, *, center=(0.0, 0.0))` declares that the asset looks the same
after turning `360/order` degrees about the vertical root +Z axis through `center` (x, y in
meters): 1 when it has no such symmetry, 2 for a rectangular tray, 4 for a square block, or
`"continuous"` for a body of revolution such as a plain cylinder. Judge it from the whole asset's
shape and function, handles and spouts included, not from color, texture or wood grain: a mug
with a handle is 1, a plain wooden cube is 4. It is exported on the USD root
(`usdcraft:symmetry`) and changes no geometry or physics.

```python
model.rotational_symmetry(1)
```

## Materials and lookup

`model.material(name, **appearance_fields)` accepts all `Material` appearance fields listed in
core types, including PBR and texture inputs, and registers the result. Use `rgba` or `color`,
not both. `model.physics_material(name, static_friction=..., dynamic_friction=...,
restitution=..., density=..., compliant_contact_stiffness=..., compliant_contact_damping=...)`
registers contact material independently.

```text
model.get_part(name_or_part) -> Part
model.get_articulation(name_or_joint) -> Articulation
model.root_parts() -> list[Part]
model.validate(*, strict=True, strict_mesh_paths=False) -> None
```

Lookup raises `ValidationError` for an unknown name. `root_parts()` returns Parts that are not
children of any articulation. Validation checks names, references, geometry/material legality,
parent uniqueness and rooted graph structure. `strict_mesh_paths=True` also checks mesh files.
Model validity does not establish target fidelity, usable motion or runtime stability.

## Coupled and non-scalar poses

`mimic=Mimic(source_name, multiplier=..., offset=...)` gives a scalar follower
`q_follower = multiplier * q_source + offset` in radians and metres: a gear of twice the teeth
turns at -0.5, a lead screw's nut slides `lead / (2 * pi)` metres per radian of its screw. Avoid
mimic cycles and pose the source joint. Newton declares native mimic. PhysX enforces a mimic
between two bounded joints, REVOLUTE or PRISMATIC with finite limits: give a gear or screw its
real travel, several turns if it turns several times. A CONTINUOUS joint's angle wraps every
turn, so a mimic with one stays a description in PhysX. A mimic couples two joints of the tree
in fixed proportion; links that form a loop use `close_loop`.

A pressed pin, button or trigger link carries the mass of everything that moves with it, at
least about 0.1 g, because a lighter link barely moves against its return spring in PhysX: a
dive strap's 7 mg spring-bar pin against its 1100 N/m spring reached 0.29 of its pressed travel,
and at 0.15 g it reached it. A millimetre-stroke button does not drive a lid or follower through
a mimic of hundreds of rad/m: the follower's load reaches the button multiplied by that ratio,
and a pocket watch's 0.6 g crown driving its lid at 1147 rad/m moved 0.006 of its travel (it
reached it only at 6 g). Make such a button the release and give the lid its own joint, each
with its own `press` and `rotate` interaction. The simulation has no latch, so the lid rests at
its spring's equilibrium (closed) or has no spring: a watch cover sprung toward open stood open
before the hand reached it. A cord lock's plunger travels clear of the cord that passes through
it: a lace toggle's 0.24 g button stopped at 0.28 of its travel against the lace 2 mm below it.

A mimic follower does not carry a part through other geometry: a jack-in-the-box column
following its crank pulled 6 mm off its slide, while a sibling whose figure had its own joint
passed. Give the crank, the lid and the figure their own joints and interactions. A screw that
turns tens of times to move a jaw, nut or scissor is not operated by turning it in PhysX: a vise
screw turned 40 rad diverged halfway, and a scissor jack's nut mimic inside its loop slipped
89 mm. Put the operation on the part that moves (the jaw's slide, the scissor's arm pin) and
couple no screw to it by mimic: at a lead of a few millimetres the ratio is over a thousand
rad/m, and the screw's armature reaches the hand multiplied by its square (a vise screw of
1.07e-4 kg m^2 at 1257 rad/m weighed like 169 kg on its jaw, which moved 1 % of its travel).
FIX the screw to the part it turns in, or give it its own free joint, and name its turning in
`simulation_limitations`.

## Closed mechanisms

```text
model.close_loop(name, articulation_type, parent, child, *, origin=None,
                 axis=None) -> Articulation
```

A closed rigid mechanism keeps its links in the Part tree and closes each loop with one
`close_loop` joint between two Parts the tree already joins:

- Four-bar linkage: base -> crank and base -> rocker on their ground pins, crank -> coupler;
  `close_loop` joins coupler and rocker at their shared pin.
- Toggle clamp or locking pliers: handle and arm each hinged to the frame, the link bar hinged
  to the handle; `close_loop` pins the link bar to the arm.
- Gas strut or hydraulic ram: lid or boom hinged to the frame, cylinder hinged to the frame, rod
  PRISMATIC in the cylinder; `close_loop` pins the rod end to the lid or boom (SPHERICAL for a
  ball end).
- Scissor lift: one arm of each pair pinned at the base, the other rolling on it, the arms
  pinned at their crossing; `close_loop` closes each pair onto the deck.

`articulation_type` is REVOLUTE (a pin), PRISMATIC (a slide) or SPHERICAL (a ball end); the
joint takes no limits, drive, resistance or mimic. Put the mechanism's range, friction and any
drive or spring on the tree joint the user operates (the handle, the crank, the lid hinge).
`origin` places the joint frame in `parent`'s frame and `axis` is in that frame, as for
`articulation`; the child side is the same frame at rest. So the rest pose must be a pose of
the real mechanism: each pin where the two links meet, and in a planar mechanism every pin axis
parallel, or the loop fights itself. Count the motion that remains: a four-bar or scissor lift
moves with one hand on one joint. A loop that leaves none locks the mechanism. Put the
operation on a tree joint pinned to the part the other hand holds (the frame, deck or
pedestal): a lamp's arm at its pedestal pin, a box's end panel at its deck hinge, a ladder's
stay at its apex. A pin between two moving links (a coupler, a carrier, a knee between two
stays) has no fixed place, so a hand turning about it fights the loop: a moving box's
cover-to-end hinge moved 0.5 % of its travel while both deck hinges reached theirs. Describe
such a pin as a feature, not an operation. Posing closes the
loops: `ctx.pose({"lid_hinge": 1.2})` solves the loop's other tree joints, and sampled overlap
checks pose one driver per loop (its first scalar tree joint) at values the linkage reaches.
Give every tree joint of a loop a range that covers the motion the loop asks of it. Contact
between the two Parts of a loop joint is reported as `relation=loop-...`. URDF omits these
joints. Example: `sdk/_examples/base/storage_chest_with_gas_strut_lid.md`.

Spherical USD joints retain three rotational degrees with free twist. Their URDF representation
is a semantic fallback. SDK tests use a deterministic one-dimensional swing slice; it does not
exercise every spherical orientation. FLOATING test poses use `Origin(xyz=..., rpy=...)` in the
placement frame rather than a scalar. The testing reference defines both pose interfaces.
