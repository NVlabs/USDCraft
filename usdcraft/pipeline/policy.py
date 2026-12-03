# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# SPDX-License-Identifier: Apache-2.0

"""Authoring policy shared by every USDCraft Author task.

The physical-authoring rules below — the flexible-member rule, explicit mass and materials, contact
presets, joint limits and resistance, gravity hold, drives, the radians contract and the backend
capability facts — and the rule for declaring normal-use interactions and features are the same
for a generated asset and a reconstructed one: they describe how a simulator-ready asset is
authored with the public SDK, not what the asset is or which evidence decides its shape. Both
products render this one text into their Author tasks (the Generation DELIVERABLE list and the
Reconstruction SIMULATOR-READY MECHANICAL AUTHORING section) so the guidance cannot drift between
them. Product semantics stay in each product's own ``prompt.py``.
"""

from __future__ import annotations

_FLEXIBLE_MEMBER_BULLETS = """- Every soft or flexible kind has its own SDK document in sdk/_docs/common/; before authoring
  such a Part, read the one for its kind: 21_dynamic_rods.md (cables, cords, hoses, ropes,
  chains, closed loops, coil springs), 22_dynamic_surfaces.md (cloth, garments, bags, leather,
  squeezed containers, elastic bands, book pages), 23_dynamic_volumes.md (foam, sponges, stuffed
  toys, bread, dough, hollow rubber parts, inflated or filled bodies) and
  24_deformable_attachments.md (fittings on soft bodies, separate soft pieces). They give the
  units, derivations and limits of every property; sdk/_docs/base/56_soft_goods.md covers plush
  toys, caps, shoes and bags. Explain units, sources and assumptions beside each derivation, read
  the compile report's diagnostics and warnings for these Parts and repair unit, mesh and
  attachment mistakes while authoring. Static checks establish no backend runtime stability.
- In __PRODUCT__, a cable, cord, lead, hose or rope that leaves a rigid fitting and is handled,
  hangs, drapes or is plugged in (a charging or USB cable, a hub's or charger's attached lead, a
  hose between coupling and nozzle) uses add_rod with explicit RodProperties
  (sdk/_examples/base/dynamic_usb_c_cable.md). So does the short chain or cord from which the
  hardware of a keychain, bag charm or pendant hangs: the clasp or last link is the end fitting
  and a key ring a RIGID Part FIXED to it (sdk/_examples/base/keychain_with_chain.md). Such a
  key ring declares no hang unless the asset is installed on its mounts, because a free asset
  hung by that ring, with the rod carrying the body, is not simulated (unsupported-behavior
  rule); a ring on a rigid Part of the body declares hang. A necklace, bracelet or other closed
  cord or chain is an add_rod that ends in its own start Part (its clasp, knot or a bead).
  Fittings are RIGID Parts. Beads do not slide along a rod: strung beads are the rod's section,
  with at most about 16 bead Parts FIXED along it, never beads on their own slides or hinges.
  Take E from the modulus table in 21_dynamic_rods.md (about 200 MPa for an electrical cable,
  1 MPa for a textile cord, rope or string). Draw the centerline as the reference shows the rod:
  it is the rod's rest shape, and a soft textile cord hangs straight under its own weight. A plug
  declares insert and its port receive.
- A hose/rope/cable/cord/wire/chain/strap/belt/flexible suspension that runs along a body or
  only displays a rest shape is one BodyModel.FLEXIBLE_1D Part: smooth static q=0 rest shape,
  FIXED to its appropriate parent. That parent is rigid: FIXED to a dynamic surface or volume, the
  member pins every node it touches like a rigid fitting, so a ribbon, bow, label or strap on a
  soft body is a dynamic surface or is drawn in that body's texture, never a static member.
  The simulator welds it to that parent, so give it its own inertial mass and a rigid_body
  physics material. The same holds for VOLUME_DEFORMABLE without VolumeDeformableProperties and
  for SURFACE_DEFORMABLE without SurfaceDeformableProperties. Keep flexible visuals collidable;
  use allow_overlap for intended contact, not collidable=False.
- Apart from add_rod, distributed 1D flexible dynamics are unsupported in __PRODUCT__: neither
  add_segmented_flexible_member nor an equivalent hand-built rigid-segment joint chain is valid.
- Choose each part's body model from its material and its everyday handling: what hands and grippers
  do to the object in ordinary use (pick up, squeeze, fold, hang, pull, open), whether or not the
  request names that use. A part a normal grip visibly deforms is a deformable body: cloth, leather
  and textile sheet (garments, towels, scarves, bag bodies and straps, cap crowns, shoe uppers) is a
  dynamic surface; a soft plastic or paperboard container that is squeezed in use (a squeeze
  bottle, a shampoo bottle, a carton, including one with a cap, pump or trigger head) is a dynamic
  surface of its wall, and its screw or flip cap, with the collar it screws onto, is one RIGID
  Part FIXED over the neck (only a pump stem or trigger moves on a joint, on its own collar); a
  solid soft body a grip squashes (a stuffed toy, a cushion, a heavy punching bag, a sponge, foam,
  dough, soft bread) is a dynamic volume. A RIGID Part with a
  compliant-contact material is for a hard body with a thin soft skin or layer that a grip sinks
  only a few millimetres into (a felt pad, a rubber grip, a soft-vinyl figure). It never stands in
  for a body the request calls soft, stuffed or filled: the compile's "RIGID body with compliant
  contact" warning on such a body is a defect to repair, not a limitation to report. Hard
  materials stay RIGID:
  wood, metal, glass, ceramic, thick or structural plastic, cardboard boxes, and crisp baked goods
  (cookies, crackers, biscuits). Drink containers that are picked up, stacked, filled and poured
  from (plastic cups and tumblers, PET water and soft-drink bottles, drink cans) are RIGID with an
  open cavity and a `receive` on an open mouth. Parts of different body models or materials are
  separate Parts with their real relations; a deformable joins other Parts through FIXED deformable
  attachments where it is sewn, moulded or glued, and a separate loose soft piece (each sock or
  glove of a pair, each foam peanut or leaf, the top half of a split bun, a muffin's paper cup) is
  its own dynamic Part on a FLOATING placement edge, touching the others only by contact. The
  rigid Part a deformable is FIXED to may itself move on any joint, and the deformable rides it (a
  punching bag's volume FIXED to a rigid carrier that swings on a SPHERICAL joint). A handle,
  strap or bail a hand lifts the asset by carries the whole asset, so it is a RIGID Part even
  when it is rubber or webbing, FIXED to the part that carries the load (a lap desk's handle on
  its rigid tray, not on its foam pad; a water bottle's rubber bail on its cap)
  (24_deformable_attachments.md, Carry handles on a soft body).
  Supports the object only rests on, leans against or hangs from (a table, tray, shelf, door, wall)
  belong to the scene, not the asset. An object installed hanging (a curtain on its rod, an
  organizer on its door hooks) declares the rigid rod or hook with `model.mount(part, reason=...)`
  so the scene fixes it; a portable object that is only sometimes hung rests on the ground.
  Hanging hardware the request names (a swivel hook and its ceiling plate) is part of the asset,
  and its top piece is the Part that mounts.
  A physics material covers a whole Part, so a soft layer on a hard body (the felt pad of a
  whiteboard eraser, a seat cushion on a chair) is its own Part, FIXED to the hard body (compliant
  stiffness in Contact and body properties, 20_core_types.md). Before writing geometry, record the
  decision as a comment table at the top of model.py, one row per Part: material, everyday
  handling, body model, and relation to its parent.
- A stuffed toy, plush doll, cushion or pillow is one VOLUME_DEFORMABLE Part with the `stuffed`
  preset; its stuffed limbs, ears and tail belong to that body, not to jointed Parts, and its fur
  is pile on one smooth form (sdk/_examples/base/plush_bear_bag_clip.md), not tuft or strand
  meshes. A part the request calls hard (a button eye, a hard nose) is a RIGID fitting sunk into the
  body when it fills a cell of the body's simulation grid (below); smaller eyes, badges and prints
  are collidable=False Mesh decorations that deform with it. A ribbon or bow worn on it is a dynamic
  surface FIXED to the body. A hang loop or clasp is a RIGID Part joined by a FIXED deformable
  attachment, its loop or stem sunk a few millimetres into the body, with a hang interaction and an
  open hole for a hook. A doll or figure with real mechanical joints keeps those joints.
- Sewn goods split by material: a cap's stiff brim and a shoe's cupsole, toe cap and heel counter
  are RIGID Parts on a dynamic surface crown or upper. A trim softer than the surface it sits on
  (laces, a fabric strap, ribbon, a label, piping) is never a RIGID Part: it is drawn into the
  surface's texture, and only a hanging end is an add_rod. Every rigid fitting pins the surface
  nodes within 4 mm of it, so make rigid only what is hard in the real object. Panels of one
  fabric (a garment, a bag body and its straps) are one dynamic surface sewn with sew_panels or
  flat_garment.
- A squeezable solid (a stress ball, a sponge block, dough, a foam block) is one
  VOLUME_DEFORMABLE Part with VolumeDeformableProperties from a preset and one collidable closed
  Mesh visual; toppings, prints or crumbs carried on it are collidable=False Mesh visuals that
  deform with it. Soft bread, buns and pastries are dynamic volumes too, even when the request
  only moves them (soft_foam, resolution=16). A hollow or thin-walled rubber part whose flex
  matters (a plunger cup, a squeeze bulb) is a dynamic volume with its resolution set from the
  wall. A sealed body held in shape by the air or liquid inside (a balloon, a ball, an
  inflatable, a filled hot water bottle or IV bag) is one dynamic volume of its inflated or filled
  shape with VolumeDeformableProperties.inflated; a squeeze bulb that pushes its air out is not
  inflated. A rigid fitting moulded or sewn into a volume is a RIGID Part joined by a FIXED
  deformable attachment, with its geometry sunk into the volume
  (sdk/_examples/base/dynamic_volume_stress_ball.md, dynamic_volume_keychain.md). It holds only
  the volume's simulation-grid nodes inside it (cells of the volume's longest side / resolution),
  so sink a stem, washer or tab at least one cell across, or raise the volume's resolution; a
  small hard bead, eye, zipper pull or valve that cannot fill a cell is drawn as a
  collidable=False Mesh visual of the volume.
- Dynamic cloth, rags and membranes are SURFACE_DEFORMABLE with explicit
  SurfaceDeformableProperties and one triangle middle-surface Mesh visual for simulation and
  collision (sdk/_examples/base/dynamic_surface_cloth.md); a print, label or patch lying on it is
  a collidable=False Mesh visual of that surface Part, such as a decal, which bends with it. A
  fitting sewn or clipped onto the cloth and a cloth joined to a dynamic volume are Parts joined by
  a FIXED deformable attachment with overlapping geometry. That attachment switches off the cloth's
  contact with the whole Part it is FIXED to, so pin the cloth only where it lies on that Part and
  keep the rest of it from resting on, wrapping around or sliding against it (a map hangs flat
  from its rod instead of rolled around it). Separate sheets joined through a rigid stay or strip
  stay at least 3 * rest_offset from each other and from other cloth everywhere but the pinned
  seam. A dynamic rod does not run through a rigid ring, eyelet or grommet: end the rod at the
  ring or draw the threaded run as a visual. Author a garment or slouchy bag as it
  rests, lying flat with flat_garment, not upright or as worn. An interaction annotation declares
  an operation; it implements no grasp constraint.
- Unsupported behavior: when the request asks for a behavior the SDK or the simulation engine
  (PhysX at 120 Hz) cannot simulate, take the first outcome that keeps a usable
  asset, because a usable asset without that behavior serves the request better than none:
  1. Substitute a supported simpler body model that keeps the requested normal use: a rubber band
     or hair tie is a narrow dynamic surface strip; a book, notebook or magazine whose page is
     turned is a RIGID text block with one dynamic paper leaf bound to its gutter, or for a
     closed pad or spiral notebook bound to a rigid margin strip on a hinge
     (22_dynamic_surfaces.md); a balloon or inflatable is an inflated volume.
     These rules hold for every object, because the simulation does not yet do the rest reliably:
     a. The body model follows the material and its size. Only a cloth, leather, textile, paper or
        film sheet is a dynamic surface; a soft solid about 1.5 cm or more across is a dynamic
        volume; anything else soft but thinner or smaller (a crepe, a watch strap, an insole, a
        mushroom cap, a bead) is RIGID, with a compliant contact material if a grip should sink
        into it.
     b. One cloth piece is one continuous sheet, drawn lying flat and open, never rolled, folded
        or stacked. A garment keeps its two flat_garment layers and a bag or cover one body;
        every further layer or attached piece of cloth (pockets, collar, cuffs, hood, lining,
        flaps, hip belt, laces, a net or open weave) is texture or decal visuals, and straps
        and handles are sewn on as one panel (sew_panels). Its two layers lie at least
        3 * rest_offset and at least 2 * rest_offset + 1.5 mm apart up to the seam, since their
        contact shells need room to move; on a glove, purse or small pouch the second decides.
        Separate soft pieces of one assembly (petals, leaves, a playard's wall panels) start at
        least their summed rest_offset plus 1 mm apart, or are sewn into one surface: closer,
        their contact is filtered and they pass through each other. One cushion or mattress
        is one dynamic volume, a cover attaches only to its outermost body, and a padded or
        down garment is one cloth body with the loft in its visual, not a bonded fill volume.
     c. A rigid Part joined to a deformable is sunk into it over at least three of its nodes;
        hardware heavier than the cloth around it (a sewn-in weight, a stay, a batten) is
        texture rather than a Part hung from a few nodes, and a cloth over about 2 m across
        carries none. A row of rigid slats or bars joined by soft strips or a backing (a
        roll-up dish rack, a bamboo mat, a roller or roman shade) is one dynamic sheet with the
        slats drawn on it, or RIGID slats on REVOLUTE hinges, never slats attached to a cloth. A sheet that only rests against a rigid Part of the asset (a page on its
        block and under its cover, a lining in its frame, a garment under its buttons) is
        drawn at least its rest_offset off it, and is attached where the two really join.
     d. Parts that rest pressed against each other inside one body (the coils of a toy spring)
        are one RIGID part.
  2. Otherwise keep the object at a lower fidelity tier: a display-only static member, or the
     object authored in its stated open or closed state.
  3. Only when no usable asset remains, finish `blocked`.
  After 1 or 2, set model.meta["simulation_fidelity"] = "reduced_order" and list in
  model.meta["simulation_limitations"] one short string for each requested behavior the asset
  substitutes, simplifies or leaves out (an ordinary joint standing for a runner, spindle or hinge
  is full fidelity and needs neither), so the asset states what it does not simulate. Engine
  limits to plan for: deformable attachments neither form nor break during simulation, so a
  zipper, button or other fastener is authored in its stated open or closed state; deformables
  have no plasticity and spring back from every dent or crease; a cord does not slide through a
  cloth channel, so a drawstring does not cinch; granular material (sand, rice) is not
  simulated; and a free asset hung from a hook by its key ring, with a rod carrying the body,
  falls or diverges within seconds."""

_MECHANICAL_AUTHORING_BULLETS = """- Every rigid Part, including root/moving members, needs explicit positive-mass Inertial and
  RigidBodyProperties contact binding, separate from visual PBR. Choose contact by external role:
  static/dynamic pairs metal .25/.18, painted .40/.30, plastic .50/.35, wood .55/.40, rubber .90/.70,
  guide .15/.10 (only for a Part that is wholly a slide or bearing surface: a drawer whose handle
  is gripped keeps its finish, and its joint carries the slide resistance); static >= dynamic >=
  0, usually restitution 0-.1.
- Derive mass visibly from modeled dimensions and plausible density using
  estimate_mass_from_density(Box/Cylinder/Sphere, density, fill_fraction=...). Justify hollow/thin
  construction by fill fraction or area*thickness*density; sum 1-2 major compound components.
  Mass literals need a supplied-specification source comment. Exclude people/contents/cargo unless
  requested; a requested or shown liquid in a rigid open container is model.add_liquid, never a
  visual fill, and its mass stays out of the container's Inertial; a spout it pours through keeps
  a bore at least 24 mm across, or the particles jam in it, and its `pour` declares the
  `tilt_angle` a person pours it at. A representative primitive
  Inertial.from_geometry suffices.
  Runtime COM/inertia come from final colliders; preserve plausible geometry and mass instead of
  changing COM, inertia or collision offsets to silence diagnostics.
- Each disconnected mesh island becomes its own collider. Author appearance-only surface relief
  (crumbs, sprinkles, seeds, grit, embossed dots, fur tufts) as visuals with collidable=False:
  the body surface beneath carries the contact. Small features that work (a hook, a pin, a
  lever) stay collidable. Fixed raised details that only bound contact (fixed keycaps, ribs,
  studs) are merged into the body mesh rather than kept as separate islands.
- For scalar REVOLUTE/CONTINUOUS/PRISMATIC joints, explicitly choose positive effort/velocity,
  damping and resistance. Bounded limits are finite and contain q=0. Select PhysxJointFriction
  for absolute breakaway/drag (0 <= dynamic <= static), or PhysxJointFrictionCoefficient only for
  intentionally load-proportional bearing/shaft/slider resistance; coefficient 0 declares a
  frictionless joint. Angular effort is N*m, viscosity N*m*s/rad; linear effort is N, viscosity
  N*s/m. Newton maps absolute static effort to mjc:frictionloss and adds its viscosity to native
  damping, losing separate static/dynamic thresholds. MotionProperties.friction is the Newton
  fallback without absolute resistance and the URDF friction value. Choose it deliberately;
  backend friction models are not physically equivalent.
- Mark every scalar joint meta={"gravity_hold": True} if it must stay where released, or False
  for deliberate gravity-driven/free motion or modeled contact support. Zero-axis-load joints may
  remain True. Across the full limits, compute signed gravity effort from all mechanically
  connected downstream bodies, other joints at q=0, including joint-origin rotation and only the
  modeled default payload. Exclude independent FLOATING branches. Angular load is
  sum(axis_world dot ((COM_world - joint_world) cross (mass * gravity))); linear load is
  sum(axis_world dot (mass * gravity)). Use coarse primitive-volume-weighted collider centroids,
  not object/AABB height as a lever arm. Vertical hinges and horizontal slides have zero axis load.
- For hold joints sample max_q |gravity(q) + passive_spring(q) + force_mode_drive(q)|.
  Spring effort is stiffness*(reference-q); clamp drive effort by its effective max force.
  PhysxJointFriction.stay_put(max_passive_effort) adds its margins to that maximum residual.
  A variable payload needs a stated/tested design load; otherwise size the empty asset. Add a
  ctx.check proving static resistance covers the residual, then run __CHECK__.
  For positive residual held by dry friction, also set
  NewtonJointSolverTuning(solimp_friction=(0.999, 0.9999, 0.001, 0.5, 2.0)); d0 >= .999 is
  required by __PRODUCT__ pose-hold policy, and dwidth affects damping. Newton's default soft
  impedance can creep even with adequate frictionloss. This tuning sets no friction magnitude;
  stay_put supplies no tuning or spring. Zero residual and gravity_hold=False do not require it.
  Coverage/impedance diagnostics are authoring checks: explicit undercoverage fails repair, missing
  legacy markers warn. They add no semantic Host gate and prove no runtime stability.
- Choose plausible resistance: free cabinet hinge 1-3 N at handle radius, small knob .005-.08 N*m,
  reduced-order drawer 3-10 N with dynamic/static ratio .6-.9 (the empty drawer: contents the
  request does not model add no resistance), free wheel/shaft load coefficient .01-.05.
  Model a real counterbalance with PassiveJointSpring plus residual friction, never a
  spring added solely to suppress a diagnostic. Spring stiffness/reference use N*m/rad and radians
  (linear N/m and metres); it is mutually exclusive with JointDrive. Static friction is not a
  detent: clicks require discrete targets, angle-dependent effort or contact geometry. Avoid
  double-counting guide friction when real rail contact already supplies that resistance.
- A pressed pin, button or trigger link carries the mass of everything that moves with it, at
  least about 0.1 g: a lighter link barely moves against its return spring in PhysX. A
  millimetre-stroke button drives no lid or follower through a mimic of hundreds of rad/m: the
  follower's load reaches the button multiplied by that ratio, so the button stalls; make the
  button the release and give the lid its own joint, resting closed (the simulation has no
  latch, so a lid sprung toward open opens by itself). A mimic follower carries no part through
  other geometry, and a screw turned tens of times is not operated: put the operation on the
  part that moves and couple no screw to it by mimic, since a thread's ratio of over a thousand
  rad/m makes the screw weigh like tens of kilograms on the hand (30_articulated_object.md).
- A closed mechanism is operated at a tree joint pinned to the part the other hand holds (a
  lamp's arm at its pedestal pin), never at a pin between two moving links, which fights the
  loop; describe such a pin as a feature.
- Passive damping belongs in MotionProperties.damping. With an active JointDrive, set that field
  to 0.0 and use JointDrive.damping alone. Omit target drives for passive hand-operated mechanisms;
  use them only for actual actuation/counterbalance/return. A part an internal motor turns (a
  microwave turntable, a fan) stays an undriven joint with light damping; the scene drives it.
  max_force=None uses MotionLimits.effort; explicit max_force is finite, nonnegative and <= effort.
  Author public SDK fields; compiled USD and customData are not places to patch essential physics.
- Screen extreme inertia disparity within each connected native articulation component using
  check_generation_physx_armature_stability. Its limited q=0 proxy uses source inertia about the
  scalar axis through link COM, or masses for slides; it excludes parallel-axis, subtree, contact
  and runtime collider effects. For flagged ratios >100, total physx_armature is
  max(0, J_max/100-J_child) kg*m^2 or max(0, m_max/100-m_child) kg. This empirical __PRODUCT__
  screen has limited Isaac Sim 6 evidence; 100:1 is untested, not an NVIDIA threshold or Host gate.
  Leave ordinary joints at zero. Comment numerical compensation vs real rotor inertia J*G^2;
  preserve plausible mass/inertia/COM. The SDK field selects the correct export API, without
  angular conversion. It is PhysX-only: no inferred Newton value. Validate runtime stability.
- Keep angular limits/targets in radians, velocity in rad/s and gains per radian; linear values
  stay SI. Exporters handle USD degree conversion. For matching static active-controller structure
  prefer force mode, omit target_velocity and use position PD or zero-stiffness positive damping.
  Newton has no verified static equivalent for target velocity, acceleration mode, pure-P or
  velocity limits: acceleration becomes direct force without static gain/bias, velocity limits
  are metadata only. Passive damping/springs use native Newton properties, not active actuators.
  __PRODUCT__ does not run an Isaac Sim import/runtime test; static exports prove no motion result.
- SPHERICAL is native USDC, has no Workbench controls and only semantic URDF fallback;
  no scalar limits/damping/friction/mimic/drive. D6 is unsupported; spherical/floating is no D6
  substitute. Full types/backends: sdk/_docs/common/20_core_types.md; diagnostics: 80_testing.md
  in that directory."""


_INTERACTION_DECLARATION_BULLETS = """- Declare every normal-use operation and functional feature with
  `object_model.interaction(...)`; these declarations are how the asset drives robot training
  data. Cover every feature the asset's normal use relies on, whatever task it may later serve: a
  cup declares its opening and its pouring rim whether it will be filled, stacked or carried.
  Name each declaration for what it does (`press_power`, `open_drawer`, `pour_from_spout`) and
  give the part it acts on, its `kind` and its pose in that part's frame, computed from the
  model's named dimensions: `point` where it acts and the `approach` direction an end effector or
  another object travels at contact. Several candidates for one function are separate
  declarations.
- Joint kinds operate a joint: `pull` holds a handle to open a drawer or slide, `rotate` holds a
  handle to swing a door or lid, `turn` holds a knob to rotate it, `press` pushes a button or
  plunger, `push` pushes a drawer or slide closed, and `toggle` tips a rocker or lever at one end.
  They name the `joint` that moves the part and its `target` value, plus `start` when the
  operation begins from another state (closing an open drawer); give every operable joint an
  operation, except the inner hinges of a chain of folding panels or links (a folding mat or
  screen): declare the end hinge a hand turns, since turning an inner one swings the free panels
  beyond it into the floor, where the hand traps them.
- Features describe a region with `extent=` (`Extent.disk`, `Extent.rect` or `Extent.segment`, in
  the plane across `approach`): `receive` is an opening or socket that accepts contents or an
  inserted object (`approach` points inward, `extent` the opening); `pour` is the outlet contents
  leave by (`approach` is the outflow direction, `extent` the outlet); `support` is a face other
  objects rest on (`approach` points into the face, `extent` the usable area); `insert` is the
  part that moves into its mate, such as a peg into a hole, a key into a lock or a ring dropped
  over a post, and the mate (hole, lock, post) is the `receive` (`approach` is the direction the
  insert travels, `extent` its cross-section, which should match the receiving `extent`); `hang`
  is where the asset hangs from a hook or rail.
- Declare one `pick` for every asset a hand lifts or carries: the hold a person picks it up by
  (a mug's handle, a bucket's bail, a bag's strap, a towel's corner, a stuffed toy's body, a
  ball's top), with `point` on the surface of the part that carries the rest of the asset when
  lifted; simulation tests grip and lift the asset there. The first `pick` is the main hold.
- Coverage: an asset that holds contents or objects declares `receive`; one that pours declares
  `pour`; a top that other objects can rest on declares `support`; a part that fits into another
  declares `insert` or `receive`; an asset that hangs declares `hang`. A part a hand draws away
  with no joint may declare `pull` without `joint` (it runs no test; a blade or cord paying out of
  a housing is a prismatic joint pull); an elastic part a hand pulls long (a rubber band,
  hair tie, headband, wristband, resistance band, spring, bungee) declares `stretch`, with
  `retracts=False` only when it is not expected to spring back (a beaded stretch bracelet);
  `stretch` belongs to the part that is elastic in normal use, never to a whole garment, bag or
  sheet, whose elastic waistband or cuff takes it only when built as its own part; a
  book's or notebook's turnable dynamic leaf declares `turn_page` at its free corner. Use these
  kinds only for what they name. A face that is only touched, struck or looked at (a trackpad, a
  screen, a lamp's light, a punching bag's striking face) gets a feature with a description and
  no interaction, never a borrowed kind; a soft or squeezed wall is no `support`; an outlet
  contents leave by is `pour`, never `receive`; a button, key or plunger captive on its own joint
  is operated by `press` and is no `insert`; a garment declares `receive` at its openings and
  `hang` where a hanger carries it. Declare the asset's
  `object_model.rotational_symmetry(order)` about the vertical axis, judged from shape and
  function rather than color, texture or grain (4 for a plain cube, 1 for a mug with a handle,
  `"continuous"` for a body of revolution). The poses describe the operation itself, not a
  particular robot or gripper.
- Declare the asset's simulation test plan once with `object_model.action_tests(*names)`:
  simulation runs `drop` and `pick` for every asset and then exactly the listed tests, so an
  interaction runs no test unless its test is listed. List the tests its normal use calls for:
  `gravity_hold` and `joint_sweep` for movable joints, `open_close` for a joint operation,
  `fold` for a sheet lying open and flat that is folded in use (not a standing bag, a shaped
  cover, a tube or bellows, or a sheet on another body), `cloth_drape` for a cloth that drapes
  over things, `squeeze` for a soft body squeezed in use, `rod_root_hold` for a cord, cable or hose
  held by its root, `liquid_carry_pour` for a liquid in its container, and `hang`, `place_in`,
  `stretch` and `turn_page` for their interactions. A listed test needs the
  interaction or body it acts on. When the check warns that a usual test is left out and that is
  intended (a notebook's one paper leaf is turned, not draped), say why in the asset description,
  the `model.py` docstring.
- Declare the functional pieces of each part with `object_model.feature(name, function, part,
  ...)`: its handles, knobs, grips, spout, rim, opening, lid, body, base, buttons, blades. These
  tell a robot which geometry to hold and which to keep clear of, so cover every such piece.
  Build a feature as its own named visual when practical and name it with `visuals=`; on a fused
  mesh give `regions=` (`FeatureRegion.box`, `.cylinder`, `.sphere` in the part frame) drawn
  tightly around the piece, since the faces whose centers fall inside belong to the feature.
  For a piece a hand should not hold (a liquid outlet, a hot surface, a blade, a fragile spout),
  say so and why in one sentence of its `description`. Name the operations a piece is used for
  with `serves` (the handle used to pour).
  The signatures and examples are in the "Interactions", "Features", "Action tests" and
  "Rotational symmetry" sections of `sdk/_docs/common/30_articulated_object.md`."""


def render_flexible_member_bullets(*, product: str) -> str:
    """The shared flexible-member rule and the unsupported-behavior rule for both products.

    The unsupported-behavior rule is the one statement of the three outcomes for a behavior the
    SDK or engine cannot simulate (substitute, lower fidelity tier with a declared
    ``simulation_fidelity``/``simulation_limitations``, block only with no usable asset), with the
    engine limits an Author plans for.

    A cable, cord, hose or rope that leaves a rigid fitting and moves is an ``add_rod`` rod; any
    other hose, rope, cable, cord, wire, chain, strap or belt is one static-rest
    ``BodyModel.FLEXIBLE_1D`` Part welded to its parent. No Author segments a member into a
    rigid-body joint chain by hand.
    """

    name = str(product).strip()
    if not name:
        raise ValueError("Authoring policy product name must not be empty.")
    return _FLEXIBLE_MEMBER_BULLETS.replace("__PRODUCT__", name)


def render_mechanical_authoring_bullets(
    *, product: str, check_command: str = "usdcraft check"
) -> str:
    """The shared physical-authoring bullets.

    ``product`` is named where a policy is attributed; ``check_command`` is the arm's authoring
    check (the shell command or the Provider ``check_model`` tool) named in the gravity-hold rule.
    """

    name = str(product).strip()
    if not name:
        raise ValueError("Authoring policy product name must not be empty.")
    check = str(check_command).strip()
    if not check:
        raise ValueError("Authoring policy check command must not be empty.")
    return _MECHANICAL_AUTHORING_BULLETS.replace("__PRODUCT__", name).replace("__CHECK__", check)


def render_interaction_declaration_bullets() -> str:
    """The shared rule for declaring an asset's normal-use operations and features.

    The declarations become the asset's training annotations; both products ask for them so every
    canonical record describes how a simulator or training pipeline can operate it.
    """

    return _INTERACTION_DECLARATION_BULLETS


def render_mechanical_authoring_block(
    *, product: str, intro: str | None = None, check_command: str = "usdcraft check"
) -> str:
    """The bullets under their own section header, with an optional product-owned lead sentence."""

    lead = f"{str(intro).strip()}\n" if intro and str(intro).strip() else ""
    flexible = render_flexible_member_bullets(product=product)
    bullets = render_mechanical_authoring_bullets(product=product, check_command=check_command)
    interactions = render_interaction_declaration_bullets()
    return f"""SIMULATOR-READY MECHANICAL AUTHORING
{lead}{flexible}
{bullets}
{interactions}
"""


__all__ = [
    "render_flexible_member_bullets",
    "render_interaction_declaration_bullets",
    "render_mechanical_authoring_block",
    "render_mechanical_authoring_bullets",
]
