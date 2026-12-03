# Dynamic rods

Import these types from `sdk`. Units, frames, materials and the choice of body model are in
`sdk/_docs/common/20_core_types.md`.

A cable, cord, lead, hose or rope that leaves a rigid fitting and is handled, hangs, drapes or
is plugged in (a charging or USB cable, a hub's or charger's attached lead, a hose between its
coupling and nozzle, a shoelace with its aglets) uses `add_rod`, described below. Represent a
member that runs along a body and never moves on its own (piping, trim, a cord clipped along a
housing, hair) as one `FLEXIBLE_1D` Part with a plausible rest shape. Keep rigid fittings
separate. A mesh named chain is not a dynamic chain. Apart from `add_rod`, distributed 1D
flexible dynamics are outside the Author contract: do not build serial rigid segments or use
`add_segmented_flexible_member` to imply that behavior. A necklace, bracelet, lanyard or other
closed cord or chain is an `add_rod` that ends in its own start Part, and a cord between two
Parts already joined (a swing rope's second end) ends in that Part (Closed rods below).
A rubber band or hair tie is a narrow dynamic surface strip, not a rod (Elastic bands in `22_dynamic_surfaces.md`).

```text
RodProperties(radius, linear_density, bending_stiffness, twist_stiffness=None,
              damping_time=0.2, provenance)
RodEnd(part, exit=Origin())
RodLinks(pitch, wire_radius)
add_rod(model, name, *, centerline, props, start, end=None, material=None,
        physics_material=None, links=None) -> Rod(name, props, parts, joints, segment_length, length)
```

- `radius` [m] of the jacket or hose wall's outside; `linear_density` [kg/m] of the rod without
  fittings.
- `bending_stiffness` is the flexural rigidity EI [N·m²]. For an assumed homogeneous section,
  EI = E·π·radius⁴/4 with an effective modulus E [Pa]; for a tube, EI = E·π·(r_out⁴ − r_in⁴)/4.
  Choose E from what the member is, then state it and its source:

  | Member | Effective E |
  | --- | --- |
  | Electrical cable: a USB hub, dock, monitor or adapter lead, a mains or power cord, a data or charging cable | 200 MPa |
  | Thin earphone or headset wire | 50–100 MPa |
  | Shoelace | 20 MPa |
  | Textile cord, rope or string: a lanyard, neck or phone strap cord, paracord, drawstring, textile tether | 1 MPa |
  | Hose, with the tube formula and the wall's material | 10–50 MPa (soft PVC or rubber), 100–300 MPa (reinforced) |
  | Chain drawn with `RodLinks` (its links pivot freely) | 1 MPa |
  | Steel wire of a coil spring (see Coil springs) | 200 GPa, with `twist_stiffness` = G·π·radius⁴/2, G = 77 GPa |

  A stranded cable is stiffer than its jacket alone: the conductors, shield and braid carry most
  of the bending, and a softer value makes it hang limp like string. `radius`, EI and
  `linear_density` describe one section: beads or a sleeve strung tightly on a cord bend as a
  string of their own diameter (about 10 MPa for plastic beads), not as the bare core. The compile
  rejects a rod whose bending springs are too weak for the rod and fittings they swing (a thin
  1 MPa core carrying heavy beads), because the simulation diverges at its first step; raise its
  radius or modulus. A closed rod, whose `end` is its own start Part or another Part already in
  the tree (a necklace, a bracelet, a line between two kite spars), needs five times the bending
  stiffness an open rod of the same mass needs: a closed string of 0.3 g pearls on a 0.18 mm,
  1 MPa cord diverged at 1 and 10 MPa and held at 100 MPa.
- `twist_stiffness` GJ [N·m²] defaults to EI/1.4. `damping_time` [s] turns each spring k into
  viscous damping time·k.
- `provenance`: `assumed`, `measured`, or `user_provided`.

`start` names the `RIGID` fitting the rod leaves, normally the asset root (a plug, a hub body,
a hose coupling). `centerline` points are in the start Part's frame; the first point is
`start.exit`'s origin, where the rod leaves the fitting, and the rod leaves along `start.exit`'s
+Z. The curve through the points is the rod's rest shape, except that it first runs straight out
along `start.exit` for about two segment lengths: give the points from there on. `end`, when given, names the far
`RIGID` fitting: author it in its own frame with the origin where the rod enters it and +Z
pointing out of it along the rod, and do not attach it otherwise; `add_rod` places it at the end
of the rest shape. Fittings carry explicit `Inertial` and `RigidBodyProperties`; a plug that goes
into a port declares an `insert` interaction, the port a `receive`.

The SDK chooses the number of segments from the rod's stiffness, weight and length (at least six
where the rod is long enough), adds segments where the centerline bends tightly so the chain follows
it within half a radius, and gives every joint its bending and twisting springs, so the rod sags,
drapes and springs back towards its rest shape. Do not count segments or tune joints, and do not
draw the rod yourself: it renders as a smooth tube of `radius` with `material`, or, with
`links=RodLinks(pitch, wire_radius)`, as a chain of interlocking oval links `2·radius` wide whose
centres are `pitch` apart [m]. The rod, its fittings and the body it leaves do not collide with each
other (a hub's own plug passes through the hub body); they collide with everything else. So a rod
cannot rest on the body it leaves or on any Part jointed to it: a steamer hose draped over its own
hanger bar, or a cord wound on its own appliance, falls through and keeps moving. Author such a
rod as it rests without that support (hanging from its coupling, lying on the table), or put the
support in a separate Part that is not jointed to the rod's assembly. A rod that
piles up on itself (a chain dropped in a heap, a long noodle, a net of chains that cross) takes
`RodProperties(..., self_contact=True)`: its segments then collide with each other beyond their
near neighbours, at about twice the simulation cost. Every rod of one articulation sets it alike.

A strand with nothing hard at either end (a strand of cooked pasta, a loose fibre) is a rod whose
start fitting is its own first centimetre: a short `RIGID` Part of the strand's radius and
material. Several strands are separate pieces on `FLOATING` edges and touch each other; split a
strand that should coil onto itself into shorter strands, or give it `self_contact`. A light
textile line on a heavy end (a kite's flying line, about 1 g/m) breaks up the simulation: keep
lines short enough that the segment count stays under its cap, at least a few g/m, and take a
stiffer row of the modulus table (a shoelace) when the line still diverges. A soft line held by
Parts at both ends, or closed into a loop, that bears a heavy end (a yo-yo string, a badge-reel
cord, a fishing line, the cords of a hung net) keeps its modulus from the table: the export
steadies it without changing its stiffness or rest drape. The same holds for a soft line that
carries Parts fixed along it (beads, ties, the felt balls or pom-poms of a garland), whether they
are rigid or dynamic volumes and surfaces. When the heaviest load assembly (the Parts beyond a rod
end or hung on one segment, dynamic bodies included, not counting other rods) outweighs one
segment's bending spring, `g * M * l^2 / EI >= 1`, its rod joints get a 300 deg/s velocity cap
and five times their damping and armature; from a ratio of 1000 twenty times their armature and
a hundred times their damping, and from 1 when Parts hang along the line twenty times both; a line with a free end and nothing hung along it is left as
authored. Separate bead Parts joined one to the next by short rods form one long chain that
the simulation cannot keep steady: a 1.2 m garland of 48 wooden beads on 1 MPa cotton spans
diverged, and the same garland with 16 beads or fewer rested. Draw a long bead string as one rod
whose section is the bead string (its diameter, modulus and linear density, as above), and keep
a chain of separate bead Parts to about 16 beads. Beads do not slide along a rod in the
simulation: 33 glass beads of 2.3 g, each on a ±1 mm slide off the 14 mg segments of a 0.65 mm
nylon loop, diverged within 0.3 s in every test. Draw strung beads as the rod's section, FIX at
most about 16 bead Parts along it, and name bead sliding in `simulation_limitations`. Turning a
swivel that carries a rod's end twists the whole rod: a spray gun's swivel turned with its 2 m
hose attached reached 48 % of half a turn, so a hose swivel is a feature, not a `turn`. 3 mm guy lines with 2.6 g cord locks swinging off a tent fly's corners still diverged
at 1 MPa, once in two runs at 20 MPa, and rested at 200 MPa. Check
`compile_report.json` → `metrics.rods[]` (segment count, effective modulus, bulk density, segment
mass, and `rest_deviation_m`, the farthest authored centerline point from the segment chain); the
compile warns about values that look like unit mistakes and about an authored point the chain misses
by more than a radius. The first segment leaves the start fitting straight along `start.exit` +Z.
See `sdk/_examples/base/dynamic_usb_c_cable.md` and `sdk/_examples/base/dynamic_usb_hub.md`.
Declare the stretch of rod a hand takes as a grip feature with `span=` (Rods and cloth in
`30_articulated_object.md`).

The short chain or cord of a keychain, bag charm or pendant is a rod too, so the hardware falls
with gravity: its clasp or last link is the end fitting, a key ring is a `RIGID` Part `FIXED` to
it, and `RodLinks` draws the links (`sdk/_examples/base/keychain_with_chain.md`). That key ring
declares `hang` only when the asset is installed on its mounts: a free asset hung from a hook by
its key ring, with the rod carrying the body, falls or diverges within seconds in PhysX at 120 Hz.

`add_rod` chooses an end fitting's roll about the rod axis: it carries the segment frames along
the centerline without twist and places the fitting on the last one, its +Z pointing back up the
rod. The carried +X starts perpendicular to the rod's first direction d and the start Part's X
axis (`cross(X, d)`, or `cross(Y, d)` when d lies within about 25° of ±X, in the start Part's
frame). For a rod lying flat in the start Part's XY plane it stays vertical, so the end fitting's
+X is vertical: author a flat end fitting that lies on a table (a micro-USB plug) with its
thickness along its own X. Declare the fitting's interactions in its own frame, which turns with
it.

A toy spring whose coils rest against each other (a slinky) is a RIGID Part for now; its turns
pulled apart in every test.

## Closed rods

A necklace, bracelet, lanyard or chain loop is a rod that leaves its clasp and returns into it:
pass `end=RodEnd(clasp, exit=...)` naming the start Part. Here `end.exit` is in the clasp's frame,
with its origin where the rod returns into the clasp and +Z pointing out of the clasp back along
the rod. The centerline runs from `start.exit` around the loop and ends at `end.exit`, arriving
along `end.exit` −Z. A loop without a clasp (a cord tied into a ring, a beaded bracelet) uses its
knot or one bead as the start Part. The rod's joint into the clasp closes the loop with the same
bending and twisting springs as the other end joints, and the loop hangs on a hook, drapes over a
rail and lies on a table. `metrics.rods[].closed` is true for such a rod. Take the stiffness from
the table above: a jewellery chain is `RodLinks` at 1 MPa, and a cord or string necklace takes
the textile cord row, since a stiffer cord keeps its circle and slides off a rail. The rod does
not stretch. See `sdk/_examples/base/chain_necklace.md`.

A rod can end the same way in another rigid Part that is already joined into the tree: a
marionette's strings from the control bar down to its hands, a swing's second rope from the seat
back up to its other hook, two strings holding one weight. Add the rod after both Parts are in
the tree and pass `end=RodEnd(part, exit=...)` naming that Part: `end.exit` is in that Part's
frame, at the point where the rod enters it with +Z pointing out of it back along the rod, and
the centerline, in the start Part's frame, ends where that exit lies at rest. The rod's last
joint closes onto the Part outside the tree, with the end-joint springs. Every other end Part (a
plug, a tassel) is placed by `add_rod` at the rod's tip and must not be attached otherwise.

## Coil springs

A compression or extension spring is a rod along its wire's helix: `radius` is the wire's,
`linear_density` steel's 7850 kg/m³ times the wire section, `bending_stiffness` E·π·radius⁴/4 and
`twist_stiffness` G·π·radius⁴/2 with steel's E = 200 GPa and G = 77 GPa. The coil compresses
mostly by twisting its wire, so give the twist explicitly rather than the EI/1.4 default. The start
Part is a `RIGID` closed end turn or end hook; an extension spring's far hook is the `end` fitting.
The rod does not collide with itself, so the turns pass through each other instead of binding when
the spring is pressed flat.

Size the spring from what it is used for. A loose spring a hand presses or pulls is small: wire
0.5–1.5 mm in diameter, coil 10–30 mm across, 20–80 mm long. Its rate k = G·d⁴/(8·D³·n) (wire
diameter d, mean coil diameter D, n active turns) is then tens to a few hundred N/m, so a 5–30 N
hand force moves it visibly; at a few kN/m (a 7 mm wire on a 66 mm coil) it is a machine
spring that a hand barely moves. State the assumed size and k in the model's header comment.

A spring or bungee cord a hand pulls long declares `stretch` on the rod (pass the `Rod` with
`at=`); a leash, pull cord or toy's string by which the asset is towed declares a `pull` without a
joint and `drags_body=True` on the handle or fitting a hand takes (Interactions in
`30_articulated_object.md`).
