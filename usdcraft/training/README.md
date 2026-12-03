# Training annotations

`usdcraft training-annotate` writes, for a compiled asset, what a robot-learning or simulation
pipeline needs to use it: each declared operation (where a hand acts, from which direction, the
joint it moves), each functional feature (a handle, rim, spout or body) with the geometry it
covers, the bodies' centers of mass, the cables, cloths and soft bodies, liquids and the asset's
rotational symmetry. It carries no grasp poses: a consumer plans its own grasps on the declared
features.

The agent declares operations with `model.interaction(...)`, features with `model.feature(...)` and
symmetry with `model.rotational_symmetry(...)` (see
[`30_articulated_object.md`](../../sdk/_docs/common/30_articulated_object.md#interactions)).

## Commands

Every successful Generation and Reconstruction run writes these annotations for its new record,
and `usdcraft rematerialize` rewrites them with the rebuilt files. To annotate other records, compile outputs or USD files:

```bash
uv run usdcraft training-annotate <record_id> [<record_id> ...]
uv run usdcraft training-annotate /abs/compile/output --output /abs/annotations
```

Output goes to `data/cache/record_training/<id>/` for a record, `<build>/training/` for a compile
output and `<file>_training/` for a USD file:

| File | Content |
| --- | --- |
| `interaction_annotations.json` | The annotations (schema `usdcraft.training_interactions` version 6, below) |
| `interaction_preview.usda` | An overlay on the asset with a marker per interaction, for usdview or Isaac Sim |

The Viewer's **Interaction** tab shows the same annotations on the model.

## Annotation format

Units are meters and radians, Z is up. Interaction poses are in the frame of the body (link) named
by `body`, the rigid-body prim name, which is also the simulator body name; a consumer composes them
with the body's current world pose, so they remain valid for any placement and articulation state.

`interactions[]`, one per declared operation on a rigid body:

| Field | Meaning |
| --- | --- |
| `name`, `kind`, `part`, `body` | as declared; the authored part and its rigid-body prim name |
| `pose` | `position_m` (the declared point) and `approach_axis` (the direction an end effector or object travels at contact) |
| `extent` | the region in the plane across the approach, when declared: `{"radius_m"}` or `{"size_m": [along, across]}` |
| `joint` | joint kinds: authored `name` (URDF joint), `type`, `axis_in_body`, `origin_in_body_m`, `limits`, `start`, `target` |
| `issues` | a joint that is not in the USD |

Kinds: `receive`, `support`, `insert`, `hang`, `pour`, `pull`, `push`, `rotate`, `turn`,
`toggle`, `press`. A consumer that meets a kind it does not know ignores that interaction.

`features[]`, one per declaration:

| Field | Meaning |
| --- | --- |
| `name`, `function`, `description` | as declared; `function` is one of `handle`, `knob`, `rim`, `opening`, `spout`, `lid`, `body`, `base`, `button`, `blade`, `grip`, `edge`, `other`; a consumer treats an unknown value as `other` |
| `body` | the rigid-body prim name (null on a cable, surface or volume) |
| `target` | `{"type": "rigid", "body"}`; `{"type": "cable", "bodies", "aabb_body"}` (the segments the span covers, and the fitting whose frame its bounds use); `{"type": "surface" \| "volume", "prim_path", "vertices"}` (indices into that Mesh's `points`: a surface's simulation nodes, a volume's render-mesh vertices, or a decoration's vertices for a feature on a volume decoration that deforms with it) |
| `prims[]` | `role` (`visual` or `collision`), mesh or primitive `path`, `subset` (the face subset name, null when the whole prim belongs to the feature) |
| `face_count`, `aabb_in_body_m` | visual faces of the feature and the bounds of their vertices at rest: in the body frame, the surface or volume mesh's frame, or for a cable the frame of `target.aabb_body` |
| `serves` | the interactions it is used for |
| `issues` | a part that is neither a rigid body nor a flexible member, no visual face selected, an undeclared served interaction |

Other top-level fields:

- `source`: record id, USD file name and SHA-256 of the annotated file.
- `conventions`: units and frames.
- `asset.links[]`: `body`, `center_of_mass_in_body_m` (uniform density over its colliders, as a
  USD runtime derives it) and `lifted_center_of_mass_in_body_m` (of what a hold on this body lifts:
  it and every body jointed to it, with a cable hanging from it acting where it leaves the held
  bodies; see `carried_load` in [`sdk/_core/interactions.py`](../../sdk/_core/interactions.py));
  null when a body has no mass or collider.
- `asset.flexibles[]`: `name`, `type` (`cable`, `surface`, `volume`), `representation`
  (`rod_capsule_segments` or `articulated_rigid_segments`, `surface_deformable`,
  `volume_deformable`), `prim_path` (the surface or volume mesh; null for a cable) and `mass_kg`;
  a cable adds its ordered `segments` and `joints` and its `length_m`.
- `asset.liquids[]` (present only when the asset holds a liquid): `name`, `liquid`, `container`
  and `container_prim`, `particles_prim` and `particle_system_prim` (PhysX fluid particles in the
  asset frame; PhysX entry only), `particle_count`, `particle_spacing_m`, `volume_m3`, `mass_kg`,
  `fill` (share of the cavity depth) and `surface_height_m` (the rest level in the asset frame).
- `symmetry`: `{"order"}`: the asset looks the same after turning `360/order` degrees about the root
  +Z axis; an integer (1 for none) or `"continuous"`; null when undeclared.
- `warnings`: no declared interaction, declarations on no part of the asset, and every interaction
  and feature issue.
