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

"""Authoring checks on the dynamic surfaces and volumes of an exported physics stage.

Each ``measure_*`` function returns the raw numbers of one check per surface, volume or Part, so
sweeps and tests read what a threshold decides on; each ``*_findings`` function turns them into
the ``usdcraft check`` messages. They run on the physics layer alone (``physics_stage_exporter``)
and change nothing in the asset.
"""

# mypy: disable-error-code="import-untyped"
from __future__ import annotations

from typing import Any

import numpy as np
from pxr import Usd, UsdGeom

from ._surface_diagnostics import surface_diagnostics, surface_free_standing
from .types import ArticulationType

# A self-colliding surface whose PhysX rest offset is below this share of its median edge keeps
# folded layers apart only where nodes meet nodes; with many layers stacked in its rest shape the
# contacts overflow PhysX's deformable contact buffer. A 1.3 x 2.1 m mylar blanket folded six
# times into a 16 x 26 cm pack of 64 layers 0.12 mm apart (rest offset 0.0068 x its 8.8 mm edge,
# 50k nodes) overflowed the buffer and ended in a CUDA illegal memory access; folded twice (4
# layers) at rest offset 0.32 x a 12.5 mm edge it rested (Isaac Sim 6.0.1).
STACKED_LAYER_REST_OFFSET_TO_EDGE = 0.1
# Nodes count as stacked when they lie within this many rest offsets of a node of another part of
# the mesh (more than ``STACKED_LAYER_MIN_HOPS`` edges away), i.e. where folded layers touch.
STACKED_LAYER_PAIR_DISTANCE = 2.0
STACKED_LAYER_MIN_HOPS = 3
# ... and only when this share of the surface's nodes is stacked: a stray node pair is not a pile.
STACKED_LAYER_MIN_NODE_SHARE = 0.05

# A rigid fitting pinned to a deformable by this many nodes or fewer, carrying a jointed child,
# acts as a small pendulum on a point: on a soft briefcase standing 9.1 bending lengths tall, a
# 3.9 g zipper pull on 3 leather nodes with a 4.8 g tab on a revolute joint rocked the bag over
# within 5 s; without the tab, or with the pull holding 6 nodes, it stood.
JOINTED_ACCESSORY_MAX_PINNED = 3


def _joint_type(joint: Any) -> str:
    return str(getattr(joint.articulation_type, "value", joint.articulation_type)).lower()


def _world(prim: Usd.Prim, points: Any) -> np.ndarray:
    matrix = np.asarray(
        UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default()), dtype=float
    )
    return np.asarray(points, dtype=float) @ matrix[:3, :3] + matrix[3, :3]


def _surface_mesh(exporter: Any, name: str) -> tuple[Usd.Prim, np.ndarray, np.ndarray]:
    """The simulation mesh of a dynamic surface, its world points and its triangles."""

    prim = exporter.stage.GetPrimAtPath(exporter._surface_paths[name])
    mesh = UsdGeom.Mesh(prim)
    points = _world(prim, mesh.GetPointsAttr().Get())
    faces = np.asarray(mesh.GetFaceVertexIndicesAttr().Get(), dtype=int).reshape(-1, 3)
    return prim, points, faces


def _surface_props(exporter: Any, name: str) -> Any:
    return exporter._parts_by_name[name].surface_deformable


def _floating_children(model: Any) -> list[str]:
    return [
        joint.child
        for joint in model.articulations
        if _joint_type(joint) == ArticulationType.FLOATING.value
    ]


def measure_loose_contents(exporter: Any, holders: dict[str, float]) -> list[dict[str, Any]]:
    """Per dynamic surface: whether it stands with nothing holding it up, and the FLOATING
    bodies whose centre lies inside its convex hull (loose contents of an open bag).
    ``holders`` maps a surface to the extent of the largest rigid Part holding it up."""

    from scipy.spatial import ConvexHull, QhullError

    bounds = UsdGeom.BBoxCache(
        Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.proxy]
    )
    floating = _floating_children(exporter.model)
    found = []
    for name in exporter._surface_paths:
        prim, points, faces = _surface_mesh(exporter, name)
        rest = prim.GetAttribute("omniphysics:restShapePoints").Get()
        diagnostics = surface_diagnostics(
            rest, faces.ravel(), _surface_props(exporter, name), world_points=points
        )
        others = [other for other in floating if other != name and other in exporter._part_paths]
        facets = None
        if others:
            try:
                facets = ConvexHull(points[np.unique(faces)]).equations
            except (QhullError, ValueError):
                facets = None
        contents = []
        for other in others:
            if facets is None:
                break
            box = bounds.ComputeWorldBound(
                exporter.stage.GetPrimAtPath(exporter._part_paths[other])
            )
            centre = np.asarray(box.ComputeAlignedRange().GetMidpoint(), dtype=float)
            # Facet equations: normal . x + offset <= 0 inside.
            if np.all(facets[:, :3] @ centre + facets[:, 3] <= 0):
                contents.append(other)
        found.append(
            {
                "surface": name,
                "rest_height_m": diagnostics["rest_height_m"],
                "gravity_bending_length_m": diagnostics["physx_solver"]["gravity_bending_length_m"],
                "self_supporting": diagnostics["physx_solver"]["self_supporting"],
                "held_by_m": holders.get(name, 0.0),
                "free_standing": surface_free_standing(
                    diagnostics, held_by_m=holders.get(name, 0.0)
                ),
                "contents": sorted(contents),
            }
        )
    return found


def loose_contents_findings(measured: list[dict[str, Any]]) -> list[str]:
    findings = []
    for item in measured:
        if not (item["free_standing"] and item["contents"]):
            continue
        shown = ", ".join(repr(name) for name in item["contents"][:6]) + (
            f" and {len(item['contents']) - 6} more" if len(item["contents"]) > 6 else ""
        )
        findings.append(
            f"Surface {item['surface']!r} stands {item['rest_height_m'] * 1000:.0f} mm tall "
            "with nothing holding it (gravity-bending length "
            f"{item['gravity_bending_length_m'] * 1000:.0f} mm) and holds loose FLOATING "
            f"contents {shown}: a soft bag slumps as the simulation starts and spills them, "
            "and a round piece rolls off the table. Draw the bag as it rests with its contents "
            "(slumped round them, its mouth gathered smaller than they are where a drawstring "
            "or toggle closes it), give its wall the rigidity of a lined or structured bag, or "
            "keep the contents to one layer that the slumped bag still holds."
        )
    return findings


def _two_ring(faces: np.ndarray, count: int) -> Any:
    """Sparse boolean matrix of node pairs fewer than ``STACKED_LAYER_MIN_HOPS`` edges apart."""

    from scipy.sparse import coo_matrix, identity

    edges = np.concatenate((faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]))
    adjacency = coo_matrix(
        (
            np.ones(len(edges) * 2),
            (np.r_[edges[:, 0], edges[:, 1]], np.r_[edges[:, 1], edges[:, 0]]),
        ),
        shape=(count, count),
    ).tocsr()
    adjacency.data[:] = 1
    near = identity(count, format="csr") + adjacency
    reach = near
    for _ in range(STACKED_LAYER_MIN_HOPS - 2):
        reach = reach @ near
        reach.data[:] = 1
    return reach


def measure_stacked_layers(exporter: Any) -> list[dict[str, Any]]:
    """Per dynamic surface: the PhysX rest offset against the median edge, and how many nodes
    lie within ``STACKED_LAYER_PAIR_DISTANCE`` rest offsets of a node of another part of the
    mesh in the authored shape."""

    from scipy.spatial import cKDTree

    found = []
    for name in exporter._surface_paths:
        _, points, faces = _surface_mesh(exporter, name)
        props = _surface_props(exporter, name)
        edges = np.unique(
            np.sort(np.concatenate((faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]])), 1),
            axis=0,
        )
        median_edge = float(
            np.median(np.linalg.norm(points[edges[:, 0]] - points[edges[:, 1]], axis=1))
        )
        rest_offset = float(props.physx.rest_offset)
        ratio = rest_offset / median_edge if median_edge > 0 else float("inf")
        stacked = 0
        pairs = 0
        if ratio < STACKED_LAYER_REST_OFFSET_TO_EDGE:
            close = cKDTree(points).query_pairs(
                STACKED_LAYER_PAIR_DISTANCE * rest_offset, output_type="ndarray"
            )
            if len(close):
                reach = _two_ring(faces, len(points))
                far = np.asarray(reach[close[:, 0], close[:, 1]]).ravel() == 0
                close = close[far]
                pairs = int(len(close))
                stacked = int(len(np.unique(close)))
        found.append(
            {
                "surface": name,
                "nodes": int(len(points)),
                "rest_offset_m": rest_offset,
                "median_edge_m": median_edge,
                "rest_offset_to_edge": ratio,
                "stacked_pairs": pairs,
                "stacked_nodes": stacked,
                "stacked_share": stacked / max(len(points), 1),
            }
        )
    return found


def stacked_layer_findings(measured: list[dict[str, Any]]) -> list[str]:
    findings = []
    for item in measured:
        if (
            item["rest_offset_to_edge"] >= STACKED_LAYER_REST_OFFSET_TO_EDGE
            or item["stacked_share"] < STACKED_LAYER_MIN_NODE_SHARE
        ):
            continue
        findings.append(
            f"Surface {item['surface']!r} is drawn with folded layers stacked on each other "
            f"({item['stacked_nodes']} of its {item['nodes']} nodes lie within "
            f"{STACKED_LAYER_PAIR_DISTANCE:g} x rest_offset of a node of another layer), while "
            f"its PhysX rest_offset is {item['rest_offset_to_edge']:.2g}x its "
            f"{item['median_edge_m'] * 1000:.1f} mm median edge. PhysX self-collision then "
            "overflows its contact buffer and the simulation fails. Fold it into a few layers "
            "at most, with rest_offset at least 0.3x the edge length and the layers at least "
            "twice rest_offset apart; show a tightly folded pack as a rigid body or a texture."
        )
    return findings


def measure_jointed_accessories(
    exporter: Any, attachments: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """Per rigid Part pinned to a deformable: the deformable nodes it pins and its children on
    joints that move (neither FIXED nor FLOATING)."""

    pinned: dict[str, int] = {}
    deformables: dict[str, set[str]] = {}
    for item in attachments:
        if not item["rigid_partner"]:
            continue
        rigid = item["other"]
        pinned[rigid] = pinned.get(rigid, 0) + int(item["overlapping_vertices"])
        deformables.setdefault(rigid, set()).add(str(item["deformable"]))
    moving: dict[str, list[dict[str, Any]]] = {}
    for joint in exporter.model.articulations:
        if joint.parent in pinned and _joint_type(joint) not in {
            ArticulationType.FIXED.value,
            ArticulationType.FLOATING.value,
        }:
            moving.setdefault(joint.parent, []).append(
                {
                    "child": joint.child,
                    "joint": joint.name,
                    "rod": isinstance(
                        (getattr(joint, "meta", None) or {}).get("usdcraft:rodJoint"), dict
                    ),
                }
            )
    return [
        {
            "part": rigid,
            "deformables": sorted(deformables[rigid]),
            "pinned_vertices": count,
            "jointed_children": moving.get(rigid, []),
        }
        for rigid, count in sorted(pinned.items())
    ]


def jointed_accessory_findings(measured: list[dict[str, Any]]) -> list[str]:
    findings = []
    for item in measured:
        children = [child for child in item["jointed_children"] if not child["rod"]]
        if not children or not 0 < item["pinned_vertices"] <= JOINTED_ACCESSORY_MAX_PINNED:
            continue
        names = ", ".join(repr(child["child"]) for child in children)
        findings.append(
            f"Rigid Part {item['part']!r} pins only {item['pinned_vertices']} node(s) of "
            f"{', '.join(repr(name) for name in item['deformables'])} and carries {names} on a "
            "moving joint: the fitting swings about those few nodes like a pendulum and keeps "
            "pushing the soft body, which can rock a standing bag over. Sink the fitting "
            "deeper or widen it so it pins more nodes, or make a part that only hangs at rest "
            "(a zipper tab, a charm) part of the fitting instead of a jointed child."
        )
    return findings


# A dynamic surface FIXED only to dynamic volumes and held by them over less than this share of
# its nodes hangs off them by its sewn ends: a strap, loop or handle. Lifted by it, PhysX tears
# the triangles next to the sewn ends and the grip instead of carrying the body, at any modulus: a
# 0.26 kg knee pillow lifted by the free arc of its fabric strap rose 0.4 % of the grip's rise
# (strap E 8e6, 1e9 and 3e9 bit-identical), a 1.9 kg pouf by its side loop 0.2 %, a 15 kg sandbag
# by a top handle 0.4 %; a RIGID handle FIXED through sunk tabs, or a rod between two rigid tabs,
# lifted them 0.94-0.996 (Isaac Sim 6.0.1). A cover drawn on its body is held over
# most of its nodes and is not reported.
STRAP_ON_VOLUME_MAX_HELD_SHARE = 0.5


def measure_straps_on_volumes(attachments: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Per dynamic surface joined to a dynamic volume: the volumes, the nodes they hold, its node
    count and whether a rigid Part is also attached to it."""

    found: dict[str, dict[str, Any]] = {}
    rigid_held: set[str] = set()
    for item in attachments:
        if item["rigid_partner"]:
            rigid_held.add(str(item["deformable"]))
            continue
        surface = str(item["counted_part"])
        volume = str(item["deformable"] if surface == item["other"] else item["other"])
        if float(item["holding_offset_m"]) <= 0:  # two volumes: holding counts nodes inside
            continue
        entry = found.setdefault(
            surface,
            {
                "surface": surface,
                "volumes": [],
                "holding_vertices": 0,
                "surface_vertices": int(item["deformable_vertices"]),
            },
        )
        entry["volumes"].append(volume)
        entry["holding_vertices"] += int(item["holding_vertices"])
    for surface, entry in found.items():
        entry["rigid_attached"] = surface in rigid_held
        entry["held_share"] = round(
            entry["holding_vertices"] / max(entry["surface_vertices"], 1), 3
        )
    return [found[name] for name in sorted(found)]


def strap_on_volume_findings(measured: list[dict[str, Any]]) -> list[str]:
    findings = []
    for item in measured:
        if item["rigid_attached"] or not 0 < item["held_share"] < STRAP_ON_VOLUME_MAX_HELD_SHARE:
            continue
        volumes = ", ".join(repr(name) for name in item["volumes"])
        findings.append(
            f"Dynamic surface {item['surface']!r} hangs off the dynamic volume {volumes} by "
            f"{item['held_share']:.0%} of its nodes. If a hand or gripper carries the object by "
            f"it (a carry handle, strap or loop), PhysX tears {item['surface']!r} next to the "
            "sewn ends and the grip, at any modulus, and the body stays down. Make a carry "
            "handle a RIGID Part FIXED to the volume through tabs sunk into it (about 30 mm for "
            "a light body, 70 mm for a heavy one), drawn with the fabric's texture, or an "
            "add_rod running between two small RIGID tabs FIXED to the volume. A part that "
            "only hangs (a cape, a tag, a decorative loop) may stay a surface."
        )
    return findings


# A rigid handle FIXED to a dynamic volume carries the body only where its tabs fill the volume's
# simulation grid (``volume_grid_nodes_pinned``). A pouf's rigid loop whose 3 mm thick tails
# filled about 0.3-0.6 cells of its 45 mm grid came away and the 1.9 kg body stayed down (0.01 of
# the hand's rise, with an SDF or convex collider alike), while handles filling 1.3 cells or more
# lifted 0.26-15 kg bodies (Isaac Sim 6.0.1).
HANDLE_MIN_GRID_NODES = 1.0


def measure_handle_anchors(
    exporter: Any, attachments: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """Per rigid Part carrying a handle or grip feature and FIXED to a dynamic volume: the
    expected volume-grid nodes its attachments pin and the volume's cell size."""

    handles = {
        str(getattr(feature.part, "name", feature.part))
        for feature in getattr(exporter.model, "features", ()) or ()
        if str(getattr(feature.function, "value", feature.function)) in {"handle", "grip"}
    }
    found: dict[str, dict[str, Any]] = {}
    for item in attachments:
        if "volume_grid_nodes" not in item or item["other"] not in handles:
            continue
        entry = found.setdefault(
            str(item["other"]),
            {
                "part": str(item["other"]),
                "volumes": [],
                "grid_nodes": 0.0,
                "cell_m": float(item["volume_cell_m"]),
            },
        )
        entry["volumes"].append(str(item["deformable"]))
        entry["grid_nodes"] = round(entry["grid_nodes"] + float(item["volume_grid_nodes"]), 2)
    return [found[name] for name in sorted(found)]


def measure_fitting_anchors(
    exporter: Any, attachments: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """As ``measure_handle_anchors`` for every other rigid Part FIXED to a dynamic volume (an eye,
    a button, a buckle): a fitting pinned by less than one grid cell comes away as a handle does
    (a plush dinosaur's 0.06-cell eye fell 32 cm)."""

    handles = {item["part"] for item in measure_handle_anchors(exporter, attachments)}
    found: dict[str, dict[str, Any]] = {}
    for item in attachments:
        if "volume_grid_nodes" not in item or str(item["other"]) in handles:
            continue
        entry = found.setdefault(
            str(item["other"]),
            {
                "part": str(item["other"]),
                "volumes": [],
                "grid_nodes": 0.0,
                "cell_m": float(item["volume_cell_m"]),
            },
        )
        entry["volumes"].append(str(item["deformable"]))
        entry["grid_nodes"] = round(entry["grid_nodes"] + float(item["volume_grid_nodes"]), 2)
    return [found[name] for name in sorted(found)]


def fitting_anchor_findings(measured: list[dict[str, Any]]) -> list[str]:
    findings = []
    for item in measured:
        if not item["grid_nodes"] < HANDLE_MIN_GRID_NODES:
            continue
        volumes = ", ".join(repr(name) for name in item["volumes"])
        cell = item["cell_m"] * 1000
        findings.append(
            f"Rigid part {item['part']!r} is FIXED to the dynamic volume {volumes} but fills "
            f"about {item['grid_nodes']:.1f} cells of its simulation grid ({cell:.0f} mm cells): "
            "too few nodes hold it, and it can come away when the body is dropped or handled. "
            f"Make the part at least one cell ({cell:.0f} mm) across where it sinks into the "
            "volume, raise the volume's `resolution`, or draw a small decoration (an eye, a "
            "stitched button) as a visual of the volume with no collider of its own."
        )
    return findings


def handle_anchor_findings(measured: list[dict[str, Any]]) -> list[str]:
    findings = []
    for item in measured:
        if not item["grid_nodes"] < HANDLE_MIN_GRID_NODES:
            continue
        volumes = ", ".join(repr(name) for name in item["volumes"])
        cell = item["cell_m"] * 1000
        findings.append(
            f"Handle {item['part']!r} is FIXED to the dynamic volume {volumes} but its tabs fill "
            f"about {item['grid_nodes']:.1f} cells of the volume's simulation grid "
            f"({cell:.0f} mm cells): lifted by it, the handle pulls out and the body stays down. "
            f"Make each sunk tab a block at least one cell ({cell:.0f} mm) across in every "
            "direction, larger for a heavy body, or raise the volume's `resolution` so its cells "
            "are smaller than the tabs."
        )
    return findings
