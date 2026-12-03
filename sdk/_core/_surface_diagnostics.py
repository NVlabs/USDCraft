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

"""Advisory surface measurements; these neither change materials nor impose quality gates."""

from __future__ import annotations

from dataclasses import asdict
from typing import Any

import numpy as np

from .deformable import (
    SELF_SUPPORTING_BENDING_LENGTH,
    SHELL_SOLVER_ITERATIONS,
    SurfaceDeformableProperties,
    surface_extent,
    surface_solver_iterations,
    surface_standing,
)

_REFERENCE_DT = 1 / 600
# Discrete-shell estimate: per-edge dihedral stiffness ~ 3 * D * |e|^2 / (A1 + A2). Newton 1.2.1
# multiplies edge_ke by |e|, so the matching edge_ke is ~ 3 * D * |e| / (A1 + A2).
_SHELL_FACTOR = 3.0
# Edge stiffness within this factor range of the PhysX plate rigidity behaved alike in release
# tests; a cotton record 70x softer crumpled in Newton while PhysX stayed flat.
_BENDING_RATIO_RANGE = (0.3, 3.0)
# PhysX surface self-collision is node-based: it holds two layers apart only when the rest offset
# is a large enough fraction of the edge length. In Isaac Sim 6.0.1 a towel folded on a 10 mm grid
# kept its layers apart at rest offsets of 2-5 mm and let 17% of the folded layer through at
# 1.5 mm. Folding by hand is harsher: a 45 x 65 cm towel on a 9 mm grid folded in half by one
# held edge crumpled into a 79-81 mm pile with layers passed through each other and sprang up
# at release (2.0 m/s) at 0.22x, and lay folded 23-34 mm high at 0.28x, 0.33x and 0.39x.
# A shell that holds its own shape does not fold into layers and keeps 0.2.
_SELF_COLLISION_REST_OFFSET_TO_EDGE = 0.3
_SHELL_REST_OFFSET_TO_EDGE = 0.2
# Rest wrinkles lying on a table keep their crests only while their spacing is short against the
# gravity-bending length (D / (area density * g))^(1/3): in Isaac Sim 6.0 (dt 1/120 s) a 5 mm towel
# kept crests at 2.1-2.3x that length, kept a third of them at 3.5x and lay flat at 5.9x.
_WRINKLE_WAVELENGTH_TO_BENDING_LENGTH = 2.5
# A free surface standing taller than this many gravity-bending lengths (and this tall) folds into
# a heap at load: in the dev-set runs a T-shirt authored upright (0.7 m) and a scarf
# authored as worn (1.1 m) collapsed within the first second, so their authored shape never acted.
# A soft leather briefcase standing 333 mm on a 36.6 mm bending length (9.1 times) was rocked
# over within 5 s by a zipper pull on its top edge (Isaac Sim 6.0.1).
_FREE_STANDING_HEIGHT_TO_BENDING_LENGTH = 8.0
_FREE_STANDING_MIN_HEIGHT = 0.1
# An attached rigid Part holds the surface up only when it is at least this share of the surface's
# height (a frame, rib, brim or hanger). A backpack shell 545 mm tall with only zipper pulls and
# strap fittings attached slumped into a 0.2 m heap within a second.
_HOLDER_TO_HEIGHT = 0.5
# A self-supporting shell below this many PhysX iterations acts several times softer than its
# material (64 gave half the squeeze force of 128 on a 0.8 mm LDPE bottle).
_SHELL_MIN_SOLVER_ITERATIONS = 64


# Layers of one surface drawn closer than its self-collision keeps them: a node with another node
# within 2 * rest_offset in space but more than max(4 * rest_offset, 3 median edges) away along the
# surface. A work shirt with its sleeves folded behind and hem folded up 1.2 mm apart (5.3 % of its
# nodes) and a lab coat (8.9 %) crossed themselves from the first step whatever the solver
# settings; passing garments read about 0, a few up to 3 %.
CLOSE_LAYER_WARN_SHARE = 0.03
# Sewn layers drawn apart need room to move before their contact shells (2 * rest_offset) meet;
# with a rest offset near 1 mm, three of them leave about 1 mm. A node counts as tight when its
# far layer lies closer than 2 * rest_offset + TIGHT_LAYER_MARGIN, unless it rests in contact
# (2-2.5 * rest_offset apart, as folded layers settle), and it counts when it is closer than
# 2 * rest_offset (the close layers above). Over 574 compiled assets with dynamic surfaces
# evaluated, 5 % tight nodes flagged 25 of the 60 that crossed
# themselves (R2) in a drop, drape, pick or squeeze, among them all 12 gloves (layers 3.0-3.2 x
# a 0.8-1.4 mm rest offset apart: 1.8-5.4 % crossed in the drape) and a coin purse whose layers
# narrow towards its seams (4.4 % in the drop), and 19 of the 407 that crossed nowhere, mostly
# small stiff two-layer items (hair ties, watch straps, a coffee filter); a latex glove 4.3 x
# apart passed. A garment whose rest offset is 3 mm or more has no tight band: 3 * rest_offset
# already leaves that room.
TIGHT_LAYER_MARGIN = 0.0015
TIGHT_LAYER_RESTING = 2.5
TIGHT_LAYER_WARN_SHARE = 0.05


def layer_gaps(vertices: Any, faces: Any, rest_offset: float, upto: float) -> np.ndarray:
    """Per node, the distance to the nearest node of the same surface that is far from it along
    the surface (more than max(4 * ``rest_offset``, 3 median edges)): the gap to another layer,
    where it is under ``upto``; infinite elsewhere."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import dijkstra
    from scipy.spatial import cKDTree

    points = np.asarray(vertices, dtype=float)
    tri = np.asarray(faces, dtype=int).reshape(-1, 3)
    count = len(points)
    gaps = np.full(count, np.inf)
    if count < 4 or not len(tri) or rest_offset <= 0:
        return gaps
    edges = np.unique(
        np.sort(np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]]), 1), axis=0
    )
    weights = np.linalg.norm(points[edges[:, 0]] - points[edges[:, 1]], axis=1)
    graph = coo_matrix((weights, (edges[:, 0], edges[:, 1])), shape=(count, count)).tocsr()
    graph = graph + graph.T
    reach = max(4 * rest_offset, 3 * float(np.median(weights)))
    pairs = cKDTree(points).query_pairs(upto, output_type="ndarray")
    if not len(pairs):
        return gaps
    sources = np.unique(pairs[:, 0])
    for start in range(0, len(sources), 2000):
        chunk = sources[start : start + 2000]
        distance = dijkstra(graph, indices=chunk, limit=reach)
        row = np.full(count, -1, dtype=int)
        row[chunk] = np.arange(len(chunk))
        mine = pairs[np.isin(pairs[:, 0], chunk)]
        mine = mine[np.isinf(distance[row[mine[:, 0]], mine[:, 1]])]
        apart = np.linalg.norm(points[mine[:, 0]] - points[mine[:, 1]], axis=1)
        np.minimum.at(gaps, mine[:, 0], apart)
        np.minimum.at(gaps, mine[:, 1], apart)
    return gaps


def layer_shares(vertices: Any, faces: Any, rest_offset: float) -> dict[str, float]:
    """The share of a surface's nodes whose far layer lies within 2 * ``rest_offset`` (close, see
    CLOSE_LAYER_WARN_SHARE) and the share that is tight (see TIGHT_LAYER_MARGIN)."""

    count = len(np.asarray(vertices))
    if not count or rest_offset <= 0:
        return {"close": 0.0, "tight": 0.0}
    gaps = layer_gaps(vertices, faces, rest_offset, 2 * rest_offset + TIGHT_LAYER_MARGIN)
    close = gaps < 2 * rest_offset
    tight = close | (
        (gaps >= TIGHT_LAYER_RESTING * rest_offset) & (gaps < 2 * rest_offset + TIGHT_LAYER_MARGIN)
    )
    return {"close": float(close.mean()), "tight": float(tight.mean())}


def surface_diagnostics(
    points: Any,
    indices: Any,
    props: SurfaceDeformableProperties,
    *,
    world_points: Any = None,
) -> dict[str, Any]:
    """Measure an already validated middle surface and make backend parameter units explicit.

    ``world_points`` are the same nodes in the asset frame (+Z up), for the rest height.
    """
    vertices = np.asarray(points, dtype=float)
    upright = vertices if world_points is None else np.asarray(world_points, dtype=float)
    faces = np.asarray(indices, dtype=int).reshape(-1, 3)
    triangles = vertices[faces]
    sides = np.linalg.norm(triangles - np.roll(triangles, 1, axis=1), axis=2)
    areas = (
        np.linalg.norm(
            np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]), axis=1
        )
        / 2
    )
    quality = 4 * np.sqrt(3) * areas / np.sum(sides**2, axis=1)
    edges = np.unique(
        np.sort(np.concatenate((faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]])), axis=1),
        axis=0,
    )
    lengths = np.linalg.norm(vertices[edges[:, 0]] - vertices[edges[:, 1]], axis=1)
    minimum = float(lengths.min())
    reference = props.youngs_modulus / (12 * (1 - props.poissons_ratio**2))
    # Newton add_cloth_mesh lumps one third of each triangle's mass on its nodes.
    node_mass = np.zeros(len(vertices))
    np.add.at(node_mass, faces.ravel(), np.repeat(areas * props.area_density / 3, 3))
    light = float(node_mass.min())
    newton = props.newton
    # Interior edges and the summed area of their two adjacent triangles.
    all_edges = np.sort(
        np.concatenate((faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]])), axis=1
    )
    unique, inverse, counts = np.unique(all_edges, axis=0, return_inverse=True, return_counts=True)
    adjacent_area = np.zeros(len(unique))
    np.add.at(adjacent_area, inverse.ravel(), np.tile(areas, 3))
    interior = counts == 2
    extent = surface_extent(vertices)
    bending_length = props.gravity_bending_length
    unique_lengths = np.linalg.norm(vertices[unique[:, 0]] - vertices[unique[:, 1]], axis=1)
    edge_over_area = float(np.median(unique_lengths[interior] / adjacent_area[interior]))
    physx_rigidity = props.physx.bend_stiffness * props.thickness**3
    reference_edge_ke = _SHELL_FACTOR * physx_rigidity * edge_over_area
    wrinkles = None
    if props.rest_wrinkles is not None:
        wrinkles = {
            "height_m": props.rest_wrinkles.height,
            "wavelength_m": props.rest_wrinkles.wavelength,
            "gravity_bending_length_m": bending_length,
            "wavelength_to_bending_length": props.rest_wrinkles.wavelength / bending_length
            if bending_length > 0
            else None,
            "keep_below": _WRINKLE_WAVELENGTH_TO_BENDING_LENGTH,
        }
    return {
        "nodes": len(vertices),
        "triangles": len(faces),
        "surface_area_m2": float(areas.sum()),
        "edge_length_m": dict(
            zip(
                ("min", "p05", "median", "p95", "max"),
                map(float, np.percentile(lengths, [0, 5, 50, 95, 100])),
            )
        ),
        "triangle_quality": {
            "definition": "4*sqrt(3)*area/sum(edge_length**2); equilateral=1",
            "min": float(quality.min()),
            "p05": float(np.percentile(quality, 5)),
        },
        "thickness_to_min_edge": props.thickness / minimum,
        "newton_particle_radius_to_min_edge": props.newton.particle_radius / minimum,
        "physx_contact_offset_to_min_edge": props.physx.contact_offset / minimum,
        "physx_rest_offset_to_median_edge": props.physx.rest_offset / float(np.median(lengths)),
        **{
            f"{name}_layer_share": share
            for name, share in layer_shares(vertices, faces, props.physx.rest_offset).items()
        },
        "newton_per_node": {
            "reference_dt_s": _REFERENCE_DT,
            "node_mass_kg": {"min": light, "median": float(np.median(node_mass))},
            "contact_damping_number": newton.contact_kd * newton.contact_ke * _REFERENCE_DT / light,
            "contact_stiffness_number": newton.contact_ke * _REFERENCE_DT**2 / light,
            "tri_kd_to_dt": newton.tri_kd / _REFERENCE_DT,
            "edge_kd_to_dt": newton.edge_kd / _REFERENCE_DT,
        },
        "newton_bending": {
            "physx_plate_rigidity_D_n_m": physx_rigidity,
            "median_edge_over_adjacent_area_per_m": edge_over_area,
            "reference_edge_ke": reference_edge_ke,
            "edge_ke_to_reference": newton.edge_ke / reference_edge_ke
            if reference_edge_ke > 0
            else None,
            "guidance_range": list(_BENDING_RATIO_RANGE),
        },
        "rest_wrinkles": wrinkles,
        "boundary_edges": int((counts == 1).sum()),
        "rest_height_m": float(np.ptp(upright[:, 2])),
        "physx_solver": {
            "gravity_bending_length_m": bending_length,
            "largest_extent_m": extent,
            "bending_length_to_extent": bending_length / extent if extent > 0 else None,
            "self_supporting": bending_length >= SELF_SUPPORTING_BENDING_LENGTH * extent,
            "self_supporting_from": SELF_SUPPORTING_BENDING_LENGTH,
            "standing_shell": surface_standing(
                bending_length, extent, float(np.ptp(upright[:, 2]))
            ),
            "solver_iterations": surface_solver_iterations(
                props, extent, float(np.ptp(upright[:, 2]))
            ),
            "authored": props.solver_iterations is not None,
        },
        "material": {
            "provenance": props.provenance,
            "thickness_m": props.thickness,
            "density_kg_m3": props.density,
            "area_density_kg_m2": props.area_density,
            "youngs_modulus_pa": props.youngs_modulus,
            "poissons_ratio": props.poissons_ratio,
            "physx_bend_stiffness_pa": props.physx.bend_stiffness,
            "isotropic_plate_reference_bend_stiffness_pa": reference,
            "isotropic_plate_reference_D_N_m": reference * props.thickness**3,
            "physx_bend_to_plate_reference_ratio": props.physx.bend_stiffness / reference,
            "physx": asdict(props.physx),
            "newton": asdict(props.newton),
        },
        "interpretation": [
            "Advisory geometry and parameter measurements; no stability or calibration verdict.",
            "PhysX bend_stiffness is Pa; thickness cubed is incorporated by PhysX. "
            "The homogeneous isotropic plate reference is optional, not a woven-fabric target.",
            "Newton values use the Newton 1.2.1 VBD coefficient convention; density is kg/m2 "
            "and particle_radius is m. No implicit PhysX-to-Newton conversion is performed.",
            "Newton tri_kd, edge_kd and contact_kd are stiffness-proportional damping in s. "
            "contact_ke/contact_kd act per particle, so refining the mesh lowers node mass and "
            "raises newton_per_node numbers at the same coefficients. Numbers use the lightest "
            "node at reference_dt_s; they are scale indicators, not stability limits.",
            "newton_bending.reference_edge_ke converts the PhysX plate rigidity D = "
            "bend_stiffness * thickness^3 with the discrete-shell estimate 3*D*|e|/(A1+A2); "
            "keep edge_ke_to_reference within guidance_range so both backends resist bending "
            "alike.",
        ],
    }


def surface_free_standing(diagnostics: dict[str, Any], *, held_by_m: float = 0.0) -> bool:
    """Whether a surface not holding its own shape stands taller than it can carry; ``held_by_m``
    as for ``surface_warnings``."""

    solver = diagnostics["physx_solver"]
    height = diagnostics["rest_height_m"]
    return bool(
        held_by_m < _HOLDER_TO_HEIGHT * height
        and not solver["self_supporting"]
        and height >= _FREE_STANDING_MIN_HEIGHT
        and height > _FREE_STANDING_HEIGHT_TO_BENDING_LENGTH * solver["gravity_bending_length_m"]
    )


def surface_warnings(
    name: str, diagnostics: dict[str, Any], *, held_by_m: float = 0.0
) -> list[str]:
    """Authoring feedback for coefficients that break self-contact or diverge between backends,
    and for a free surface whose authored shape cannot stand. ``held_by_m`` is the largest extent
    of a rigid Part attached to the surface that stands on the ground with it or is mounted."""
    messages = []
    solver = diagnostics["physx_solver"]
    height = diagnostics["rest_height_m"]
    bending_length = solver["gravity_bending_length_m"]
    if surface_free_standing(diagnostics, held_by_m=held_by_m):
        messages.append(
            f"Surface {name!r} stands {height * 1000:.0f} mm tall with nothing holding it, "
            f"against a gravity-bending length of {bending_length * 1000:.0f} mm: it folds into "
            "a heap as soon as the simulation starts, so its authored shape never acts. Small "
            "fittings attached to it (zipper pulls, buckles) do not hold it up. If the real "
            "object keeps this shape when empty (a structured backpack or case whose walls are "
            "lined with foam or board), give the sheet the bending rigidity of that lined wall "
            f"and solver_iterations={SHELL_SOLVER_ITERATIONS}. "
            "Otherwise author the cloth as it rests: laid flat or folded on the ground plane "
            "(flat_garment and SurfaceFold for a garment or bag), draped as it would settle, or "
            "hung from a frame or hanger it is attached to. A cloth installed hanging (a curtain "
            "on its rod, an organizer on its door hooks) keeps that shape only when the rod or "
            "hook is declared with model.mount(part, reason=...), so the scene fixes it; a "
            "floating rod falls with the cloth."
        )
    bending = diagnostics["newton_bending"]
    ratio = bending["edge_ke_to_reference"]
    low, high = _BENDING_RATIO_RANGE
    if ratio is not None and not low <= ratio <= high:
        messages.append(
            f"Surface {name!r}: Newton edge_ke is {ratio:.3g}x the bending reference "
            f"{bending['reference_edge_ke']:.3g} derived from the PhysX plate rigidity (guidance "
            f"{low}-{high}x); the backends will bend differently. Set edge_ke near the reference."
        )
    rest_ratio = diagnostics["physx_rest_offset_to_median_edge"]
    least = (
        _SHELL_REST_OFFSET_TO_EDGE
        if solver["self_supporting"]
        else _SELF_COLLISION_REST_OFFSET_TO_EDGE
    )
    if rest_ratio < least * (1 - 1e-6):
        messages.append(
            f"Surface {name!r}: PhysX rest_offset is {rest_ratio:.2g}x the median edge length; "
            f"below {least}x, layers of a folded surface pass through each other and tangle. "
            "Raise rest_offset (folded layers settle about twice it apart)."
        )
    close = diagnostics.get("close_layer_share") or 0.0
    tight = diagnostics.get("tight_layer_share") or 0.0
    offset = diagnostics["material"]["physx"]["rest_offset"]
    least = max(3 * offset, 2 * offset + TIGHT_LAYER_MARGIN)
    if close >= CLOSE_LAYER_WARN_SHARE:
        messages.append(
            f"Surface {name!r}: {close:.1%} of its nodes lie within twice rest_offset of a part of "
            "the same surface that is far from them along the cloth (a sleeve folded onto the "
            "back, a hem folded up to it): such layers pass through each other from the first "
            f"step. Draw separate layers at least {least * 1000:.1f} mm apart "
            "(3 * rest_offset and 2 * rest_offset + 1.5 mm), or lay the garment flatter."
        )
    elif tight >= TIGHT_LAYER_WARN_SHARE:
        messages.append(
            f"Surface {name!r}: {tight:.1%} of its nodes face another layer of the same surface "
            f"closer than 2 * rest_offset + {TIGHT_LAYER_MARGIN * 1000:.1f} mm "
            f"({(2 * offset + TIGHT_LAYER_MARGIN) * 1000:.1f} mm), or narrowing to under twice "
            "rest_offset towards a seam: their contact shells leave the layers too little room, "
            "and a drop or drape presses them through each other (gloves, purses and small "
            f"pouches). Draw the layers at least {least * 1000:.1f} mm apart everywhere but at "
            "the seam itself: give flat_garment that layer_gap, or scale its result in z when "
            "the gap would exceed its edge."
        )
    wrinkles = diagnostics["rest_wrinkles"]
    if wrinkles is not None:
        ratio = wrinkles["wavelength_to_bending_length"]
        if ratio is None or ratio > wrinkles["keep_below"]:
            messages.append(
                f"Surface {name!r}: rest_wrinkles wavelength is "
                f"{'unbounded' if ratio is None else f'{ratio:.2g}x'} the gravity-bending length "
                f"{wrinkles['gravity_bending_length_m'] * 1000:.0f} mm; above "
                f"{wrinkles['keep_below']}x the wrinkles sag nearly flat on a table. Shorten the "
                "wavelength (refining the grid if needed) or raise the bending rigidity."
            )
    if solver["self_supporting"] and solver["solver_iterations"] < _SHELL_MIN_SOLVER_ITERATIONS:
        messages.append(
            f"Surface {name!r} holds its own shape (gravity-bending length "
            f"{solver['gravity_bending_length_m'] * 1000:.0f} mm against a "
            f"{solver['largest_extent_m'] * 1000:.0f} mm extent), but solver_iterations is "
            f"{solver['solver_iterations']}; PhysX then bends it several times more easily than "
            f"its material. Leave solver_iterations unset (the SDK uses "
            f"{SHELL_SOLVER_ITERATIONS})."
        )
    if diagnostics["material"]["newton"]["tri_kd"] > 0:
        messages.append(
            f"Surface {name!r}: Newton tri_kd > 0 adds net momentum to Newton 1.2.1 cloth at "
            "small strains; set tri_kd=0 and damp with edge_kd and contact_kd."
        )
    return messages
