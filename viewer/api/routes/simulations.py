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

"""Stored simulation playbacks and on-demand simulation jobs, for both record products.

``GET .../simulations`` lists a record's stored runs and active jobs, ``POST`` starts one (403 in a
read-only Viewer, 503 when the Viewer has no engine), ``GET .../simulations/{sim_id}`` returns one
run with its ``playback.json`` document, ``GET .../simulations/{sim_id}/playback.bin`` its binary
tracks, and ``DELETE`` cancels an active job or deletes a finished result.
"""

from __future__ import annotations

import asyncio
from typing import Any, cast

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import FileResponse

from viewer.api.schemas import SimulationStartRequest
from viewer.api.simulations import Pipeline, SimulationError, SimulationService

router = APIRouter()

_PREFIXES: dict[Pipeline, str] = {
    "generation": "/api/records/{record_id}/simulations",
    "reconstruction": "/api/reconstruction-records/{record_id}/simulations",
}


def _service(request: Request) -> SimulationService:
    return cast(SimulationService, request.app.state.simulation_service)


async def _call(function: Any, *args: Any) -> Any:
    try:
        return await asyncio.to_thread(function, *args)
    except SimulationError as exc:
        raise HTTPException(status_code=exc.status, detail=exc.detail) from exc


def _register(pipeline: Pipeline) -> None:
    prefix = _PREFIXES[pipeline]

    async def list_simulations(record_id: str, request: Request) -> dict[str, Any]:
        result: dict[str, Any] = await _call(_service(request).runs, record_id, pipeline)
        return result

    async def start_simulation(
        record_id: str, payload: SimulationStartRequest, request: Request
    ) -> dict[str, Any]:
        result: dict[str, Any] = await _call(
            _service(request).start, record_id, pipeline, payload.scenario, payload.target
        )
        return result

    async def simulation(record_id: str, sim_id: str, request: Request) -> dict[str, Any]:
        result: dict[str, Any] = await _call(_service(request).get, record_id, pipeline, sim_id)
        return result

    async def playback_bin(record_id: str, sim_id: str, request: Request) -> FileResponse:
        path = await _call(_service(request).playback_bin, record_id, pipeline, sim_id)
        # A sim id names one immutable result.
        return FileResponse(
            path,
            media_type="application/octet-stream",
            headers={"Cache-Control": "private, max-age=31536000, immutable"},
        )

    async def delete_simulation(record_id: str, sim_id: str, request: Request) -> dict[str, Any]:
        result: dict[str, Any] = await _call(_service(request).delete, record_id, pipeline, sim_id)
        return result

    router.add_api_route(prefix, list_simulations, methods=["GET"], name=f"{pipeline}_simulations")
    router.add_api_route(
        prefix, start_simulation, methods=["POST"], name=f"{pipeline}_start_simulation"
    )
    router.add_api_route(
        prefix + "/{sim_id}", simulation, methods=["GET"], name=f"{pipeline}_simulation"
    )
    router.add_api_route(
        prefix + "/{sim_id}/playback.bin",
        playback_bin,
        methods=["GET"],
        name=f"{pipeline}_simulation_playback",
    )
    router.add_api_route(
        prefix + "/{sim_id}",
        delete_simulation,
        methods=["DELETE"],
        name=f"{pipeline}_delete_simulation",
    )


for _pipeline in ("generation", "reconstruction"):
    _register(cast(Pipeline, _pipeline))
