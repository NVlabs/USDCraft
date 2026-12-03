// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
//
// SPDX-License-Identifier: Apache-2.0

import { useMemo, useState, type JSX } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { Loader2, Play, Square, Trash2, X } from "lucide-react";

import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { ScrollArea } from "@/components/ui/scroll-area";
import { deleteSimulation, startSimulation, type RecordProduct } from "@/lib/api";
import {
  describeSimulationState,
  formatBytes,
  formatSeconds,
  liftTargets,
  scenarioAvailable,
} from "@/lib/simulation-view";
import type { SimulationRun } from "@/lib/types";
import { simulationsQueryOptions, viewerQueryKeys, viewerStatusQueryOptions } from "@/lib/viewer-queries";
import { cn } from "@/lib/utils";
import type { UrdfSpec } from "@/components/viewer3d/urdf-parser";

export type SimulationPanelProps = {
  product: RecordProduct;
  recordId: string;
  urdfSpec: UrdfSpec | null;
  activeSimId: string | null;
  loadingSimId: string | null;
  playbackError: string | null;
  onPlay: (simId: string) => void;
  onStop: () => void;
};

function SectionTitle({ children }: { children: string }): JSX.Element {
  return (
    <div className="flex items-center gap-2 pb-1 pt-2">
      <span className="text-[10px] font-medium uppercase tracking-[0.05em] text-[var(--text-tertiary)]">
        {children}
      </span>
      <div className="h-px flex-1 bg-[var(--border-subtle)]" />
    </div>
  );
}

function ActiveJob({
  run,
  canCancel,
  onCancel,
}: {
  run: SimulationRun;
  canCancel: boolean;
  onCancel: () => void;
}): JSX.Element {
  return (
    <div
      className="space-y-1.5 rounded-md border border-[var(--border-default)] bg-[var(--surface-1)] p-2 text-[10px]"
      data-simulation-job={run.sim_id}
    >
      <div className="flex items-center gap-2">
        <Loader2 className="size-3 animate-spin text-[var(--accent)]" />
        <span className="font-medium text-[var(--text-primary)]">{run.title ?? run.scenario}</span>
        <Badge variant="secondary">{describeSimulationState(run.state)}</Badge>
        {canCancel ? (
          <Button
            type="button"
            variant="ghost"
            size="sm"
            className="ml-auto h-6 gap-1 px-2 text-[10px]"
            onClick={onCancel}
          >
            <X className="size-3" />
            Cancel
          </Button>
        ) : null}
      </div>
      {run.log_tail.length > 0 ? (
        <details>
          <summary className="cursor-pointer text-[var(--text-tertiary)]">Log</summary>
          <pre className="mt-1 max-h-40 overflow-auto whitespace-pre-wrap break-all rounded bg-[var(--surface-2)] p-1.5 font-mono text-[9px] text-[var(--text-secondary)]">
            {run.log_tail.join("\n")}
          </pre>
        </details>
      ) : null}
    </div>
  );
}

function StoredRun({
  run,
  playing,
  loading,
  canDelete,
  onPlay,
  onStop,
  onDelete,
}: {
  run: SimulationRun;
  playing: boolean;
  loading: boolean;
  canDelete: boolean;
  onPlay: () => void;
  onStop: () => void;
  onDelete: () => void;
}): JSX.Element {
  const failed = run.state !== "done";
  const timings = run.timings ?? {};
  return (
    <li
      className={cn(
        "space-y-1 rounded-md border p-2 text-[10px]",
        playing
          ? "border-[var(--accent)] bg-[var(--accent-soft)]"
          : "border-[var(--border-default)] bg-[var(--surface-1)]",
      )}
      data-simulation-run={run.sim_id}
    >
      <div className="flex items-center gap-1.5">
        <span className="font-medium text-[var(--text-primary)]">{run.title ?? run.scenario}</span>
        <Badge variant="secondary">{run.scenario}</Badge>
        {run.source === "eval" ? <Badge variant="default">usdcraft eval</Badge> : null}
        {run.verdict ? (
          run.verdict.problem ? (
            <Badge variant="destructive">{run.verdict.problem}</Badge>
          ) : run.verdict.flag ? (
            <Badge variant="warning">{run.verdict.flag}</Badge>
          ) : (
            <Badge variant="success">pass</Badge>
          )
        ) : null}
        {run.stale ? <Badge variant="warning">stale</Badge> : null}
        {run.state === "failed" ? <Badge variant="destructive">failed</Badge> : null}
        {run.state === "cancelled" ? <Badge variant="secondary">cancelled</Badge> : null}
        {run.run_status && run.run_status !== "completed" ? (
          <Badge variant="warning">{run.run_status}</Badge>
        ) : null}
        <div className="ml-auto flex items-center gap-1">
          {run.playback_available ? (
            playing ? (
              <Button type="button" variant="outline" size="sm" className="h-6 gap-1 px-2 text-[10px]" onClick={onStop}>
                <Square className="size-3" />
                Stop
              </Button>
            ) : (
              <Button
                type="button"
                variant="outline"
                size="sm"
                className="h-6 gap-1 px-2 text-[10px]"
                onClick={onPlay}
                disabled={loading}
                data-simulation-play={run.sim_id}
              >
                {loading ? <Loader2 className="size-3 animate-spin" /> : <Play className="size-3" />}
                Play
              </Button>
            )
          ) : null}
          {canDelete ? (
            <Button
              type="button"
              variant="ghost"
              size="sm"
              className="h-6 px-1.5 text-[var(--text-tertiary)]"
              onClick={onDelete}
              aria-label={`Delete simulation ${run.sim_id}`}
            >
              <Trash2 className="size-3" />
            </Button>
          ) : null}
        </div>
      </div>
      <p className="text-[var(--text-tertiary)]">
        {new Date(run.created_at).toLocaleString()}
        {run.target ? ` · held by ${run.grip_target ?? run.target}` : ""}
        {timings.simulation_s != null ? ` · sim ${formatSeconds(timings.simulation_s)}` : ""}
        {timings.engine_startup_s != null ? ` · engine ${formatSeconds(timings.engine_startup_s)}` : ""}
        {run.playback?.playback_bytes != null ? ` · ${formatBytes(run.playback.playback_bytes)}` : ""}
      </p>
      {run.stale ? (
        <p className="text-[var(--warning)]">
          Simulated from an earlier materialization; the record was rematerialized since.
        </p>
      ) : null}
      {failed && run.error ? <p className="break-words text-[var(--destructive)]">{run.error}</p> : null}
      {failed && run.log_tail.length > 0 ? (
        <details>
          <summary className="cursor-pointer text-[var(--text-tertiary)]">Log</summary>
          <pre className="mt-1 max-h-40 overflow-auto whitespace-pre-wrap break-all rounded bg-[var(--surface-2)] p-1.5 font-mono text-[9px] text-[var(--text-secondary)]">
            {run.log_tail.join("\n")}
          </pre>
        </details>
      ) : null}
    </li>
  );
}

export function SimulationPanel({
  product,
  recordId,
  urdfSpec,
  activeSimId,
  loadingSimId,
  playbackError,
  onPlay,
  onStop,
}: SimulationPanelProps): JSX.Element {
  const queryClient = useQueryClient();
  const statusQuery = useQuery(viewerStatusQueryOptions());
  const listQuery = useQuery(simulationsQueryOptions(product, recordId));
  const [target, setTarget] = useState("auto");
  const [actionError, setActionError] = useState<string | null>(null);
  const readOnly = statusQuery.data?.read_only === true;
  const simulation = statusQuery.data?.simulation;
  const enabled = simulation?.enabled === true;
  const targets = useMemo(() => liftTargets(urdfSpec), [urdfSpec]);
  const invalidate = () =>
    queryClient.invalidateQueries({ queryKey: viewerQueryKeys.simulations(product, recordId) });

  const start = useMutation({
    mutationFn: ({ scenario, lift }: { scenario: string; lift: string | null }) =>
      startSimulation(product, recordId, scenario, lift),
    onSuccess: () => {
      setActionError(null);
      void invalidate();
    },
    onError: (error) => setActionError(error instanceof Error ? error.message : String(error)),
  });
  const remove = useMutation({
    mutationFn: (simId: string) => deleteSimulation(product, recordId, simId),
    onSuccess: (_, simId) => {
      if (simId === activeSimId) onStop();
      void invalidate();
    },
    onError: (error) => setActionError(error instanceof Error ? error.message : String(error)),
  });

  const list = listQuery.data;
  const active = list?.active ?? [];
  const stored = (list?.runs ?? []).filter((run) => !active.some((job) => job.sim_id === run.sim_id));
  const scenarios = (list?.scenarios ?? []).filter((scenario) => scenarioAvailable(scenario.id, urdfSpec));

  return (
    <ScrollArea className="h-full [&_[data-slot=scroll-area-viewport]>div]:!block">
      <div className="min-w-0 space-y-2 px-3 pb-3 pt-3" data-simulation-panel>
        <div className="space-y-1 text-[10px]">
          {enabled ? (
            <p className="text-[var(--text-secondary)]">
              PhysX · Isaac Sim {simulation?.engine_versions.isaacsim ?? "?"}
              {simulation?.gpu ? ` · ${simulation.gpu}` : ""}
            </p>
          ) : (
            <p className="rounded-md bg-[var(--surface-2)] px-2 py-1.5 text-[var(--text-tertiary)]">
              {simulation?.reason ?? "Simulation is not available on this Viewer."}
            </p>
          )}
        </div>

        {enabled && !readOnly ? (
          <>
            <SectionTitle>Simulate</SectionTitle>
            <p className="text-[10px] leading-[1.35] text-[var(--text-tertiary)]">
              The PhysX eval probes on the 2 m workbench, simulated once and stored for playback.
              One simulation runs at a time; others wait in line.
            </p>
            <div className="space-y-1">
              {scenarios.map((scenario) => (
                <div key={scenario.id} className="flex items-center gap-2 text-[10px]">
                  <Button
                    type="button"
                    variant="outline"
                    size="sm"
                    className="h-7 w-28 justify-start gap-1 px-2 text-[10px]"
                    disabled={start.isPending}
                    data-simulation-start={scenario.id}
                    onClick={() =>
                      start.mutate({ scenario: scenario.id, lift: scenario.id === "pick" ? target : null })
                    }
                  >
                    <Play className="size-3" />
                    {scenario.title}
                  </Button>
                  {scenario.id === "pick" ? (
                    <select
                      className="h-7 min-w-0 flex-1 rounded-md border border-[var(--border-default)] bg-[var(--surface-0)] px-1.5 text-[10px] text-[var(--text-secondary)]"
                      value={target}
                      onChange={(event) => setTarget(event.target.value)}
                      aria-label="Part to lift by"
                    >
                      {targets.map((option) => (
                        <option key={option.value} value={option.value}>
                          {option.label}
                        </option>
                      ))}
                    </select>
                  ) : (
                    <span className="min-w-0 truncate text-[var(--text-tertiary)]">{scenario.description}</span>
                  )}
                </div>
              ))}
            </div>
          </>
        ) : null}

        {actionError ? <p className="text-[10px] text-[var(--destructive)]">{actionError}</p> : null}
        {playbackError ? <p className="text-[10px] text-[var(--destructive)]">{playbackError}</p> : null}

        {active.length > 0 ? (
          <>
            <SectionTitle>{`Running (${active.length})`}</SectionTitle>
            <div className="space-y-1">
              {active.map((run) => (
                <ActiveJob
                  key={run.sim_id}
                  run={run}
                  canCancel={!readOnly}
                  onCancel={() => remove.mutate(run.sim_id)}
                />
              ))}
            </div>
          </>
        ) : null}

        <SectionTitle>{`Stored (${stored.length})`}</SectionTitle>
        {listQuery.isPending ? (
          <p className="text-[10px] text-[var(--text-quaternary)]">Loading…</p>
        ) : stored.length === 0 ? (
          <p className="text-[10px] text-[var(--text-tertiary)]">No stored simulations for this record.</p>
        ) : (
          <ul className="space-y-1">
            {stored.map((run) => (
              <StoredRun
                key={run.sim_id}
                run={run}
                playing={run.sim_id === activeSimId}
                loading={run.sim_id === loadingSimId}
                canDelete={!readOnly && run.source !== "eval"}
                onPlay={() => onPlay(run.sim_id)}
                onStop={onStop}
                onDelete={() => remove.mutate(run.sim_id)}
              />
            ))}
          </ul>
        )}
        <p className="pt-1 text-[9.5px] leading-[1.35] text-[var(--text-quaternary)]">
          Recorded engine motion played back in the browser; observations are not verdicts.
        </p>
      </div>
    </ScrollArea>
  );
}
