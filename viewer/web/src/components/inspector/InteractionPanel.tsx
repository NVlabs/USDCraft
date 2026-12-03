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

import { useEffect, type JSX, type ReactNode } from "react";

import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Label } from "@/components/ui/label";
import { ScrollArea } from "@/components/ui/scroll-area";
import { Switch } from "@/components/ui/switch";
import {
  describeExtent,
  describeTarget,
  formatJointValue,
  interactionJointValue,
  jointUnit,
  selectedInteraction,
  type InteractionViewState,
} from "@/lib/interaction-view";
import type { InteractionAnnotationsResponse, InteractionFeature, InteractionRecord } from "@/lib/types";
import { cn } from "@/lib/utils";

export type InteractionPanelProps = {
  response: InteractionAnnotationsResponse | undefined;
  loading: boolean;
  error: string | null;
  state: InteractionViewState;
  onStateChange: (next: InteractionViewState) => void;
  /** Told when the panel is shown or hidden, so viewport markers follow the open tab. */
  onActiveChange?: (active: boolean) => void;
  /** Drive one joint to a value to preview an interaction's start or end state. */
  onPreviewJoint?: (name: string, value: number) => void;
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

function Vector({ value }: { value: readonly number[] }): JSX.Element {
  return <span className="font-mono tabular-nums">[{value.map((v) => v.toFixed(3)).join(", ")}]</span>;
}

function InteractionDetail({
  interaction,
  onPreviewJoint,
}: {
  interaction: InteractionRecord;
  onPreviewJoint?: (name: string, value: number) => void;
}): JSX.Element {
  const pose = interaction.pose;
  const rows: Array<[string, ReactNode]> = [
    ["kind", interaction.kind],
    ["part", `${interaction.part ?? "-"} (${interaction.body ?? "no body"})`],
    ["point (m)", <Vector key="p" value={pose.position_m} />],
    ["approach", <Vector key="a" value={pose.approach_axis} />],
  ];
  const extent = describeExtent(interaction);
  if (extent) rows.push(["extent", extent]);
  const joint = interaction.joint;
  if (joint) {
    const unit = jointUnit(joint);
    rows.push([
      "joint",
      `${joint.name} (${joint.type}) ${formatJointValue(joint.start, unit)} → ${formatJointValue(joint.target, unit)}`,
    ]);
    if (joint.limits) {
      rows.push(["limits", `${formatJointValue(joint.limits[0], unit)} … ${formatJointValue(joint.limits[1], unit)}`]);
    }
    if (joint.axis_in_body) rows.push(["joint axis", <Vector key="j" value={joint.axis_in_body} />]);
  }
  const issues = interaction.issues ?? [];
  const start = interactionJointValue(interaction, "start");
  const target = interactionJointValue(interaction, "target");
  return (
    <div className="space-y-1.5">
      <div className="space-y-1 rounded-md border border-[var(--border-default)] bg-[var(--surface-1)] p-2 text-[10px]">
        {rows.map(([label, value]) => (
          <div key={label} className="flex gap-2">
            <span className="w-24 shrink-0 text-[var(--text-tertiary)]">{label}</span>
            <span className="min-w-0 break-words text-[var(--text-secondary)]">{value}</span>
          </div>
        ))}
      </div>
      {start && target && onPreviewJoint ? (
        <div className="flex gap-1.5">
          <Button
            type="button"
            variant="outline"
            size="sm"
            className="h-6 px-2 text-[10px]"
            onClick={() => onPreviewJoint(start.name, start.value)}
          >
            Show start
          </Button>
          <Button
            type="button"
            variant="outline"
            size="sm"
            className="h-6 px-2 text-[10px]"
            onClick={() => onPreviewJoint(target.name, target.value)}
          >
            Show target
          </Button>
        </div>
      ) : null}
      {issues.length > 0 ? (
        <ul className="space-y-0.5 text-[10px] text-[var(--warning)]">
          {issues.map((issue) => (
            <li key={issue}>{issue}</li>
          ))}
        </ul>
      ) : null}
    </div>
  );
}

function FeatureRow({ feature }: { feature: InteractionFeature }): JSX.Element {
  return (
    <div className="space-y-0.5 rounded-md border border-[var(--border-default)] bg-[var(--surface-1)] p-2 text-[10px] text-[var(--text-secondary)]">
      <p className="flex flex-wrap items-center gap-1.5">
        <span className="font-mono">{feature.name}</span>
        <Badge variant="secondary">{feature.function}</Badge>
        <span className="text-[var(--text-tertiary)]">
          {describeTarget(feature)} · {feature.face_count} faces
        </span>
      </p>
      {feature.serves?.length ? <p>serves {feature.serves.join(", ")}</p> : null}
      {feature.description ? <p className="text-[var(--text-tertiary)]">{feature.description}</p> : null}
      {(feature.issues ?? []).map((issue) => (
        <p key={issue} className="text-[var(--warning)]">
          {issue}
        </p>
      ))}
    </div>
  );
}

export function InteractionPanel({
  response,
  loading,
  error,
  state,
  onStateChange,
  onActiveChange,
  onPreviewJoint,
}: InteractionPanelProps): JSX.Element {
  useEffect(() => {
    onActiveChange?.(true);
    return () => onActiveChange?.(false);
  }, [onActiveChange]);

  if (loading) {
    return <p className="p-4 text-[11px] text-[var(--text-quaternary)]">Loading interactions...</p>;
  }
  if (error) {
    return <p className="p-4 text-[11px] text-[var(--destructive)]">{error}</p>;
  }
  if (!response?.available || !response.annotations) {
    return (
      <div className="space-y-2 p-4 text-[11px] text-[var(--text-secondary)]">
        <p className="font-medium">No interaction annotations for this record</p>
        {response?.issue ? <p className="text-[var(--warning)]">{response.issue}</p> : null}
        <p className="text-[10px] text-[var(--text-tertiary)]">Generate them from the repository root:</p>
        <code className="block select-all break-all rounded-md bg-[var(--surface-2)] px-2 py-1.5 font-mono text-[10px]">
          {response?.command ?? "uv run usdcraft training-annotate <record_id>"}
        </code>
      </div>
    );
  }

  const document = response.annotations;
  const update = (patch: Partial<InteractionViewState>): void => onStateChange({ ...state, ...patch });
  const interaction = selectedInteraction(document, state);

  return (
    // Radix wraps scroll content in a `display: table` layer that sizes to the widest nowrap row;
    // forcing it to block keeps truncated rows inside the inspector width.
    <ScrollArea className="h-full [&_[data-slot=scroll-area-viewport]>div]:!block">
      <div className="min-w-0 space-y-2 px-3 pb-3 pt-3">
        <div className="flex flex-wrap items-center gap-1.5 text-[10px]">
          <Badge variant="secondary">{document.interactions.length} interactions</Badge>
          <Badge variant="warning">not runtime validated</Badge>
        </div>
        {response.issue ? (
          <p className="rounded-md bg-[rgba(194,120,3,0.08)] px-2 py-1.5 text-[10px] text-[var(--warning)]">
            {response.issue}: <code className="font-mono">{response.command}</code>
          </p>
        ) : null}
        {response.stale ? (
          <p className="rounded-md bg-[rgba(194,120,3,0.08)] px-2 py-1.5 text-[10px] text-[var(--warning)]">
            The materialization was rebuilt after these annotations were written. Rerun{" "}
            <code className="font-mono">{response.command}</code>
          </p>
        ) : null}

        <div className="flex items-center justify-between gap-3 py-1">
          <div className="min-w-0">
            <Label htmlFor="interaction-show" className="text-[12px] text-[var(--text-primary)]">
              Show in viewport
            </Label>
            <p className="text-[10px] leading-[1.3] text-[var(--text-tertiary)]">
              The selected interaction: its point and approach arrow and the outline of its region
              (blue), and the axis of the joint it drives (pink).
            </p>
          </div>
          <Switch
            id="interaction-show"
            checked={state.showInViewport}
            onCheckedChange={(checked: boolean) => update({ showInViewport: checked })}
          />
        </div>

        {document.interactions.length === 0 ? (
          <p className="rounded-md bg-[rgba(194,120,3,0.08)] px-2 py-1.5 text-[10px] text-[var(--warning)]">
            This asset declares no interactions. Declare them in model.py with
            object_model.interaction(...) and regenerate.
          </p>
        ) : (
          <>
            <SectionTitle>{`Interactions (${document.interactions.length})`}</SectionTitle>
            <ul className="space-y-0.5">
              {document.interactions.map((item) => (
                <li key={item.name}>
                  <button
                    type="button"
                    onClick={() => update({ interaction: item.name })}
                    className={cn(
                      "flex w-full items-center gap-2 rounded-md px-2 py-1 text-left text-[10px]",
                      item.name === state.interaction
                        ? "bg-[var(--accent-soft)] text-[var(--accent-strong)]"
                        : "text-[var(--text-secondary)] hover:bg-[var(--surface-2)]",
                    )}
                  >
                    <span className="w-28 shrink-0 truncate font-mono">{item.name}</span>
                    <Badge variant="secondary">{item.kind}</Badge>
                    {item.joint ? (
                      <span className="min-w-0 truncate text-[var(--text-tertiary)]">{item.joint.name}</span>
                    ) : null}
                    {item.issues?.length ? (
                      <span className="ml-auto shrink-0 text-[var(--warning)]">!</span>
                    ) : null}
                  </button>
                </li>
              ))}
            </ul>
          </>
        )}

        {interaction ? (
          <>
            <SectionTitle>{interaction.name}</SectionTitle>
            <InteractionDetail interaction={interaction} onPreviewJoint={onPreviewJoint} />
          </>
        ) : null}

        {document.features && document.features.length > 0 ? (
          <>
            <SectionTitle>{`Features (${document.features.length})`}</SectionTitle>
            {document.features.map((feature) => (
              <FeatureRow key={feature.name} feature={feature} />
            ))}
          </>
        ) : null}

        {document.symmetry ? (
          <>
            <SectionTitle>Asset</SectionTitle>
            <p className="text-[10px] text-[var(--text-secondary)]">
              symmetry about +Z:{" "}
              {document.symmetry.order === "continuous"
                ? "continuous"
                : document.symmetry.order === 1
                  ? "none"
                  : `order ${document.symmetry.order}`}
            </p>
          </>
        ) : null}

        {document.warnings && document.warnings.length > 0 ? (
          <>
            <SectionTitle>{`Warnings (${document.warnings.length})`}</SectionTitle>
            {document.warnings.map((warning) => (
              <p key={warning} className="text-[10px] text-[var(--warning)]">
                {warning}
              </p>
            ))}
          </>
        ) : null}
      </div>
    </ScrollArea>
  );
}
