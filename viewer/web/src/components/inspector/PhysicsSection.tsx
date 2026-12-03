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

import type { JSX, ReactNode } from "react";

import {
  liquidParameters,
  softPartKindLabel,
  softPartParameters,
  type PhysicsParameter,
} from "@/lib/physics-format";
import type { PhysicsSummary } from "@/lib/types";

function GroupHeading({ children, count }: { children: ReactNode; count: number }): JSX.Element {
  return (
    <div className="flex items-center gap-2 pt-1">
      <h3 className="text-[9px] font-medium uppercase tracking-[0.05em] text-[#999]">{children}</h3>
      <span className="font-mono text-[9px] tabular-nums text-[#bbb]">{count}</span>
      <div className="h-px flex-1 bg-[#ececec]" />
    </div>
  );
}

function Parameters({ items }: { items: PhysicsParameter[] }): JSX.Element | null {
  if (items.length === 0) {
    return null;
  }
  return (
    <dl className="mt-1.5 grid grid-cols-[auto_minmax(0,1fr)] gap-x-2 gap-y-0.5 font-mono text-[9px]">
      {items.map((item) => (
        <div key={item.label} className="contents">
          <dt className="text-[#aaa]">{item.label}</dt>
          <dd className="truncate text-[#666]" title={item.value}>{item.value}</dd>
        </div>
      ))}
    </dl>
  );
}

function Card({
  title,
  badge,
  swatch,
  children,
}: {
  title: string;
  badge: string;
  swatch?: string;
  children?: ReactNode;
}): JSX.Element {
  return (
    <div className="rounded-sm border border-[var(--border-subtle)] bg-[var(--surface-0)] px-2.5 py-2">
      <div className="flex items-start justify-between gap-2">
        <p className="flex min-w-0 items-center gap-1.5 truncate font-mono text-[11px] text-[#1e1e1e]" title={title}>
          {swatch ? (
            <span
              aria-hidden
              className="inline-block size-2.5 shrink-0 rounded-full border border-black/10"
              style={{ backgroundColor: swatch }}
            />
          ) : null}
          <span className="truncate">{title}</span>
        </p>
        <span className="shrink-0 rounded-full bg-[var(--accent-soft)] px-1.5 py-0.5 font-mono text-[9px] font-medium text-[var(--accent)]">
          {badge}
        </span>
      </div>
      {children}
    </div>
  );
}

function cssColor(color: [number, number, number] | null): string | undefined {
  if (!color) {
    return undefined;
  }
  const [r, g, b] = color.map((channel) => Math.round(Math.min(Math.max(channel, 0), 1) * 255));
  return `rgb(${r} ${g} ${b})`;
}

/**
 * The record's declared soft parts, liquids, mounts and attachments, read from its materialized
 * `model.usdz`. Values are the authored declarations, not simulation results.
 */
export function PhysicsSection({ summary }: { summary: PhysicsSummary }): JSX.Element {
  const { soft_parts: softParts, liquids, mounts, attachments } = summary;
  return (
    <div className="space-y-2" data-physics-section>
      {softParts.length > 0 ? (
        <section className="space-y-2" aria-label="Soft parts">
          <GroupHeading count={softParts.length}>Soft parts</GroupHeading>
          {softParts.map((part) => (
            <Card key={part.name} title={part.name} badge={softPartKindLabel(part.kind)}>
              <Parameters items={softPartParameters(part)} />
            </Card>
          ))}
        </section>
      ) : null}
      {liquids.length > 0 ? (
        <section className="space-y-2" aria-label="Liquids">
          <GroupHeading count={liquids.length}>Liquids</GroupHeading>
          {liquids.map((liquid) => (
            <Card
              key={liquid.name}
              title={liquid.name}
              badge={liquid.liquid ?? "Liquid"}
              swatch={cssColor(liquid.color)}
            >
              <Parameters
                items={[
                  ...(liquid.container ? [{ label: "in", value: liquid.container }] : []),
                  ...liquidParameters(liquid),
                ]}
              />
            </Card>
          ))}
        </section>
      ) : null}
      {mounts.length > 0 ? (
        <section className="space-y-2" aria-label="Mounts">
          <GroupHeading count={mounts.length}>Mounts</GroupHeading>
          {mounts.map((mount) => (
            <Card key={mount.part} title={mount.part} badge="Mounted">
              {mount.reason ? (
                <p className="mt-1 text-[10px] leading-4 text-[var(--text-secondary)]">{mount.reason}</p>
              ) : null}
            </Card>
          ))}
        </section>
      ) : null}
      {attachments.length > 0 ? (
        <section className="space-y-1.5" aria-label="Attachments">
          <GroupHeading count={attachments.length}>Attachments</GroupHeading>
          {attachments.map((attachment) => (
            <div
              key={`${attachment.name}:${attachment.part_a}:${attachment.part_b}`}
              className="flex items-baseline justify-between gap-2 font-mono text-[10px]"
            >
              <span className="truncate text-[#1e1e1e]">
                {attachment.part_a} <span className="text-[#aaa]">↔</span> {attachment.part_b}
              </span>
              <span className="shrink-0 truncate text-[9px] text-[#aaa]" title={attachment.name}>
                {attachment.name}
              </span>
            </div>
          ))}
        </section>
      ) : null}
    </div>
  );
}
