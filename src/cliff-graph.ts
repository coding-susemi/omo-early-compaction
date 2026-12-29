/**
 * CliffCompaction immutable leaf DAG with deterministic oldest-leaf archival.
 * Never re-summarizes prior leaf summaries; archived leaves move intact into OffloadStore.
 */
import { createHash } from "node:crypto";
import { summaryTokens } from "./constants";
import type { OffloadStore } from "./offload-store";

export interface CliffLeafNode {
  readonly nodeId: string;
  readonly spanIndex: number;
  readonly firstSpanEntryId: string;
  readonly lastSpanEntryId: string;
  readonly createdAt: string;
  readonly summary: string;
  readonly summaryTokens: number;
  readonly sourceTokens: number;
  readonly offloadHandles: readonly string[];
  readonly state: "active" | "archived";
  readonly archiveHandle?: string;
  readonly oneLineDigest: string;
}

export interface CliffCompactionGraph {
  readonly v: 1;
  readonly pinnedTaskIntent: string;
  readonly nodes: readonly CliffLeafNode[];
  readonly activeTokenBudget: number;
}

function makeDigest(summary: string): string {
  const one = summary.replace(/\s+/g, " ").trim();
  return one.length <= 160 ? one : `${one.slice(0, 157)}...`;
}

function makeNodeId(spanIndex: number, seedText: string): string {
  const seq = String(Math.max(0, spanIndex)).padStart(4, "0");
  const hash = createHash("sha256").update(seedText, "utf8").digest("hex").slice(0, 12);
  return `cliff_${seq}_${hash}`;
}

export function activeTokenBudgetFor(contextWindow: number): number {
  return Math.min(12_000, Math.floor(Math.max(0, contextWindow) * 0.15));
}

export function createCliffLeafNode(input: {
  readonly spanIndex: number;
  readonly firstSpanEntryId: string;
  readonly lastSpanEntryId: string;
  readonly createdAt: string;
  readonly summary: string;
  readonly sourceTokens: number;
  readonly offloadHandles?: readonly string[];
}): CliffLeafNode {
  const tokens = summaryTokens(input.summary);
  return {
    nodeId: makeNodeId(input.spanIndex, `${input.firstSpanEntryId}..${input.lastSpanEntryId}:${input.summary}`),
    spanIndex: input.spanIndex,
    firstSpanEntryId: input.firstSpanEntryId,
    lastSpanEntryId: input.lastSpanEntryId,
    createdAt: input.createdAt,
    summary: input.summary,
    summaryTokens: tokens,
    sourceTokens: input.sourceTokens,
    offloadHandles: [...(input.offloadHandles ?? [])],
    state: "active",
    oneLineDigest: makeDigest(input.summary),
  };
}

export function seedCliffGraph(input: {
  readonly contextWindow: number;
  readonly pinnedTaskIntent?: string;
  readonly previousCompaction?: { readonly summary?: string; readonly details?: Record<string, unknown> };
}): CliffCompactionGraph {
  const existing = input.previousCompaction?.details?.cliffGraph as CliffCompactionGraph | undefined;
  if (existing && existing.v === 1 && Array.isArray(existing.nodes)) {
    return existing;
  }
  const budget = activeTokenBudgetFor(input.contextWindow);
  const prevSummary = input.previousCompaction?.summary;
  if (!prevSummary) {
    return { v: 1, pinnedTaskIntent: input.pinnedTaskIntent ?? "", nodes: [], activeTokenBudget: budget };
  }
  const seed = createCliffLeafNode({
    spanIndex: 0,
    firstSpanEntryId: "seed",
    lastSpanEntryId: "seed",
    createdAt: "1970-01-01T00:00:00.000Z",
    summary: prevSummary,
    sourceTokens: summaryTokens(prevSummary),
  });
  return { v: 1, pinnedTaskIntent: input.pinnedTaskIntent ?? "", nodes: [seed], activeTokenBudget: budget };
}

export function appendAndAgeCliffLeaf(
  graph: CliffCompactionGraph,
  newLeaf: CliffLeafNode,
  store?: Pick<OffloadStore, "write">,
): CliffCompactionGraph {
  const nodes: CliffLeafNode[] = [...graph.nodes, newLeaf];
  let activeTokens = nodes.reduce((sum, n) => sum + (n.state === "active" ? n.summaryTokens : 0), 0);
  const minKeepActive = 1;
  let activeCount = nodes.filter((n) => n.state === "active").length;

  for (let i = 0; i < nodes.length && activeTokens > graph.activeTokenBudget && activeCount > minKeepActive; i++) {
    const node = nodes[i]!;
    if (node.state !== "active") continue;
    let archiveHandle: string | undefined;
    if (store) {
      const saved = store.write("cliff", node.summary, { tool: "cliff", isError: false });
      if (!saved.ok) continue;
      archiveHandle = saved.handle;
    }
    nodes[i] = {
      ...node,
      state: "archived",
      ...(archiveHandle ? { archiveHandle } : {}),
    };
    activeTokens -= node.summaryTokens;
    activeCount -= 1;
  }

  return { ...graph, nodes };
}

export function renderCliffGraphSummary(graph: CliffCompactionGraph): string {
  const parts: string[] = [];
  if (graph.pinnedTaskIntent.trim()) parts.push(`Task Intent: ${graph.pinnedTaskIntent.trim()}`);
  const archived = graph.nodes.filter((n) => n.state === "archived");
  const active = graph.nodes.filter((n) => n.state === "active");
  if (archived.length > 0) {
    parts.push("### Archived Compaction Leaves");
    for (const n of archived) {
      parts.push(`- ${n.archiveHandle ?? n.nodeId} (span ${n.spanIndex}): ${n.oneLineDigest}`);
    }
  }
  for (const n of active) {
    parts.push(`### Active Leaf ${n.nodeId} (span ${n.spanIndex})\n${n.summary}`);
  }
  return parts.join("\n\n");
}
