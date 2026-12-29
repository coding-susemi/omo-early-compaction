import { estimateTokens } from "@code-yeongyu/senpi";
import type { PreparedSource } from "./prepare";

type SpanMessages = PreparedSource["spanMessages"];

function isToolResult(message: unknown): boolean {
  return (
    typeof message === "object" &&
    message !== null &&
    "role" in message &&
    (message as { role?: unknown }).role === "toolResult"
  );
}

function collectToolCalls(message: unknown): string[] {
  if (typeof message !== "object" || message === null) return [];
  const rec = message as { role?: unknown; content?: unknown };
  if (rec.role !== "assistant" || !Array.isArray(rec.content)) return [];
  const ids: string[] = [];
  for (const block of rec.content) {
    if (block && typeof block === "object" && (block as { type?: unknown }).type === "toolCall") {
      const id = (block as { id?: unknown }).id;
      if (typeof id === "string" && id.length > 0) ids.push(id);
    }
  }
  return ids;
}

export function computeSafeSplitIndices(spanMessages: SpanMessages): number[] {
  const m = spanMessages.length;
  if (m < 2) return [];

  const eventsById = new Map<string, Array<{ index: number; kind: "call" | "result" }>>();
  const push = (id: string, index: number, kind: "call" | "result") => {
    const list = eventsById.get(id);
    if (list) list.push({ index, kind });
    else eventsById.set(id, [{ index, kind }]);
  };

  for (let i = 0; i < m; i++) {
    const msg = spanMessages[i];
    if (isToolResult(msg)) {
      const id = (msg as { toolCallId?: unknown }).toolCallId;
      if (typeof id === "string" && id.length > 0) push(id, i, "result");
    } else {
      for (const id of collectToolCalls(msg)) push(id, i, "call");
    }
  }

  const diff = new Int32Array(m + 2);
  const blockRange = (lo: number, hi: number) => {
    const a = Math.max(1, lo);
    const b = Math.min(m - 1, hi);
    if (a <= b) {
      diff[a] += 1;
      diff[b + 1] -= 1;
    }
  };

  for (const events of eventsById.values()) {
    const openCalls: number[] = [];
    for (const ev of events) {
      if (ev.kind === "call") {
        openCalls.push(ev.index);
      } else if (openCalls.length > 0) {
        const open = openCalls.shift()!;
        blockRange(open + 1, ev.index);
      } else {
        blockRange(1, ev.index);
      }
    }
    for (const open of openCalls) blockRange(open + 1, m - 1);
  }

  const safe: number[] = [];
  let crossings = 0;
  for (let split = 1; split < m; split++) {
    crossings += diff[split]!;
    if (crossings === 0 && !isToolResult(spanMessages[split])) safe.push(split);
  }
  return safe;
}

function greedyChunkCount(atomWeights: readonly number[], maxWeight: number): number {
  let chunks = 1;
  let current = 0;
  for (const w of atomWeights) {
    if (current > 0 && current + w > maxWeight) {
      chunks += 1;
      current = w;
    } else {
      current += w;
    }
  }
  return chunks;
}

export function partitionSpanMessages(
  spanMessages: SpanMessages,
  requestedK: 2 | 3 | 4 = 2,
): SpanMessages[] | null {
  const safeSplits = computeSafeSplitIndices(spanMessages);
  if (safeSplits.length === 0) return null;

  const targetK = Math.min(requestedK, safeSplits.length + 1);
  const weights = spanMessages.map((msg) => Math.max(1, estimateTokens(msg)));
  const boundaries = [0, ...safeSplits, spanMessages.length];
  const atomWeights: number[] = [];
  let maxAtom = 0;
  let total = 0;
  for (let i = 0; i < boundaries.length - 1; i++) {
    let w = 0;
    for (let j = boundaries[i]!; j < boundaries[i + 1]!; j++) w += weights[j]!;
    atomWeights.push(w);
    if (w > maxAtom) maxAtom = w;
    total += w;
  }

  let lo = maxAtom;
  let hi = total;
  while (lo < hi) {
    const mid = Math.floor((lo + hi) / 2);
    if (greedyChunkCount(atomWeights, mid) <= targetK) hi = mid;
    else lo = mid + 1;
  }

  const chunks: SpanMessages[] = [];
  let chunkStart = 0;
  let current = 0;
  for (let i = 0; i < atomWeights.length; i++) {
    const w = atomWeights[i]!;
    if (current > 0 && current + w > lo) {
      const splitIdx = boundaries[i]!;
      chunks.push(spanMessages.slice(chunkStart, splitIdx));
      chunkStart = splitIdx;
      current = w;
    } else {
      current += w;
    }
  }
  chunks.push(spanMessages.slice(chunkStart));
  return chunks;
}
