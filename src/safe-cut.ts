import { buildSessionProjection, type SessionEntry, type SessionProjection } from "@code-yeongyu/senpi";
import { isVisibleAnchor, visibleCut, type UnsafeCut } from "./visible-cut";

export { isVisibleAnchor, visibleCut, type UnsafeCut } from "./visible-cut";

export interface SafeCutAnalysis {
  readonly entries: readonly SessionEntry[];
  readonly isVisible: Uint8Array;
  readonly isSafeCut: Uint8Array;
  readonly unclosedCallIndices: readonly number[];
}

export type SnapDirection = "none" | "backward" | "forward";
export type SnapKind = "exact" | "advance-metadata" | "backward" | "forward" | "fallback-backward";

export interface SnapToSafeCutOptions {
  readonly keepRecentEff: number;
  readonly contextWindow: number;
  readonly isSpanMessage: (entry: SessionEntry) => boolean;
  readonly estimateEntryTokens: (entry: SessionEntry) => number;
  readonly allowDropUnclosed?: boolean;
}

export type SnapToSafeCutResult =
  | { readonly ok: true; readonly index: number; readonly direction: SnapDirection; readonly kind: SnapKind }
  | { readonly ok: false; readonly reason: UnsafeCut };

export type WarmCutValidation =
  | { readonly ok: true }
  | { readonly ok: false; readonly transient: true; readonly reason: "in-flight-tail" }
  | { readonly ok: false; readonly transient: false; readonly reason: UnsafeCut };

type ToolEventKind = "call" | "result" | "poison";
interface ToolEvent {
  readonly index: number;
  readonly kind: ToolEventKind;
}

function hasUnclosedInRange(unclosed: readonly number[], start: number, end: number): boolean {
  let lo = 0;
  let hi = unclosed.length;
  while (lo < hi) {
    const mid = (lo + hi) >>> 1;
    if (unclosed[mid] < start) lo = mid + 1;
    else hi = mid;
  }
  return lo < unclosed.length && unclosed[lo] < end;
}

function projectAnalysisEntries(projection: SessionProjection): SessionEntry[] {
  const entries: SessionEntry[] = [];
  for (const { sourceEntry: src, messages } of projection.entries) {
    if (src.type === "compaction") continue;
    const base = { id: src.id, parentId: src.parentId, timestamp: src.timestamp };
    if (messages.length === 0) {
      entries.push({ ...base, type: "custom", customType: "piomo.early-compaction.projected-empty" });
    } else {
      for (const message of messages) entries.push({ ...base, type: "message", message });
    }
  }
  return entries;
}

/** O(N) safe-cut analysis: isSafeCut[s] === 1 iff visibleCut(entries, s) === s. */
export function analyzeSafeCuts(entries: readonly SessionEntry[]): SafeCutAnalysis {
  const n = entries.length;
  const isVisible = new Uint8Array(n);
  const isSafeCut = new Uint8Array(n);
  if (n === 0) return { entries, isVisible, isSafeCut, unclosedCallIndices: [] };

  const eventsById = new Map<string, ToolEvent[]>();
  const pushEvent = (id: string, index: number, kind: ToolEventKind): void => {
    const list = eventsById.get(id);
    if (!list) { eventsById.set(id, [{ index, kind }]); return; }
    const last = list[list.length - 1];
    if (last && last.index === index) list[list.length - 1] = { index, kind: "poison" };
    else list.push({ index, kind });
  };

  for (let i = 0; i < n; i++) {
    const entry = entries[i];
    if (isVisibleAnchor(entry)) isVisible[i] = 1;
    if (entry.type !== "message") continue;
    const message = entry.message;
    if (message.role === "toolResult") {
      pushEvent(message.toolCallId, i, "result");
    } else if (message.role === "assistant") {
      for (const block of message.content) {
        if (block.type === "toolCall") pushEvent(block.id, i, block.incomplete ? "poison" : "call");
      }
    }
  }

  const diff = new Int32Array(n + 1);
  const unclosedMask = new Uint8Array(n);
  for (const events of eventsById.values()) {
    for (let m = events.length - 1; m >= 0; ) {
      const cur = events[m];
      if (cur.kind !== "result" || m === 0 || events[m - 1].kind !== "call") {
        diff[0] += 1;
        diff[cur.index + 1] -= 1;
        break;
      }
      diff[events[m - 1].index + 1] += 1;
      diff[cur.index + 1] -= 1;
      m -= 2;
    }
    let open = -1;
    for (const ev of events) {
      switch (ev.kind) {
        case "call": if (open >= 0) unclosedMask[open] = 1; open = ev.index; break;
        case "poison": unclosedMask[ev.index] = 1; if (open >= 0) unclosedMask[open] = 1; open = -1; break;
        case "result": open = -1; break;
        default: { const unreachable: never = ev.kind; throw new Error(`Unexpected kind: ${String(unreachable)}`); }
      }
    }
    if (open >= 0) unclosedMask[open] = 1;
  }

  const unclosedCallIndices: number[] = [];
  let blocked = 0;
  for (let i = 0; i < n; i++) {
    blocked += diff[i];
    if (isVisible[i] === 1 && blocked === 0) isSafeCut[i] = 1;
    if (unclosedMask[i] === 1) unclosedCallIndices.push(i);
  }
  return { entries, isVisible, isSafeCut, unclosedCallIndices };
}

export function snapToSafeCut(
  analysis: SafeCutAnalysis,
  proposed: number,
  opts: SnapToSafeCutOptions,
): SnapToSafeCutResult {
  const { entries, isVisible, isSafeCut, unclosedCallIndices } = analysis;
  const n = entries.length;
  if (n === 0 || !Number.isInteger(proposed) || proposed < 0 || proposed >= n) {
    return { ok: false, reason: "missing-visible-message" };
  }
  if (isSafeCut[proposed] === 1) {
    return { ok: true, index: proposed, direction: "none", kind: "exact" };
  }

  let advanced = proposed;
  while (advanced < n && isVisible[advanced] === 0) {
    const entry = entries[advanced];
    if (opts.isSpanMessage(entry) || (entry.type === "message" && entry.message.role === "toolResult")) break;
    advanced += 1;
  }
  if (advanced > proposed && advanced < n && isSafeCut[advanced] === 1) {
    return { ok: true, index: advanced, direction: "none", kind: "advance-metadata" };
  }

  const spanCount = new Int32Array(n + 1);
  const prefixTokens = new Float64Array(n + 1);
  let backward = -1;
  let forward = -1;
  for (let i = 0; i < n; i++) {
    if (isSafeCut[i] === 1 && spanCount[i] > 0) {
      if (i < proposed) backward = i;
      else if (i > proposed && forward < 0) forward = i;
    }
    spanCount[i + 1] = spanCount[i] + (opts.isSpanMessage(entries[i]) ? 1 : 0);
    prefixTokens[i + 1] = prefixTokens[i] + Math.max(0, opts.estimateEntryTokens(entries[i]));
  }

  const maxExtraKept = Math.max(opts.keepRecentEff, Math.floor(0.15 * opts.contextWindow));
  const minPrefixTokens = Math.floor(0.25 * prefixTokens[n]);
  if (backward >= 0 && (prefixTokens[proposed] - prefixTokens[backward] <= maxExtraKept || prefixTokens[backward] >= minPrefixTokens)) {
    return { ok: true, index: backward, direction: "backward", kind: "backward" };
  }
  if (forward >= 0 && (opts.allowDropUnclosed === true || !hasUnclosedInRange(unclosedCallIndices, proposed, forward))) {
    return { ok: true, index: forward, direction: "forward", kind: "forward" };
  }
  if (backward >= 0) return { ok: true, index: backward, direction: "backward", kind: "fallback-backward" };
  const reason = visibleCut(entries, proposed);
  return { ok: false, reason: typeof reason === "number" ? "missing-visible-message" : reason };
}

export function validateWarmCutDetailed(
  branch: readonly SessionEntry[],
  firstKeptEntryId: string,
  inFlightToolIds?: ReadonlySet<string>,
): WarmCutValidation {
  const fail = (reason: UnsafeCut): WarmCutValidation => ({ ok: false, transient: false, reason });
  const entries = projectAnalysisEntries(buildSessionProjection([...branch]));
  const start = entries.findIndex((entry) => entry.id === firstKeptEntryId);
  if (start < 0) return fail("missing-visible-message");

  let first = -1;
  let hasTransientIncomplete = false;
  const pending = new Set<string>();
  for (let i = start; i < entries.length; i++) {
    const entry = entries[i];
    if (entry.type !== "message") continue;
    const message = entry.message;
    if (message.role === "toolResult") {
      if (!pending.delete(message.toolCallId)) return fail("split-tool-pair");
    } else if (isVisibleAnchor(entry)) {
      if (first < 0) first = i;
      if (message.role !== "assistant") continue;
      for (const block of message.content) {
        if (block.type !== "toolCall") continue;
        if (pending.has(block.id) || (block.incomplete && !inFlightToolIds?.has(block.id))) {
          return fail("split-tool-pair");
        }
        if (block.incomplete) hasTransientIncomplete = true;
        pending.add(block.id);
      }
    }
  }
  for (const id of pending) {
    if (!inFlightToolIds?.has(id)) return fail("split-tool-pair");
  }
  if (first !== start) return fail("missing-visible-message");
  return pending.size > 0 || hasTransientIncomplete
    ? { ok: false, transient: true, reason: "in-flight-tail" }
    : { ok: true };
}
