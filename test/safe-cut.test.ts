// allow: SIZE_OK -- single deliverable test file covering analyzeSafeCuts property fuzz, snapToSafeCut precedence, and validateWarmCutDetailed
import { describe, expect, test } from "bun:test";
import type { SessionEntry } from "@code-yeongyu/senpi";
import type { ToolCall } from "@earendil-works/pi-ai";
import {
  analyzeSafeCuts,
  isVisibleAnchor,
  snapToSafeCut,
  validateWarmCutDetailed,
  visibleCut,
  type SnapToSafeCutOptions,
} from "../src/safe-cut";

const TS = "1970-01-01T00:00:00.000Z";
const ZERO_USAGE = {
  input: 0, output: 0, cacheRead: 0, cacheWrite: 0, totalTokens: 0,
  cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
};

interface CallSpec { readonly id: string; readonly incomplete?: true; }

class Builder {
  readonly entries: SessionEntry[] = [];
  readonly tokenMap = new Map<string, number>();
  private seq = 0;

  private push(entry: SessionEntry, tokens = 0): SessionEntry {
    this.tokenMap.set(entry.id, tokens);
    this.entries.push(entry);
    return entry;
  }

  private base() {
    const id = `e${++this.seq}`;
    const parentId = this.entries.length > 0 ? this.entries[this.entries.length - 1].id : null;
    return { id, parentId, timestamp: TS };
  }

  user(text = "u", tokens = 100): SessionEntry {
    return this.push({ ...this.base(), type: "message", message: { role: "user", content: [{ type: "text", text }], timestamp: 0 } }, tokens);
  }

  assistant(calls: readonly CallSpec[] = [], tokens = 100): SessionEntry {
    const toolCalls: ToolCall[] = calls.map((c) => ({
      type: "toolCall", id: c.id, name: "read", arguments: {}, ...(c.incomplete ? { incomplete: true as const } : {}),
    }));
    return this.push({
      ...this.base(),
      type: "message",
      message: {
        role: "assistant", content: [{ type: "text", text: "a" }, ...toolCalls],
        api: "openai-responses", provider: "openai", model: "gpt-test",
        usage: ZERO_USAGE, stopReason: toolCalls.length > 0 ? "toolUse" : "stop", timestamp: 0,
      },
    }, tokens);
  }

  toolResult(toolCallId: string, tokens = 100): SessionEntry {
    return this.push({
      ...this.base(),
      type: "message",
      message: { role: "toolResult", toolCallId, toolName: "read", content: [{ type: "text", text: "r" }], isError: false, timestamp: 0 },
    }, tokens);
  }

  customMeta(customType = "piomo.early-compaction.projected-empty"): SessionEntry {
    return this.push({ ...this.base(), type: "custom", customType });
  }

  system(text = "sys"): SessionEntry {
    return this.push({ ...this.base(), type: "message", message: { role: "system", content: text, timestamp: 0 } });
  }

  branchSummary(fromId: string, tokens = 100): SessionEntry {
    return this.push({ ...this.base(), type: "message", message: { role: "branchSummary", summary: "sum", fromId, timestamp: 0 } }, tokens);
  }

  contextEdit(targetId: string): SessionEntry {
    return this.push({ ...this.base(), type: "context_edit", targetId, replacement: null });
  }

  compaction(firstKeptEntryId: string): SessionEntry {
    return this.push({ ...this.base(), type: "compaction", summary: "prev", firstKeptEntryId, tokensBefore: 100 });
  }

  opts(overrides: Partial<SnapToSafeCutOptions> = {}): SnapToSafeCutOptions {
    return {
      keepRecentEff: 200,
      contextWindow: 1_000,
      isSpanMessage: (e) => e.type === "message" && e.message.role !== "system",
      estimateEntryTokens: (e) => this.tokenMap.get(e.id) ?? 0,
      ...overrides,
    };
  }
}

function makeRng(seed: number): () => number {
  let state = seed >>> 0;
  return () => {
    state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
    return state / 0x1_0000_0000;
  };
}

function buildRandomSequence(rng: () => number, length: number): Builder {
  const b = new Builder();
  const idPool = ["t0", "t1", "t2", "t3", "t4", "t5"];
  const openIds: string[] = [];
  for (let i = 0; i < length; i++) {
    const r = rng();
    const tokens = 50 + Math.floor(rng() * 500);
    if (r < 0.22) b.user(`u${i}`, tokens);
    else if (r < 0.52) {
      const count = Math.floor(rng() * 4);
      const calls: CallSpec[] = [];
      for (let k = 0; k < count; k++) {
        const id = idPool[Math.floor(rng() * idPool.length)];
        const incomplete = rng() < 0.08 ? (true as const) : undefined;
        calls.push(incomplete ? { id, incomplete } : { id });
        if (!incomplete) openIds.push(id);
      }
      b.assistant(calls, tokens);
    } else if (r < 0.80) {
      const id = openIds.length > 0 && rng() < 0.78
        ? openIds.splice(Math.floor(rng() * openIds.length), 1)[0]
        : idPool[Math.floor(rng() * idPool.length)];
      b.toolResult(id, tokens);
    } else if (r < 0.90) b.customMeta("meta");
    else if (r < 0.95) b.system();
    else b.branchSummary(b.entries[0]?.id ?? "root", tokens);
  }
  return b;
}

describe("analyzeSafeCuts", () => {
  test("proves isSafeCut[s] === 1 <=> visibleCut(entries, s) === s and 0 orphan results after snap across 300 random interleavings", () => {
    const rng = makeRng(0x5a7ec0de);
    for (let trial = 0; trial < 300; trial++) {
      const b = buildRandomSequence(rng, 1 + Math.floor(rng() * 24));
      const analysis = analyzeSafeCuts(b.entries);
      for (let s = 0; s < b.entries.length; s++) {
        expect(analysis.isVisible[s]).toBe(isVisibleAnchor(b.entries[s]) ? 1 : 0);
        expect(analysis.isSafeCut[s] === 1).toBe(visibleCut(b.entries, s) === s);
      }
      const opts = b.opts({ keepRecentEff: 150, contextWindow: 1_200 });
      for (let proposed = 0; proposed < b.entries.length; proposed++) {
        const res = snapToSafeCut(analysis, proposed, opts);
        if (!res.ok) continue;
        expect(visibleCut(b.entries, res.index)).toBe(res.index);
        expect(analysis.isSafeCut[res.index]).toBe(1);
        if (res.kind !== "exact" && res.kind !== "advance-metadata") {
          expect(b.entries.slice(0, res.index).filter(opts.isSpanMessage).length).toBeGreaterThan(0);
        }
      }
    }
  });

  test("handles 8 interleaved parallel toolCall/toolResult pairs and snaps mid-turn to nearest safe anchor", () => {
    const b = new Builder();
    b.user("history-u", 500);
    b.assistant([], 500);
    const batchStart = b.entries.length;
    b.assistant([{ id: "c0" }, { id: "c1" }, { id: "c2" }, { id: "c3" }], 200);
    b.toolResult("c2", 100);
    b.assistant([{ id: "c4" }, { id: "c5" }, { id: "c6" }, { id: "c7" }], 200);
    for (const id of ["c0", "c7", "c1", "c5", "c3", "c4", "c6"]) b.toolResult(id, 100);
    const afterBatch = b.entries.length;
    b.user("next", 200);

    const analysis = analyzeSafeCuts(b.entries);
    expect(analysis.isSafeCut[batchStart]).toBe(1);
    for (let s = batchStart + 1; s < afterBatch; s++) expect(analysis.isSafeCut[s]).toBe(0);
    expect(analysis.isSafeCut[afterBatch]).toBe(1);
    expect(analysis.unclosedCallIndices).toEqual([]);
    expect(snapToSafeCut(analysis, batchStart + 4, b.opts({ keepRecentEff: 2_000, contextWindow: 20_000 }))).toEqual({
      ok: true, index: batchStart, direction: "backward", kind: "backward",
    });
    expect(visibleCut(b.entries, batchStart)).toBe(batchStart);
  });

  test("tracks repeated IDs, same-entry duplicates, incomplete calls, and unclosedCallIndices accurately", () => {
    const b = new Builder();
    b.user("u0"); // 0
    b.assistant([{ id: "reuse" }]); // 1
    b.toolResult("reuse"); // 2
    b.assistant([{ id: "superseded" }]); // 3 (unclosed)
    b.assistant([{ id: "superseded" }]); // 4
    b.toolResult("superseded"); // 5
    b.assistant([{ id: "dup" }, { id: "dup" }]); // 6 (poison)
    b.assistant([{ id: "inc", incomplete: true }, { id: "open1" }, { id: "open2" }]); // 7
    b.toolResult("orphan"); // 8
    b.user("tail"); // 9
    const analysis = analyzeSafeCuts(b.entries);
    expect(analysis.unclosedCallIndices).toEqual([3, 6, 7]);
    for (let s = 0; s < b.entries.length; s++) expect(analysis.isSafeCut[s] === 1).toBe(visibleCut(b.entries, s) === s);
    expect(analyzeSafeCuts([]).unclosedCallIndices).toEqual([]);
  });
});

describe("snapToSafeCut precedence", () => {
  test("prefers exact (including index 0) and advance-metadata only over context-invisible entries into a safe anchor", () => {
    const bExact = new Builder();
    bExact.user("short", 10);
    bExact.assistant([], 10);
    expect(snapToSafeCut(analyzeSafeCuts(bExact.entries), 0, bExact.opts())).toEqual({ ok: true, index: 0, direction: "none", kind: "exact" });

    const bMeta = new Builder();
    bMeta.user("u0", 500); bMeta.customMeta(); bMeta.system(); bMeta.user("u1", 500);
    expect(snapToSafeCut(analyzeSafeCuts(bMeta.entries), 1, bMeta.opts())).toEqual({ ok: true, index: 3, direction: "none", kind: "advance-metadata" });

    // Does NOT skip over a span message (branchSummary) or advance into an unsafe split-pair anchor.
    const bSpan = new Builder();
    bSpan.user("u0", 500); bSpan.assistant([], 500); bSpan.branchSummary(bSpan.entries[0].id, 500); bSpan.user("u1", 500);
    expect(snapToSafeCut(analyzeSafeCuts(bSpan.entries), 2, bSpan.opts({ keepRecentEff: 1_000 }))).toEqual({ ok: true, index: 1, direction: "backward", kind: "backward" });

    const bUnsafeAfterMeta = new Builder();
    bUnsafeAfterMeta.user("u0", 500); bUnsafeAfterMeta.assistant([{ id: "t" }], 100); bUnsafeAfterMeta.customMeta(); bUnsafeAfterMeta.toolResult("t", 100); bUnsafeAfterMeta.user("u1", 500);
    expect(snapToSafeCut(analyzeSafeCuts(bUnsafeAfterMeta.entries), 2, bUnsafeAfterMeta.opts({ keepRecentEff: 500 }))).toEqual({ ok: true, index: 1, direction: "backward", kind: "backward" });
  });

  test("enforces exact backward token-threshold boundaries, forward unclosed guard, fallback-backward, and UnsafeCut failures", () => {
    const b = new Builder();
    b.user("prefix", 200); b.assistant([{ id: "p" }], 300); b.toolResult("p", 300); b.user("after", 200);
    const analysis = analyzeSafeCuts(b.entries);
    expect(snapToSafeCut(analysis, 2, b.opts({ keepRecentEff: 300, contextWindow: 1_000 }))).toEqual({ ok: true, index: 1, direction: "backward", kind: "backward" });
    expect(snapToSafeCut(analysis, 2, b.opts({ keepRecentEff: 100, contextWindow: 2_000 }))).toEqual({ ok: true, index: 1, direction: "backward", kind: "backward" });
    expect(snapToSafeCut(analysis, 2, b.opts({ keepRecentEff: 299, contextWindow: 1_999 }))).toEqual({ ok: true, index: 3, direction: "forward", kind: "forward" });
    b.tokenMap.set(b.entries[0].id, 262); b.tokenMap.set(b.entries[3].id, 188); // P[1]=262 === floor(0.25*1050)
    expect(snapToSafeCut(analysis, 2, b.opts({ keepRecentEff: 100, contextWindow: 1_000 }))).toEqual({ ok: true, index: 1, direction: "backward", kind: "backward" });

    // Unclosed in [proposed, f) blocks forward unless allowDropUnclosed; unclosed strictly before proposed does not.
    const bUnclosed = new Builder();
    bUnclosed.user("u0", 100); bUnclosed.assistant([{ id: "stuck" }], 100); bUnclosed.user("mid", 100); bUnclosed.user("u1", 100);
    const aUnclosed = analyzeSafeCuts(bUnclosed.entries);
    expect(snapToSafeCut(aUnclosed, 1, bUnclosed.opts())).toEqual({ ok: false, reason: "split-tool-pair" });
    expect(snapToSafeCut(aUnclosed, 1, bUnclosed.opts({ allowDropUnclosed: true }))).toEqual({ ok: true, index: 2, direction: "forward", kind: "forward" });

    const bPriorUnclosed = new Builder();
    bPriorUnclosed.assistant([{ id: "old" }], 50); bPriorUnclosed.assistant([{ id: "c" }], 100); bPriorUnclosed.toolResult("c", 100); bPriorUnclosed.user("u1", 100);
    expect(snapToSafeCut(analyzeSafeCuts(bPriorUnclosed.entries), 2, bPriorUnclosed.opts({ keepRecentEff: 10, contextWindow: 10 }))).toEqual({
      ok: true, index: 3, direction: "forward", kind: "forward",
    });

    // Fallback backward when token thresholds fail and no forward candidate exists.
    const bFallback = new Builder();
    bFallback.user("tiny", 10); bFallback.assistant([{ id: "big" }], 50_000); bFallback.toolResult("big", 50_000);
    expect(snapToSafeCut(analyzeSafeCuts(bFallback.entries), 2, bFallback.opts({ keepRecentEff: 1_000, contextWindow: 10_000 }))).toEqual({
      ok: true, index: 1, direction: "backward", kind: "fallback-backward",
    });

    // Unrecoverable: toolCall at index 0 with no prior span, checkpoint-only, and empty/out-of-range proposed.
    const bIdx0 = new Builder();
    bIdx0.assistant([{ id: "only" }], 100); bIdx0.toolResult("only", 100);
    expect(snapToSafeCut(analyzeSafeCuts(bIdx0.entries), 1, bIdx0.opts())).toEqual({ ok: false, reason: "split-tool-pair" });
    const bCkpt = new Builder();
    bCkpt.customMeta("compaction.agent-checkpoint");
    expect(snapToSafeCut(analyzeSafeCuts(bCkpt.entries), 0, bCkpt.opts())).toEqual({ ok: false, reason: "missing-visible-message" });
    expect(snapToSafeCut(analyzeSafeCuts([]), 0, bCkpt.opts())).toEqual({ ok: false, reason: "missing-visible-message" });
  });
});

describe("validateWarmCutDetailed", () => {
  test("classifies healthy, transient in-flight-tail, and hard failure cases across boundaries", () => {
    const cases: { name: string; build: () => { branch: SessionEntry[]; anchorId: string; inFlight?: ReadonlySet<string> }; expected: ReturnType<typeof validateWarmCutDetailed> }[] = [
      {
        name: "healthy suffix with closed parallel calls and compaction history",
        build: () => {
          const b = new Builder();
          b.user("old"); const kept = b.user("u0"); b.compaction(kept.id);
          const anchor = b.user("u1"); b.assistant([{ id: "a" }, { id: "b" }]); b.toolResult("b"); b.toolResult("a");
          return { branch: b.entries, anchorId: anchor.id, inFlight: new Set(["a", "unrelated"]) };
        },
        expected: { ok: true },
      },
      {
        name: "transient in-flight-tail for unclosed call in [start, N) inside inFlightToolIds",
        build: () => {
          const b = new Builder();
          b.user("u0"); const anchor = b.user("u1"); b.assistant([{ id: "done" }, { id: "live" }]); b.toolResult("done");
          return { branch: b.entries, anchorId: anchor.id, inFlight: new Set(["live"]) };
        },
        expected: { ok: false, transient: true, reason: "in-flight-tail" },
      },
      {
        name: "transient in-flight-tail for incomplete toolCall at anchor in inFlightToolIds",
        build: () => {
          const b = new Builder();
          b.user("u0"); const anchor = b.assistant([{ id: "stream", incomplete: true }]);
          return { branch: b.entries, anchorId: anchor.id, inFlight: new Set(["stream"]) };
        },
        expected: { ok: false, transient: true, reason: "in-flight-tail" },
      },
      {
        name: "hard split-tool-pair for incomplete toolCall absent from inFlightToolIds",
        build: () => {
          const b = new Builder();
          b.user("u0"); const anchor = b.assistant([{ id: "stream", incomplete: true }]);
          return { branch: b.entries, anchorId: anchor.id, inFlight: new Set(["other"]) };
        },
        expected: { ok: false, transient: false, reason: "split-tool-pair" },
      },
      {
        name: "hard split-tool-pair for unclosed call absent from inFlightToolIds or mixed with live call",
        build: () => {
          const b = new Builder();
          b.user("u0"); const anchor = b.user("u1"); b.assistant([{ id: "live" }, { id: "dead" }]);
          return { branch: b.entries, anchorId: anchor.id, inFlight: new Set(["live"]) };
        },
        expected: { ok: false, transient: false, reason: "split-tool-pair" },
      },
      {
        name: "hard split-tool-pair on cross-boundary orphan toolResult even if ID is in inFlightToolIds",
        build: () => {
          const b = new Builder();
          b.assistant([{ id: "cross" }]); const anchor = b.user("u1"); b.toolResult("cross");
          return { branch: b.entries, anchorId: anchor.id, inFlight: new Set(["cross"]) };
        },
        expected: { ok: false, transient: false, reason: "split-tool-pair" },
      },
      {
        name: "hard split-tool-pair on duplicate open toolCall in [start, N) even if ID is in inFlightToolIds",
        build: () => {
          const b = new Builder();
          b.user("u0"); const anchor = b.user("u1"); b.assistant([{ id: "dup" }, { id: "dup" }]);
          return { branch: b.entries, anchorId: anchor.id, inFlight: new Set(["dup"]) };
        },
        expected: { ok: false, transient: false, reason: "split-tool-pair" },
      },
      {
        name: "hard missing-visible-message when anchor is omitted by context_edit even with live tail",
        build: () => {
          const b = new Builder();
          b.user("u0"); const anchor = b.user("u1"); b.contextEdit(anchor.id); b.assistant([{ id: "live" }]);
          return { branch: b.entries, anchorId: anchor.id, inFlight: new Set(["live"]) };
        },
        expected: { ok: false, transient: false, reason: "missing-visible-message" },
      },
      {
        name: "hard missing-visible-message when anchor ID is absent",
        build: () => { const b = new Builder(); b.user("u0"); return { branch: b.entries, anchorId: "missing" }; },
        expected: { ok: false, transient: false, reason: "missing-visible-message" },
      },
      {
        name: "hard split-tool-pair when anchor points directly to a toolResult",
        build: () => { const b = new Builder(); b.assistant([{ id: "c1" }]); const anchor = b.toolResult("c1"); return { branch: b.entries, anchorId: anchor.id }; },
        expected: { ok: false, transient: false, reason: "split-tool-pair" },
      },
    ];
    for (const row of cases) {
      const { branch, anchorId, inFlight } = row.build();
      expect(validateWarmCutDetailed(branch, anchorId, inFlight), row.name).toEqual(row.expected);
    }
  });
});
