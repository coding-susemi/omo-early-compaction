import { describe, expect, test } from "bun:test";
import { computeSafeSplitIndices, partitionSpanMessages } from "../src/chunk-plan";
import type { PreparedSource } from "../src/prepare";

type Msg = PreparedSource["spanMessages"][number];
const user = (t: string): Msg => ({ role: "user", content: [{ type: "text", text: t }], timestamp: 0 }) as Msg;
const call = (ids: string[], pad = 100): Msg => ({
  role: "assistant",
  content: [
    { type: "text", text: "x".repeat(pad) },
    ...ids.map((id) => ({ type: "toolCall", id, name: "read", arguments: {} })),
  ],
  api: "openai-responses",
  provider: "openai",
  model: "gpt-4o",
  usage: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, totalTokens: 0, cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 } },
  stopReason: "toolUse",
  timestamp: 0,
}) as Msg;
const result = (id: string, pad = 200): Msg => ({
  role: "toolResult",
  toolCallId: id,
  toolName: "read",
  content: [{ type: "text", text: "r".repeat(pad) }],
  isError: false,
  timestamp: 0,
}) as Msg;

function verifyChunksSafe(chunks: readonly Msg[][]) {
  for (const chunk of chunks) {
    const open = new Set<string>();
    for (const msg of chunk) {
      if (msg.role === "toolResult") {
        expect(open.delete(msg.toolCallId)).toBe(true);
      } else if (msg.role === "assistant") {
        for (const b of msg.content) {
          if (b.type === "toolCall") open.add(b.id);
        }
      }
    }
    expect(open.size).toBe(0);
  }
}

describe("partitionSpanMessages", () => {
  test("returns null when no safe split exists instead of splitting tool pairs", () => {
    const singleGroup: Msg[] = [call(["c1", "c2"]), result("c1"), result("c2")];
    expect(computeSafeSplitIndices(singleGroup)).toEqual([]);
    expect(partitionSpanMessages(singleGroup, 2)).toBeNull();
  });

  test("fuzzes 220 multi-tool spans with zero cross-chunk orphans across K=2,3,4", () => {
    let seed = 42;
    const rand = () => { seed = (seed * 1664525 + 1013904223) >>> 0; return seed / 0x100000000; };
    for (let trial = 0; trial < 220; trial++) {
      const msgs: Msg[] = [];
      const groups = 2 + Math.floor(rand() * 4);
      for (let g = 0; g < groups; g++) {
        msgs.push(user(`u-${trial}-${g}-${"a".repeat(20 + Math.floor(rand() * 120))}`));
        const width = 1 + Math.floor(rand() * 4);
        const ids = Array.from({ length: width }, (_, k) => `t-${trial}-${g}-${k}`);
        msgs.push(call(ids, 40 + Math.floor(rand() * 200)));
        for (const id of ids) msgs.push(result(id, 40 + Math.floor(rand() * 300)));
      }
      const k = ([2, 3, 4] as const)[trial % 3]!;
      const chunks = partitionSpanMessages(msgs, k);
      expect(chunks).not.toBeNull();
      expect(chunks!.length).toBeLessThanOrEqual(k);
      expect(chunks!.flat().length).toBe(msgs.length);
      verifyChunksSafe(chunks!);
    }
  });
});
