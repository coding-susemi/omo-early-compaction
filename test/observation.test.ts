import { describe, expect, test } from "bun:test";
import { planLiveContextEdits, planPreSummarizationMasking, type MaskableMessage } from "../src/observation";

const okOffload = (prefix = "obs") => {
  let n = 0;
  return (_raw: string) => ({
    ok: true as const,
    handle: `${prefix}_${String(++n).padStart(4, "0")}_abcdef123456`,
    sha256: "a".repeat(64),
    bytes: _raw.length,
    lines: _raw.split("\n").length,
    truncated: false,
    deduplicated: false,
  });
};

describe("planPreSummarizationMasking", () => {
  test("masks 150K log bomb outside protected recent tail without mutating input messages", () => {
    const bigLog = Array.from({ length: 2_500 }, (_, i) => `log line ${i}: ${"x".repeat(50)}`).join("\n");
    const spanMessages: MaskableMessage[] = [
      { role: "user", content: [{ type: "text", text: "run tests" }] },
      { role: "toolResult", toolCallId: "t1", toolName: "bash", content: [{ type: "text", text: bigLog }], isError: false },
      { role: "assistant", content: [{ type: "text", text: "ok" }] },
      { role: "user", content: [{ type: "text", text: "recent ".repeat(6_000) }] },
      { role: "assistant", content: [{ type: "text", text: "tail ".repeat(6_000) }] },
    ];
    const snapshot = structuredClone(spanMessages);
    const res = planPreSummarizationMasking({
      spanMessages,
      spanEntryIds: spanMessages.map((_, i) => ({ entryId: `e${i}`, messageOrdinal: 0 })),
      offload: okOffload(),
    });
    expect(spanMessages).toEqual(snapshot);
    expect(res.offloadedHandles).toHaveLength(1);
    expect(res.maskedChars).toBeLessThan(res.rawChars * 0.35);
    expect(res.savedTokens).toBeGreaterThan(30_000);
    const stubBlock = (res.maskedMessages[1].content as Array<{ text: string }>)[0].text;
    expect(stubBlock.length).toBeLessThanOrEqual(450);
    expect(stubBlock).toContain(res.offloadedHandles[0]!);
  });

  test("preserves error tail lines and leaves message untouched when offload fails", () => {
    const errLog = `${"ok\n".repeat(400)}FATAL: boom on line 401\nexit code 1`;
    const msgs: MaskableMessage[] = [
      { role: "toolResult", toolCallId: "e1", toolName: "bash", content: [{ type: "text", text: errLog }], isError: true },
      { role: "user", content: [{ type: "text", text: "r".repeat(40_000) }] },
      { role: "assistant", content: [{ type: "text", text: "a".repeat(40_000) }] },
    ];
    const okRes = planPreSummarizationMasking({
      spanMessages: msgs,
      spanEntryIds: msgs.map((_, i) => ({ entryId: `e${i}`, messageOrdinal: 0 })),
      offload: okOffload(),
    });
    const stub = (okRes.maskedMessages[0].content as Array<{ text: string }>)[0].text;
    expect(stub).toContain("FATAL: boom on line 401");

    const failRes = planPreSummarizationMasking({
      spanMessages: msgs,
      spanEntryIds: msgs.map((_, i) => ({ entryId: `e${i}`, messageOrdinal: 0 })),
      offload: () => ({ ok: false, reason: "redaction-residual-secret" }),
    });
    expect(failRes.offloadedHandles).toHaveLength(0);
    expect(failRes.maskedMessages[0]).toBe(msgs[0]);
  });
});

describe("planLiveContextEdits", () => {
  test("skips bashExecution, respects warm stageAMaskRatio gate, and enforces batchMinSavingsTokens", () => {
    const big = "z".repeat(24_000);
    const entries = [
      { sourceEntry: { id: "bash-1", type: "message", message: { role: "bashExecution", command: "cat", output: big } }, messages: [] },
      { sourceEntry: { id: "tr-1", type: "message", message: { role: "toolResult", toolName: "read", content: [{ type: "text", text: big }] } }, messages: [] },
      { sourceEntry: { id: "u-tail", type: "message", message: { role: "user", content: [{ type: "text", text: "u".repeat(20_000) }] } }, messages: [] },
      { sourceEntry: { id: "a-tail", type: "message", message: { role: "assistant", content: [{ type: "text", text: "a".repeat(20_000) }] } }, messages: [] },
    ];

    expect(planLiveContextEdits({
      projectionEntries: entries,
      cacheState: "warm",
      usageTokens: 40_000,
      contextWindow: 100_000,
      offload: okOffload(),
    })).toEqual([]);

    const drafts = planLiveContextEdits({
      projectionEntries: entries,
      cacheState: "cold",
      usageTokens: 40_000,
      contextWindow: 100_000,
      offload: okOffload(),
    });
    expect(drafts).toHaveLength(1);
    expect(drafts[0]!.targetId).toBe("tr-1");
    expect(drafts.some((d) => d.targetId === "bash-1")).toBe(false);

    expect(planLiveContextEdits({
      projectionEntries: entries,
      cacheState: "cold",
      usageTokens: 90_000,
      contextWindow: 100_000,
      batchMinSavingsTokens: 50_000,
      offload: okOffload(),
    })).toEqual([]);
  });

  test("redacts secrets from compact context_edit stubs (error tail and head/tail)", () => {
    const entries = [
      {
        sourceEntry: {
          id: "tr-secret",
          type: "message",
          message: {
            role: "toolResult",
            toolName: "bash",
            isError: true,
            content: [{ type: "text", text: `ERROR: failed\n${"ok\n".repeat(1200)}key=sk-test-secret-canary-obs-999` }],
          },
        },
        messages: [],
      },
      { sourceEntry: { id: "u-end", type: "message", message: { role: "user", content: [{ type: "text", text: "end" }] } }, messages: [] },
    ];
    const drafts = planLiveContextEdits({
      projectionEntries: entries,
      cacheState: "cold",
      usageTokens: 90_000,
      contextWindow: 100_000,
      minChars: 2_400,
      keepRecentTurns: 1,
      keepRecentMinTokens: 1,
      batchMinSavingsTokens: 500,
      offload: okOffload(),
    });
    expect(drafts).toHaveLength(1);
    const stub = drafts[0]!.replacement.content[0].text;
    expect(stub).not.toContain("sk-test-secret-canary-obs-999");
    expect(stub).toContain("[REDACTED:");
  });
});
