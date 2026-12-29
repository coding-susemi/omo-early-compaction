import { describe, expect, test } from "bun:test";
import { runConvergence, verifyAssembledFallbackReduction } from "../src/convergence";
import type { PreparedSource } from "../src/prepare";

type Msg = PreparedSource["spanMessages"][number];
const user = (t: string): Msg => ({ role: "user", content: [{ type: "text", text: t }], timestamp: 0 }) as Msg;

describe("runConvergence", () => {
  test("passes through auth/abort/rate-limit errors without Level-3 fallback masking", async () => {
    for (const reason of ["auth", "aborted", "rate-limited"] as const) {
      const out = await runConvergence({
        kind: "notes",
        spanMessages: [user("a".repeat(400)), user("b".repeat(400))],
        replacedTokens: 2_000,
        maxTokens: 500,
        fitsLevel1: true,
        remainingMs: () => 60_000,
        allowLevel3Fallback: true,
        runDirect: async () => ({ status: "error", reason, usageTokens: 10 }),
        runChunk: async () => ({ status: "ok", text: "unused" }),
        runReduce: async () => ({ status: "ok", text: "unused" }),
      });
      expect(out.status).toBe("failed");
      if (out.status === "failed") expect(out.reason).toBe(reason);
    }
  });

  test("escalates to L2 map-reduce, caps LLM calls <= 6, and checks R2 fully assembled L3 fallback", async () => {
    let chunkCalls = 0;
    const l2 = await runConvergence({
      kind: "notes",
      spanMessages: [user("a".repeat(400)), user("b".repeat(400)), user("c".repeat(400))],
      replacedTokens: 3_000,
      maxTokens: 500,
      fitsLevel1: false,
      remainingMs: () => 60_000,
      allowLevel3Fallback: true,
      runDirect: async () => ({ status: "error", reason: "truncated" }),
      runChunk: async (_c, idx) => { chunkCalls += 1; return { status: "ok", text: `part-${idx}`, usageTokens: 50 }; },
      runReduce: async (parts) => ({ status: "ok", text: parts.join("+"), usageTokens: 40 }),
    });
    expect(l2.status).toBe("ok");
    if (l2.status === "ok") {
      expect(l2.escalationLevel).toBe(2);
      expect(l2.attempts).toBeLessThanOrEqual(6);
      expect(chunkCalls).toBeGreaterThanOrEqual(2);
    }

    // R2 check: reject L3 fallback when assembled summary (inherited + headers + manifest) >= replacedTokens.
    const l3Rejected = await runConvergence({
      kind: "notes",
      spanMessages: [user("a".repeat(400))],
      replacedTokens: 500,
      maxTokens: 500,
      fitsLevel1: true,
      remainingMs: () => 60_000,
      allowLevel3Fallback: true,
      runDirect: async () => ({ status: "error", reason: "reasoning-exhausted" }),
      runChunk: async () => ({ status: "ok", text: "unused" }),
      runReduce: async () => ({ status: "ok", text: "unused" }),
      assembleFullSummary: (body) => `${"inherited ".repeat(260)}\n${body}`,
    });
    expect(l3Rejected).toMatchObject({ status: "failed", reason: "no-reduction", escalationLevel: 3 });
    expect(verifyAssembledFallbackReduction({ fullAssembledSummary: "short", replacedTokens: 500 }).ok).toBe(true);
  });
});
