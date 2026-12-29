import { describe, expect, test } from "bun:test";
import { NOTES_SECTION_TITLES, summaryTokens } from "../src/constants";
import { synthesizeDeterministicFallback } from "../src/deterministic-summary";
import { MANIFEST_V3_SCHEMA } from "../src/manifest-v3";

describe("synthesizeDeterministicFallback", () => {
  test("rejects replacedTokens < 64 with no-reduction", () => {
    expect(synthesizeDeterministicFallback({ kind: "notes", replacedTokens: 0 })).toEqual({ ok: false, reason: "no-reduction" });
    expect(synthesizeDeterministicFallback({ kind: "notes", replacedTokens: 63 })).toEqual({ ok: false, reason: "no-reduction" });
  });

  test("switches cleanly between compact (64..319) and full-structured (>=320) regimes in <50ms", () => {
    const manifestV3 = {
      schema: MANIFEST_V3_SCHEMA,
      constraints: ["Never modify settings.json"],
      modifiedFiles: ["src/app.ts"],
      failedCommands: [{ command: "bun test", exitCode: 1, errorLine: "boom" }],
      sha256Digests: [],
      pinnedIdentifiers: ["obs_0001_abcdef123456"],
      verifiedChecks: [],
      readOnlyFiles: [],
      windowsPaths: [],
      koreanSentences: [],
    };
    const t0 = performance.now();
    for (const boundary of [64, 319]) {
      const compact = synthesizeDeterministicFallback({
        kind: "notes",
        replacedTokens: boundary,
        inheritedTaskIntent: "fix parser",
        manifestV3,
      });
      expect(compact.ok).toBe(true);
      if (!compact.ok) return;
      expect(compact.regime).toBe("compact");
      expect(compact.summary.startsWith("[L3 fallback]")).toBe(true);
      expect(summaryTokens(compact.summary)).toBeLessThan(boundary);
    }

    const fullNotes = synthesizeDeterministicFallback({
      kind: "notes",
      replacedTokens: 2_000,
      inheritedTaskIntent: "finish upgrade",
      manifestV3,
      lastAssistantSnippet: "tests pending",
    });
    expect(fullNotes.ok).toBe(true);
    if (!fullNotes.ok) return;
    expect(fullNotes.regime).toBe("full-structured");
    for (const title of NOTES_SECTION_TITLES) expect(fullNotes.summary).toContain(title);
    expect(summaryTokens(fullNotes.summary)).toBeLessThan(2_000);

    const fullRewrite = synthesizeDeterministicFallback({
      kind: "rewrite",
      replacedTokens: 2_000,
      inheritedTaskIntent: "finish upgrade",
      manifestV3,
    });
    expect(fullRewrite.ok).toBe(true);
    if (!fullRewrite.ok) return;
    expect(fullRewrite.summary.startsWith("<summary>")).toBe(true);
    expect(fullRewrite.summary.endsWith("</summary>")).toBe(true);
    expect(performance.now() - t0).toBeLessThan(50);
  });
});
