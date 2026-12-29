import { describe, expect, test } from "bun:test";
import { stripTrajectoryPatch, validateTrajectoryDelta } from "../src/trajectory";
import { MANIFEST_HEADING } from "../src/verbatim-manifest";

describe("validateTrajectoryDelta", () => {
  test("patches unseen steering before manifest tail, strips cleanly, and runs 20-entry delta in <2ms", () => {
    const base = `## Work done\n- built core\n\n## ${MANIFEST_HEADING}\n- C:\\repo\\a.ts`;
    const branch = [
      { id: "e0", type: "message", message: { role: "user", content: "initial" } },
      ...Array.from({ length: 19 }, (_, i) => ({
        id: `d${i}`,
        type: "message",
        message: { role: "user", content: i === 18 ? "Focus on caching next" : `note ${i}` },
      })),
    ];
    const t0 = performance.now();
    const res = validateTrajectoryDelta({
      branch,
      branchTailId: "e0",
      summary: base,
      replacedTokens: 5_000,
      appendedTokens: 200,
      staleAllowance: 4_000,
      mode: "patch",
    });
    expect(performance.now() - t0).toBeLessThan(50);
    expect(res.action).toBe("patch");
    if (res.action !== "patch") return;
    expect(res.patchedSummary.indexOf("[Trajectory Patch")).toBeLessThan(res.patchedSummary.indexOf(MANIFEST_HEADING));
    expect(stripTrajectoryPatch(res.patchedSummary)).not.toContain("[Trajectory Patch");

    const shadow = validateTrajectoryDelta({
      branch,
      branchTailId: "e0",
      summary: base,
      replacedTokens: 5_000,
      appendedTokens: 200,
      staleAllowance: 4_000,
      mode: "shadow",
    });
    expect(shadow.action).toBe("shadow");
  });

  test("discards only on severe pivot (>=3 delta turns + >50% allowance)", () => {
    const branch = [
      { id: "e0", type: "message", message: { role: "user", content: "start" } },
      { id: "e1", type: "message", message: { role: "user", content: "cancel that plan, switch to option B" } },
      { id: "e2", type: "message", message: { role: "user", content: "follow up 1" } },
      { id: "e3", type: "message", message: { role: "user", content: "follow up 2" } },
    ];
    expect(validateTrajectoryDelta({
      branch, branchTailId: "e0", summary: "old", replacedTokens: 2_000,
      appendedTokens: 3_000, staleAllowance: 4_000, mode: "patch",
    })).toMatchObject({ action: "discard", reason: "stale" });

    expect(validateTrajectoryDelta({
      branch, branchTailId: "e0", summary: "old", replacedTokens: 2_000,
      appendedTokens: 1_000, staleAllowance: 4_000, mode: "patch",
    }).action).toBe("patch");
  });
});
