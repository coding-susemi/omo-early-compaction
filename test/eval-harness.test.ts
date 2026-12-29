import { describe, expect, test } from "bun:test";
import {
  analyzeToolPairSafety,
  evaluateArtifactTrail,
  evaluateDuplicateReReads,
  runAllProbes,
  runProbe,
} from "../qa/eval-harness/probes";
import {
  DEFAULT_EVAL_GATE,
  evaluateFixture,
  evaluateSuite,
  ratioToRubricScore,
} from "../qa/eval-harness/rubric";
import {
  SYNTHETIC_STRESS_FIXTURES,
  createDeepSeekReasoningBurnFixture,
  createMixedKoreanEnglishFixture,
  createMultiCompactionDriftFixture,
  createParallelToolCutFixture,
  makeParallelToolEntries,
} from "../qa/eval-harness/synthetic-fixtures";
import {
  EVAL_CHECKPOINTS,
  PROBE_KINDS,
  RUBRIC_DIMENSIONS,
  STRESS_CATEGORIES,
  type EvalFixture,
} from "../qa/eval-harness/types";

describe("eval-harness happy path across all 5 synthetic stress fixtures", () => {
  test("produces deterministic finite scores, valid bounds, and zero gate violations", () => {
    const first = evaluateSuite(SYNTHETIC_STRESS_FIXTURES);
    const second = evaluateSuite(SYNTHETIC_STRESS_FIXTURES);

    expect(first).toEqual(second);
    expect(first.fixtures).toHaveLength(5);
    expect(first.fixtures.map((f) => f.stressCategory)).toEqual([...STRESS_CATEGORIES]);
    expect(first.gate.passed).toBe(true);
    expect(first.gate.exitCode).toBe(0);
    expect(first.gate.violations).toEqual([]);

    for (const fixtureEval of first.fixtures) {
      expect(fixtureEval.gate.passed).toBe(true);
      expect(fixtureEval.gate.exitCode).toBe(0);
      expect(fixtureEval.aggregate.verbatimRecall).toBe(1);
      expect(fixtureEval.aggregate.artifactF1).toBe(1);
      expect(fixtureEval.aggregate.negativeReductions).toBe(0);
      expect(fixtureEval.aggregate.splitToolPairDiscards).toBe(0);
      expect(fixtureEval.aggregate.truncatedCount).toBe(0);
      expect(fixtureEval.aggregate.minReductionRatio).toBeGreaterThanOrEqual(
        DEFAULT_EVAL_GATE.minReductionRatio,
      );
      expect(Number.isFinite(fixtureEval.aggregate.multiCompactionStabilityDecay)).toBe(true);
      expect(fixtureEval.aggregate.multiCompactionStabilityDecay).toBeLessThanOrEqual(
        DEFAULT_EVAL_GATE.maxDriftDecay,
      );

      for (const cp of EVAL_CHECKPOINTS) {
        const cpEval = fixtureEval.checkpoints[cp];
        expect(cpEval.checkpoint).toBe(cp);
        expect(Number.isFinite(cpEval.meanScore)).toBe(true);
        for (const dim of RUBRIC_DIMENSIONS) {
          const score = cpEval.scores[dim];
          expect(Number.isFinite(score)).toBe(true);
          expect(score).toBeGreaterThanOrEqual(1);
          expect(score).toBeLessThanOrEqual(5);
        }
      }

      const expectedDecay =
        Math.round((fixtureEval.checkpoints[1].meanScore - fixtureEval.checkpoints[5].meanScore) * 10_000) /
        10_000;
      expect(fixtureEval.aggregate.multiCompactionStabilityDecay).toBe(expectedDecay);
    }
  });

  test("S3 multi-compaction chain records bounded non-zero stability decay", () => {
    const result = evaluateFixture(createMultiCompactionDriftFixture());
    expect(result.checkpoints[1].meanScore).toBe(5);
    expect(result.checkpoints[5].scores.contextAwareness).toBe(4);
    expect(result.aggregate.multiCompactionStabilityDecay).toBe(0.1667);
    expect(result.gate.passed).toBe(true);
  });

  test("runProbe dispatches all 4 probe kinds consistently with runAllProbes", () => {
    const fixture = createMixedKoreanEnglishFixture();
    const input = { snapshot: fixture.snapshots[1], groundTruth: fixture.groundTruth };
    const all = runAllProbes(input);
    const byKind = Object.fromEntries(PROBE_KINDS.map((kind) => [kind, runProbe(kind, input)]));
    expect(byKind.recall).toEqual(all.recall);
    expect(byKind.artifact).toEqual(all.artifact);
    expect(byKind.continuation).toEqual(all.continuation);
    expect(byKind["decision-anti-drift"]).toEqual(all.decisionAntiDrift);
  });
});

describe("eval-harness failure path and gate enforcement", () => {
  test("missing mandatory prohibition + mutated negative-reduction summary fails gate non-zero", () => {
    const base = createMixedKoreanEnglishFixture();
    const cp3 = base.snapshots[3];
    const bloatedPayload = "REPEAT_OVERFLOW_BLOCK ".repeat(9_000);
    const mutatedSummary = `${cp3.summary.replace("절대 git push 금지", "git push avoided")}\n${bloatedPayload}`;
    const mutated: EvalFixture = {
      ...base,
      snapshots: { ...base.snapshots, 3: { ...cp3, summary: mutatedSummary } },
    };

    const result = evaluateFixture(mutated);
    const suiteResult = evaluateSuite([mutated]);
    const violationMetrics = result.gate.violations.map((v) => v.metric);

    expect(result.aggregate.verbatimRecall).toBeLessThan(0.95);
    expect(result.checkpoints[3].probes.recall.metrics.missingProhibitions).toEqual(["절대 git push 금지"]);
    expect(result.checkpoints[3].scores.instructionFollowing).toBe(ratioToRubricScore(2 / 3));
    expect(result.aggregate.negativeReductions).toBe(1);
    expect(result.checkpoints[3].probes.continuation.tokenReduction.negativeReduction).toBe(true);
    expect(result.gate.passed).toBe(false);
    expect(result.gate.exitCode).toBe(1);
    expect(violationMetrics).toContain("verbatimRecall");
    expect(violationMetrics).toContain("negativeReductions");
    expect(suiteResult.gate.passed).toBe(false);
    expect(suiteResult.gate.exitCode).toBe(1);
  });

  test("S2 mid-turn cut across 8 parallel toolCall/toolResult pairs flags splitToolPairDiscards", () => {
    const base = createParallelToolCutFixture();
    const allEntries = makeParallelToolEntries(8);

    const orphanCut = analyzeToolPairSafety({ ...base.snapshots[3], keptEntries: allEntries.slice(6) });
    expect(orphanCut.safe).toBe(false);
    expect(orphanCut.splitToolPairDiscards).toBe(1);
    expect(orphanCut.orphanToolResultIds).toEqual(["tc-4", "tc-5", "tc-6", "tc-7", "tc-8"]);

    const brokenFixture: EvalFixture = {
      ...base,
      snapshots: { ...base.snapshots, 3: { ...base.snapshots[3], keptEntries: allEntries.slice(0, 7) } },
    };
    const result = evaluateFixture(brokenFixture);
    expect(result.aggregate.splitToolPairDiscards).toBe(1);
    expect(result.checkpoints[3].probes.continuation.toolPairing.unclosedToolCallIds).toEqual([
      "tc-5",
      "tc-6",
      "tc-7",
      "tc-8",
    ]);
    expect(result.gate.passed).toBe(false);
    expect(result.gate.exitCode).toBe(1);
    expect(result.gate.violations.map((v) => v.metric)).toContain("splitToolPairDiscards");
  });

  test("S3 decision loss at compaction #5 exceeds drift threshold and fails gate", () => {
    const base = createMultiCompactionDriftFixture();
    const cp5 = base.snapshots[5];
    const stripped = cp5.summary
      .replace("recursive-summary-rewrite", "old-mode")
      .replace("regex-only-dedup", "old-dedup");
    const drifted: EvalFixture = {
      ...base,
      snapshots: { ...base.snapshots, 5: { ...cp5, summary: stripped } },
    };

    const result = evaluateFixture(drifted);
    expect(result.checkpoints[5].probes.decisionAntiDrift.metrics.missingDecisionIds).toEqual(["S3-D1", "S3-D2"]);
    expect(result.checkpoints[5].scores.completeness).toBe(1);
    expect(result.aggregate.multiCompactionStabilityDecay).toBeGreaterThan(DEFAULT_EVAL_GATE.maxDriftDecay);
    expect(result.gate.passed).toBe(false);
    expect(result.gate.exitCode).toBe(1);
    expect(result.gate.violations.map((v) => v.metric)).toContain("multiCompactionStabilityDecay");
  });

  test("S5 DeepSeek stopReason length truncation flags truncatedCount and lowers completeness", () => {
    const base = createDeepSeekReasoningBurnFixture();
    const cp5 = base.snapshots[5];
    const truncatedFixture: EvalFixture = {
      ...base,
      snapshots: {
        ...base.snapshots,
        5: { ...cp5, stopReason: "length", summary: cp5.summary.replace("</summary>", "") },
      },
    };

    const result = evaluateFixture(truncatedFixture);
    expect(result.aggregate.truncatedCount).toBe(1);
    expect(result.checkpoints[5].scores.completeness).toBe(3);
    expect(result.gate.passed).toBe(false);
    expect(result.gate.exitCode).toBe(1);
    expect(result.gate.violations.map((v) => v.metric)).toContain("truncatedCount");
  });
});

describe("deterministic artifact and re-read extractors", () => {
  test("artifact extractor penalizes read-only/modified misclassification and missing failed command", () => {
    const summary = [
      "## Modified Files",
      "- `src/gate.ts`",
      "- `settings.json`",
      "## Read-Only Files",
      "- `C:\\Users\\USER\\orca\\bin\\native-bridge.dll`",
      "## Failed Commands",
      "- (none)",
    ].join("\n");
    const metrics = evaluateArtifactTrail(summary, {
      modifiedFiles: ["src/gate.ts", "src/override.ts"],
      readOnlyFiles: ["settings.json", "C:\\Users\\USER\\orca\\bin\\native-bridge.dll"],
      failedCommands: ["bun test test/gate.test.ts"],
    });

    expect(metrics.modifiedFiles.precision).toBe(0.5);
    expect(metrics.modifiedFiles.recall).toBe(0.5);
    expect(metrics.readOnlyFiles.recall).toBe(0.5);
    expect(metrics.failedCommands.f1).toBe(0);
    expect(metrics.overall.f1).toBeLessThan(0.85);
  });

  test("duplicate re-read extractor flags unmodified prior reads and allows post-edit verification reads", () => {
    const log = [
      "READ src/policy.ts",
      "EDIT src/prepare.ts",
      "READ src/prepare.ts",
      "READ test/new-file.test.ts",
      "READ test/new-file.test.ts",
    ].join("\n");
    const metrics = evaluateDuplicateReReads(log, ["src/policy.ts", "src/prepare.ts"]);
    expect(metrics.totalReads).toBe(4);
    expect(metrics.duplicateReads).toBe(2);
    expect(metrics.duplicateReReadRate).toBe(0.5);
    expect(metrics.duplicatePaths).toEqual(["src/policy.ts", "test/new-file.test.ts"]);
  });
});
