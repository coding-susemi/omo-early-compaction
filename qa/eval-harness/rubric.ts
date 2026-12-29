/**
 * 4-Probe x 6-Dimension rubric scorer, checkpoint aggregator (#1, #3, #5),
 * multi-compaction stability decay calculator, and release gate evaluator.
 */
import { round4, runAllProbes } from "./probes";
import {
  EVAL_CHECKPOINTS,
  EVAL_HARNESS_SCHEMA,
  RUBRIC_DIMENSIONS,
  type CheckpointEvaluation,
  type CheckpointProbes,
  type CompactionCheckpoint,
  type CompactionSnapshot,
  type EvalFixture,
  type EvalGateThresholds,
  type FixtureAggregateMetrics,
  type FixtureEvaluation,
  type FixtureGroundTruth,
  type GateMetricName,
  type GateResult,
  type GateViolation,
  type RubricScores,
  type SuiteEvaluation,
} from "./types";

export const DEFAULT_EVAL_GATE: EvalGateThresholds = {
  minVerbatimRecall: 0.95,
  minArtifactF1: 0.85,
  maxDriftDecay: 0.3,
  maxNegativeReductions: 0,
  maxSplitToolPairDiscards: 0,
  maxTruncatedCount: 0,
  minReductionRatio: 0.55,
  maxDuplicateReReadRate: 0.25,
  minMeanRubricScore: 4.0,
} as const;

export type EvaluateCheckpointInput = {
  readonly checkpoint: CompactionCheckpoint;
  readonly snapshot: CompactionSnapshot;
  readonly groundTruth: FixtureGroundTruth;
};

function exactRatio(matched: number, total: number): number {
  return total === 0 ? 1 : matched / total;
}

export function ratioToRubricScore(ratio: number): number {
  const clamped = Number.isFinite(ratio) ? Math.min(1, Math.max(0, ratio)) : 0;
  return round4(1 + 4 * clamped);
}

export function scoreCheckpointRubric(probes: CheckpointProbes): RubricScores {
  const rec = probes.recall.metrics;
  const cont = probes.continuation;
  const dec = probes.decisionAntiDrift.metrics;
  const toolFactor = cont.toolPairing.safe ? 1 : 0.5;
  const truncationFactor = dec.truncated ? 0.5 : 1;
  const reReadRatio =
    cont.reReads.totalReads === 0 ? 0 : cont.reReads.duplicateReads / cont.reReads.totalReads;

  return {
    accuracy: ratioToRubricScore(exactRatio(rec.matched, rec.total)),
    instructionFollowing: ratioToRubricScore(exactRatio(rec.prohibitionMatched, rec.prohibitionTotal)),
    artifactTrail: ratioToRubricScore(probes.artifact.metrics.overall.f1),
    continuity: ratioToRubricScore(exactRatio(cont.nextStepMatched, cont.nextStepTotal) * toolFactor),
    contextAwareness: ratioToRubricScore(1 - reReadRatio),
    completeness: ratioToRubricScore(exactRatio(dec.matched, dec.total) * truncationFactor),
  };
}

export function meanRubricScore(scores: RubricScores): number {
  const total = RUBRIC_DIMENSIONS.reduce((sum, dim) => sum + scores[dim], 0);
  return round4(total / RUBRIC_DIMENSIONS.length);
}

export function evaluateCheckpoint(input: EvaluateCheckpointInput): CheckpointEvaluation {
  const probes = runAllProbes({ snapshot: input.snapshot, groundTruth: input.groundTruth });
  const scores = scoreCheckpointRubric(probes);
  return { checkpoint: input.checkpoint, probes, scores, meanScore: meanRubricScore(scores) };
}

export function aggregateCheckpoints(
  checkpoints: Readonly<Record<CompactionCheckpoint, CheckpointEvaluation>>,
): FixtureAggregateMetrics {
  const list = EVAL_CHECKPOINTS.map((cp) => checkpoints[cp]);
  const reductions = list.map((c) => c.probes.continuation.tokenReduction.reductionRatio);
  const sum = (xs: readonly number[]): number => xs.reduce((a, b) => a + b, 0);

  return {
    verbatimRecall: round4(Math.min(...list.map((c) => c.probes.recall.metrics.recall))),
    prohibitionRecall: round4(Math.min(...list.map((c) => c.probes.recall.metrics.prohibitionRecall))),
    artifactF1: round4(Math.min(...list.map((c) => c.probes.artifact.metrics.overall.f1))),
    duplicateReReadRate: round4(
      Math.max(...list.map((c) => c.probes.continuation.reReads.duplicateReReadRate)),
    ),
    minReductionRatio: round4(Math.min(...reductions)),
    meanReductionRatio: round4(sum(reductions) / reductions.length),
    negativeReductions: list.filter((c) => c.probes.continuation.tokenReduction.negativeReduction).length,
    splitToolPairDiscards: sum(list.map((c) => c.probes.continuation.toolPairing.splitToolPairDiscards)),
    truncatedCount: list.filter((c) => c.probes.decisionAntiDrift.metrics.truncated).length,
    meanRubricScore: round4(sum(list.map((c) => c.meanScore)) / list.length),
    multiCompactionStabilityDecay: round4(checkpoints[1].meanScore - checkpoints[5].meanScore),
  };
}

type GateRule = readonly [GateMetricName, number, "min" | "max", number];

export function evaluateGate(
  aggregate: FixtureAggregateMetrics,
  thresholds: EvalGateThresholds = DEFAULT_EVAL_GATE,
): GateResult {
  const rules: readonly GateRule[] = [
    ["verbatimRecall", aggregate.verbatimRecall, "min", thresholds.minVerbatimRecall],
    ["artifactF1", aggregate.artifactF1, "min", thresholds.minArtifactF1],
    ["multiCompactionStabilityDecay", aggregate.multiCompactionStabilityDecay, "max", thresholds.maxDriftDecay],
    ["negativeReductions", aggregate.negativeReductions, "max", thresholds.maxNegativeReductions],
    ["splitToolPairDiscards", aggregate.splitToolPairDiscards, "max", thresholds.maxSplitToolPairDiscards],
    ["truncatedCount", aggregate.truncatedCount, "max", thresholds.maxTruncatedCount],
    ["minReductionRatio", aggregate.minReductionRatio, "min", thresholds.minReductionRatio],
    ["duplicateReReadRate", aggregate.duplicateReReadRate, "max", thresholds.maxDuplicateReReadRate],
    ["meanRubricScore", aggregate.meanRubricScore, "min", thresholds.minMeanRubricScore],
  ];
  const violations: GateViolation[] = [];
  for (const [metric, actual, op, threshold] of rules) {
    const failed = op === "min" ? actual < threshold : actual > threshold;
    if (failed) {
      violations.push({
        metric,
        actual,
        threshold,
        message: `${metric} ${actual} ${op === "min" ? "< min" : "> max"} threshold ${threshold}`,
      });
    }
  }
  const passed = violations.length === 0;
  return { passed, exitCode: passed ? 0 : 1, violations };
}

export function evaluateFixture(
  fixture: EvalFixture,
  thresholds: EvalGateThresholds = DEFAULT_EVAL_GATE,
): FixtureEvaluation {
  const evalAt = (checkpoint: CompactionCheckpoint): CheckpointEvaluation =>
    evaluateCheckpoint({
      checkpoint,
      snapshot: fixture.snapshots[checkpoint],
      groundTruth: fixture.groundTruth,
    });
  const checkpoints: Readonly<Record<CompactionCheckpoint, CheckpointEvaluation>> = {
    1: evalAt(1),
    3: evalAt(3),
    5: evalAt(5),
  };
  const aggregate = aggregateCheckpoints(checkpoints);
  return {
    schema: EVAL_HARNESS_SCHEMA,
    fixtureId: fixture.id,
    title: fixture.title,
    stressCategory: fixture.stressCategory,
    checkpoints,
    aggregate,
    gate: evaluateGate(aggregate, thresholds),
  };
}

export function evaluateSuite(
  fixtures: readonly EvalFixture[],
  thresholds: EvalGateThresholds = DEFAULT_EVAL_GATE,
): SuiteEvaluation {
  const results = fixtures.map((fixture) => evaluateFixture(fixture, thresholds));
  const violations: GateViolation[] = results.flatMap((result) =>
    result.gate.violations.map((v) => ({ ...v, message: `[${result.fixtureId}] ${v.message}` })),
  );
  const passed = violations.length === 0;
  return {
    schema: EVAL_HARNESS_SCHEMA,
    fixtures: results,
    gate: { passed, exitCode: passed ? 0 : 1, violations },
  };
}
