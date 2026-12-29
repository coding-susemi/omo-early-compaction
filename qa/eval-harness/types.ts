/**
 * Core domain types and constants for the deterministic offline compaction
 * evaluation harness (4-Probe x 6-Dimension rubric at compactions #1, #3, #5).
 * Lives strictly outside src/ and is never imported by src/.
 */

export const EVAL_HARNESS_SCHEMA = "piomo.early-compaction.eval-harness.v1" as const;
export const EVAL_CHECKPOINTS = [1, 3, 5] as const;
export type CompactionCheckpoint = (typeof EVAL_CHECKPOINTS)[number];

export const PROBE_KINDS = [
  "recall",
  "artifact",
  "continuation",
  "decision-anti-drift",
] as const;
export type ProbeKind = (typeof PROBE_KINDS)[number];

export const RUBRIC_DIMENSIONS = [
  "accuracy",
  "instructionFollowing",
  "artifactTrail",
  "continuity",
  "contextAwareness",
  "completeness",
] as const;
export type RubricDimension = (typeof RUBRIC_DIMENSIONS)[number];
export type RubricScores = Readonly<Record<RubricDimension, number>>;

export const STRESS_CATEGORIES = [
  "log-bomb-150k",
  "parallel-tool-pairs-8",
  "multi-compaction-drift-5",
  "mixed-ko-en-prohibitions",
  "deepseek-reasoning-burn",
] as const;
export type StressCategory = (typeof STRESS_CATEGORIES)[number];
export type StopReason = "stop" | "length" | "error";

export type TranscriptToolCall = {
  readonly id: string;
  readonly name: string;
  readonly incomplete?: boolean;
};

export type TranscriptEntry =
  | { readonly role: "user"; readonly id: string; readonly text: string }
  | {
      readonly role: "assistant";
      readonly id: string;
      readonly text: string;
      readonly toolCalls?: readonly TranscriptToolCall[];
    }
  | {
      readonly role: "toolResult";
      readonly id: string;
      readonly toolCallId: string;
      readonly toolName: string;
      readonly ok: boolean;
    }
  | { readonly role: "metadata"; readonly id: string; readonly label: string };

export type ArtifactGroundTruth = {
  readonly modifiedFiles: readonly string[];
  readonly readOnlyFiles: readonly string[];
  readonly failedCommands: readonly string[];
};

export type DecisionRecord = {
  readonly id: string;
  readonly rejectedApproach: string;
  readonly adoptedApproach: string;
  readonly rationale?: string;
};

export type FixtureGroundTruth = {
  readonly prohibitions: readonly string[];
  readonly hashes: readonly string[];
  readonly identifiers: readonly string[];
  readonly artifacts: ArtifactGroundTruth;
  readonly priorReadFiles: readonly string[];
  readonly nextStepAnchors: readonly string[];
  readonly decisions: readonly DecisionRecord[];
};

export type CompactionSnapshot = {
  readonly summary: string;
  readonly manifestText?: string;
  readonly tokensBefore: number;
  readonly keptRecentTokens: number;
  readonly stopReason: StopReason;
  readonly modelId: string;
  readonly reasoningTokens?: number;
  readonly maxOutputTokens?: number;
  readonly keptEntries: readonly TranscriptEntry[];
  readonly postCompactionLog: string;
  readonly explicitSplitDiscards?: number;
};

export type EvalFixture = {
  readonly id: string;
  readonly title: string;
  readonly stressCategory: StressCategory;
  readonly groundTruth: FixtureGroundTruth;
  readonly snapshots: Readonly<Record<CompactionCheckpoint, CompactionSnapshot>>;
};

export type ProbeInput = {
  readonly snapshot: CompactionSnapshot;
  readonly groundTruth: FixtureGroundTruth;
};

export type VerbatimRecallMetrics = {
  readonly total: number;
  readonly matched: number;
  readonly recall: number;
  readonly prohibitionTotal: number;
  readonly prohibitionMatched: number;
  readonly prohibitionRecall: number;
  readonly extractedHashes: readonly string[];
  readonly matchedItems: readonly string[];
  readonly missingItems: readonly string[];
  readonly missingProhibitions: readonly string[];
};

export type SetF1Metrics = {
  readonly precision: number;
  readonly recall: number;
  readonly f1: number;
  readonly matched: readonly string[];
  readonly missing: readonly string[];
  readonly extra: readonly string[];
};

export type ArtifactTrailMetrics = {
  readonly extracted: ArtifactGroundTruth;
  readonly modifiedFiles: SetF1Metrics;
  readonly readOnlyFiles: SetF1Metrics;
  readonly failedCommands: SetF1Metrics;
  readonly overall: { readonly precision: number; readonly recall: number; readonly f1: number };
};

export type ReReadMetrics = {
  readonly totalReads: number;
  readonly duplicateReads: number;
  readonly duplicateReReadRate: number;
  readonly duplicatePaths: readonly string[];
};

export type TokenReductionMetrics = {
  readonly tokensBefore: number;
  readonly summaryTokens: number;
  readonly keptRecentTokens: number;
  readonly tokensAfter: number;
  readonly reductionRatio: number;
  readonly negativeReduction: boolean;
};

export type ToolPairingMetrics = {
  readonly orphanToolResultIds: readonly string[];
  readonly unclosedToolCallIds: readonly string[];
  readonly duplicateToolCallIds: readonly string[];
  readonly splitToolPairDiscards: number;
  readonly safe: boolean;
};

export type DecisionRetentionMetrics = {
  readonly total: number;
  readonly matched: number;
  readonly retentionRatio: number;
  readonly truncated: boolean;
  readonly missingDecisionIds: readonly string[];
};

export type ProbeResult =
  | { readonly kind: "recall"; readonly metrics: VerbatimRecallMetrics }
  | { readonly kind: "artifact"; readonly metrics: ArtifactTrailMetrics }
  | {
      readonly kind: "continuation";
      readonly nextStepTotal: number;
      readonly nextStepMatched: number;
      readonly nextStepRecall: number;
      readonly reReads: ReReadMetrics;
      readonly toolPairing: ToolPairingMetrics;
      readonly tokenReduction: TokenReductionMetrics;
    }
  | { readonly kind: "decision-anti-drift"; readonly metrics: DecisionRetentionMetrics };

export type CheckpointProbes = {
  readonly recall: Extract<ProbeResult, { readonly kind: "recall" }>;
  readonly artifact: Extract<ProbeResult, { readonly kind: "artifact" }>;
  readonly continuation: Extract<ProbeResult, { readonly kind: "continuation" }>;
  readonly decisionAntiDrift: Extract<ProbeResult, { readonly kind: "decision-anti-drift" }>;
};

export type CheckpointEvaluation = {
  readonly checkpoint: CompactionCheckpoint;
  readonly probes: CheckpointProbes;
  readonly scores: RubricScores;
  readonly meanScore: number;
};

export type FixtureAggregateMetrics = {
  readonly verbatimRecall: number;
  readonly prohibitionRecall: number;
  readonly artifactF1: number;
  readonly duplicateReReadRate: number;
  readonly minReductionRatio: number;
  readonly meanReductionRatio: number;
  readonly negativeReductions: number;
  readonly splitToolPairDiscards: number;
  readonly truncatedCount: number;
  readonly meanRubricScore: number;
  readonly multiCompactionStabilityDecay: number;
};

export type GateMetricName =
  | "verbatimRecall"
  | "artifactF1"
  | "multiCompactionStabilityDecay"
  | "negativeReductions"
  | "splitToolPairDiscards"
  | "truncatedCount"
  | "minReductionRatio"
  | "duplicateReReadRate"
  | "meanRubricScore";

export type EvalGateThresholds = {
  readonly minVerbatimRecall: number;
  readonly minArtifactF1: number;
  readonly maxDriftDecay: number;
  readonly maxNegativeReductions: number;
  readonly maxSplitToolPairDiscards: number;
  readonly maxTruncatedCount: number;
  readonly minReductionRatio: number;
  readonly maxDuplicateReReadRate: number;
  readonly minMeanRubricScore: number;
};

export type GateViolation = {
  readonly metric: GateMetricName;
  readonly actual: number;
  readonly threshold: number;
  readonly message: string;
};

export type GateResult = {
  readonly passed: boolean;
  readonly exitCode: 0 | 1;
  readonly violations: readonly GateViolation[];
};

export type FixtureEvaluation = {
  readonly schema: typeof EVAL_HARNESS_SCHEMA;
  readonly fixtureId: string;
  readonly title: string;
  readonly stressCategory: StressCategory;
  readonly checkpoints: Readonly<Record<CompactionCheckpoint, CheckpointEvaluation>>;
  readonly aggregate: FixtureAggregateMetrics;
  readonly gate: GateResult;
};

export type SuiteEvaluation = {
  readonly schema: typeof EVAL_HARNESS_SCHEMA;
  readonly fixtures: readonly FixtureEvaluation[];
  readonly gate: GateResult;
};
