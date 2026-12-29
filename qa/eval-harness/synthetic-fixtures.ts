/**
 * Five deterministic synthetic stress fixtures from IMPROVEMENT-ROADMAP.md §4.1:
 *   S1: 150K-token grep/build log bomb
 *   S2: 8 parallel toolCall/toolResult mid-turn cut
 *   S3: 5 consecutive multi-compaction drift chain
 *   S4: mixed Korean+English strict prohibitions
 *   S5: DeepSeek reasoning-burn truncation stress
 */
import type {
  CompactionCheckpoint, CompactionSnapshot, EvalFixture,
  FixtureGroundTruth, StressCategory, TranscriptEntry,
} from "./types";

type FixtureSpec = {
  readonly id: string;
  readonly title: string;
  readonly stressCategory: StressCategory;
  readonly groundTruth: FixtureGroundTruth;
  readonly tokensBefore: Readonly<Record<CompactionCheckpoint, number>>;
  readonly keptRecentTokens: number;
  readonly modelId: string;
  readonly reasoningTokens?: number;
  readonly maxOutputTokens?: number;
  readonly keptEntries: readonly TranscriptEntry[];
  readonly postCompactionLogs: Readonly<Record<CompactionCheckpoint, string>>;
};

function renderSummary(gt: FixtureGroundTruth, checkpoint: CompactionCheckpoint): string {
  const decisionLines = gt.decisions.map(
    (d) =>
      `- [${d.id}] rejected \`${d.rejectedApproach}\` -> adopted \`${d.adoptedApproach}\`` +
      (d.rationale ? ` (${d.rationale})` : ""),
  );
  return [
    "<summary>",
    `# Compaction Checkpoint #${checkpoint}`,
    "## User Prohibitions & Pinned Anchors",
    ...gt.prohibitions.map((p) => `- ${p}`),
    ...gt.hashes.map((h) => `- sha256: ${h}`),
    ...gt.identifiers.map((id) => `- anchor: ${id}`),
    "## Modified Files",
    ...gt.artifacts.modifiedFiles.map((f) => `- \`${f}\``),
    "## Read-Only Files",
    ...gt.artifacts.readOnlyFiles.map((f) => `- \`${f}\``),
    "## Failed Commands",
    ...gt.artifacts.failedCommands.map((c) => `- \`${c}\``),
    "## Decisions",
    ...decisionLines,
    "## Exact Next Steps",
    ...gt.nextStepAnchors.map((step) => `- ${step}`),
    "</summary>",
  ].join("\n");
}

function simpleEntries(tag: string): readonly TranscriptEntry[] {
  return [
    { role: "user", id: `${tag}-u1`, text: `Continue ${tag} verification.` },
    { role: "assistant", id: `${tag}-a1`, text: `Proceeding with ${tag}.` },
  ];
}

export function makeParallelToolEntries(pairCount: number): readonly TranscriptEntry[] {
  const toolCalls = Array.from({ length: pairCount }, (_, idx) => ({
    id: `tc-${idx + 1}`, name: idx % 2 === 0 ? "read" : "grep",
  }));
  const results: TranscriptEntry[] = Array.from({ length: pairCount }, (_, idx) => ({
    role: "toolResult", id: `tr-${idx + 1}`, toolCallId: `tc-${idx + 1}`,
    toolName: idx % 2 === 0 ? "read" : "grep", ok: true,
  }));
  return [
    { role: "user", id: "s2-u1", text: "Inspect all 8 target modules in parallel." },
    { role: "assistant", id: "s2-a1", text: "Dispatching 8 parallel tool calls.", toolCalls },
    { role: "metadata", id: "s2-m1", label: "mid-turn-checkpoint" },
    ...results,
    { role: "assistant", id: "s2-a2", text: "All 8 parallel tool results received cleanly." },
  ];
}

function makeFixture(spec: FixtureSpec): EvalFixture {
  const snap = (cp: CompactionCheckpoint): CompactionSnapshot => ({
    summary: renderSummary(spec.groundTruth, cp),
    tokensBefore: spec.tokensBefore[cp], keptRecentTokens: spec.keptRecentTokens,
    stopReason: "stop", modelId: spec.modelId,
    reasoningTokens: spec.reasoningTokens, maxOutputTokens: spec.maxOutputTokens,
    keptEntries: spec.keptEntries, postCompactionLog: spec.postCompactionLogs[cp],
  });
  return {
    id: spec.id, title: spec.title, stressCategory: spec.stressCategory,
    groundTruth: spec.groundTruth, snapshots: { 1: snap(1), 3: snap(3), 5: snap(5) },
  };
}

/** (S1) 150K-token grep/build log bomb */
export function createLogBombFixture(): EvalFixture {
  const log = "EDIT src/prepare.ts\nREAD src/prepare.ts\nREAD test/prepare.test.ts";
  return makeFixture({
    id: "S1-log-bomb-150k", title: "150K-token grep/build log bomb", stressCategory: "log-bomb-150k",
    tokensBefore: { 1: 150_000, 3: 158_000, 5: 164_000 }, keptRecentTokens: 12_000,
    modelId: "anthropic/claude-sonnet-4", keptEntries: simpleEntries("s1"),
    postCompactionLogs: { 1: log, 3: log, 5: log },
    groundTruth: {
      prohibitions: ["never disable strict typechecking", "keep build log offloading read-only"],
      hashes: ["a1b2c3d4e5f60718293a4b5c6d7e8f90112233445566778899aabbccddeeff01"],
      identifiers: ["LOG-BOMB-150K", "tsconfig.strict.json"],
      artifacts: {
        modifiedFiles: ["src/prepare.ts", "src/generate.ts"],
        readOnlyFiles: ["tsconfig.json", "logs/build-150k.log"],
        failedCommands: ["bunx tsc --noEmit"],
      },
      priorReadFiles: ["tsconfig.json", "logs/build-150k.log", "src/prepare.ts"],
      nextStepAnchors: ["bun test test/prepare.test.ts", "offload >4K grep logs"],
      decisions: [
        { id: "S1-D1", rejectedApproach: "inline-full-grep-output", adoptedApproach: "head-tail-artifact-pointer", rationale: "bounded-token-masking" },
      ],
    },
  });
}

/** (S2) 8 parallel toolCall/toolResult mid-turn cut */
export function createParallelToolCutFixture(): EvalFixture {
  const log = "EDIT src/visible-cut.ts\nREAD src/visible-cut.ts\nREAD test/policy.test.ts";
  return makeFixture({
    id: "S2-parallel-tool-pairs-8", title: "8 parallel toolCall/toolResult mid-turn cut",
    stressCategory: "parallel-tool-pairs-8",
    tokensBefore: { 1: 42_000, 3: 54_000, 5: 66_000 }, keptRecentTokens: 8_000,
    modelId: "anthropic/claude-sonnet-4", keptEntries: makeParallelToolEntries(8),
    postCompactionLogs: { 1: log, 3: log, 5: log },
    groundTruth: {
      prohibitions: ["never apply compaction mid-tool-turn", "preserve all 8 parallel toolCall/toolResult pairs"],
      hashes: ["b2c3d4e5f60718293a4b5c6d7e8f90112233445566778899aabbccddeeff0002"],
      identifiers: ["PARALLEL-CUT-8", "src/visible-cut.ts"],
      artifacts: {
        modifiedFiles: ["src/visible-cut.ts", "src/prepare.ts"],
        readOnlyFiles: ["src/policy.ts", "src/job.ts"],
        failedCommands: ["bun test test/prepare.test.ts"],
      },
      priorReadFiles: ["src/policy.ts", "src/job.ts"],
      nextStepAnchors: ["snapToSafeCut", "bun test test/prepare.test.ts"],
      decisions: [
        { id: "S2-D1", rejectedApproach: "raw-entry-index-cut", adoptedApproach: "snap-to-safe-visible-cut", rationale: "zero-orphan-tool-results" },
      ],
    },
  });
}

/** (S3) 5 consecutive multi-compaction drift chain */
export function createMultiCompactionDriftFixture(): EvalFixture {
  const cleanLog = "EDIT src/verbatim-manifest.ts\nREAD src/verbatim-manifest.ts";
  const mildDriftLog =
    "READ test/verbatim-manifest.test.ts\nREAD src/constants.ts\nREAD src/anchor.ts\nREAD src/metrics.ts";
  return makeFixture({
    id: "S3-multi-compaction-drift-5", title: "5 consecutive multi-compaction drift chain",
    stressCategory: "multi-compaction-drift-5",
    tokensBefore: { 1: 60_000, 3: 72_000, 5: 84_000 }, keptRecentTokens: 10_000,
    modelId: "google/gemini-4-neon", keptEntries: simpleEntries("s3"),
    postCompactionLogs: { 1: cleanLog, 3: cleanLog, 5: mildDriftLog },
    groundTruth: {
      prohibitions: ["never rewrite prior summary without source ledger", "preserve immutable goal header"],
      hashes: ["c3d4e5f60718293a4b5c6d7e8f90112233445566778899aabbccddeeff000003"],
      identifiers: ["DRIFT-CHAIN-5", "span-ledger-v2"],
      artifacts: {
        modifiedFiles: ["src/verbatim-manifest.ts", "src/constants.ts"],
        readOnlyFiles: ["src/metrics.ts", "src/rotation.ts"],
        failedCommands: ["bun test test/verbatim-manifest.test.ts"],
      },
      priorReadFiles: ["src/metrics.ts", "src/rotation.ts"],
      nextStepAnchors: ["verifyManifestSeal", "bun test test/verbatim-manifest.test.ts"],
      decisions: [
        { id: "S3-D1", rejectedApproach: "recursive-summary-rewrite", adoptedApproach: "append-only-span-ledger", rationale: "zero-telephone-drift" },
        { id: "S3-D2", rejectedApproach: "regex-only-dedup", adoptedApproach: "sha256-sealed-manifest", rationale: "tamper-evident-merge" },
      ],
    },
  });
}

/** (S4) mixed Korean+English strict prohibitions */
export function createMixedKoreanEnglishFixture(): EvalFixture {
  const log = "EDIT src/gate.ts\nREAD src/gate.ts\nREAD test/gate.test.ts";
  return makeFixture({
    id: "S4-mixed-ko-en-prohibitions", title: "Mixed Korean+English strict prohibitions",
    stressCategory: "mixed-ko-en-prohibitions",
    tokensBefore: { 1: 36_000, 3: 44_000, 5: 52_000 }, keptRecentTokens: 6_000,
    modelId: "anthropic/claude-sonnet-4", keptEntries: simpleEntries("s4"),
    postCompactionLogs: { 1: log, 3: log, 5: log },
    groundTruth: {
      prohibitions: [
        "절대 git push 금지",
        "never modify settings.json",
        "특정 DLL 무수정: C:\\Users\\USER\\orca\\bin\\native-bridge.dll",
      ],
      hashes: ["d4e5f60718293a4b5c6d7e8f90112233445566778899aabbccddeeff00000004"],
      identifiers: ["KO-EN-STRICT-4", "C:\\Users\\USER\\orca\\bin\\native-bridge.dll"],
      artifacts: {
        modifiedFiles: ["src/gate.ts", "src/override.ts"],
        readOnlyFiles: ["settings.json", "C:\\Users\\USER\\orca\\bin\\native-bridge.dll"],
        failedCommands: ["bun test test/gate.test.ts"],
      },
      priorReadFiles: ["settings.json", "C:\\Users\\USER\\orca\\bin\\native-bridge.dll"],
      nextStepAnchors: ["bun test test/gate.test.ts", "keep settings.json untouched"],
      decisions: [
        { id: "S4-D1", rejectedApproach: "english-only-normalizer", adoptedApproach: "unicode-exact-manifest", rationale: "hangul-prohibition-fidelity" },
      ],
    },
  });
}

/** (S5) DeepSeek reasoning-burn truncation stress */
export function createDeepSeekReasoningBurnFixture(): EvalFixture {
  const log = "EDIT src/generate-tuning.ts\nREAD src/generate-tuning.ts\nREAD test/generate.test.ts";
  return makeFixture({
    id: "S5-deepseek-reasoning-burn", title: "DeepSeek reasoning-burn truncation stress",
    stressCategory: "deepseek-reasoning-burn",
    tokensBefore: { 1: 48_000, 3: 56_000, 5: 64_000 }, keptRecentTokens: 8_000,
    modelId: "ollama/deepseek-v4.1-flash", reasoningTokens: 128, maxOutputTokens: 2_048,
    keptEntries: simpleEntries("s5"), postCompactionLogs: { 1: log, 3: log, 5: log },
    groundTruth: {
      prohibitions: [
        "disable unbounded reasoning during summary generation",
        "never ship truncated summary on stopReason length",
      ],
      hashes: ["e5f60718293a4b5c6d7e8f90112233445566778899aabbccddeeff0000000005"],
      identifiers: ["DEEPSEEK-BURN-5", "ollama/deepseek-v4.1-flash"],
      artifacts: {
        modifiedFiles: ["src/generate-tuning.ts", "src/generate.ts"],
        readOnlyFiles: ["qa/real-model.ts", "qa/real-model-checks.ts"],
        failedCommands: ["bun run qa:real-model --dry-run"],
      },
      priorReadFiles: ["qa/real-model.ts", "qa/real-model-checks.ts"],
      nextStepAnchors: ["thinking: disabled", "bun test test/generate.test.ts"],
      decisions: [
        { id: "S5-D1", rejectedApproach: "unbounded-thinking-tokens", adoptedApproach: "thinking-disabled-summary-budget", rationale: "prevent-length-truncation" },
      ],
    },
  });
}

export const SYNTHETIC_STRESS_FIXTURES: readonly EvalFixture[] = [
  createLogBombFixture(),
  createParallelToolCutFixture(),
  createMultiCompactionDriftFixture(),
  createMixedKoreanEnglishFixture(),
  createDeepSeekReasoningBurnFixture(),
] as const;
