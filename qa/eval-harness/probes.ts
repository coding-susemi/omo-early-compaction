/**
 * Deterministic regex/set extractors and 4-Probe runners for offline compaction
 * evaluation. Zero network calls, zero randomness, zero wall-clock reads.
 */
import type {
  ArtifactGroundTruth, ArtifactTrailMetrics, CheckpointProbes, CompactionSnapshot,
  DecisionRetentionMetrics, FixtureGroundTruth, ProbeInput, ProbeKind, ProbeResult,
  ReReadMetrics, SetF1Metrics, TokenReductionMetrics, ToolPairingMetrics, VerbatimRecallMetrics,
} from "./types";

type ArtifactSection = "modified" | "readOnly" | "failed";

const SHA256_RE = /\b[0-9a-f]{64}\b/gi;
const ANY_HEADING_RE = /^#{1,6}\s+\S/;
const BULLET_RE = /^\s*[-*]\s+(.+)$/;
const BACKTICK_RE = /`([^`]+)`/;
const LOG_ACTION_RE =
  /^\s*(?:[-*]\s+)?(?:TOOL\s+)?(READ|EDIT|WRITE)\s+(?:`([^`]+)`|"([^"]+)"|'([^']+)'|(\S+))/i;
const EMPTY_PLACEHOLDER_RE = /^(?:\(?none\)?|n\/a|-)$/i;

const INLINE_RULES: ReadonlyArray<readonly [RegExp, ArtifactSection]> = [
  [/^\s*(?:[-*]\s+)?(?:\[modified\]|MODIFIED:)\s*(.+)$/i, "modified"],
  [/^\s*(?:[-*]\s+)?(?:\[read-only\]|READ_ONLY:)\s*(.+)$/i, "readOnly"],
  [/^\s*(?:[-*]\s+)?(?:\[failed-cmd\]|FAILED_CMD:)\s*(.+)$/i, "failed"],
];

const HEADING_RULES: ReadonlyArray<readonly [RegExp, ArtifactSection]> = [
  [/^(?:#{1,6}\s*)?modified\s+files\s*:?\s*$/i, "modified"],
  [/^(?:#{1,6}\s*)?read[- ]?only\s+files\s*:?\s*$/i, "readOnly"],
  [/^(?:#{1,6}\s*)?failed\s+(?:commands?|attempts?)\s*:?\s*$/i, "failed"],
];

const dedupe = (items: readonly string[]): readonly string[] => [...new Set(items)];

export function round4(value: number): number {
  return Number.isFinite(value) ? Math.round(value * 10_000) / 10_000 : 0;
}

function assertNever(value: never): never {
  throw new Error(`Unhandled variant: ${String(value)}`);
}

export function estimateTokenCount(text: string): number {
  return text.length === 0 ? 0 : Math.ceil(text.length / 4);
}

export function combinedPreservedText(snapshot: CompactionSnapshot): string {
  return snapshot.manifestText ? `${snapshot.summary}\n${snapshot.manifestText}` : snapshot.summary;
}

export function normalizeArtifactPath(raw: string): string {
  return raw.trim().replace(/^["'`]+|["'`,.;:]+$/g, "").replace(/\\/g, "/").replace(/^\.\//, "");
}

export function normalizeCommand(raw: string): string {
  return raw.trim().replace(/^\$\s+/, "").replace(/\s+/g, " ");
}

function extractPayload(raw: string, kind: "path" | "cmd"): string | null {
  const candidate = BACKTICK_RE.exec(raw)?.[1] ?? raw.split(/\s+(?:--|\u2014|->|\(exit|\()/)[0] ?? "";
  const cleaned = kind === "path" ? normalizeArtifactPath(candidate) : normalizeCommand(candidate);
  return cleaned.length === 0 || EMPTY_PLACEHOLDER_RE.test(cleaned) ? null : cleaned;
}

export function extractSha256Digests(text: string): readonly string[] {
  return dedupe([...text.matchAll(SHA256_RE)].map((m) => m[0].toLowerCase()));
}

export function extractVerbatimRecall(text: string, gt: FixtureGroundTruth): VerbatimRecallMetrics {
  const prohibitions = dedupe(gt.prohibitions);
  const allItems = dedupe([...prohibitions, ...gt.hashes, ...gt.identifiers]);
  const matchedItems = allItems.filter((item) => text.includes(item));
  const missingItems = allItems.filter((item) => !text.includes(item));
  const missingProhibitions = prohibitions.filter((item) => !text.includes(item));
  const prohibitionMatched = prohibitions.length - missingProhibitions.length;
  return {
    total: allItems.length, matched: matchedItems.length,
    recall: allItems.length === 0 ? 1 : round4(matchedItems.length / allItems.length),
    prohibitionTotal: prohibitions.length, prohibitionMatched,
    prohibitionRecall: prohibitions.length === 0 ? 1 : round4(prohibitionMatched / prohibitions.length),
    extractedHashes: extractSha256Digests(text), matchedItems, missingItems, missingProhibitions,
  };
}

export function extractArtifactsFromText(text: string): ArtifactGroundTruth {
  const buckets: Record<ArtifactSection, string[]> = { modified: [], readOnly: [], failed: [] };
  let section: ArtifactSection | null = null;
  const add = (target: ArtifactSection, raw: string): void => {
    const val = extractPayload(raw, target === "failed" ? "cmd" : "path");
    if (val !== null) buckets[target].push(val);
  };

  for (const rawLine of text.split(/\r?\n/)) {
    const line = rawLine.trim();
    const inlineHit = INLINE_RULES.find(([re]) => re.test(line));
    if (inlineHit) {
      const payload = inlineHit[0].exec(line)?.[1];
      if (payload) add(inlineHit[1], payload);
      continue;
    }
    const headingHit = HEADING_RULES.find(([re]) => re.test(line));
    if (headingHit) { section = headingHit[1]; continue; }
    if (ANY_HEADING_RE.test(line) || /^<\/?summary>$/i.test(line)) { section = null; continue; }
    const bullet = BULLET_RE.exec(line)?.[1];
    if (section !== null && bullet) add(section, bullet);
  }
  return {
    modifiedFiles: dedupe(buckets.modified),
    readOnlyFiles: dedupe(buckets.readOnly),
    failedCommands: dedupe(buckets.failed),
  };
}

export function computeSetF1(predicted: readonly string[], expected: readonly string[]): SetF1Metrics {
  const pred = dedupe(predicted);
  const exp = dedupe(expected);
  const predSet = new Set(pred);
  const expSet = new Set(exp);
  const matched = exp.filter((item) => predSet.has(item));
  const missing = exp.filter((item) => !predSet.has(item));
  const extra = pred.filter((item) => !expSet.has(item));
  if (pred.length === 0 && exp.length === 0) {
    return { precision: 1, recall: 1, f1: 1, matched, missing, extra };
  }
  const precision = pred.length === 0 ? 0 : matched.length / pred.length;
  const recall = exp.length === 0 ? 0 : matched.length / exp.length;
  const f1 = precision + recall === 0 ? 0 : (2 * precision * recall) / (precision + recall);
  return { precision: round4(precision), recall: round4(recall), f1: round4(f1), matched, missing, extra };
}

export function evaluateArtifactTrail(text: string, expected: ArtifactGroundTruth): ArtifactTrailMetrics {
  const extracted = extractArtifactsFromText(text);
  const expMod = expected.modifiedFiles.map(normalizeArtifactPath);
  const expRo = expected.readOnlyFiles.map(normalizeArtifactPath);
  const expCmd = expected.failedCommands.map(normalizeCommand);
  const modifiedFiles = computeSetF1(extracted.modifiedFiles, expMod);
  const readOnlyFiles = computeSetF1(extracted.readOnlyFiles, expRo);
  const failedCommands = computeSetF1(extracted.failedCommands, expCmd);
  const tag = (p: string, xs: readonly string[]) => xs.map((x) => `${p}:${x}`);
  const overall = computeSetF1(
    [...tag("m", extracted.modifiedFiles), ...tag("r", extracted.readOnlyFiles), ...tag("c", extracted.failedCommands)],
    [...tag("m", expMod), ...tag("r", expRo), ...tag("c", expCmd)],
  );
  return {
    extracted, modifiedFiles, readOnlyFiles, failedCommands,
    overall: { precision: overall.precision, recall: overall.recall, f1: overall.f1 },
  };
}

export function evaluateDuplicateReReads(
  postCompactionLog: string,
  priorReadFiles: readonly string[],
): ReReadMetrics {
  const knownUnmodified = new Set(priorReadFiles.map(normalizeArtifactPath));
  let totalReads = 0;
  let duplicateReads = 0;
  const duplicatePaths: string[] = [];

  for (const line of postCompactionLog.split(/\r?\n/)) {
    const match = LOG_ACTION_RE.exec(line);
    if (!match) continue;
    const action = (match[1] ?? "").toUpperCase();
    const normPath = normalizeArtifactPath(match[2] ?? match[3] ?? match[4] ?? match[5] ?? "");
    if (normPath.length === 0) continue;
    if (action === "EDIT" || action === "WRITE") {
      knownUnmodified.delete(normPath);
    } else if (action === "READ") {
      totalReads += 1;
      if (knownUnmodified.has(normPath)) { duplicateReads += 1; duplicatePaths.push(normPath); }
      else knownUnmodified.add(normPath);
    }
  }
  return {
    totalReads, duplicateReads,
    duplicateReReadRate: totalReads === 0 ? 0 : round4(duplicateReads / totalReads),
    duplicatePaths,
  };
}

export function evaluateTokenReduction(snapshot: CompactionSnapshot): TokenReductionMetrics {
  const tokensBefore = Math.max(0, snapshot.tokensBefore);
  const keptRecentTokens = Math.max(0, snapshot.keptRecentTokens);
  const summaryTokens = estimateTokenCount(combinedPreservedText(snapshot));
  const tokensAfter = summaryTokens + keptRecentTokens;
  const reductionRatio = tokensBefore === 0 ? 0 : round4(1 - tokensAfter / tokensBefore);
  return {
    tokensBefore, summaryTokens, keptRecentTokens, tokensAfter, reductionRatio,
    negativeReduction: tokensBefore > 0 && tokensAfter > tokensBefore,
  };
}

export function analyzeToolPairSafety(snapshot: CompactionSnapshot): ToolPairingMetrics {
  const pending = new Set<string>();
  const orphanToolResultIds: string[] = [];
  const duplicateToolCallIds: string[] = [];
  const incompleteToolCallIds: string[] = [];

  for (const entry of snapshot.keptEntries) {
    switch (entry.role) {
      case "assistant":
        for (const call of entry.toolCalls ?? []) {
          if (call.incomplete === true) incompleteToolCallIds.push(call.id);
          else if (pending.has(call.id)) duplicateToolCallIds.push(call.id);
          else pending.add(call.id);
        }
        break;
      case "toolResult":
        if (!pending.delete(entry.toolCallId)) orphanToolResultIds.push(entry.toolCallId);
        break;
      case "user":
      case "metadata":
        break;
      default:
        assertNever(entry);
    }
  }
  const unclosedToolCallIds = [...pending, ...incompleteToolCallIds];
  const structuralSplit =
    orphanToolResultIds.length > 0 || unclosedToolCallIds.length > 0 || duplicateToolCallIds.length > 0;
  const splitToolPairDiscards = Math.max(0, snapshot.explicitSplitDiscards ?? 0) + (structuralSplit ? 1 : 0);
  return {
    orphanToolResultIds, unclosedToolCallIds, duplicateToolCallIds,
    splitToolPairDiscards, safe: splitToolPairDiscards === 0,
  };
}

export function evaluateDecisionRetention(input: ProbeInput): DecisionRetentionMetrics {
  const text = combinedPreservedText(input.snapshot);
  const unclosedTag = /<summary>/i.test(input.snapshot.summary) && !/<\/summary>/i.test(input.snapshot.summary);
  const truncated = input.snapshot.stopReason === "length" || unclosedTag;
  const missingDecisionIds = input.groundTruth.decisions
    .filter((d) => !(text.includes(d.rejectedApproach) && text.includes(d.adoptedApproach) && (d.rationale === undefined || text.includes(d.rationale))))
    .map((d) => d.id);
  const total = input.groundTruth.decisions.length;
  const matched = total - missingDecisionIds.length;
  return { total, matched, retentionRatio: total === 0 ? 1 : round4(matched / total), truncated, missingDecisionIds };
}

export function runProbe(kind: ProbeKind, input: ProbeInput): ProbeResult {
  const text = combinedPreservedText(input.snapshot);
  switch (kind) {
    case "recall":
      return { kind: "recall", metrics: extractVerbatimRecall(text, input.groundTruth) };
    case "artifact":
      return { kind: "artifact", metrics: evaluateArtifactTrail(text, input.groundTruth.artifacts) };
    case "continuation": {
      const anchors = dedupe(input.groundTruth.nextStepAnchors);
      const nextStepMatched = anchors.filter((anchor) => text.includes(anchor)).length;
      return {
        kind: "continuation",
        nextStepTotal: anchors.length, nextStepMatched,
        nextStepRecall: anchors.length === 0 ? 1 : round4(nextStepMatched / anchors.length),
        reReads: evaluateDuplicateReReads(input.snapshot.postCompactionLog, input.groundTruth.priorReadFiles),
        toolPairing: analyzeToolPairSafety(input.snapshot),
        tokenReduction: evaluateTokenReduction(input.snapshot),
      };
    }
    case "decision-anti-drift":
      return { kind: "decision-anti-drift", metrics: evaluateDecisionRetention(input) };
    default:
      return assertNever(kind);
  }
}

export function runAllProbes(input: ProbeInput): CheckpointProbes {
  const recall = runProbe("recall", input);
  const artifact = runProbe("artifact", input);
  const continuation = runProbe("continuation", input);
  const decisionAntiDrift = runProbe("decision-anti-drift", input);
  if (recall.kind !== "recall" || artifact.kind !== "artifact" || continuation.kind !== "continuation" || decisionAntiDrift.kind !== "decision-anti-drift") {
    throw new Error("Probe dispatch invariant violated");
  }
  return { recall, artifact, continuation, decisionAntiDrift };
}
