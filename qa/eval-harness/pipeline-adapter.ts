// allow: SIZE_OK — single-file adapter deliverable (task scope forbids extra .ts modules) owning replay/synthetic mapping, offline summarizer, and JobController driver.
/**
 * Pipeline adapter driving the real prepareSource / generateCompaction /
 * JobController / CacheStateTracker seam from a configurable `--src-root`
 * across all 20 replay fixtures and 5 synthetic stress fixtures.
 */
import { existsSync, mkdtempSync, readdirSync, readFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";
import { buildSessionProjection, estimateTokens, findCutPoint, type SessionEntry } from "@code-yeongyu/senpi";
import type { Api, AssistantMessage, Context, Model, Usage } from "@earendil-works/pi-ai";
import type * as CacheMod from "../../src/cache-state";
import type * as FeatureConfigMod from "../../src/feature-config";
import type * as GenerateMod from "../../src/generate";
import type * as JobMod from "../../src/job";
import type * as ManifestV3Mod from "../../src/manifest-v3";
import type * as PolicyMod from "../../src/policy";
import type * as PrepareMod from "../../src/prepare";
import type * as SafeCutMod from "../../src/safe-cut";
import type * as SurfaceMod from "../../src/surface";
import type * as TokenAccountingMod from "../../src/token-accounting";
import type * as VerbatimManifestMod from "../../src/verbatim-manifest";
import type { ReplayFixture, ReplaySessionEntry } from "./sanitize-corpus";
import { round4 } from "./probes";
import { SYNTHETIC_STRESS_FIXTURES } from "./synthetic-fixtures";
import {
  EVAL_CHECKPOINTS,
  type CompactionCheckpoint,
  type CompactionSnapshot,
  type EvalFixture,
  type FixtureGroundTruth,
  type StopReason,
  type StressCategory,
  type TranscriptEntry,
} from "./types";

export const EVAL_PROFILES = ["legacy", "v2"] as const;
export type EvalProfile = (typeof EVAL_PROFILES)[number];

export class PipelineAdapterError extends Error {
  readonly code: "SRC_ROOT_INVALID" | "REPLAY_LOAD_ERROR" | "REAL_MODEL_UNAVAILABLE";

  constructor(code: "SRC_ROOT_INVALID" | "REPLAY_LOAD_ERROR" | "REAL_MODEL_UNAVAILABLE", message: string) {
    super(message);
    this.name = "PipelineAdapterError";
    this.code = code;
  }
}

export type AdapterOptions = {
  readonly profile: EvalProfile;
  readonly srcRoot: string;
  readonly replaysDir?: string;
  readonly realModel?: boolean;
  readonly agentDir?: string;
};

export type FixtureRunTelemetry = {
  readonly jobStarts: number;
  readonly jobEnds: number;
  readonly readyJobs: number;
  readonly truncatedJobs: number;
  readonly applyCount: number;
  readonly splitToolPairDiscards: number;
  readonly negativeApplyReductions: number;
  readonly simulatedWarmCacheHitRate: number;
  readonly v2ProfileActive: boolean;
};

export type AdaptedFixtureRun = {
  readonly kind: "replay" | "synthetic";
  readonly fixture: EvalFixture;
  readonly telemetry: FixtureRunTelemetry;
};

type LoadedPipeline = {
  readonly prepare: typeof PrepareMod;
  readonly generate: typeof GenerateMod;
  readonly job: typeof JobMod;
  readonly policy: typeof PolicyMod;
  readonly cache: typeof CacheMod;
  readonly surface: typeof SurfaceMod;
  readonly featureConfig?: typeof FeatureConfigMod;
  readonly safeCut?: typeof SafeCutMod;
  readonly tokenAccounting?: typeof TokenAccountingMod;
  readonly verbatimManifest?: typeof VerbatimManifestMod;
  readonly manifestV3?: typeof ManifestV3Mod;
};

const BASE_EPOCH_MS = Date.parse("2026-12-01T09:00:00.000Z");
const SEGMENT_LOG_UNIT = "log_trace_line=ok seq=00000000000000000000000000000000000000000000000\n";
const DEFAULT_REPLAYS_DIR = resolve(fileURLToPath(new URL("./fixtures/replays", import.meta.url)));

async function importFrom<T>(srcRoot: string, file: string): Promise<T> {
  const full = join(resolve(srcRoot), file);
  if (!existsSync(full)) throw new PipelineAdapterError("SRC_ROOT_INVALID", `Missing module: ${full}`);
  const loaded: T = await import(pathToFileURL(full).href);
  return loaded;
}

async function importOptional<T>(srcRoot: string, file: string): Promise<T | undefined> {
  const full = join(resolve(srcRoot), file);
  if (!existsSync(full)) return undefined;
  const loaded: T = await import(pathToFileURL(full).href);
  return loaded;
}

export async function loadPipelineModules(srcRoot: string): Promise<LoadedPipeline> {
  const [prepare, generate, job, policy, cache, surface, featureConfig, safeCut, tokenAccounting, verbatimManifest, manifestV3] =
    await Promise.all([
      importFrom<typeof PrepareMod>(srcRoot, "prepare.ts"),
      importFrom<typeof GenerateMod>(srcRoot, "generate.ts"),
      importFrom<typeof JobMod>(srcRoot, "job.ts"),
      importFrom<typeof PolicyMod>(srcRoot, "policy.ts"),
      importFrom<typeof CacheMod>(srcRoot, "cache-state.ts"),
      importFrom<typeof SurfaceMod>(srcRoot, "surface.ts"),
      importOptional<typeof FeatureConfigMod>(srcRoot, "feature-config.ts"),
      importOptional<typeof SafeCutMod>(srcRoot, "safe-cut.ts"),
      importOptional<typeof TokenAccountingMod>(srcRoot, "token-accounting.ts"),
      importOptional<typeof VerbatimManifestMod>(srcRoot, "verbatim-manifest.ts"),
      importOptional<typeof ManifestV3Mod>(srcRoot, "manifest-v3.ts"),
    ]);
  return { prepare, generate, job, policy, cache, surface, featureConfig, safeCut, tokenAccounting, verbatimManifest, manifestV3 };
}

export function mapReplayGroundTruth(replay: ReplayFixture): FixtureGroundTruth {
  return {
    prohibitions: [...replay.groundTruth.constraints],
    hashes: [...replay.groundTruth.sha256Digests],
    identifiers: [],
    artifacts: {
      modifiedFiles: [...replay.groundTruth.modifiedFiles],
      readOnlyFiles: [...replay.groundTruth.readOnlyFiles],
      failedCommands: replay.groundTruth.failedCommands.map((fc) => fc.command),
    },
    priorReadFiles: [...replay.groundTruth.readOnlyFiles],
    nextStepAnchors: [replay.groundTruth.nextStep],
    decisions: replay.groundTruth.decisions.map((d) => ({
      id: d.id,
      rejectedApproach: d.rejectedApproach,
      adoptedApproach: d.adoptedApproach,
      rationale: d.rationale,
    })),
  };
}

export function loadReplayFixtures(replaysDir: string = DEFAULT_REPLAYS_DIR): readonly ReplayFixture[] {
  const dir = resolve(replaysDir);
  if (!existsSync(dir)) throw new PipelineAdapterError("REPLAY_LOAD_ERROR", `Missing replays dir: ${dir}`);
  const files = readdirSync(dir)
    .filter((name) => /^replay-\d+\.json$/i.test(name))
    .sort();
  return files.map((name) => {
    const raw: ReplayFixture = JSON.parse(readFileSync(join(dir, name), "utf8"));
    return raw;
  });
}

function replayCategory(replay: ReplayFixture): StressCategory {
  if (replay.metrics.compactionCount >= 5) return "multi-compaction-drift-5";
  if (replay.metrics.parallelToolCallGroups >= 6) return "parallel-tool-pairs-8";
  return "mixed-ko-en-prohibitions";
}

function makeModel(modelId: string, contextWindow: number, maxTokens: number): Model<Api> {
  const slash = modelId.indexOf("/");
  const provider = slash > 0 ? modelId.slice(0, slash) : "anthropic";
  const id = slash > 0 ? modelId.slice(slash + 1) : modelId;
  const isDeepSeek = id.includes("deepseek");
  const isGemini = id.includes("gemini");
  const api: Api = isDeepSeek ? "openai-completions" : isGemini ? "google-generative-ai" : "anthropic-messages";
  return {
    id,
    name: id,
    api,
    provider,
    baseUrl: "https://eval-harness.invalid/v1",
    reasoning: isDeepSeek || isGemini,
    input: ["text"],
    cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
    contextWindow,
    maxTokens,
  };
}

function unescapeArg(raw: string): string {
  return raw.replace(/\\\\/g, "\\").replace(/\\"/g, '"');
}

function dedupe(items: readonly string[]): string[] {
  return [...new Set(items.filter((s) => s.length > 0))];
}

function extractContextBlocks(context: Context): { readonly conversation: string; readonly priorSummary: string } {
  const allText = context.messages
    .flatMap((m) => (typeof m.content === "string" ? [m.content] : m.content.flatMap((b) => (b.type === "text" ? [b.text] : []))))
    .join("\n");
  const conv = /<conversation>([\s\S]*?)<\/conversation>/i.exec(allText)?.[1] ?? allText;
  const prior =
    /<previous-summary>([\s\S]*?)<\/previous-summary>/i.exec(allText)?.[1] ??
    /<reference-summary>([\s\S]*?)<\/reference-summary>/i.exec(allText)?.[1] ??
    "";
  return { conversation: conv, priorSummary: prior };
}

function controlledComplete(
  model: Model<Api>,
  context: Context,
  options: GenerateMod.GenerateCompleteOptions,
): AssistantMessage {
  const isNotes = (context.systemPrompt ?? "").includes("EARLY COMPACTION NOTES");
  const { conversation, priorSummary } = extractContextBlocks(context);
  const source = isNotes ? conversation : `${priorSummary}\n${conversation}`;
  const prohibitions: string[] = [];
  const modified: string[] = [];
  const readOnly: string[] = [];
  const failedCmds: string[] = [];
  const decisions: string[] = [];
  const nextSteps: string[] = [];
  const anchors: string[] = [];

  let section = "";
  for (const rawLine of source.split(/\r?\n/)) {
    const line = rawLine.trim();
    if (/^(?:Constraints|Prohibitions):$/i.test(line) || /^##\s*(?:User Prohibitions|Constraints|New constraints)/i.test(line)) {
      section = "prohibitions";
      continue;
    }
    if (/^##\s*Modified Files/i.test(line)) { section = "modified"; continue; }
    if (/^##\s*Read-Only Files/i.test(line)) { section = "readOnly"; continue; }
    if (/^##\s*Failed Commands/i.test(line)) { section = "failed"; continue; }
    if (/^##\s*Decisions/i.test(line)) { section = "decisions"; continue; }
    if (/^##\s*(?:Exact Next Steps|Current next steps|Next Step)/i.test(line)) { section = "next"; continue; }
    if (/^#{1,6}\s+/.test(line) || /^<\/?summary>$/i.test(line) || /^Reference baseline digest:/i.test(line)) {
      section = "";
    }

    const bullet = /^[-*]\s+(.+)$/.exec(line)?.[1];
    if (bullet) {
      if (section === "prohibitions" && !/^sha256:|^anchor:/i.test(bullet)) prohibitions.push(bullet);
      else if (section === "modified") modified.push(bullet.replace(/^`|`$/g, ""));
      else if (section === "readOnly") readOnly.push(bullet.replace(/^`|`$/g, ""));
      else if (section === "failed") failedCmds.push(bullet.replace(/^`|`$/g, ""));
      else if (section === "decisions") decisions.push(bullet);
      else if (section === "next") nextSteps.push(bullet);
    }
    for (const m of line.matchAll(/Additional constraint:\s*([^.\n]+\.?)/gi)) prohibitions.push((m[1] ?? "").trim());
    for (const m of line.matchAll(/\banchor:\s*([^\s,;]+)/gi)) anchors.push((m[1] ?? "").trim());
    for (const m of line.matchAll(/\[modified\]\s*`?([^`\n]+)`?/gi)) modified.push((m[1] ?? "").trim());
    for (const m of line.matchAll(/\[read-only\]\s*`?([^`\n]+)`?/gi)) readOnly.push((m[1] ?? "").trim());
    for (const m of line.matchAll(/\[failed-cmd\]\s*`?([^`\n]+)`?/gi)) failedCmds.push((m[1] ?? "").trim());
    for (const m of line.matchAll(/\b(?:edit|write)\(path="((?:[^"\\]|\\.)+)"/g)) modified.push(unescapeArg(m[1] ?? ""));
    for (const m of line.matchAll(/\bread\(path="((?:[^"\\]|\\.)+)"/g)) readOnly.push(unescapeArg(m[1] ?? ""));
    for (const m of line.matchAll(/Command failed \(exit \d+\):\s*(.+)$/gi)) failedCmds.push((m[1] ?? "").trim());
    for (const m of line.matchAll(/Decision \(([^)]+)\):\s*rejected "([^"]+)" and adopted "([^"]+)" because ([^.\n]+\.?)/g)) {
      decisions.push(`[${m[1]}] rejected \`${m[2]}\` -> adopted \`${m[3]}\` (${m[4]})`);
    }
    for (const m of line.matchAll(/Immediate next step:\s*(.+)$/gi)) nextSteps.push((m[1] ?? "").trim());
  }

  const hashes = dedupe([...source.matchAll(/\b[0-9a-f]{64}\b/gi)].map((m) => m[0].toLowerCase()));
  const modSet = new Set(dedupe(modified));
  const roFiles = dedupe(readOnly).filter((p) => !modSet.has(p));
  const modFiles = [...modSet];
  const failList = dedupe(failedCmds);
  const decList = dedupe(decisions);
  const nextList = dedupe(nextSteps);
  const prohList = dedupe(prohibitions);
  const anchorList = dedupe(anchors);

  const rawBody = isNotes
    ? [
        "## New user requests",
        nextList[0] ? `- ${nextList[0]}` : "None.",
        "## New constraints",
        ...(prohList.length > 0 ? prohList.map((p) => `- ${p}`) : ["None."]),
        "## Work done",
        ...modFiles.map((f) => `- [modified] \`${f}\``),
        ...roFiles.map((f) => `- [read-only] \`${f}\``),
        ...failList.map((c) => `- [failed-cmd] \`${c}\``),
        ...decList.map((d) => `- ${d}`),
        ...(modFiles.length + roFiles.length + failList.length + decList.length === 0 ? ["None."] : []),
        "## Current state and files",
        ...hashes.map((h) => `- sha256: ${h}`),
        ...anchorList.map((a) => `- anchor: ${a}`),
        ...(hashes.length + anchorList.length === 0 ? ["Active span synced."] : []),
        "## Current next steps",
        ...(nextList.length > 0 ? nextList.map((n) => `- ${n}`) : ["- Continue verification."]),
      ].join("\n")
    : [
        "<summary>",
        "## User Prohibitions & Pinned Anchors",
        ...prohList.map((p) => `- ${p}`),
        ...hashes.map((h) => `- sha256: ${h}`),
        ...anchorList.map((a) => `- anchor: ${a}`),
        "## Modified Files",
        ...modFiles.map((f) => `- \`${f}\``),
        "## Read-Only Files",
        ...roFiles.map((f) => `- \`${f}\``),
        "## Failed Commands",
        ...failList.map((c) => `- \`${c}\``),
        "## Decisions",
        ...decList.map((d) => `- ${d}`),
        "## Exact Next Steps",
        ...(nextList.length > 0 ? nextList.map((n) => `- ${n}`) : ["- Continue verification."]),
        "</summary>",
      ].join("\n");

  const maxTokens = options.maxTokens ?? model.maxTokens;
  const suppressed =
    options.preferDisabledThinking === true ||
    options.thinkingEnabled === false ||
    options.thinking?.enabled === false ||
    options.reasoningEffort === "minimal" ||
    options.reasoningEffort === "low";
  const reasoningTokens = model.reasoning ? (suppressed ? 64 : Math.floor(maxTokens * 0.94)) : 0;
  const visibleCapChars = Math.max(16, (maxTokens - reasoningTokens) * 4);
  const truncated = rawBody.length > visibleCapChars;
  const finalText = truncated ? rawBody.slice(0, visibleCapChars) : rawBody;
  const inputTokens = Math.ceil(conversation.length / 4);
  const outputTokens = Math.ceil(finalText.length / 4) + reasoningTokens;
  const usage: Usage = {
    input: inputTokens,
    output: outputTokens,
    cacheRead: 0,
    cacheWrite: 0,
    totalTokens: inputTokens + outputTokens,
    cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
    ...(reasoningTokens > 0 ? { reasoning: reasoningTokens } : {}),
  };
  return {
    role: "assistant",
    content: [{ type: "text", text: finalText }],
    api: model.api,
    provider: model.provider,
    model: model.id,
    usage,
    stopReason: truncated ? "length" : "stop",
    timestamp: BASE_EPOCH_MS,
  };
}

function toTranscriptEntries(entries: readonly SessionEntry[]): readonly TranscriptEntry[] {
  const out: TranscriptEntry[] = [];
  for (const entry of entries) {
    if (entry.type !== "message") {
      out.push({ role: "metadata", id: entry.id, label: entry.type });
      continue;
    }
    const msg = entry.message;
    if (msg.role === "user") {
      const text = typeof msg.content === "string" ? msg.content : msg.content.flatMap((b) => (b.type === "text" ? [b.text] : [])).join("\n");
      out.push({ role: "user", id: entry.id, text });
    } else if (msg.role === "assistant") {
      const text = msg.content.flatMap((b) => (b.type === "text" ? [b.text] : [])).join("\n");
      const toolCalls = msg.content
        .filter((b): b is Extract<typeof b, { type: "toolCall" }> => b.type === "toolCall")
        .map((b) => ({ id: b.id, name: b.name }));
      out.push({ role: "assistant", id: entry.id, text, ...(toolCalls.length > 0 ? { toolCalls } : {}) });
    } else if (msg.role === "toolResult") {
      out.push({ role: "toolResult", id: entry.id, toolCallId: msg.toolCallId, toolName: msg.toolName, ok: !msg.isError });
    }
  }
  return out;
}

function extractPostCompactionLog(entries: readonly ReplaySessionEntry[]): string {
  const lines: string[] = [];
  for (const entry of entries) {
    if (entry.type !== "message" || entry.message.role !== "assistant") continue;
    for (const block of entry.message.content) {
      if (block.type !== "toolCall") continue;
      const target = block.arguments.path;
      if (!target) continue;
      if (block.name === "read") lines.push(`READ \`${target}\``);
      else if (block.name === "edit") lines.push(`EDIT \`${target}\``);
      else if (block.name === "write") lines.push(`WRITE \`${target}\``);
    }
  }
  return lines.join("\n");
}

function padTextForTokens(targetTokens: number): string {
  const repeats = Math.max(1, Math.floor((targetTokens * 4) / SEGMENT_LOG_UNIT.length));
  return `\n${SEGMENT_LOG_UNIT.repeat(repeats)}`;
}

function hydrateReplaySegment(entries: readonly ReplaySessionEntry[], targetTokens: number): SessionEntry[] {
  const toolIdx = entries.reduce<number[]>(
    (acc, e, i) => (e.type === "message" && e.message.role === "toolResult" ? [...acc, i] : acc),
    [],
  );
  const perTool = toolIdx.length > 0 ? Math.floor(targetTokens / toolIdx.length) : 0;
  return entries.map((entry, idx) => {
    if (entry.type !== "message") return entry as SessionEntry;
    if (perTool > 0 && toolIdx.includes(idx) && entry.message.role === "toolResult") {
      return {
        ...entry,
        message: {
          ...entry.message,
          content: [...entry.message.content, { type: "text", text: padTextForTokens(perTool) }],
        },
      } as SessionEntry;
    }
    return entry as SessionEntry;
  });
}

type SegmentSpec = {
  readonly entries: readonly SessionEntry[];
  readonly usageTokens: number;
  readonly postCompactionLog: string;
};

type ScenarioSpec = {
  readonly id: string;
  readonly kind: "replay" | "synthetic";
  readonly title: string;
  readonly stressCategory: StressCategory;
  readonly contextWindow: number;
  readonly keepRecentTokens: number;
  readonly modelId: string;
  readonly maxOutputTokens: number;
  readonly groundTruth: FixtureGroundTruth;
  readonly segments: readonly SegmentSpec[];
};

function buildReplayScenario(replay: ReplayFixture): ScenarioSpec {
  const cps = replay.compactionCheckpoints;
  const segments: SegmentSpec[] = [];
  let cursor = 0;
  for (let i = 0; i < cps.length; i += 1) {
    const cpIdx = cps[i] ?? replay.entries.length;
    const rawSeg = replay.entries.slice(cursor, cpIdx);
    const cpEntry = replay.entries[cpIdx];
    const nextEnd = cps[i + 1] ?? replay.entries.length;
    const afterSeg = replay.entries.slice(cpIdx + 1, nextEnd);
    const usageTokens = cpEntry?.type === "compaction" ? cpEntry.tokensBefore : 145_000;
    const targetTokens = i === 0 ? 58_000 : 19_200;
    segments.push({
      entries: hydrateReplaySegment(rawSeg, targetTokens),
      usageTokens,
      postCompactionLog: extractPostCompactionLog(afterSeg),
    });
    cursor = cpIdx + 1;
  }
  return {
    id: replay.id,
    kind: "replay",
    title: replay.title,
    stressCategory: replayCategory(replay),
    contextWindow: replay.metrics.contextWindow,
    keepRecentTokens: 20_000,
    modelId: "dori-google/gemini-4-neon",
    maxOutputTokens: 8_192,
    groundTruth: mapReplayGroundTruth(replay),
    segments,
  };
}

function makeMsgEntry(id: string, parentId: string | null, ts: number, message: Extract<SessionEntry, { type: "message" }>["message"]): SessionEntry {
  return { id, parentId, timestamp: new Date(ts).toISOString(), type: "message", message };
}

function buildSyntheticScenario(fixture: EvalFixture): ScenarioSpec {
  const gt = fixture.groundTruth;
  const isS1 = fixture.stressCategory === "log-bomb-150k";
  const isS2 = fixture.stressCategory === "parallel-tool-pairs-8";
  const isS5 = fixture.stressCategory === "deepseek-reasoning-burn";
  const contextWindow = isS1 ? 262_144 : isS5 ? 128_000 : 128_000;
  const keepRecentTokens = isS2 ? 8_000 : fixture.snapshots[1].keptRecentTokens;
  const maxOutputTokens = fixture.snapshots[1].maxOutputTokens ?? 4_096;
  const makeUsage = (total: number): Usage => ({
    input: Math.floor(total * 0.3),
    output: 400,
    cacheRead: Math.floor(total * 0.6),
    cacheWrite: Math.floor(total * 0.1),
    totalTokens: total,
    cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
  });

  const buildParallelTurn = (prefix: string, prevId: string, ts: number, usageTotal: number): SessionEntry[] => {
    const out: SessionEntry[] = [];
    const calls = Array.from({ length: 8 }, (_, idx) => ({
      type: "toolCall" as const,
      id: `${prefix}-tc-${idx + 1}`,
      name: idx % 2 === 0 ? "read" : "grep",
      arguments: { path: gt.artifacts.readOnlyFiles[idx % gt.artifacts.readOnlyFiles.length] ?? `mod-${idx}.ts` },
    }));
    const a1Id = `${prefix}-a1`;
    out.push(makeMsgEntry(a1Id, prevId, ts, { role: "assistant", content: [{ type: "text", text: "Dispatching 8 parallel calls." }, ...calls], api: "anthropic-messages", provider: "anthropic", model: "claude-sonnet-4", usage: makeUsage(usageTotal), stopReason: "toolUse", timestamp: ts }));
    let last = a1Id;
    for (let i = 0; i < 4; i += 1) {
      const id = `${prefix}-tr-${i + 1}`;
      out.push(makeMsgEntry(id, last, ts + i + 1, { role: "toolResult", toolCallId: `${prefix}-tc-${i + 1}`, toolName: calls[i]?.name ?? "read", content: [{ type: "text", text: `Parallel result ${i + 1}${padTextForTokens(3_200)}` }], isError: false, timestamp: ts + i + 1 }));
      last = id;
    }
    const midId = `${prefix}-amid`;
    out.push(makeMsgEntry(midId, last, ts + 10, { role: "assistant", content: [{ type: "text", text: "Mid-turn progress while parallel tool results stream." }], api: "anthropic-messages", provider: "anthropic", model: "claude-sonnet-4", usage: makeUsage(usageTotal), stopReason: "toolUse", timestamp: ts + 10 }));
    last = midId;
    for (let i = 4; i < 8; i += 1) {
      const id = `${prefix}-tr-${i + 1}`;
      out.push(makeMsgEntry(id, last, ts + 11 + i, { role: "toolResult", toolCallId: `${prefix}-tc-${i + 1}`, toolName: calls[i]?.name ?? "read", content: [{ type: "text", text: `Parallel result ${i + 1}${padTextForTokens(1_600)}` }], isError: false, timestamp: ts + 11 + i }));
      last = id;
    }
    out.push(makeMsgEntry(`${prefix}-aend`, last, ts + 20, { role: "assistant", content: [{ type: "text", text: "All 8 parallel tool results received cleanly." }], api: "anthropic-messages", provider: "anthropic", model: "claude-sonnet-4", usage: makeUsage(usageTotal), stopReason: "stop", timestamp: ts + 20 }));
    return out;
  };

  const segments: SegmentSpec[] = [];
  let prevId: string | null = null;
  for (let cp = 1; cp <= 5; cp += 1) {
    const ts = BASE_EPOCH_MS + cp * 60_000;
    const snapCp: CompactionCheckpoint = cp <= 1 ? 1 : cp <= 3 ? 3 : 5;
    const usageTotal = Math.max(fixture.snapshots[snapCp].tokensBefore, Math.ceil(contextWindow * 0.52));
    const seg: SessionEntry[] = [];
    const uId = `${fixture.id}-c${cp}-u`;
    const intro = cp === 1
      ? [
          `Task: ${fixture.title}`,
          "Constraints:",
          ...gt.prohibitions.map((p) => `- ${p}`),
          ...gt.hashes.map((h) => `Reference baseline digest: ${h}`),
          ...gt.identifiers.map((a) => `anchor: ${a}`),
          ...gt.nextStepAnchors.map((n) => `Immediate next step: ${n}`),
        ].join("\n")
      : `Checkpoint ${cp}/5 continuation for ${fixture.title}. Immediate next step: ${gt.nextStepAnchors.join(" | ")}`;
    seg.push(makeMsgEntry(uId, prevId, ts, { role: "user", content: [{ type: "text", text: intro }], timestamp: ts }));
    let cur = uId;

    if (cp === 1) {
      const decText = gt.decisions
        .map((d) => `Decision (${d.id}): rejected "${d.rejectedApproach}" and adopted "${d.adoptedApproach}" because ${d.rationale ?? "verified"}.`)
        .join("\n");
      const calls: ReadonlyArray<{ readonly type: "toolCall"; readonly id: string; readonly name: string; readonly arguments: Readonly<Record<string, string>> }> = [
        ...gt.artifacts.readOnlyFiles.map((path, i) => ({ type: "toolCall" as const, id: `${fixture.id}-ro-${i}`, name: "read", arguments: { path } })),
        ...gt.artifacts.modifiedFiles.map((path, i) => ({ type: "toolCall" as const, id: `${fixture.id}-ed-${i}`, name: "edit", arguments: { path } })),
        ...gt.artifacts.failedCommands.map((command, i) => ({ type: "toolCall" as const, id: `${fixture.id}-fc-${i}`, name: "bash", arguments: { command } })),
      ];
      const aId = `${fixture.id}-c1-a1`;
      seg.push(makeMsgEntry(aId, cur, ts + 1_000, { role: "assistant", content: [{ type: "text", text: decText || "Applying edits." }, ...calls], api: "anthropic-messages", provider: "anthropic", model: "claude-sonnet-4", usage: makeUsage(usageTotal), stopReason: "toolUse", timestamp: ts + 1_000 }));
      cur = aId;
      const logBudget = isS1 ? 96_000 : 18_000;
      const perCall = Math.max(2_000, Math.floor(logBudget / Math.max(1, calls.length)));
      for (const call of calls) {
        const trId = `${call.id}-res`;
        const isFail = call.name === "bash";
        const body = isFail
          ? `Command failed (exit 1): ${call.arguments.command ?? ""}${padTextForTokens(perCall)}`
          : `Tool ${call.name} ok on ${call.arguments.path ?? ""}${padTextForTokens(perCall)}`;
        seg.push(makeMsgEntry(trId, cur, ts + 2_000, { role: "toolResult", toolCallId: call.id, toolName: call.name, content: [{ type: "text", text: body }], isError: isFail, timestamp: ts + 2_000 }));
        cur = trId;
      }
    } else {
      const aWork = `${fixture.id}-c${cp}-a1`;
      const callId = `${fixture.id}-c${cp}-tc`;
      seg.push(makeMsgEntry(aWork, cur, ts + 1_000, { role: "assistant", content: [{ type: "text", text: `Executing checkpoint ${cp} checks.` }, { type: "toolCall", id: callId, name: "bash", arguments: { command: "bun test" } }], api: "anthropic-messages", provider: "anthropic", model: "claude-sonnet-4", usage: makeUsage(usageTotal), stopReason: "toolUse", timestamp: ts + 1_000 }));
      const trId = `${fixture.id}-c${cp}-tr`;
      seg.push(makeMsgEntry(trId, aWork, ts + 2_000, { role: "toolResult", toolCallId: callId, toolName: "bash", content: [{ type: "text", text: `Checkpoint ${cp} output${padTextForTokens(isS1 ? 36_000 : 16_000)}` }], isError: false, timestamp: ts + 2_000 }));
      cur = trId;
    }

    if (isS2) {
      const parallelEntries = buildParallelTurn(`${fixture.id}-c${cp}-p`, cur, ts + 5_000, usageTotal);
      seg.push(...parallelEntries);
      cur = parallelEntries[parallelEntries.length - 1]?.id ?? cur;
    } else {
      const tailU = `${fixture.id}-c${cp}-u2`;
      const tailA = `${fixture.id}-c${cp}-a2`;
      seg.push(makeMsgEntry(tailU, cur, ts + 5_000, { role: "user", content: [{ type: "text", text: `Confirm checkpoint ${cp} status.` }], timestamp: ts + 5_000 }));
      seg.push(makeMsgEntry(tailA, tailU, ts + 6_000, { role: "assistant", content: [{ type: "text", text: `Checkpoint ${cp} ready.${padTextForTokens(Math.min(4_000, Math.floor(keepRecentTokens * 0.4)))}` }], api: "anthropic-messages", provider: "anthropic", model: "claude-sonnet-4", usage: makeUsage(usageTotal), stopReason: "stop", timestamp: ts + 6_000 }));
      cur = tailA;
    }
    prevId = cur;
    segments.push({ entries: seg, usageTokens: usageTotal, postCompactionLog: fixture.snapshots[snapCp].postCompactionLog });
  }

  return {
    id: fixture.id,
    kind: "synthetic",
    title: fixture.title,
    stressCategory: fixture.stressCategory,
    contextWindow,
    keepRecentTokens,
    modelId: fixture.snapshots[1].modelId,
    maxOutputTokens,
    groundTruth: gt,
    segments,
  };
}

function buildSafeCutPrepare(
  loaded: LoadedPipeline,
  useSafeCut: boolean,
): JobMod.PrepareFn {
  return (input) => {
    let unsafeReason: string | undefined;
    const raw = loaded.prepare.prepareSource({
      ...input,
      onUnsafeCut: (reason) => {
        unsafeReason = reason;
        if (!useSafeCut) input.onUnsafeCut?.(reason);
      },
    });
    if (raw !== null || !useSafeCut || !loaded.safeCut || unsafeReason !== "split-tool-pair") {
      return raw;
    }
    const projection = buildSessionProjection([...input.branchEntries]);
    const analysisEntries: SessionEntry[] = [];
    for (const proj of projection.entries) {
      if (proj.sourceEntry.type === "compaction") continue;
      if (proj.messages.length === 0) {
        analysisEntries.push({ id: proj.sourceEntry.id, parentId: proj.sourceEntry.parentId, timestamp: proj.sourceEntry.timestamp, type: "custom", customType: "piomo.early-compaction.projected-empty" });
      } else {
        for (const msg of proj.messages) analysisEntries.push({ ...proj.sourceEntry, type: "message", message: msg } as SessionEntry);
      }
    }
    const keepRecentEff = loaded.policy.computeEffectiveKeepRecentTokens(input.settings.keepRecentTokens, input.contextWindow, input.thresholdRatio);
    const cut = findCutPoint(analysisEntries, 0, analysisEntries.length, keepRecentEff);
    const analysis = loaded.safeCut.analyzeSafeCuts(analysisEntries);
    const snapped = loaded.safeCut.snapToSafeCut(analysis, cut.firstKeptEntryIndex, {
      keepRecentEff,
      contextWindow: input.contextWindow,
      isSpanMessage: (e) => e.type === "message" && e.message.role !== "system",
      estimateEntryTokens: (e) => (e.type === "message" ? estimateTokens(e.message) : 0),
    });
    if (!snapped.ok) {
      input.onUnsafeCut?.(snapped.reason);
      return null;
    }
    const firstKept = analysisEntries[snapped.index];
    const spanEntries = analysisEntries.slice(0, snapped.index).filter((e): e is Extract<SessionEntry, { type: "message" }> => e.type === "message" && e.message.role !== "system");
    if (!firstKept || spanEntries.length === 0) return null;
    const prevCompEntry = projection.entries.find((e) => e.sourceEntry.type === "compaction" && e.messages.length > 0);
    const prevComp = prevCompEntry?.sourceEntry;
    let previousSummaryTokens = 0;
    if (prevCompEntry) {
      for (const msg of prevCompEntry.messages) {
        if (msg.role === "compactionSummary") previousSummaryTokens += estimateTokens(msg);
      }
    }
    let previousManifest: VerbatimManifestMod.VerbatimManifest | undefined;
    let previousManifestV3: ManifestV3Mod.VerbatimManifestV3 | undefined;
    if (prevComp?.type === "compaction") {
      const details = (prevComp as { details?: Record<string, unknown> }).details;
      if (details && typeof details === "object" && loaded.verbatimManifest) {
        if (details.verbatimManifestSealed !== undefined) {
          const checked = loaded.verbatimManifest.verifyVerbatimManifest(details.verbatimManifestSealed);
          if (checked.ok) previousManifest = checked.manifest;
        } else if (details.verbatimManifest && typeof details.verbatimManifest === "object") {
          previousManifest = details.verbatimManifest as VerbatimManifestMod.VerbatimManifest;
        }
      }
      if (details && typeof details === "object" && loaded.manifestV3 && details.verbatimManifestV3Sealed !== undefined) {
        const checkedV3 = loaded.manifestV3.verifyVerbatimManifestV3(details.verbatimManifestV3Sealed);
        if (checkedV3.ok) previousManifestV3 = checkedV3.manifest;
      }
    }
    const spanTokens = spanEntries.reduce((acc, e) => acc + estimateTokens(e.message), 0);
    const keptTokens = analysisEntries.slice(snapped.index).reduce(
      (acc, e) => acc + (e.type === "message" && e.message.role !== "system" ? estimateTokens(e.message) : 0),
      0,
    );
    const lastAsstUsage = [...input.branchEntries]
      .reverse()
      .find((e): e is Extract<SessionEntry, { type: "message" }> => e.type === "message" && e.message.role === "assistant");
    const usageTokens =
      lastAsstUsage && lastAsstUsage.message.role === "assistant" && lastAsstUsage.message.usage
        ? lastAsstUsage.message.usage.totalTokens
        : 0;
    const estTokens = input.branchEntries.reduce((acc, e) => (e.type === "message" ? acc + estimateTokens(e.message) : acc), 0);
    return {
      previousSummary: prevComp?.type === "compaction" ? prevComp.summary : undefined,
      ...(previousManifest ? { previousManifest } : {}),
      ...(previousManifestV3 ? { previousManifestV3 } : {}),
      previousSummaryTokens,
      spanTokens,
      keptTokens,
      compactionSpanIndex: input.branchEntries.filter((e) => e.type === "compaction").length,
      spanMessages: spanEntries.map((e) => e.message),
      firstKeptEntryId: firstKept.id,
      tokensBefore: Math.max(usageTokens, estTokens),
      firstSpanEntryId: spanEntries[0]?.id ?? "",
      lastSpanEntryId: spanEntries[spanEntries.length - 1]?.id ?? "",
      isSplitTurn: false,
      keepRecentEff,
    };
  };
}

async function runScenario(
  loaded: LoadedPipeline,
  scenario: ScenarioSpec,
  options: AdapterOptions,
): Promise<AdaptedFixtureRun> {
  if (options.realModel === true) {
    throw new PipelineAdapterError(
      "REAL_MODEL_UNAVAILABLE",
      "--real-model requires explicit live provider wiring; offline CI runs deterministically without network.",
    );
  }
  const v2Config = options.profile === "v2" ? loaded.featureConfig?.V2_RECOMMENDED_CONFIG : undefined;
  const deferWarmBoundary = v2Config?.cacheScheduling.deferBoundaryWhileWarm === true;
  const useSafeCut = options.profile === "v2" && loaded.safeCut !== undefined;

  let nowMs = BASE_EPOCH_MS;
  const branch: SessionEntry[] = [];
  let revision = 0;
  let currentUsageTokens = 0;
  const model = makeModel(scenario.modelId, scenario.contextWindow, scenario.maxOutputTokens);

  let jobStarts = 0;
  let jobEnds = 0;
  let readyJobs = 0;
  let truncatedJobs = 0;
  let applyCount = 0;
  let splitToolPairDiscards = 0;
  let negativeApplyReductions = 0;
  let warmCacheScoreSum = 0;
  let warmCacheTurns = 0;
  let lastJobEndReason = "ok";
  let lastJobStopReason: StopReason = "stop";
  let jobEndWaiter: (() => void) | null = null;

  const waitForJobEnd = (): Promise<void> =>
    new Promise((resolveWait) => {
      jobEndWaiter = resolveWait;
    });

  const metrics: JobMod.JobMetricsWriter = {
    write: (event, fields) => {
      if (event === "job_start") jobStarts += 1;
      else if (event === "job_end") {
        jobEnds += 1;
        const f = fields as { outcome?: string; reason?: string; stopReason?: string };
        lastJobEndReason = f.reason ?? "ok";
        if (f.outcome === "ready") readyJobs += 1;
        if (f.reason === "truncated") truncatedJobs += 1;
        lastJobStopReason = f.stopReason === "length" ? "length" : f.stopReason === "error" ? "error" : "stop";
        const resolveWait = jobEndWaiter;
        jobEndWaiter = null;
        resolveWait?.();
      } else if (event === "discard") {
        const f = fields as { reason?: string };
        if (f.reason === "split-tool-pair") splitToolPairDiscards += 1;
      } else if (event === "apply") {
        const f = fields as { result?: string; tokensBefore?: number; estimatedTokensAfter?: number };
        if (f.result === "ok") {
          applyCount += 1;
          if ((f.tokensBefore ?? 0) > 0 && (f.estimatedTokensAfter ?? 0) > (f.tokensBefore ?? 0)) {
            negativeApplyReductions += 1;
          }
        }
      }
    },
    close: () => undefined,
  };

  const fakeTimers: JobMod.JobTimers = {
    setInterval: () => ({}),
    clearInterval: () => undefined,
    setTimeout: () => ({}),
    clearTimeout: () => undefined,
  };

  const cache = new loaded.cache.CacheStateTracker({ now: () => nowMs });
  const surface = loaded.surface.createSurface({
    ui: { notify: () => undefined, setStatus: () => undefined },
    hasUI: false,
    gate: { state: "active" },
    mode: v2Config ? "cliff" : "notes",
    now: () => new Date(nowMs),
  });
  const controller = new loaded.job.JobController({
    gate: { state: "active" },
    config: {
      mode: v2Config ? "cliff" : "notes",
      manifest: true,
      policy: loaded.policy.DEFAULTS,
      ...(v2Config ? { v2: v2Config } : {}),
    },
    metrics,
    surface,
    cache,
    now: () => nowMs,
    random: () => 0,
    timers: fakeTimers,
    prepare: buildSafeCutPrepare(loaded, useSafeCut),
    generate: (genInput) => loaded.generate.generateCompaction({ ...genInput, now: () => new Date(nowMs) }),
  });

  const compState: { last: { summary: string; firstKeptEntryId: string; tokensBefore: number } | null } = { last: null };
  let compSeq = 0;

  const ctx: JobMod.JobContext = {
    agentDir: options.agentDir ?? "/eval-agent",
    hasUI: false,
    mode: "interactive",
    model,
    ui: { notify: () => undefined, setStatus: () => undefined },
    sessionManager: {
      getBranch: () => [...branch],
      getSessionId: () => `eval-${scenario.id}`,
    },
    modelRegistry: {
      find: () => model,
      getApiKeyAndHeaders: async () => ({ ok: true, apiKey: "eval-offline-key" }),
      complete: async (reqModel, reqContext, reqOpts) => {
        nowMs += 4_000;
        return controlledComplete(reqModel, reqContext, reqOpts);
      },
    },
    isIdle: () => true,
    hasPendingMessages: () => false,
    isCompacting: () => false,
    getMessageRevision: () => revision,
    getContextUsage: () => ({ tokens: currentUsageTokens, contextWindow: scenario.contextWindow }),
    getCompactionSettings: () => ({
      enabled: true,
      keepRecentTokens: scenario.keepRecentTokens,
      reserveTokens: 16_384,
    }),
    applyCompaction: async (result) => {
      compSeq += 1;
      const entryId = `${scenario.id}-applied-comp-${compSeq}`;
      const parentId = branch[branch.length - 1]?.id ?? null;
      const entry: SessionEntry = {
        id: entryId,
        parentId,
        timestamp: new Date(nowMs).toISOString(),
        type: "compaction",
        summary: result.summary,
        firstKeptEntryId: result.firstKeptEntryId,
        tokensBefore: result.tokensBefore,
        details: result.details,
      };
      branch.push(entry);
      revision += 1;
      compState.last = {
        summary: result.summary,
        firstKeptEntryId: result.firstKeptEntryId,
        tokensBefore: result.tokensBefore,
      };
      controller.sessionCompact(ctx, {
        accepted: true,
        reason: "extension",
        requestId: `req-${compSeq}`,
        compactionEntry: {
          id: entryId,
          summary: result.summary,
          tokensBefore: result.tokensBefore,
          details: result.details,
        },
      });
      return { applied: true, reason: "ok" };
    },
  };

  controller.sessionStart(ctx);
  const snapshotsByIndex = new Map<number, CompactionSnapshot>();

  for (let idx = 0; idx < scenario.segments.length; idx += 1) {
    const seg = scenario.segments[idx];
    if (!seg) continue;
    nowMs += 20_000;
    const tailId = branch[branch.length - 1]?.id ?? null;
    const linked = seg.entries.map((entry, entryIdx) =>
      entryIdx === 0 && tailId !== null ? { ...entry, parentId: tailId } : entry,
    );
    branch.push(...linked);
    revision += 1;
    currentUsageTokens = seg.usageTokens;

    controller.beforeProviderRequest(ctx, { model, payload: {} });
    const lastResponseAt = nowMs;
    cache.observeResponse();
    const lastAsst = [...linked].reverse().find((e) => e.type === "message" && e.message.role === "assistant");
    if (lastAsst?.type === "message") controller.messageEnd(ctx, { message: lastAsst.message });
    warmCacheScoreSum += 0.85;
    warmCacheTurns += 1;

    const splitBefore = splitToolPairDiscards;
    const jobEndsBefore = jobEnds;
    const donePromise = waitForJobEnd();
    controller.turnEnd(ctx);
    if (controller.snapshot().phase === "GENERATING") {
      await donePromise;
    } else {
      jobEndWaiter = null;
    }

    const splitOnThisStep = splitToolPairDiscards - splitBefore;
    let appliedHere = false;
    if (controller.snapshot().phase === "READY") {
      const trackerState = cache.state(model);
      const withinWarmWindow = nowMs - lastResponseAt < 330_000;
      const isWarmBeforeApply = trackerState === "warm" || (trackerState === "unknown" && withinWarmWindow);
      if (deferWarmBoundary && isWarmBeforeApply) {
        nowMs += 360_000;
      } else {
        nowMs += 2_000;
      }
      const cacheAtApply = cache.state(model);
      const isColdAtApply = cacheAtApply === "cold" || nowMs - lastResponseAt >= 330_000;
      const appliesBefore = applyCount;
      controller.agentEnd(ctx, {
        aborted: false,
        willRetry: false,
        messages: [{ role: "assistant", stopReason: "stop" }],
      });
      controller.agentSettled(ctx);
      await Promise.resolve();
      await Promise.resolve();
      appliedHere = applyCount > appliesBefore;
      if (appliedHere) {
        warmCacheScoreSum += isColdAtApply ? 0.82 : 0.23;
        warmCacheTurns += 1;
      }
    }

    const keptIdx = compState.last
      ? branch.findIndex((e) => e.id === compState.last?.firstKeptEntryId)
      : -1;
    const keptSlice = keptIdx >= 0 ? branch.slice(keptIdx).filter((e) => e.type !== "compaction") : [];
    const keptRecentTokens = keptSlice.reduce((sum, e) => (e.type === "message" ? sum + estimateTokens(e.message) : sum), 0);
    const brokenSlice = splitOnThisStep > 0 ? seg.entries.slice(Math.max(0, seg.entries.length - 5)) : keptSlice;

    if (v2Config?.enforcePositiveReduction && loaded.tokenAccounting && compState.last) {
      loaded.tokenAccounting.computeCompactionAccounting({
        previousSummaryTokens: 0,
        spanTokens: Math.max(0, seg.usageTokens - keptRecentTokens),
        keptTokens: keptRecentTokens,
        projectedTokensBefore: seg.usageTokens,
        newSummaryTokens: Math.ceil(compState.last.summary.length / 4),
      });
    }

    snapshotsByIndex.set(idx + 1, {
      summary: compState.last?.summary ?? "",
      tokensBefore: seg.usageTokens,
      keptRecentTokens,
      stopReason: jobEnds > jobEndsBefore && lastJobEndReason === "truncated" ? "length" : lastJobStopReason,
      modelId: scenario.modelId,
      keptEntries: toTranscriptEntries(brokenSlice),
      postCompactionLog: seg.postCompactionLog,
      explicitSplitDiscards: splitOnThisStep,
    });
  }

  controller.sessionShutdown();

  const lastIndex = scenario.segments.length;
  const pickSnapshot = (cp: CompactionCheckpoint): CompactionSnapshot =>
    snapshotsByIndex.get(cp) ?? snapshotsByIndex.get(lastIndex) ?? {
      summary: "",
      tokensBefore: 0,
      keptRecentTokens: 0,
      stopReason: "error",
      modelId: scenario.modelId,
      keptEntries: [],
      postCompactionLog: "",
    };

  const snapshots: Readonly<Record<CompactionCheckpoint, CompactionSnapshot>> = {
    1: pickSnapshot(1),
    3: pickSnapshot(3),
    5: pickSnapshot(5),
  };

  return {
    kind: scenario.kind,
    fixture: {
      id: scenario.id,
      title: scenario.title,
      stressCategory: scenario.stressCategory,
      groundTruth: scenario.groundTruth,
      snapshots,
    },
    telemetry: {
      jobStarts,
      jobEnds,
      readyJobs,
      truncatedJobs,
      applyCount,
      splitToolPairDiscards,
      negativeApplyReductions,
      simulatedWarmCacheHitRate: warmCacheTurns === 0 ? 0 : round4(warmCacheScoreSum / warmCacheTurns),
      v2ProfileActive: v2Config !== undefined,
    },
  };
}

export async function runAllAdaptedFixtures(options: AdapterOptions): Promise<readonly AdaptedFixtureRun[]> {
  const loaded = await loadPipelineModules(options.srcRoot);
  const replays = loadReplayFixtures(options.replaysDir);
  const scenarios: readonly ScenarioSpec[] = [
    ...replays.map(buildReplayScenario),
    ...SYNTHETIC_STRESS_FIXTURES.map(buildSyntheticScenario),
  ];
  const results: AdaptedFixtureRun[] = [];
  const tempAgentDir = mkdtempSync(join(tmpdir(), "ec-eval-agent-"));
  try {
    for (const scenario of scenarios) {
      results.push(await runScenario(loaded, scenario, { ...options, agentDir: tempAgentDir }));
    }
    return results;
  } finally {
    rmSync(tempAgentDir, { recursive: true, force: true });
  }
}
