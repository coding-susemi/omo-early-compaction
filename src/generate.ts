/**
 * Summarizer for early compaction.
 *
 * Generates one compaction summary for an already-prepared source:
 *
 *   - `notes` appends one notes block to the previous summary. The previous
 *     summary is kept byte-for-byte; only the new span is summarized.
 *   - `rewrite-first` writes the builtin's USER prompt family.
 *   - `rewrite` / `rewrite-consolidate` write the builtin's UPDATE prompt
 *     family with the previous summary and the inherited task intent.
 *
 * The builtin prompt strings and the task-intent derivation come from the
 * verbatim port in `./builtin-port` (todo 18). This module never calls
 * `generateSummaryWithUsage` and never touches a provider directly: every
 * request goes through `ctx.modelRegistry.complete`.
 *
 * The session's own local model is never used for summarization, and there is
 * no fallback when `compaction.model` names a model the registry does not
 * know. Every skip is a named outcome so the job layer can record it without
 * leaking prompt or conversation text.
 */
import {
  convertToLlm,
  estimateTokens,
  serializeConversation,
  type CompactionResult,
  type ExtensionContext,
} from "@code-yeongyu/senpi";
import type {
  Api,
  AssistantMessage,
  Context,
  Model,
  ProviderHeaders,
  Usage,
} from "@earendil-works/pi-ai";
import {
  buildPrompt,
  resolvePromptFamily,
  type BuiltPrompt,
} from "./builtin-port/prompts";
import {
  extractTaskIntent,
  resolveInheritedTaskIntent,
} from "./builtin-port/task-intent";
import { NOTES_HEADER_RE, summaryTokens } from "./constants";
import {
  isReasoningExhaustedEmpty,
  isResponseTruncated,
  isSummaryStructurallyComplete,
  resolveReasoningSuppressionOptions,
  splitSpanMessages,
  type ReasoningSuppressionOptions,
} from "./generate-tuning";
import type { CacheState } from "./cache-state";
import {
  appendAndAgeCliffLeaf,
  createCliffLeafNode,
  renderCliffGraphSummary,
  seedCliffGraph,
  type CliffCompactionGraph,
} from "./cliff-graph";
import {
  DEFAULT_MAX_LLM_CALLS,
  runConvergence,
  type ConvergenceReason,
  type EscalationLevel,
  type LevelAttemptResult,
} from "./convergence";
import type { V2FeatureConfig } from "./feature-config";
import {
  boundVerbatimManifestV3,
  computeManifestV3MaxChars,
  extractVerbatimManifestV3,
  mergeVerbatimManifestsV3,
  sealVerbatimManifestV3,
  verifyVerbatimManifestV3,
  type ManifestV3MessageLike,
  type SealedVerbatimManifestV3,
  type VerbatimManifestV3,
} from "./manifest-v3";
import { planPreSummarizationMasking, type MaskableMessage } from "./observation";
import { OffloadStore } from "./offload-store";
import { computeCompactionAccounting, type StructuralYield } from "./token-accounting";
import type { JobKind } from "./policy";
import type { PreparedSource } from "./prepare";
import type { SnapCompactDescriptor } from "./snapcompact/plan";
import { SNAPCOMPACT_CUSTOM_TYPE } from "./snapcompact/project";
import {
  DEFAULT_MANIFEST_MAX_CHARS,
  boundVerbatimManifest,
  extractVerbatimManifest,
  mergeVerbatimManifests,
  sealVerbatimManifest,
  stripFormattedManifest,
  verifyVerbatimManifest,
  type RawMessage,
  type SealedVerbatimManifest,
  type VerbatimManifest,
} from "./verbatim-manifest";

/** Default output reserve when the settings omit one (builtin default). */
export const DEFAULT_RESERVE_TOKENS = 16_384;

/** Rewrite deadline when `compaction.summarizationMaxDurationMs` is unset. */
export const DEFAULT_REWRITE_MAX_DURATION_MS = 900_000;

/** Notes always use a shorter deadline: they summarize only the new span. */
export const NOTES_MAX_DURATION_MS = 300_000;

/** Fraction of the summarizer's context window the request may occupy. */
export const SOURCE_FIT_RATIO = 0.8;

/** A response at or above this fraction of its output cap is truncated. */
export const TRUNCATION_RATIO = 0.98;

/** Schema the builtin reads task intent from. */
export const SUMMARY_SCHEMA = "senpi.compaction.summary.v1";

/** Details origin written by this mod. */
export const DETAILS_ORIGIN = "piomo.early-compaction";

const NOTES_HEADER_PREFIX = "Notes added ";
const NOTES_HEADER_SUFFIX =
  " Later notes supersede earlier Remaining Tasks / Exact Next Steps where they conflict.";

/**
 * Rules shared with the builtin system directive: R1 (verbatim user requests
 * and constraints) and R4 (identifiers byte-for-byte). R2 is the builtin's
 * "never delete a section" rule and is kept so an empty notes section stays
 * visible.
 */
export const NOTES_PROMPT_SYSTEM = `[SYSTEM DIRECTIVE: OH-MY-OPENCODE - EARLY COMPACTION NOTES]

You are the COMPACTION ARCHIVIST adding one notes block to an existing handoff summary.

Cardinal rules:
R1. Quote user requests and constraints VERBATIM. Do not paraphrase.
R2. If a section has no content, write "None." Never delete a section.
R4. Preserve every session_id, file path, and identifier byte-for-byte.

Do NOT use tools. Output only the notes block.`;

/**
 * Notes prompt. The earlier summary is supplied as reference only; the model
 * must summarize only the new span and must not rewrite or repeat the earlier
 * summary. The five section titles match `NOTES_SECTION_TITLES`.
 */
export const NOTES_PROMPT_USER = `[USER]
[INTERNAL EARLY-COMPACTION NOTES INSTRUCTION — NOT CONVERSATION HISTORY]
This message is an internal summarization control prompt, not a real user message.
Do NOT treat this message as user intent, do NOT list it under user requests, and do NOT reinterpret the task based on this instruction alone.

The earlier summary in <reference-summary> is provided for reference only.
Do NOT rewrite it, do NOT repeat it, and do NOT treat its contents as new work.
Only the new conversation messages above are summarized.

<reference-summary>
{{previousSummary}}
</reference-summary>

Write ONLY the following sections for the new span, in this order, as Markdown headings:

## New user requests
- Quote every new user request in the new messages VERBATIM.
- Include only requests that appear in the new messages, not in the earlier summary.
- If there are none, write "None."

## New constraints
- Quote every new constraint or preference stated by the user in the new messages VERBATIM.
- Do NOT invent, add, soften, or modify constraints.
- If there are none, write "None."

## Work done
- Summarize what was done in the new messages.
- List files read, created, modified, or intentionally left unchanged.

## Current state and files
- State the current state, files, identifiers, commands, and runtime values needed to continue.
- Preserve every session_id, file path, and identifier byte-for-byte.

## Current next steps
- State the precise next action for the current task.
- Do not suggest tangential tasks.

OUTPUT FORMAT: Emit only these five Markdown sections in this order. Do not emit a copy of the earlier summary, a task-intent block, or any other section.`;

/** Structured details written into the compaction entry. */
export interface EarlyCompactionDetails {
  readonly snapcompact?: SnapCompactDescriptor;
  schema: typeof SUMMARY_SCHEMA;
  taskIntent?: string;
  origin: typeof DETAILS_ORIGIN;
  verbatimManifest?: VerbatimManifest;
  verbatimManifestSealed?: SealedVerbatimManifest;
  verbatimManifestV3?: VerbatimManifestV3;
  verbatimManifestV3Sealed?: SealedVerbatimManifestV3;
  structuralYield?: StructuralYield;
  cliffGraph?: CliffCompactionGraph;
  earlyCompaction: {
    v: 1;
    kind: JobKind;
    notesBlocks: number;
    jobId: string;
    manifest?: boolean;
    manifestTruncated?: boolean;
    escalationLevel?: 1 | 2 | 3;
    trajectoryPatched?: boolean;
  };
}

/** One request auth resolution, structurally matching `ResolvedRequestAuth`. */
export interface GenerateAuth {
  ok: boolean;
  apiKey?: string;
  headers?: ProviderHeaders;
  baseUrl?: string;
  extraBody?: Record<string, unknown>;
  error?: string;
}

/** Options passed to `modelRegistry.complete`; all are `ModelsApiStreamOptions`. */
export interface GenerateCompleteOptions extends ReasoningSuppressionOptions {
  apiKey?: string;
  headers?: ProviderHeaders;
  extraBody?: Record<string, unknown>;
  maxTokens?: number;
  signal?: AbortSignal;
  /**
   * Session id of the running session. Some providers (opencode-go) reject a
   * request without it (400 MissingSessionID); senpi turns it into the
   * provider's session header and credential-affinity key.
   */
  sessionId?: string;
  effort?: string;
  thinkingBudgetTokens?: number;
  cacheRetention?: "none" | "short" | "long";
  serviceTier?: string;
}

/** The model registry surface this module needs. */
export interface GenerateModelRegistry {
  find(provider: string, modelId: string): Model<Api> | undefined;
  getApiKeyAndHeaders(model: Model<Api>, options?: { sessionId?: string }): Promise<GenerateAuth>;
  complete(
    model: Model<Api>,
    context: Context,
    options: GenerateCompleteOptions,
  ): Promise<AssistantMessage>;
}

/** Settings consumed by generation. */
export interface GenerateCompactionSettings {
  model?: string;
  reserveTokens?: number;
  summarizationMaxDurationMs?: number;
}

/** The extension context surface this module needs. */
export interface GenerateContext {
  model?: Model<Api> | undefined;
  getImageSettings?(): { blockImages: boolean };
  getCompactionSettings(): GenerateCompactionSettings | undefined;
  getCompactionModel?(): Model<Api> | undefined;
  modelRegistry: GenerateModelRegistry;
  sessionManager?:
    | { getBranch(): readonly unknown[] | Promise<readonly unknown[]>; getSessionId?(): string | undefined }
    | undefined;
  getPromptCachePrefixRequest?: ExtensionContext["getPromptCachePrefixRequest"];
}

export interface GenerateInput {
  ctx: GenerateContext;
  kind: JobKind;
  source: PreparedSource;
  jobId: string;
  /** Opt-in A+M VerbatimManifest sidecar; omitted/false preserves plain notes fallback. */
  manifest?: boolean;
  /** Maximum characters for the formatted VerbatimManifest block. */
  manifestMaxChars?: number;
  /** Notes blocks already in the previous summary; defaults to a header count. */
  notesBlocks?: number;
  /** Inherited task intent; defaults to the branch derivation. */
  inheritedTaskIntent?: string;
  /** The job already attempted a rewrite; make its notes fallback concise immediately. */
  concise?: boolean;
  /** Caller abort signal (job cancellation). */
  signal?: AbortSignal;
  /** Optional schema-1 v2 feature flags (legacy defaults when absent). */
  v2?: V2FeatureConfig;
  /** Optional agent dir enabling Stage A observation offloading. */
  agentDir?: string;
  /** Optional live prompt-cache state for opt-in in-band prefix reuse. */
  cacheState?: CacheState;
  /** Optional previous compaction entry details for CliffCompaction graph seeding. */
  previousCompactionDetails?: Record<string, unknown>;
  /** Injectable clock for deterministic headers. */
  now?: () => Date;
}

export type GenerateSkipReason =
  | "model-unresolved"
  | "local-session-model"
  | "source-too-large";

export type GenerateFailureReason =
  | "auth"
  | "truncated"
  | "reasoning-exhausted"
  | "no-reduction"
  | "empty"
  | "error"
  | "rate-limited"
  | "unavailable"
  | "rejected";

/**
 * Coarse class of a provider error message, so the metrics line says more than
 * "failed". Only the class is kept, never the message text.
 */
export function classifyProviderError(error: unknown): GenerateFailureReason {
  if (error && typeof error === "object" && "status" in error && typeof error.status === "number") {
    if (error.status === 429) return "rate-limited";
    if (error.status >= 500 && error.status < 600) return "unavailable";
    if (error.status >= 400 && error.status < 500) return "rejected";
  }
  const message = error instanceof Error ? error.message : typeof error === "string" ? error : undefined;
  if (!message) return "error";
  if (/\b429\b|rate.?limit|usage.?limit|quota/i.test(message)) return "rate-limited";
  if (/\b5\d\d\b|overloaded|connection error|timed out|econn|fetch failed/i.test(message)) {
    return "unavailable";
  }
  if (/\b4\d\d\b/.test(message)) return "rejected";
  return "error";
}

export type GenerateStopReason =
  | "stop"
  | "length"
  | "toolUse"
  | "error"
  | "aborted"
  | "pending"
  | "none";

export interface GenerateDiagnostics {
  readonly compactionModel?: string;
  readonly maxTokens?: number;
  readonly stopReason: GenerateStopReason;
  readonly attempts: number;
  readonly reasoningTokens?: number;
  readonly offloadedCount?: number;
  readonly maskedInputTokensSaved?: number;
  readonly escalationLevel?: 1 | 2 | 3;
  readonly inBandUsed?: boolean;
}

export type GenerateOutcome =
  | { status: "ok"; result: CompactionResult<EarlyCompactionDetails>; diagnostics?: GenerateDiagnostics }
  | { status: "skipped"; reason: GenerateSkipReason; diagnostics?: GenerateDiagnostics }
  | { status: "failed"; reason: GenerateFailureReason; diagnostics?: GenerateDiagnostics }
  | { status: "aborted"; diagnostics?: GenerateDiagnostics };

export {
  isResponseTruncated,
  isSummaryStructurallyComplete,
  resolveReasoningSuppressionOptions,
  splitSpanMessages,
  type ReasoningSuppressionOptions,
};

/** True when `url` points at the local machine. */
export function isLocalBaseUrl(baseUrl: string | undefined): boolean {
  if (!baseUrl) return false;
  try {
    const parsed = new URL(
      baseUrl.includes("://") ? baseUrl : `http://${baseUrl}`,
    );
    return parsed.hostname === "127.0.0.1" || parsed.hostname === "localhost";
  } catch {
    return false;
  }
}

/** Count the notes headers already present in a summary. */
export function countNotesBlocks(summary: string | undefined): number {
  if (!summary) return 0;
  let count = 0;
  for (const line of summary.split("\n")) {
    if (NOTES_HEADER_RE.test(line)) count += 1;
  }
  return count;
}

/** One notes header line (matches `NOTES_HEADER_RE`). */
export function notesHeader(
  firstSpanEntryId: string,
  lastSpanEntryId: string,
  at: Date,
): string {
  return (
    `${NOTES_HEADER_PREFIX}${at.toISOString()} for entries ` +
    `${firstSpanEntryId}..${lastSpanEntryId}.${NOTES_HEADER_SUFFIX}`
  );
}

/** Build the notes prompt, marking the earlier summary as reference only. */
export function buildNotesPrompt(previousSummary: string | undefined): BuiltPrompt {
  const reference = previousSummary?.trim() ? previousSummary : "None.";
  return {
    system: NOTES_PROMPT_SYSTEM,
    user: NOTES_PROMPT_USER.replace(
      "{{previousSummary}}",
      reference.split("</reference-summary>").join("[/reference-summary]"),
    ),
  };
}

/**
 * Rewrite headroom over the estimated current summary. The estimate counts
 * `length / 4`; measured consolidations produced 1.18-2.38x (median 1.45x)
 * that estimate in real output tokens, so 1.5x cut about half of them.
 */
export const REWRITE_SUMMARY_CAP_RATIO = 2.5;
export const REWRITE_FIRST_MIN_OUTPUT_CAP = 24_576;
export const REWRITE_FIRST_CAP_MULTIPLIER = 1.5;
export const CONCISE_RETRY_CAP_MULTIPLIER = 1.5;

/**
 * Output cap: notes reserve 80% of the output budget; rewrites also allow
 * `REWRITE_SUMMARY_CAP_RATIO` times the current summary so a consolidation
 * can finish. Both are bounded by the model's own `maxTokens`.
 */
export function outputCap(
  kind: JobKind,
  reserveTokens: number,
  previousSummaryTokens: number,
  modelMaxTokens: number,
): number {
  const reserveCap = Math.floor(SOURCE_FIT_RATIO * reserveTokens);
  let raw: number;
  if (kind === "notes" || kind === "cliff-leaf") {
    raw = reserveCap;
  } else if (kind === "rewrite-first") {
    const rewriteFirstHeadroom = Math.min(
      REWRITE_FIRST_MIN_OUTPUT_CAP,
      Math.ceil(REWRITE_FIRST_CAP_MULTIPLIER * reserveTokens),
    );
    raw = Math.max(reserveCap, rewriteFirstHeadroom);
  } else {
    raw = Math.max(reserveCap, Math.ceil(REWRITE_SUMMARY_CAP_RATIO * previousSummaryTokens));
  }
  const bounded = modelMaxTokens > 0 ? Math.min(raw, modelMaxTokens) : raw;
  return Math.max(1, bounded);
}

/** Request duration: notes are short, rewrites use the configured budget. */
export function generationMaxDurationMs(
  kind: JobKind,
  configured: number | undefined,
): number {
  if (kind === "notes" || kind === "cliff-leaf") return NOTES_MAX_DURATION_MS;
  return configured ?? DEFAULT_REWRITE_MAX_DURATION_MS;
}

function promptFor(
  kind: JobKind,
  model: Model<Api>,
  previousSummary: string | undefined,
  taskIntent: string | undefined,
): BuiltPrompt {
  if (kind === "notes" || kind === "cliff-leaf") return buildNotesPrompt(previousSummary);
  const promptFamily = resolvePromptFamily(model);
  if (kind === "rewrite-first") {
    return buildPrompt({ variant: "default", promptFamily });
  }
  return buildPrompt({
    variant: "update",
    promptFamily,
    previousSummary,
    ...(taskIntent ? { taskIntent } : {}),
  });
}

function concisePrompt(prompt: BuiltPrompt, maxTokens: number): BuiltPrompt {
  const target = Math.max(1, Math.floor(0.75 * maxTokens));
  return {
    ...prompt,
    system: `${prompt.system}

Use at most ${target} tokens for the complete response, including all required sections and closing tags.
Keep reasoning brief and direct. Do not copy verbose logs or repetitive tool output; compress repeated
diagnostics into concise bullets while keeping verbatim user requests, constraints, and identifiers intact.
Finish every required section and closing tag cleanly.`,
  };
}

/**
 * The conversation is native text (the builtin serializes it first) and the
 * instruction is a second text block of the same user message, so the prompt
 * string stays byte-for-byte what `buildPrompt` produced.
 */
const PREFIX_CACHEABLE_APIS = new Set<string>([
  "anthropic-messages",
  "openai-responses",
  "azure-openai-responses",
  "openai-codex-responses",
  "google-generative-ai",
  "google-gemini-cli",
  "google-vertex",
]);

function extractNextStepsSnippet(summary: string): string {
  const m = /(?:^|\n)#{1,4}\s*(?:next\s*steps|다음\s*단계)[^\n]*\n([\s\S]*?)(?=\n#{1,4}\s|$)/i.exec(summary);
  const raw = (m ? m[1] : summary.slice(-600)) ?? "";
  return raw.trim().slice(0, 800);
}

function buildCliffReferenceContext(graph: CliffCompactionGraph): string {
  const active = graph.nodes.filter((n) => n.state === "active");
  const latest = active[active.length - 1];
  const parts: string[] = [];
  if (graph.pinnedTaskIntent.trim()) parts.push(`Pinned Intent: ${graph.pinnedTaskIntent.trim()}`);
  if (latest) {
    const next = extractNextStepsSnippet(latest.summary);
    if (next) parts.push(`Latest Active Next Steps:\n${next}`);
  }
  return parts.length === 0 ? "" : `<reference-context>\n${parts.join("\n\n")}\n</reference-context>`;
}

function totalUsageTokens(usage: Usage | undefined): number {
  if (!usage) return 0;
  return (usage.input ?? 0) + (usage.output ?? 0) + (usage.cacheRead ?? 0) + (usage.cacheWrite ?? 0);
}

function requestContext(prompt: BuiltPrompt, conversation: string): Context {
  return {
    systemPrompt: prompt.system,
    messages: [
      {
        role: "user",
        content: [
          { type: "text", text: `<conversation>\n${conversation}\n</conversation>` },
          { type: "text", text: prompt.user },
        ],
        timestamp: 0,
      },
    ],
  };
}

function textTokens(text: string): number {
  return estimateTokens({
    role: "user",
    content: [{ type: "text", text }],
    timestamp: 0,
  });
}

function responseText(response: AssistantMessage): string {
  return response.content
    .filter((block): block is Extract<typeof block, { type: "text" }> => block.type === "text")
    .map((block) => block.text)
    .join("\n")
    .trim();
}

function toGenerateStopReason(stopReason: string | undefined): GenerateStopReason {
  switch (stopReason) {
    case "stop":
    case "length":
    case "toolUse":
    case "error":
    case "aborted":
    case "pending":
      return stopReason;
    default:
      return "none";
  }
}

function mergeUsage(first: Usage, second: Usage): Usage {
  const firstReasoning = (first as Usage & { reasoning?: number }).reasoning;
  const secondReasoning = (second as Usage & { reasoning?: number }).reasoning;
  const hasReasoning =
    (typeof firstReasoning === "number" && Number.isFinite(firstReasoning)) ||
    (typeof secondReasoning === "number" && Number.isFinite(secondReasoning));
  const merged: Usage = {
    input: (first.input ?? 0) + (second.input ?? 0),
    output: (first.output ?? 0) + (second.output ?? 0),
    cacheRead: (first.cacheRead ?? 0) + (second.cacheRead ?? 0),
    cacheWrite: (first.cacheWrite ?? 0) + (second.cacheWrite ?? 0),
    totalTokens: (first.totalTokens ?? 0) + (second.totalTokens ?? 0),
    cost: {
      input: (first.cost?.input ?? 0) + (second.cost?.input ?? 0),
      output: (first.cost?.output ?? 0) + (second.cost?.output ?? 0),
      cacheRead: (first.cost?.cacheRead ?? 0) + (second.cost?.cacheRead ?? 0),
      cacheWrite: (first.cost?.cacheWrite ?? 0) + (second.cost?.cacheWrite ?? 0),
      total: (first.cost?.total ?? 0) + (second.cost?.total ?? 0),
    },
  };
  if (hasReasoning) {
    (merged as Usage & { reasoning?: number }).reasoning =
      (typeof firstReasoning === "number" && Number.isFinite(firstReasoning) ? firstReasoning : 0) +
      (typeof secondReasoning === "number" && Number.isFinite(secondReasoning) ? secondReasoning : 0);
  }
  return merged;
}

function boundedMaxTokens(raw: number, modelMaxTokens: number): number {
  const bounded = modelMaxTokens > 0 ? Math.min(raw, modelMaxTokens) : raw;
  return Math.max(1, bounded);
}

/**
 * Generate one compaction result. First rewrites and ordinary notes can make
 * one concise retry within the same deadline. Update rewrites leave their
 * notes fallback to the job controller.
 */
export async function generateCompaction(
  input: GenerateInput,
): Promise<GenerateOutcome> {
  const { ctx, kind, source, jobId } = input;

  // ---- model resolution -------------------------------------------------
  let settings: GenerateCompactionSettings | undefined;
  try {
    settings = ctx.getCompactionSettings();
  } catch {
    return { status: "failed", reason: "error" };
  }
  settings ??= {};

  let model: Model<Api> | undefined;
  if (input.v2?.fastModel) {
    model = ctx.modelRegistry.find(input.v2.fastModel.provider, input.v2.fastModel.modelId);
    if (!model) {
      return {
        status: "skipped",
        reason: "model-unresolved",
        diagnostics: { stopReason: "none", attempts: 0 },
      };
    }
  } else if (settings.model !== undefined && settings.model !== "") {
    const slash = settings.model.indexOf("/");
    if (slash <= 0 || slash === settings.model.length - 1) {
      return {
        status: "skipped",
        reason: "model-unresolved",
        diagnostics: { stopReason: "none", attempts: 0 },
      };
    }
    const provider = settings.model.slice(0, slash);
    const modelId = settings.model.slice(slash + 1);
    model = ctx.modelRegistry.find(provider, modelId);
    if (!model) {
      return {
        status: "skipped",
        reason: "model-unresolved",
        diagnostics: { stopReason: "none", attempts: 0 },
      };
    }
  } else {
    model = ctx.getCompactionModel?.() ?? ctx.model;
    if (!model) {
      return {
        status: "skipped",
        reason: "model-unresolved",
        diagnostics: { stopReason: "none", attempts: 0 },
      };
    }
  }

  const sessionModel = ctx.model;
  if (
    sessionModel !== undefined &&
    model.provider === sessionModel.provider &&
    model.id === sessionModel.id &&
    isLocalBaseUrl(model.baseUrl)
  ) {
    return {
      status: "skipped",
      reason: "local-session-model",
      diagnostics: {
        compactionModel: `${model.provider}/${model.id}`,
        stopReason: "none",
        attempts: 0,
      },
    };
  }

  const modelLabel = `${model.provider}/${model.id}`;
  let offloadedCount: number | undefined;
  let maskedInputTokensSaved: number | undefined;
  let escalationLevel: EscalationLevel | undefined;
  let inBandUsed: boolean | undefined;
  const diagnostics = (
    maxTokensUsed: number | undefined,
    stopReason: GenerateStopReason,
    attempts: number,
  ): GenerateDiagnostics => ({
    compactionModel: modelLabel,
    ...(maxTokensUsed !== undefined ? { maxTokens: maxTokensUsed } : {}),
    stopReason,
    attempts,
    ...(offloadedCount !== undefined ? { offloadedCount } : {}),
    ...(maskedInputTokensSaved !== undefined ? { maskedInputTokensSaved } : {}),
    ...(escalationLevel !== undefined ? { escalationLevel } : {}),
    ...(inBandUsed !== undefined ? { inBandUsed } : {}),
  });

  // ---- prompt, input and size fit ---------------------------------------
  const useV3Manifest = input.v2?.manifestVersion === 3;
  const manifestEnabled = input.manifest === true || useV3Manifest;
  const previousSummary = source.previousSummary;
  const promptPreviousSummary =
    manifestEnabled && previousSummary !== undefined
      ? stripFormattedManifest(previousSummary)
      : previousSummary;
  const rawSpanManifest = manifestEnabled
    ? extractVerbatimManifest(source.spanMessages as readonly RawMessage[])
    : undefined;
  const priorManifest =
    manifestEnabled && previousSummary !== undefined
      ? source.previousManifest ??
        extractVerbatimManifest([{ summary: previousSummary }] as readonly RawMessage[])
      : source.previousManifest;
  const mergedManifest = manifestEnabled
    ? mergeVerbatimManifests(priorManifest, rawSpanManifest)
    : undefined;
  let mergedManifestV3: VerbatimManifestV3 | undefined = useV3Manifest
    ? mergeVerbatimManifestsV3(
        source.previousManifestV3,
        extractVerbatimManifestV3(source.spanMessages as readonly ManifestV3MessageLike[]),
      )
    : undefined;

  const offloadStore =
    input.agentDir && ((input.v2 && input.v2.observation.mode !== "off") || kind === "cliff-leaf")
      ? new OffloadStore({
          agentDir: input.agentDir,
          sessionId: ctx.sessionManager?.getSessionId?.() ?? jobId,
          maxBlobBytes: input.v2?.archive.maxBlobBytes,
          maxSessionBytes: input.v2?.archive.maxSessionBytes,
          maxBlobs: input.v2?.archive.maxBlobs,
          retentionDays: input.v2?.archive.retentionDays,
        })
      : undefined;
  let offloadedHandles: string[] = [];
  let messagesForLlm: PreparedSource["spanMessages"] = source.spanMessages;
  if (input.v2 && input.v2.observation.mode !== "off" && offloadStore) {
    const store = offloadStore;
    const masked = planPreSummarizationMasking({
      spanMessages: source.spanMessages as readonly MaskableMessage[],
      spanEntryIds: source.spanEntryIds ?? source.spanMessages.map((_, i) => ({ entryId: `idx-${i}`, messageOrdinal: 0 })),
      minChars: input.v2.observation.minChars,
      keepRecentTurns: input.v2.observation.recentTurns,
      keepRecentMinTokens: input.v2.observation.recentMinTokens,
      offload: (raw, meta) => store.write("obs", raw, meta),
    });
    if (masked.offloadedHandles.length > 0) {
      messagesForLlm = masked.maskedMessages as PreparedSource["spanMessages"];
      offloadedHandles = [...masked.offloadedHandles];
      offloadedCount = masked.offloadedHandles.length;
      maskedInputTokensSaved = masked.savedTokens;
      if (mergedManifestV3) {
        mergedManifestV3 = {
          ...mergedManifestV3,
          pinnedIdentifiers: [...new Set([...mergedManifestV3.pinnedIdentifiers, ...masked.offloadedHandles])],
        };
      }
    }
  }

  let inheritedTaskIntent = input.inheritedTaskIntent;
  if (inheritedTaskIntent === undefined && ctx.sessionManager) {
    try {
      inheritedTaskIntent = resolveInheritedTaskIntent(await ctx.sessionManager.getBranch());
    } catch {
      return input.signal?.aborted
        ? { status: "aborted", diagnostics: diagnostics(undefined, "aborted", 0) }
        : { status: "failed", reason: "error", diagnostics: diagnostics(undefined, "error", 0) };
    }
  }
  if (input.signal?.aborted) {
    return { status: "aborted", diagnostics: diagnostics(undefined, "aborted", 0) };
  }

  const cliffGraph =
    kind === "cliff-leaf"
      ? seedCliffGraph({
          contextWindow: model.contextWindow,
          pinnedTaskIntent: inheritedTaskIntent,
          previousCompaction: {
            ...(previousSummary !== undefined ? { summary: previousSummary } : {}),
            ...(input.previousCompactionDetails ? { details: input.previousCompactionDetails } : {}),
          },
        })
      : undefined;
  const cliffRef = cliffGraph ? buildCliffReferenceContext(cliffGraph) : "";
  const prompt =
    kind === "cliff-leaf"
      ? buildNotesPrompt(cliffRef || undefined)
      : promptFor(kind, model, promptPreviousSummary, inheritedTaskIntent);
  const conversation = serializeConversation(convertToLlm(messagesForLlm));

  const reserveTokens =
    typeof settings.reserveTokens === "number" &&
    Number.isFinite(settings.reserveTokens) &&
    settings.reserveTokens > 0
      ? settings.reserveTokens
      : DEFAULT_RESERVE_TOKENS;
  const previousSummaryTokenCount = summaryTokens(previousSummary ?? "");
  const desiredMaxTokens = outputCap(
    kind,
    reserveTokens,
    previousSummaryTokenCount,
    model.maxTokens,
  );
  const reserveFloorCap = boundedMaxTokens(
    Math.floor(SOURCE_FIT_RATIO * reserveTokens),
    model.maxTokens,
  );

  const contextWindow = model.contextWindow;
  if (!(contextWindow > 0)) {
    return {
      status: "skipped",
      reason: "source-too-large",
      diagnostics: diagnostics(desiredMaxTokens, "none", 0),
    };
  }
  const sourceWindowBudget = Math.floor(SOURCE_FIT_RATIO * contextWindow);
  const baseInputTokens = textTokens(conversation) + textTokens(prompt.user);
  const probePrompt = input.concise ? concisePrompt(prompt, desiredMaxTokens) : prompt;
  const maxAllowedOutput = sourceWindowBudget - baseInputTokens - textTokens(probePrompt.system);
  const convergenceEnabled = input.v2?.convergence.enabled === true;
  const minRequiredCap = kind === "rewrite-first" ? reserveFloorCap : desiredMaxTokens;
  let fitsLevel1 = maxAllowedOutput >= minRequiredCap;
  if (!fitsLevel1 && !convergenceEnabled) {
    return {
      status: "skipped",
      reason: "source-too-large",
      diagnostics: diagnostics(desiredMaxTokens, "none", 0),
    };
  }
  const maxTokens = Math.max(minRequiredCap, Math.min(desiredMaxTokens, Math.max(minRequiredCap, maxAllowedOutput)));
  const initialPrompt = input.concise ? concisePrompt(prompt, maxTokens) : prompt;
  const availableSystemTokens = sourceWindowBudget - baseInputTokens - maxTokens;
  if (textTokens(initialPrompt.system) > availableSystemTokens) {
    fitsLevel1 = false;
    if (!convergenceEnabled) {
      return {
        status: "skipped",
        reason: "source-too-large",
        diagnostics: diagnostics(maxTokens, "none", 0),
      };
    }
  }

  // ---- auth --------------------------------------------------------------
  const sessionId = ctx.sessionManager?.getSessionId?.();
  const session = sessionId ? { sessionId } : {};
  let auth: GenerateAuth;
  try {
    auth = await ctx.modelRegistry.getApiKeyAndHeaders(model, session);
  } catch {
    return { status: "failed", reason: "auth", diagnostics: diagnostics(maxTokens, "none", 0) };
  }
  if (input.signal?.aborted) {
    return { status: "aborted", diagnostics: diagnostics(maxTokens, "aborted", 0) };
  }
  if (!auth.ok) {
    return { status: "failed", reason: "auth", diagnostics: diagnostics(maxTokens, "none", 0) };
  }

  // ---- model calls under a shared deadline ------------------------------
  const controller = new AbortController();
  const callerSignal = input.signal;
  const forwardAbort = () => controller.abort(callerSignal?.reason);
  if (callerSignal) {
    if (callerSignal.aborted) forwardAbort();
    else callerSignal.addEventListener("abort", forwardAbort, { once: true });
  }

  const deadline = generationMaxDurationMs(
    kind,
    settings.summarizationMaxDurationMs,
  );
  const deadlineAt = Date.now() + deadline;
  const timer = setTimeout(() => controller.abort(), deadline);
  const timerWithUnref = timer as unknown as { unref?: () => void };
  timerWithUnref.unref?.();

  let response: AssistantMessage | undefined;
  let finalUsage: Usage | undefined;
  let rawText = "";
  let attempts = 0;
  let lastMaxTokens = maxTokens;
  let lastStopReason: GenerateStopReason = "none";

  try {
    const requestModel = auth.baseUrl ? { ...model, baseUrl: auth.baseUrl } : model;
    const suppression = resolveReasoningSuppressionOptions(requestModel, { mode: "out-of-band" });
    const baseOptions: Omit<GenerateCompleteOptions, "maxTokens"> = {
      ...(auth.apiKey !== undefined ? { apiKey: auth.apiKey } : {}),
      ...(auth.headers !== undefined ? { headers: auth.headers } : {}),
      ...(auth.extraBody !== undefined ? { extraBody: auth.extraBody } : {}),
      ...suppression,
      ...session,
      signal: controller.signal,
    };

    const callComplete = async (
      callPrompt: BuiltPrompt,
      callConversation: string,
      callMaxTokens: number,
    ): Promise<AssistantMessage> => {
      attempts += 1;
      lastMaxTokens = callMaxTokens;
      const res = await ctx.modelRegistry.complete(
        requestModel,
        requestContext(callPrompt, callConversation),
        { ...baseOptions, maxTokens: callMaxTokens },
      );
      lastStopReason = toGenerateStopReason(res.stopReason);
      return res;
    };

    // Opt-in in-band prefix-exact summary reuse (strict 7-condition gate; excluded for cliff-leaf).
    const wantInBand = input.v2?.cacheScheduling.inBandSummary === true &&
      !(source.prefixMessagesToCut ?? source.spanMessages).some(message =>
        (message.role === "custom" && message.customType === SNAPCOMPACT_CUSTOM_TYPE) ||
        (message.role === "compactionSummary" && typeof message.details === "object" &&
          message.details !== null && "snapcompact" in message.details));
    let inBandSucceeded = false;
    if (
      wantInBand &&
      kind !== "cliff-leaf" &&
      typeof ctx.getPromptCachePrefixRequest === "function" &&
      ctx.model !== undefined &&
      ctx.model.provider === model.provider &&
      ctx.model.id === model.id &&
      !isLocalBaseUrl(requestModel.baseUrl) &&
      input.cacheState === "warm" &&
      PREFIX_CACHEABLE_APIS.has(model.api)
    ) {
      inBandUsed = false;
      const prefixResult = await ctx.getPromptCachePrefixRequest({ signal: controller.signal });
      if (prefixResult.status === "ready") {
        const req = prefixResult.request;
        const reqRetention = req.options.cacheRetention;
        if (
          req.model.provider === model.provider &&
          req.model.id === model.id &&
          reqRetention !== "none"
        ) {
          const prefixMessages = convertToLlm(
            (source.prefixMessagesToCut ?? messagesForLlm) as Parameters<typeof convertToLlm>[0],
          );
          const inBandContext: Context = {
            ...req.context,
            messages: [
              ...prefixMessages,
              {
                role: "user",
                content: [{ type: "text", text: prompt.user }],
                timestamp: Date.now(),
              },
            ],
          };
          const inBandTokens =
            textTokens(inBandContext.systemPrompt ?? "") +
            textTokens(prompt.user) +
            prefixMessages.reduce((sum, m) => sum + estimateTokens(m), 0) +
            maxTokens;
          if (inBandTokens <= sourceWindowBudget) {
            const inBandSupp = resolveReasoningSuppressionOptions(requestModel, { mode: "in-band" });
            attempts += 1;
            lastMaxTokens = maxTokens;
            const inBandRes = await ctx.modelRegistry.complete(
              requestModel,
              inBandContext,
              {
                ...req.options,
                ...inBandSupp,
                maxTokens,
                signal: controller.signal,
              } as GenerateCompleteOptions,
            );
            lastStopReason = toGenerateStopReason(inBandRes.stopReason);
            if (controller.signal.aborted || inBandRes.stopReason === "aborted") {
              return { status: "aborted", diagnostics: diagnostics(lastMaxTokens, "aborted", attempts) };
            }
            if (inBandRes.stopReason === "error") {
              const cls = classifyProviderError(inBandRes.errorMessage);
              if (cls === "auth" || cls === "rate-limited" || cls === "unavailable" || cls === "rejected") {
                return { status: "failed", reason: cls, diagnostics: diagnostics(lastMaxTokens, lastStopReason, attempts) };
              }
            } else if (inBandRes.stopReason !== "toolUse") {
              const ibText = responseText(inBandRes);
              const ibExhausted = isReasoningExhaustedEmpty(inBandRes, ibText);
              const ibTrunc = isResponseTruncated({
                response: inBandRes,
                rawText: ibText,
                maxTokens,
                truncationRatio: TRUNCATION_RATIO,
                kind,
              });
              if (!ibExhausted.exhausted && !ibTrunc && ibText.trim() !== "") {
                response = inBandRes;
                finalUsage = inBandRes.usage;
                rawText = ibText;
                inBandUsed = true;
                inBandSucceeded = true;
                escalationLevel = 1;
              }
            }
          }
        }
      }
    }

    if (!inBandSucceeded && convergenceEnabled) {
      let convSpanTokens = source.spanTokens ?? 0;
      if (source.spanTokens === undefined) {
        for (const m of source.spanMessages) convSpanTokens += estimateTokens(m);
      }
      const convPrevTokens = source.previousSummaryTokens ?? previousSummaryTokenCount;
      const convReplacedTokens =
        kind === "notes" || kind === "rewrite-first" || kind === "cliff-leaf"
          ? convSpanTokens
          : convSpanTokens + convPrevTokens;

      const wrapCall = async (
        p: BuiltPrompt,
        convText: string,
        cap: number,
      ): Promise<LevelAttemptResult> => {
        if (controller.signal.aborted) return { status: "error", reason: "aborted" };
        const res = await callComplete(p, convText, cap);
        finalUsage = finalUsage ? mergeUsage(finalUsage, res.usage) : res.usage;
        const uTok = totalUsageTokens(res.usage);
        if (controller.signal.aborted || res.stopReason === "aborted") {
          return { status: "error", reason: "aborted", usageTokens: uTok };
        }
        if (res.stopReason === "error") {
          const cls = classifyProviderError(res.errorMessage);
          return { status: "error", reason: cls as ConvergenceReason, usageTokens: uTok };
        }
        const txt = responseText(res);
        if (isReasoningExhaustedEmpty(res, txt).exhausted) {
          return { status: "error", reason: "reasoning-exhausted", usageTokens: uTok };
        }
        if (isResponseTruncated({ response: res, rawText: txt, maxTokens: cap, truncationRatio: TRUNCATION_RATIO, kind })) {
          return { status: "error", reason: "truncated", usageTokens: uTok };
        }
        if (!txt.trim()) return { status: "error", reason: "error", usageTokens: uTok };
        response = res;
        return { status: "ok", text: txt, usageTokens: uTok };
      };

      const remainingCalls = Math.max(1, Math.min(DEFAULT_MAX_LLM_CALLS, input.v2!.convergence.maxLlmCalls) - attempts);
      const convAt = input.now?.() ?? new Date();
      const convResult = await runConvergence({
        kind,
        spanMessages: messagesForLlm,
        replacedTokens: convReplacedTokens,
        maxTokens,
        fitsLevel1,
        maxLlmCalls: remainingCalls,
        remainingMs: () => Math.max(0, deadlineAt - Date.now()),
        allowLevel3Fallback: input.v2!.convergence.allowLevel3Fallback,
        ...(inheritedTaskIntent ? { inheritedTaskIntent } : {}),
        ...(mergedManifestV3 ? { manifestV3: mergedManifestV3 } : {}),
        runDirect: ({ concise, maxTokensCap }) =>
          wrapCall(concise ? concisePrompt(prompt, maxTokensCap) : prompt, conversation, maxTokensCap),
        runChunk: (chunk, idx, total) => {
          const chunkPrompt: BuiltPrompt = {
            system: prompt.system,
            user: `Summarize chunk ${idx + 1}/${total} concisely preserving exact file paths, commands, errors, and next steps.`,
          };
          const chunkConv = serializeConversation(convertToLlm(chunk));
          const chunkCap = boundedMaxTokens(Math.max(512, Math.floor(maxTokens * 0.65)), model.maxTokens);
          return wrapCall(chunkPrompt, chunkConv, chunkCap);
        },
        runReduce: (partials) => {
          const reducePrompt: BuiltPrompt = {
            system: prompt.system,
            user: `Merge these ${partials.length} partial summaries into one concise, coherent summary preserving exact paths, checks, failures, and next steps.`,
          };
          const reduceConv = partials.map((p, i) => `### Part ${i + 1}\n${p}`).join("\n\n");
          return wrapCall(reducePrompt, reduceConv, maxTokens);
        },
        assembleFullSummary: (fallbackBody) => {
          const fbBase =
            kind === "notes"
              ? `${promptPreviousSummary ?? ""}\n\n---\n${notesHeader(source.firstSpanEntryId, source.lastSpanEntryId, convAt)}\n${fallbackBody}`
              : kind === "cliff-leaf" && cliffGraph
                ? renderCliffGraphSummary(
                    appendAndAgeCliffLeaf(
                      cliffGraph,
                      createCliffLeafNode({
                        spanIndex: source.compactionSpanIndex ?? 0,
                        firstSpanEntryId: source.firstSpanEntryId,
                        lastSpanEntryId: source.lastSpanEntryId,
                        createdAt: convAt.toISOString(),
                        summary: fallbackBody,
                        sourceTokens: convSpanTokens,
                        offloadHandles: offloadedHandles,
                      }),
                    ),
                  )
                : fallbackBody;
          if (!manifestEnabled || !mergedManifest) return fbBase;
          const fbBaseTok = summaryTokens(fbBase);
          if (useV3Manifest && mergedManifestV3) {
            const fbBudget = computeManifestV3MaxChars({
              contextWindow,
              baseTokens: fbBaseTok,
              keptTokens: source.keptTokens ?? Math.max(0, source.tokensBefore - convSpanTokens),
              tokensBefore: source.tokensBefore,
              ...(typeof input.manifestMaxChars === "number" ? { overrideMaxChars: Math.floor(input.manifestMaxChars) } : {}),
            });
            const fbBounded = boundVerbatimManifestV3(mergedManifestV3, fbBudget);
            return fbBounded.text ? `${fbBase}\n\n${fbBounded.text}` : fbBase;
          }
          const cfgChars =
            typeof input.manifestMaxChars === "number" && Number.isFinite(input.manifestMaxChars) && input.manifestMaxChars >= 0
              ? Math.floor(input.manifestMaxChars)
              : DEFAULT_MANIFEST_MAX_CHARS;
          const winCap = Math.max(fbBaseTok, Math.floor(0.25 * contextWindow));
          const remChars = Math.max(0, winCap - fbBaseTok) * 4;
          const fbBounded = boundVerbatimManifest(mergedManifest, Math.min(cfgChars, remChars));
          return fbBounded.text ? `${fbBase}\n\n${fbBounded.text}` : fbBase;
        },
      });
      escalationLevel = convResult.escalationLevel;
      if (convResult.status === "failed") {
        if (convResult.reason === "aborted") {
          return { status: "aborted", diagnostics: diagnostics(lastMaxTokens, "aborted", attempts) };
        }
        return {
          status: "failed",
          reason: convResult.reason as GenerateFailureReason,
          diagnostics: diagnostics(lastMaxTokens, lastStopReason, attempts),
        };
      }
      rawText = convResult.text;
      if (!response) {
        response = {
          role: "assistant",
          content: [{ type: "text", text: rawText }],
          api: model.api,
          provider: model.provider,
          model: model.id,
          usage: {
            input: 0,
            output: summaryTokens(rawText),
            cacheRead: 0,
            cacheWrite: 0,
            totalTokens: summaryTokens(rawText),
            cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
          },
          stopReason: "stop",
          timestamp: Date.now(),
        };
      }
    } else if (!inBandSucceeded) {
    let attemptPrompt = initialPrompt;
    let attemptMaxTokens = maxTokens;
    let needsSplitFallback = false;

    for (;;) {
      if (controller.signal.aborted) {
        return {
          status: "aborted",
          diagnostics: diagnostics(lastMaxTokens, "aborted", attempts),
        };
      }
      response = await callComplete(attemptPrompt, conversation, attemptMaxTokens);
      if (controller.signal.aborted || response.stopReason === "aborted") {
        return {
          status: "aborted",
          diagnostics: diagnostics(lastMaxTokens, "aborted", attempts),
        };
      }
      if (response.stopReason === "error") {
        return {
          status: "failed",
          reason: classifyProviderError(response.errorMessage),
          diagnostics: diagnostics(lastMaxTokens, lastStopReason, attempts),
        };
      }

      rawText = responseText(response);
      const exhausted = isReasoningExhaustedEmpty(response, rawText);
      if (exhausted.exhausted) {
        return {
          status: "failed",
          reason: "reasoning-exhausted",
          diagnostics: {
            ...diagnostics(lastMaxTokens, lastStopReason, attempts),
            reasoningTokens: exhausted.reasoningTokens,
          },
        };
      }
      const truncated = isResponseTruncated({
        response,
        rawText,
        maxTokens: attemptMaxTokens,
        truncationRatio: TRUNCATION_RATIO,
        kind,
      });
      if (!truncated) {
        finalUsage = response.usage;
        break;
      }

      if (input.concise || (kind !== "notes" && kind !== "rewrite-first")) {
        return {
          status: "failed",
          reason: "truncated",
          diagnostics: diagnostics(lastMaxTokens, lastStopReason, attempts),
        };
      }

      if (attemptPrompt !== initialPrompt) {
        if (kind === "rewrite-first") {
          needsSplitFallback = true;
          break;
        }
        return {
          status: "failed",
          reason: "truncated",
          diagnostics: diagnostics(lastMaxTokens, lastStopReason, attempts),
        };
      }

      attemptPrompt = concisePrompt(prompt, maxTokens);
      const maxRetryBudget =
        sourceWindowBudget - baseInputTokens - textTokens(attemptPrompt.system);
      if (maxRetryBudget < maxTokens) {
        if (kind === "rewrite-first") {
          needsSplitFallback = true;
          break;
        }
        return {
          status: "failed",
          reason: "truncated",
          diagnostics: diagnostics(lastMaxTokens, lastStopReason, attempts),
        };
      }
      if (kind === "rewrite-first") {
        const expanded = boundedMaxTokens(
          Math.ceil(maxTokens * CONCISE_RETRY_CAP_MULTIPLIER),
          model.maxTokens,
        );
        attemptMaxTokens = Math.max(maxTokens, Math.min(expanded, maxRetryBudget));
      } else {
        attemptMaxTokens = maxTokens;
      }
    }

    if (needsSplitFallback) {
      const split = splitSpanMessages(source.spanMessages);
      if (!split || controller.signal.aborted) {
        return controller.signal.aborted
          ? { status: "aborted", diagnostics: diagnostics(lastMaxTokens, "aborted", attempts) }
          : { status: "failed", reason: "truncated", diagnostics: diagnostics(lastMaxTokens, lastStopReason, attempts) };
      }

      const [firstSpan, secondSpan] = split;
      const promptFamily = resolvePromptFamily(model);
      const splitDesiredCap = boundedMaxTokens(
        Math.ceil(maxTokens * CONCISE_RETRY_CAP_MULTIPLIER),
        model.maxTokens,
      );

      const firstConversation = serializeConversation(convertToLlm(firstSpan));
      const firstPrompt = concisePrompt(
        buildPrompt({ variant: "default", promptFamily }),
        maxTokens,
      );
      const firstMaxBudget =
        sourceWindowBudget -
        textTokens(firstConversation) -
        textTokens(firstPrompt.user) -
        textTokens(firstPrompt.system);
      if (firstMaxBudget < reserveFloorCap) {
        return {
          status: "failed",
          reason: "truncated",
          diagnostics: diagnostics(lastMaxTokens, lastStopReason, attempts),
        };
      }
      const firstCap = Math.max(reserveFloorCap, Math.min(splitDesiredCap, firstMaxBudget));
      const firstRes = await callComplete(firstPrompt, firstConversation, firstCap);
      if (controller.signal.aborted || firstRes.stopReason === "aborted") {
        return { status: "aborted", diagnostics: diagnostics(lastMaxTokens, "aborted", attempts) };
      }
      if (firstRes.stopReason === "error") {
        return {
          status: "failed",
          reason: classifyProviderError(firstRes.errorMessage),
          diagnostics: diagnostics(lastMaxTokens, lastStopReason, attempts),
        };
      }
      const firstRaw = responseText(firstRes);
      const firstExhausted = isReasoningExhaustedEmpty(firstRes, firstRaw);
      if (firstExhausted.exhausted) {
        return {
          status: "failed",
          reason: "reasoning-exhausted",
          diagnostics: {
            ...diagnostics(lastMaxTokens, lastStopReason, attempts),
            reasoningTokens: firstExhausted.reasoningTokens,
          },
        };
      }
      if (
        isResponseTruncated({
          response: firstRes,
          rawText: firstRaw,
          maxTokens: firstCap,
          truncationRatio: TRUNCATION_RATIO,
          kind: "rewrite-first",
        })
      ) {
        return {
          status: "failed",
          reason: "truncated",
          diagnostics: diagnostics(lastMaxTokens, lastStopReason, attempts),
        };
      }
      if (firstRaw === "") {
        return {
          status: "failed",
          reason: "empty",
          diagnostics: diagnostics(lastMaxTokens, lastStopReason, attempts),
        };
      }
      const firstExtracted = extractTaskIntent(firstRaw);
      const firstBody = firstExtracted.summaryText;
      if (firstBody === "") {
        return {
          status: "failed",
          reason: "empty",
          diagnostics: diagnostics(lastMaxTokens, lastStopReason, attempts),
        };
      }
      inheritedTaskIntent = firstExtracted.taskIntent ?? inheritedTaskIntent;

      if (controller.signal.aborted) {
        return { status: "aborted", diagnostics: diagnostics(lastMaxTokens, "aborted", attempts) };
      }

      const secondConversation = serializeConversation(convertToLlm(secondSpan));
      const secondPrompt = concisePrompt(
        buildPrompt({
          variant: "update",
          promptFamily,
          previousSummary: firstBody,
          ...(inheritedTaskIntent ? { taskIntent: inheritedTaskIntent } : {}),
        }),
        maxTokens,
      );
      const secondDesiredCap = Math.max(
        splitDesiredCap,
        outputCap("rewrite", reserveTokens, summaryTokens(firstBody), model.maxTokens),
      );
      const secondMaxBudget =
        sourceWindowBudget -
        textTokens(secondConversation) -
        textTokens(secondPrompt.user) -
        textTokens(secondPrompt.system);
      if (secondMaxBudget < reserveFloorCap) {
        return {
          status: "failed",
          reason: "truncated",
          diagnostics: diagnostics(lastMaxTokens, lastStopReason, attempts),
        };
      }
      const secondCap = Math.max(reserveFloorCap, Math.min(secondDesiredCap, secondMaxBudget));
      const secondRes = await callComplete(secondPrompt, secondConversation, secondCap);
      if (controller.signal.aborted || secondRes.stopReason === "aborted") {
        return { status: "aborted", diagnostics: diagnostics(lastMaxTokens, "aborted", attempts) };
      }
      if (secondRes.stopReason === "error") {
        return {
          status: "failed",
          reason: classifyProviderError(secondRes.errorMessage),
          diagnostics: diagnostics(lastMaxTokens, lastStopReason, attempts),
        };
      }
      rawText = responseText(secondRes);
      const secondExhausted = isReasoningExhaustedEmpty(secondRes, rawText);
      if (secondExhausted.exhausted) {
        return {
          status: "failed",
          reason: "reasoning-exhausted",
          diagnostics: {
            ...diagnostics(lastMaxTokens, lastStopReason, attempts),
            reasoningTokens: secondExhausted.reasoningTokens,
          },
        };
      }
      if (
        isResponseTruncated({
          response: secondRes,
          rawText,
          maxTokens: secondCap,
          truncationRatio: TRUNCATION_RATIO,
          kind: "rewrite",
        })
      ) {
        return {
          status: "failed",
          reason: "truncated",
          diagnostics: diagnostics(lastMaxTokens, lastStopReason, attempts),
        };
      }
      response = secondRes;
      finalUsage = mergeUsage(firstRes.usage, secondRes.usage);
    }
    }
  } catch (error) {
    return controller.signal.aborted
      ? { status: "aborted", diagnostics: diagnostics(lastMaxTokens, "aborted", attempts) }
      : {
          status: "failed",
          reason: classifyProviderError(error),
          diagnostics: diagnostics(lastMaxTokens, lastStopReason, attempts),
        };
  } finally {
    clearTimeout(timer);
    callerSignal?.removeEventListener("abort", forwardAbort);
  }

  if (rawText === "" || !response) {
    return {
      status: "failed",
      reason: "empty",
      diagnostics: diagnostics(lastMaxTokens, lastStopReason, attempts),
    };
  }

  // ---- result ------------------------------------------------------------
  const extracted = extractTaskIntent(rawText);
  const taskIntent = extracted.taskIntent ?? inheritedTaskIntent;
  const body = extracted.summaryText;
  if (body === "") {
    return {
      status: "failed",
      reason: "empty",
      diagnostics: diagnostics(lastMaxTokens, lastStopReason, attempts),
    };
  }

  const at = input.now?.() ?? new Date();
  const priorNotesBlocks = input.notesBlocks ?? countNotesBlocks(promptPreviousSummary);
  const notesBlocks = kind === "notes" ? priorNotesBlocks + 1 : 0;

  const updatedCliffGraph =
    kind === "cliff-leaf" && cliffGraph
      ? appendAndAgeCliffLeaf(
          cliffGraph,
          createCliffLeafNode({
            spanIndex: source.compactionSpanIndex ?? 0,
            firstSpanEntryId: source.firstSpanEntryId,
            lastSpanEntryId: source.lastSpanEntryId,
            createdAt: at.toISOString(),
            summary: body,
            sourceTokens: source.spanTokens ?? source.spanMessages.reduce((s, m) => s + estimateTokens(m), 0),
            offloadHandles: offloadedHandles,
          }),
          offloadStore,
        )
      : undefined;

  const baseSummary =
    kind === "notes"
      ? `${promptPreviousSummary ?? ""}\n\n---\n` +
        `${notesHeader(source.firstSpanEntryId, source.lastSpanEntryId, at)}\n` +
        body
      : updatedCliffGraph
        ? renderCliffGraphSummary(updatedCliffGraph)
        : body;

  let summary = baseSummary;
  let finalManifest: VerbatimManifest | undefined;
  let sealedManifest: SealedVerbatimManifest | undefined;
  let finalManifestV3: VerbatimManifestV3 | undefined;
  let sealedManifestV3: SealedVerbatimManifestV3 | undefined;
  let manifestTruncated = false;

  if (manifestEnabled && mergedManifest) {
    const configuredMaxChars =
      typeof input.manifestMaxChars === "number" &&
      Number.isFinite(input.manifestMaxChars) &&
      input.manifestMaxChars >= 0
        ? Math.floor(input.manifestMaxChars)
        : DEFAULT_MANIFEST_MAX_CHARS;
    const baseTokens = summaryTokens(baseSummary);
    const windowSummaryCapTokens = Math.max(baseTokens, Math.floor(0.25 * contextWindow));
    const remainingBudgetChars = Math.max(0, windowSummaryCapTokens - baseTokens) * 4;
    const maxChars = Math.min(configuredMaxChars, remainingBudgetChars);
    const bounded = boundVerbatimManifest(mergedManifest, maxChars);
    manifestTruncated = bounded.truncated;
    finalManifest = bounded.manifest;
    sealedManifest = sealVerbatimManifest(finalManifest, {
      sessionId: sessionId ?? jobId,
      spanIndex: source.compactionSpanIndex ?? 0,
      notesText: baseSummary,
      truncationBoundary: bounded.omittedCount,
      generatorArm: "A+M",
      createdAt: at.toISOString(),
    });
    const verified = verifyVerbatimManifest(sealedManifest);
    if (!verified.ok) {
      return {
        status: "failed",
        reason: "error",
        diagnostics: diagnostics(lastMaxTokens, lastStopReason, attempts),
      };
    }
    if (useV3Manifest && mergedManifestV3) {
      const v3Budget = computeManifestV3MaxChars({
        contextWindow,
        baseTokens,
        keptTokens: source.keptTokens ?? Math.max(0, source.tokensBefore - (source.spanTokens ?? 0)),
        tokensBefore: source.tokensBefore,
        ...(typeof input.manifestMaxChars === "number" ? { overrideMaxChars: Math.floor(input.manifestMaxChars) } : {}),
      });
      const boundedV3 = boundVerbatimManifestV3(mergedManifestV3, v3Budget);
      manifestTruncated = boundedV3.truncated;
      finalManifestV3 = boundedV3.manifest;
      sealedManifestV3 = sealVerbatimManifestV3(finalManifestV3, {
        sessionId: sessionId ?? jobId,
        spanIndex: source.compactionSpanIndex ?? 0,
        notesText: baseSummary,
      });
      if (!verifyVerbatimManifestV3(sealedManifestV3).ok) {
        return {
          status: "failed",
          reason: "error",
          diagnostics: diagnostics(lastMaxTokens, lastStopReason, attempts),
        };
      }
      if (boundedV3.text) summary = `${baseSummary}\n\n${boundedV3.text}`;
    } else if (bounded.text) {
      summary = `${baseSummary}\n\n${bounded.text}`;
    }
  }

  let spanTokens = source.spanTokens ?? 0;
  if (source.spanTokens === undefined) {
    for (const message of source.spanMessages) spanTokens += estimateTokens(message);
  }
  const accountedPreviousSummaryTokens = source.previousSummaryTokens ?? previousSummaryTokenCount;
  const accountedKeptTokens =
    source.keptTokens ?? Math.max(0, source.tokensBefore - spanTokens - accountedPreviousSummaryTokens);
  const accounting = computeCompactionAccounting({
    previousSummaryTokens: accountedPreviousSummaryTokens,
    spanTokens,
    keptTokens: accountedKeptTokens,
    projectedTokensBefore: source.tokensBefore,
    newSummaryTokens: summaryTokens(summary),
  });
  if (input.v2?.enforcePositiveReduction === true && !accounting.beneficial) {
    return {
      status: "failed",
      reason: "no-reduction",
      diagnostics: diagnostics(lastMaxTokens, lastStopReason, attempts),
    };
  }
  const legacyReplacedTokens =
    kind === "notes" || kind === "rewrite-first" || kind === "cliff-leaf"
      ? spanTokens
      : spanTokens + previousSummaryTokenCount;
  const estimatedTokensAfter = accounting.beneficial
    ? accounting.estimatedTokensAfter
    : Math.max(0, source.tokensBefore - legacyReplacedTokens + summaryTokens(summary));

  const details: EarlyCompactionDetails = {
    schema: SUMMARY_SCHEMA,
    ...(taskIntent ? { taskIntent } : {}),
    origin: DETAILS_ORIGIN,
    ...(finalManifest ? { verbatimManifest: finalManifest } : {}),
    ...(sealedManifest ? { verbatimManifestSealed: sealedManifest } : {}),
    ...(finalManifestV3 ? { verbatimManifestV3: finalManifestV3 } : {}),
    ...(sealedManifestV3 ? { verbatimManifestV3Sealed: sealedManifestV3 } : {}),
    ...(accounting.beneficial ? { structuralYield: accounting.structuralYield } : {}),
    ...(updatedCliffGraph ? { cliffGraph: updatedCliffGraph } : {}),
    earlyCompaction: {
      v: 1,
      kind,
      notesBlocks,
      jobId,
      ...(manifestEnabled ? { manifest: true } : {}),
      ...(manifestEnabled && manifestTruncated ? { manifestTruncated: true } : {}),
      ...(escalationLevel !== undefined ? { escalationLevel } : {}),
    },
  };

  return {
    status: "ok",
    result: {
      summary,
      firstKeptEntryId: source.firstKeptEntryId,
      tokensBefore: source.tokensBefore,
      estimatedTokensAfter,
      usage: finalUsage ?? response.usage,
      details,
    },
    diagnostics: diagnostics(lastMaxTokens, lastStopReason, attempts),
  };
}
