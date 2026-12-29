/**
 * Source preparation for early compaction, built only from public senpi
 * pieces.
 *
 * `prepareCompaction` is not exported (SENPI/dist/index.d.ts), so this module
 * reconstructs the same analysis input from:
 *
 *   - `buildSessionProjection` -- the canonical, compaction-aware and
 *     context-edit-aware context,
 *   - `findCutPoint` -- the builtin's keep-recent cut algorithm,
 *   - `estimateTokens` -- the builtin's token measure,
 *   - `computeEffectiveKeepRecentTokens` from `./policy.ts`.
 *
 * The projection is flattened into analysis-only session entries (never
 * persisted) so `findCutPoint` sees the same context-visible messages, the
 * same metadata gaps, and the same tool-result tails the builtin's projected
 * cut point sees. A split turn is not summarized separately here: the whole
 * removed prefix (history + turn prefix) is returned as `spanMessages`, which
 * matches how the builtin feeds `messagesToSummarize` and
 * `turnPrefixMessages` to one summarization call.
 */
import {
  buildSessionProjection,
  calculateContextTokens,
  estimateTokens,
  findCutPoint,
  type SessionEntry,
  type SessionProjection,
} from "@code-yeongyu/senpi";
import {
  dropFailedAssistantTurns,
  getCurrentSystemMessage,
  type Usage,
} from "@earendil-works/pi-ai";
import { computeEffectiveKeepRecentTokens } from "./policy";
import {
  analyzeSafeCuts,
  snapToSafeCut,
  validateWarmCutDetailed,
  visibleCut,
  type SnapDirection,
  type UnsafeCut,
} from "./safe-cut";
export { validateWarmCutDetailed, type WarmCutValidation } from "./safe-cut";
import {
  MANIFEST_V3_SCHEMA,
  verifyVerbatimManifestV3,
  type VerbatimManifestV3,
} from "./manifest-v3";
import {
  extractVerbatimManifest,
  isValidPlainManifest,
  mergeVerbatimManifests,
  verifyVerbatimManifest,
  type RawMessage,
  type VerbatimManifest,
} from "./verbatim-manifest";

type SessionMessageEntry = Extract<SessionEntry, { type: "message" }>;

/** Compaction settings consumed here. Other settings are irrelevant to the cut. */
export interface PrepareSettings {
  keepRecentTokens: number;
  reserveTokens: number;
}

export interface PrepareSourceInput {
  readonly onUnsafeCut?: (reason: UnsafeCut) => void;
  /** `ctx.sessionManager.getBranch()`. */
  branchEntries: readonly SessionEntry[];
  /** The session model's context window. */
  contextWindow: number;
  /** The builtin threshold ratio for this window (from `./policy.ts`). */
  thresholdRatio: number;
  settings: PrepareSettings;
}

/**
 * The source snapshot a summarization job renders. `spanMessages` is the
 * entire removed prefix in projection order, including a split turn's prefix.
 */
export interface PreparedSource {
  previousSummary?: string;
  /** Prior verified manifest (or literals recovered from `previousSummary`) for multi-compaction continuity. */
  previousManifest?: VerbatimManifest;
  /** Optional inherited v3 manifest promoted from v3Sealed -> v2Sealed -> v1 plain details. */
  previousManifestV3?: VerbatimManifestV3;
  /** Set when a prior sealed manifest failed integrity verification and fell back to summary text extraction. */
  previousManifestRejected?: boolean;
  /** Number of prior compaction entries seen on the branch (span index for manifest sealing). */
  compactionSpanIndex?: number;
  spanMessages: SessionMessageEntry["message"][];
  firstKeptEntryId: string;
  tokensBefore: number;
  firstSpanEntryId: string;
  lastSpanEntryId: string;
  isSplitTurn: boolean;
  keepRecentEff: number;
  spanEntryIds?: readonly { entryId: string; messageOrdinal: number }[];
  prefixMessagesToCut?: readonly SessionProjection["messages"][number][];
  previousSummaryTokens?: number;
  spanTokens?: number;
  keptTokens?: number;
  snapDirection?: SnapDirection;
}

function assistantUsage(message: SessionMessageEntry["message"]): Usage | undefined {
  if (message.role !== "assistant") return undefined;
  if (message.stopReason === "aborted" || message.stopReason === "error") return undefined;
  const usage = (message as { usage?: Usage }).usage;
  if (!usage) return undefined;
  return calculateContextTokens(usage) > 0 ? usage : undefined;
}

/**
 * Port of the builtin `estimateProjectedContextTokens`: trust the newest
 * assistant usage unless an edit or compaction happened after it, otherwise
 * estimate the projected messages (excluding failed assistant turns).
 */
function estimateProjectedContextTokens(
  projection: SessionProjection,
  branchEntries: readonly SessionEntry[],
): number {
  const messages = projection.messages;
  const counted = new Set(dropFailedAssistantTurns(messages));

  let lastUsageIndex = -1;
  let usage: Usage | undefined;
  for (let i = messages.length - 1; i >= 0; i--) {
    if (!counted.has(messages[i])) continue;
    const found = assistantUsage(messages[i] as SessionMessageEntry["message"]);
    if (found) {
      usage = found;
      lastUsageIndex = i;
      break;
    }
  }

  if (usage) {
    let projectedMessageIndex = 0;
    let usageEntryId: string | undefined;
    for (const entry of projection.entries) {
      const nextMessageIndex = projectedMessageIndex + entry.messages.length;
      if (lastUsageIndex < nextMessageIndex) {
        usageEntryId = entry.sourceEntry.id;
        break;
      }
      projectedMessageIndex = nextMessageIndex;
    }

    const usageEntryIndex = usageEntryId
      ? branchEntries.findIndex((entry) => entry.id === usageEntryId)
      : -1;
    let latestInvalidatingEntryIndex = -1;
    for (let i = branchEntries.length - 1; i >= 0; i--) {
      const entry = branchEntries[i];
      if (entry.type === "context_edit" || entry.type === "compaction") {
        latestInvalidatingEntryIndex = i;
        break;
      }
    }

    if (usageEntryIndex > latestInvalidatingEntryIndex) {
      let trailingTokens = 0;
      for (let i = lastUsageIndex + 1; i < messages.length; i++) {
        if (counted.has(messages[i])) trailingTokens += estimateTokens(messages[i]);
      }
      return calculateContextTokens(usage) + trailingTokens;
    }
  }

  const system = getCurrentSystemMessage(
    messages as unknown as Parameters<typeof getCurrentSystemMessage>[0],
  );
  let tokens = system ? estimateTokens(system as unknown as Parameters<typeof estimateTokens>[0]) : 0;
  for (const message of counted) {
    if (message.role !== "system") tokens += estimateTokens(message);
  }
  return tokens;
}

/**
 * Flatten the canonical projection into analysis-only entries.
 *
 * Every non-compaction projected entry keeps its source identity. Entries that
 * contribute no model message (metadata, or a message omitted by a
 * `context_edit`) become context-invisible placeholders, so `findCutPoint`
 * skips over them exactly like the builtin's projected cut walk. The previous
 * compaction is excluded: the builtin starts its cut after it and passes its
 * summary separately.
 */
function buildAnalysisEntries(projection: SessionProjection): {
  entries: SessionEntry[];
  projectedOffsets: number[];
  messageOrdinals: number[];
} {
  const entries: SessionEntry[] = [];
  const projectedOffsets: number[] = [];
  const messageOrdinals: number[] = [];
  let offset = 0;
  for (const projected of projection.entries) {
    const sourceEntry = projected.sourceEntry;
    if (sourceEntry.type === "compaction") {
      offset += projected.messages.length;
      continue;
    }

    if (projected.messages.length === 0) {
      entries.push({
        id: sourceEntry.id,
        parentId: sourceEntry.parentId,
        timestamp: sourceEntry.timestamp,
        type: "custom",
        customType: "piomo.early-compaction.projected-empty",
      });
      projectedOffsets.push(offset);
      messageOrdinals.push(0);
      continue;
    }

    for (let j = 0; j < projected.messages.length; j++) {
      const message = projected.messages[j];
      entries.push({ ...sourceEntry, type: "message", message } as SessionEntry);
      projectedOffsets.push(offset + j);
      messageOrdinals.push(j);
    }
    offset += projected.messages.length;
  }
  return { entries, projectedOffsets, messageOrdinals };
}

function isSpanMessageEntry(entry: SessionEntry): entry is SessionMessageEntry {
  return entry.type === "message" && entry.message.role !== "system";
}

/** Never shift an already generated summary's boundary. Its source is sealed. */
export function validateWarmCut(branch: readonly SessionEntry[], id: string): UnsafeCut | undefined {
  const result = validateWarmCutDetailed(branch, id);
  return result.ok ? undefined : result.transient ? "split-tool-pair" : result.reason;
}

// Public findCutPoint does not account for the original user message that
// senpi pins across compactions. Charge it once, without splitting a newer
// turn solely to make room for it (findCutPointWithPinnedBrief).
function cutWithBrief(entries: SessionEntry[], projection: SessionProjection, budget: number) {
  const cut = findCutPoint(entries, 0, entries.length, budget);
  const holder = projection.entries.find(({ sourceEntry, messages }) =>
    messages.some(message => message.role === "user") &&
    ((sourceEntry.type === "compaction" && sourceEntry.firstUserMessage) ||
      (sourceEntry.type === "message" && sourceEntry.message.role === "user")),
  )?.sourceEntry;
  const brief = holder?.type === "compaction" ? holder.firstUserMessage?.message :
    holder?.type === "message" ? holder.message : undefined;
  if (!brief) return cut;
  const cost = estimateTokens(brief);
  const index = entries.findIndex(entry => entry.id === holder?.id);
  const inside = index >= cut.firstKeptEntryIndex;
  if (inside && cost < budget) return cut;
  const start = inside ? index + 1 : 0;
  if (inside && !entries.slice(start).some(entry =>
    isSpanMessageEntry(entry) && entry.message.role !== "toolResult" && entry.message.role !== "configurationUpdate",
  )) return cut;
  const charged = findCutPoint(entries, start, entries.length, Math.max(0, budget - cost));
  const newest = entries.findLastIndex(entry => isSpanMessageEntry(entry) &&
    ["user", "bashExecution", "custom", "branchSummary", "compactionSummary"].includes(entry.message.role));
  if (!inside && cut.firstKeptEntryIndex >= newest) {
    return charged.firstKeptEntryIndex > cut.firstKeptEntryIndex ? cut : charged;
  }
  return newest >= start && charged.firstKeptEntryIndex > newest
    ? { firstKeptEntryIndex: newest, isSplitTurn: false }
    : charged;
}

/**
 * Prepare the summarization source from the branch.
 *
 * Returns `null` when nothing would be summarized (an empty span), including a
 * branch that ends at its own compaction.
 */
export function prepareSource(input: PrepareSourceInput): PreparedSource | null {
  const { branchEntries, contextWindow, thresholdRatio, settings } = input;
  const keepRecentEff = computeEffectiveKeepRecentTokens(
    settings.keepRecentTokens,
    contextWindow,
    thresholdRatio,
  );

  const projection = buildSessionProjection([...branchEntries]);
  const { entries: analysisEntries, projectedOffsets, messageOrdinals } = buildAnalysisEntries(projection);
  if (analysisEntries.length === 0) {
    if (branchEntries.length) input.onUnsafeCut?.("missing-visible-message");
    return null;
  }

  const cut = cutWithBrief(analysisEntries, projection, keepRecentEff);
  const analysis = analyzeSafeCuts(analysisEntries);
  const snapped = snapToSafeCut(analysis, cut.firstKeptEntryIndex, {
    keepRecentEff,
    contextWindow,
    isSpanMessage: isSpanMessageEntry,
    estimateEntryTokens: (entry) => (isSpanMessageEntry(entry) ? estimateTokens(entry.message) : 0),
  });
  if (!snapped.ok) {
    input.onUnsafeCut?.(snapped.reason);
    return null;
  }
  const first = visibleCut(analysisEntries, snapped.index);
  if (typeof first !== "number" || first !== snapped.index) {
    input.onUnsafeCut?.(typeof first === "number" ? "missing-visible-message" : first);
    return null;
  }
  const firstKeptEntry = analysisEntries[first];

  const spanEntryIds: { entryId: string; messageOrdinal: number }[] = [];
  const spanEntryMessages: SessionMessageEntry[] = [];
  let spanTokens = 0;
  for (let i = 0; i < first; i++) {
    const entry = analysisEntries[i];
    if (!isSpanMessageEntry(entry)) continue;
    spanEntryMessages.push(entry);
    spanEntryIds.push({ entryId: entry.id, messageOrdinal: messageOrdinals[i] });
    spanTokens += estimateTokens(entry.message);
  }
  const spanMessages = spanEntryMessages.map((entry) => entry.message);
  if (spanMessages.length === 0) return null;

  let keptTokens = 0;
  for (let i = first; i < analysisEntries.length; i++) {
    const entry = analysisEntries[i];
    if (isSpanMessageEntry(entry)) keptTokens += estimateTokens(entry.message);
  }
  const firstKeptProjectedMessageIndex = projectedOffsets[first] ?? projection.messages.length;
  const prefixMessagesToCut = projection.messages.slice(0, firstKeptProjectedMessageIndex);

  const previousCompactionEntry = projection.entries.find(
    (entry) => entry.sourceEntry.type === "compaction" && entry.messages.length > 0,
  );
  const previousCompaction = previousCompactionEntry?.sourceEntry;
  const previousSummary =
    previousCompaction?.type === "compaction" ? previousCompaction.summary : undefined;
  let previousSummaryTokens = 0;
  if (previousCompactionEntry) {
    for (const msg of previousCompactionEntry.messages) {
      if (msg.role === "compactionSummary") previousSummaryTokens += estimateTokens(msg);
    }
  }

  let previousManifest: VerbatimManifest | undefined;
  let previousManifestV3: VerbatimManifestV3 | undefined;
  let previousManifestRejected = false;
  if (previousCompaction?.type === "compaction") {
    const details = (previousCompaction as { details?: Record<string, unknown> }).details;
    const sealedV3 = details && typeof details === "object" ? details.verbatimManifestV3Sealed : undefined;
    const sealed = details && typeof details === "object" ? details.verbatimManifestSealed : undefined;
    const plain = details && typeof details === "object" ? details.verbatimManifest : undefined;
    if (sealed !== undefined) {
      const checked = verifyVerbatimManifest(sealed);
      if (checked.ok) {
        previousManifest = checked.manifest;
      } else {
        previousManifestRejected = true;
      }
    } else if (isValidPlainManifest(plain)) {
      previousManifest = plain;
    }
    if (sealedV3 !== undefined) {
      const checkedV3 = verifyVerbatimManifestV3(sealedV3);
      if (checkedV3.ok) previousManifestV3 = checkedV3.manifest;
    }
    if (!previousManifestV3 && previousManifest) {
      previousManifestV3 = {
        schema: MANIFEST_V3_SCHEMA,
        constraints: [],
        modifiedFiles: [],
        failedCommands: [],
        sha256Digests: previousManifest.sha256Digests,
        pinnedIdentifiers: [],
        verifiedChecks: [],
        readOnlyFiles: [],
        windowsPaths: previousManifest.windowsPaths,
        koreanSentences: previousManifest.koreanSentences,
      };
    }
    if (previousSummary) {
      const fromSummary = extractVerbatimManifest([{ summary: previousSummary }] as readonly RawMessage[]);
      previousManifest = previousManifest
        ? mergeVerbatimManifests(previousManifest, fromSummary)
        : fromSummary;
    }
  }

  const compactionSpanIndex = branchEntries.filter((entry) => entry.type === "compaction").length;

  return {
    previousSummary,
    ...(previousManifest ? { previousManifest } : {}),
    ...(previousManifestV3 ? { previousManifestV3 } : {}),
    ...(previousManifestRejected ? { previousManifestRejected } : {}),
    compactionSpanIndex,
    spanMessages,
    firstKeptEntryId: firstKeptEntry.id,
    tokensBefore: estimateProjectedContextTokens(projection, branchEntries),
    firstSpanEntryId: spanEntryMessages[0].id,
    lastSpanEntryId: spanEntryMessages[spanEntryMessages.length - 1].id,
    // Recompute split-turn status against snapped.index (never stale cut.isSplitTurn).
    isSplitTurn: isSpanMessageEntry(firstKeptEntry) && firstKeptEntry.message.role === "assistant",
    keepRecentEff,
    spanEntryIds,
    prefixMessagesToCut,
    previousSummaryTokens,
    spanTokens,
    keptTokens,
    snapDirection: snapped.direction,
  };
}

// ---------------------------------------------------------------------------
// Conservative character/structure fallback estimation (for usage: 0 / absent)
// ---------------------------------------------------------------------------

const CONSERVATIVE_CHARS_PER_TOKEN = 3;
const CONSERVATIVE_IMAGE_CHARS = 4_800;
const CONSERVATIVE_MESSAGE_OVERHEAD_TOKENS = 16;
const CONSERVATIVE_TOOL_OVERHEAD_TOKENS = 12;
const MAX_WALK_DEPTH = 6;

function weightedCharCount(text: string): number {
  let weight = 0;
  for (let i = 0; i < text.length; i++) {
    weight += text.charCodeAt(i) > 0x7f ? 2 : 1;
  }
  return weight;
}

function safeJsonChars(value: unknown): number {
  if (value === undefined || value === null) return 0;
  if (typeof value === "string") return weightedCharCount(value);
  try {
    return weightedCharCount(JSON.stringify(value) ?? "");
  } catch {
    return 0;
  }
}

function walkContentStats(
  value: unknown,
  seen: Set<object>,
  depth: number,
): { chars: number; toolBlocks: number } {
  if (value === undefined || value === null) return { chars: 0, toolBlocks: 0 };
  if (typeof value === "string") return { chars: weightedCharCount(value), toolBlocks: 0 };
  if (typeof value === "number" || typeof value === "boolean") {
    return { chars: String(value).length, toolBlocks: 0 };
  }
  if (typeof value !== "object" || depth > MAX_WALK_DEPTH) return { chars: 0, toolBlocks: 0 };
  if (seen.has(value)) return { chars: 0, toolBlocks: 0 };
  seen.add(value);

  if (Array.isArray(value)) {
    let chars = 0;
    let toolBlocks = 0;
    for (const item of value) {
      const sub = walkContentStats(item, seen, depth + 1);
      chars += sub.chars;
      toolBlocks += sub.toolBlocks;
    }
    return { chars, toolBlocks };
  }

  const record = value as Record<string, unknown>;
  const type = record.type;
  if (type === "text" && typeof record.text === "string") {
    return { chars: weightedCharCount(record.text), toolBlocks: 0 };
  }
  if (type === "thinking" && typeof record.thinking === "string") {
    return { chars: weightedCharCount(record.thinking), toolBlocks: 0 };
  }
  if (type === "image") {
    return { chars: CONSERVATIVE_IMAGE_CHARS, toolBlocks: 0 };
  }
  if (type === "toolCall") {
    const nameChars = typeof record.name === "string" ? weightedCharCount(record.name) : 0;
    const argChars = safeJsonChars(record.arguments);
    return { chars: nameChars + argChars, toolBlocks: 1 };
  }

  let chars = 0;
  let toolBlocks = 0;
  for (const [key, field] of Object.entries(record)) {
    if (key === "usage" || key === "timestamp" || key === "role" || key === "stopReason") {
      continue;
    }
    const sub = walkContentStats(field, seen, depth + 1);
    chars += sub.chars;
    toolBlocks += sub.toolBlocks;
  }
  return { chars, toolBlocks };
}

/**
 * Conservative character/structure token estimate for a single message.
 * Never returns less than the builtin `estimateTokens` for valid messages.
 */
export function estimateConservativeMessageTokens(message: unknown): number {
  if (typeof message !== "object" || message === null) return 0;
  let builtinEstimate = 0;
  try {
    builtinEstimate = estimateTokens(message as Parameters<typeof estimateTokens>[0]);
  } catch {
    builtinEstimate = 0;
  }

  const record = message as Record<string, unknown>;
  const role = typeof record.role === "string" ? record.role : undefined;
  const seen = new Set<object>();
  let chars = 0;
  let toolBlocks = role === "toolResult" ? 1 : 0;

  if (role === "system") {
    const c = walkContentStats(record.content, seen, 0);
    chars += c.chars;
    toolBlocks += c.toolBlocks;
    if (record.sections && typeof record.sections === "object") {
      for (const section of Object.values(record.sections as Record<string, unknown>)) {
        if (typeof section === "string") chars += weightedCharCount(section);
      }
    }
    if (record.toolsAdded !== undefined) chars += safeJsonChars(record.toolsAdded);
  } else if (role === "bashExecution") {
    if (typeof record.command === "string") chars += weightedCharCount(record.command);
    if (typeof record.output === "string") chars += weightedCharCount(record.output);
  } else if (role === "branchSummary" || role === "compactionSummary") {
    if (typeof record.summary === "string") chars += weightedCharCount(record.summary);
  } else {
    const c = walkContentStats(record.content ?? record, seen, 0);
    chars += c.chars;
    toolBlocks += c.toolBlocks;
  }

  if (chars === 0 && builtinEstimate === 0) return 0;
  const conservative =
    Math.ceil(chars / CONSERVATIVE_CHARS_PER_TOKEN) +
    CONSERVATIVE_MESSAGE_OVERHEAD_TOKENS +
    toolBlocks * CONSERVATIVE_TOOL_OVERHEAD_TOKENS;
  return Math.max(builtinEstimate, conservative);
}

/**
 * Conservative character/structure token estimate for an outbound provider
 * request payload (`before_provider_request`).
 */
export function estimateConservativePayloadTokens(payload: unknown): number {
  if (typeof payload !== "object" || payload === null) return 0;
  if (Array.isArray(payload)) {
    let sum = 0;
    for (const item of payload) sum += estimateConservativeMessageTokens(item);
    return sum;
  }
  const record = payload as Record<string, unknown>;
  let tokens = 0;
  let structured = false;

  const sys = record.systemPrompt ?? record.systemInstruction ?? record.system;
  if (sys !== undefined) {
    structured = true;
    const stats = walkContentStats(sys, new Set<object>(), 0);
    if (stats.chars > 0) {
      tokens += Math.ceil(stats.chars / CONSERVATIVE_CHARS_PER_TOKEN) + CONSERVATIVE_MESSAGE_OVERHEAD_TOKENS;
    }
  }

  const msgs = Array.isArray(record.messages)
    ? record.messages
    : Array.isArray(record.contents)
      ? record.contents
      : undefined;
  if (msgs !== undefined) {
    structured = true;
    for (const msg of msgs) tokens += estimateConservativeMessageTokens(msg);
  }

  if (Array.isArray(record.tools) && record.tools.length > 0) {
    structured = true;
    const toolChars = safeJsonChars(record.tools);
    if (toolChars > 0) {
      tokens +=
        Math.ceil(toolChars / CONSERVATIVE_CHARS_PER_TOKEN) +
        record.tools.length * CONSERVATIVE_TOOL_OVERHEAD_TOKENS;
    }
  }

  if (structured) return tokens;

  const fallback = walkContentStats(record, new Set<object>(), 0);
  if (fallback.chars === 0) return 0;
  return (
    Math.ceil(fallback.chars / CONSERVATIVE_CHARS_PER_TOKEN) +
    CONSERVATIVE_MESSAGE_OVERHEAD_TOKENS +
    fallback.toolBlocks * CONSERVATIVE_TOOL_OVERHEAD_TOKENS
  );
}

/**
 * Conservative branch-level context estimate respecting projections,
 * compactions, and context edits.
 */
export function estimateConservativeBranchTokens(
  branchEntries: readonly SessionEntry[],
  systemPrompt?: string,
): number {
  const projection = buildSessionProjection([...branchEntries]);
  const counted = dropFailedAssistantTurns(projection.messages);
  let hasSystem = false;
  let tokens = 0;
  for (const message of counted) {
    if ((message as { role?: string }).role === "system") hasSystem = true;
    tokens += estimateConservativeMessageTokens(message);
  }
  if (!hasSystem && typeof systemPrompt === "string" && systemPrompt.length > 0) {
    tokens +=
      Math.ceil(weightedCharCount(systemPrompt) / CONSERVATIVE_CHARS_PER_TOKEN) +
      CONSERVATIVE_MESSAGE_OVERHEAD_TOKENS;
  }
  return tokens;
}
