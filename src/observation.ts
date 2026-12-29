/**
 * Pure Stage A observation masking planner and Senpi ContextEditEntryDraft builder.
 * Never mutates input arrays or message objects.
 */
import { redactSecrets, type OffloadWriteResult } from "./offload-store";

export type MaskableMessage = Record<string, unknown> & {
  readonly role?: string;
  readonly content?: unknown;
  readonly toolCallId?: string;
  readonly toolName?: string;
  readonly isError?: boolean;
  readonly exitCode?: number;
  readonly command?: string;
  readonly output?: string;
};

export type OffloadCallback = (
  rawText: string,
  meta: { readonly tool: string; readonly isError: boolean },
) => OffloadWriteResult;

export interface SpanEntryIdentity {
  readonly entryId: string;
  readonly messageOrdinal: number;
}

export interface PreSummarizationMaskingInput {
  readonly spanMessages: readonly MaskableMessage[];
  readonly spanEntryIds: readonly SpanEntryIdentity[];
  readonly minChars?: number;
  readonly keepRecentTurns?: number;
  readonly keepRecentMinTokens?: number;
  readonly offload: OffloadCallback;
}

export interface PreSummarizationMaskingResult {
  readonly maskedMessages: readonly MaskableMessage[];
  readonly offloadedHandles: readonly string[];
  readonly rawChars: number;
  readonly maskedChars: number;
  readonly savedTokens: number;
}

export interface ProjectedEntryLike {
  readonly sourceEntry: {
    readonly id: string;
    readonly type: string;
    readonly message?: MaskableMessage;
  };
  readonly messages: readonly MaskableMessage[];
}

export interface ContextEditEntryDraft {
  readonly type: "context_edit";
  readonly targetId: string;
  readonly replacement: {
    readonly content: readonly [{ readonly type: "text"; readonly text: string }];
  };
}

export interface LiveContextEditsInput {
  readonly projectionEntries: readonly ProjectedEntryLike[];
  readonly cacheState: "warm" | "cold" | "unknown";
  readonly usageTokens: number;
  readonly contextWindow: number;
  readonly stageAMaskRatio?: number;
  readonly batchMinSavingsTokens?: number;
  readonly minChars?: number;
  readonly keepRecentTurns?: number;
  readonly keepRecentMinTokens?: number;
  readonly offload: OffloadCallback;
}

const DEFAULT_MIN_CHARS = 2_400;
const DEFAULT_KEEP_RECENT_TURNS = 2;
const DEFAULT_KEEP_RECENT_MIN_TOKENS = 8_192;
const DEFAULT_STAGE_A_RATIO = 0.55;
const DEFAULT_BATCH_MIN_SAVINGS = 4_096;
const ERROR_HINT_RE = /(?:error:|exception|traceback|failed|non-zero|exit code [1-9])/i;

function extractRawText(message: MaskableMessage): string {
  if (message.role === "bashExecution") {
    const cmd = typeof message.command === "string" ? message.command : "";
    const out = typeof message.output === "string" ? message.output : "";
    return cmd ? `$ ${cmd}\n${out}` : out;
  }
  const content = message.content;
  if (typeof content === "string") return content;
  if (Array.isArray(content)) {
    const parts: string[] = [];
    for (const block of content) {
      if (typeof block === "string") parts.push(block);
      else if (block && typeof block === "object" && "text" in block && typeof (block as { text?: unknown }).text === "string") {
        parts.push((block as { text: string }).text);
      }
    }
    return parts.join("\n");
  }
  return "";
}

function approxTokens(chars: number): number {
  return Math.ceil(chars / 4);
}

function isErrorMessage(message: MaskableMessage, rawText: string): boolean {
  if (message.isError === true) return true;
  if (typeof message.exitCode === "number" && message.exitCode !== 0) return true;
  return ERROR_HINT_RE.test(rawText.slice(-1_000));
}

function clipLine(line: string, maxLen: number): string {
  return line.length <= maxLen ? line : `${line.slice(0, maxLen - 3)}...`;
}

function buildCompactStub(handle: string, tool: string, isError: boolean, rawText: string): string {
  const bytes = Buffer.byteLength(rawText, "utf8");
  const lines = redactSecrets(rawText).split(/\r?\n/);
  const header = `[OFFLOADED ${handle} | tool=${tool} | isError=${String(isError)} | ${bytes}B / ${lines.length} lines]`;
  if (isError) {
    const tail = lines.slice(-30).map((l) => clipLine(l, 120));
    const kept = tail.length > 0 ? tail : lines.slice(0, 4).map((l) => clipLine(l, 120));
    return `${header}\nerror_tail:\n${kept.join("\n")}\nretrieve: ec_grep("${handle}", pattern) | ec_expand("${handle}")`;
  }
  const head = clipLine(lines[0] ?? "", 90);
  const tail = clipLine(lines[lines.length - 1] ?? "", 90);
  return `${header}\nhead: ${head}\ntail: ${tail}\nretrieve: ec_grep("${handle}", pattern) | ec_expand("${handle}")`;
}

function computeProtectedTailStart(
  messages: readonly MaskableMessage[],
  keepRecentTurns: number,
  keepRecentMinTokens: number,
): number {
  let turns = 0;
  let tokens = 0;
  for (let i = messages.length - 1; i >= 0; i--) {
    const msg = messages[i];
    tokens += approxTokens(extractRawText(msg).length);
    if (msg.role === "user" || msg.role === "assistant") turns += 1;
    if (turns >= keepRecentTurns && tokens >= keepRecentMinTokens) return i;
  }
  return 0;
}

function replaceMessageText(message: MaskableMessage, stub: string): MaskableMessage {
  if (message.role === "bashExecution") {
    return { ...message, output: stub };
  }
  return { ...message, content: [{ type: "text", text: stub }] };
}

export function planPreSummarizationMasking(
  input: PreSummarizationMaskingInput,
): PreSummarizationMaskingResult {
  const minChars = input.minChars ?? DEFAULT_MIN_CHARS;
  const keepRecentTurns = input.keepRecentTurns ?? DEFAULT_KEEP_RECENT_TURNS;
  const keepRecentMinTokens = input.keepRecentMinTokens ?? DEFAULT_KEEP_RECENT_MIN_TOKENS;
  const tailStart = computeProtectedTailStart(input.spanMessages, keepRecentTurns, keepRecentMinTokens);

  const maskedMessages: MaskableMessage[] = [];
  const offloadedHandles: string[] = [];
  let rawChars = 0;
  let maskedChars = 0;

  for (let i = 0; i < input.spanMessages.length; i++) {
    const msg = input.spanMessages[i];
    const raw = extractRawText(msg);
    rawChars += raw.length;
    const eligibleRole = msg.role === "toolResult" || msg.role === "bashExecution";
    if (!eligibleRole || i >= tailStart || raw.length < minChars) {
      maskedMessages.push(msg);
      maskedChars += raw.length;
      continue;
    }
    const tool = typeof msg.toolName === "string" && msg.toolName ? msg.toolName : msg.role === "bashExecution" ? "bash" : "tool";
    const isErr = isErrorMessage(msg, raw);
    const written = input.offload(raw, { tool, isError: isErr });
    if (!written.ok) {
      maskedMessages.push(msg);
      maskedChars += raw.length;
      continue;
    }
    const stub = buildCompactStub(written.handle, tool, isErr, raw);
    offloadedHandles.push(written.handle);
    maskedMessages.push(replaceMessageText(msg, stub));
    maskedChars += stub.length;
  }

  return {
    maskedMessages,
    offloadedHandles,
    rawChars,
    maskedChars,
    savedTokens: Math.max(0, approxTokens(rawChars - maskedChars)),
  };
}

export function planLiveContextEdits(input: LiveContextEditsInput): ContextEditEntryDraft[] {
  const ratio = input.stageAMaskRatio ?? DEFAULT_STAGE_A_RATIO;
  const minSavings = input.batchMinSavingsTokens ?? DEFAULT_BATCH_MIN_SAVINGS;
  const minChars = input.minChars ?? DEFAULT_MIN_CHARS;
  const keepRecentTurns = input.keepRecentTurns ?? DEFAULT_KEEP_RECENT_TURNS;
  const keepRecentMinTokens = input.keepRecentMinTokens ?? DEFAULT_KEEP_RECENT_MIN_TOKENS;

  const gateOpen = input.cacheState === "cold" || input.usageTokens >= ratio * input.contextWindow;
  if (!gateOpen) return [];

  const flatMessages = input.projectionEntries.map((pe) => pe.sourceEntry.message ?? pe.messages[0] ?? {});
  const tailStart = computeProtectedTailStart(flatMessages, keepRecentTurns, keepRecentMinTokens);

  const candidates: Array<{ targetId: string; raw: string; tool: string; isErr: boolean }> = [];
  let estimatedSavingsChars = 0;
  for (let i = 0; i < input.projectionEntries.length; i++) {
    if (i >= tailStart) break;
    const src = input.projectionEntries[i].sourceEntry;
    // STRICT: Senpi ContextEditableContent supports toolResult only (never bashExecution).
    if (src.type !== "message" || !src.message || src.message.role !== "toolResult") continue;
    const raw = extractRawText(src.message);
    if (raw.length < minChars) continue;
    const tool = typeof src.message.toolName === "string" && src.message.toolName ? src.message.toolName : "tool";
    const isErr = isErrorMessage(src.message, raw);
    candidates.push({ targetId: src.id, raw, tool, isErr });
    estimatedSavingsChars += Math.max(0, raw.length - (isErr ? 1_200 : 320));
  }

  if (approxTokens(estimatedSavingsChars) < minSavings) return [];

  const drafts: ContextEditEntryDraft[] = [];
  let actualSavedChars = 0;
  for (const c of candidates) {
    const written = input.offload(c.raw, { tool: c.tool, isError: c.isErr });
    if (!written.ok) continue;
    const stub = buildCompactStub(written.handle, c.tool, c.isErr, c.raw);
    actualSavedChars += Math.max(0, c.raw.length - stub.length);
    drafts.push({
      type: "context_edit",
      targetId: c.targetId,
      replacement: { content: [{ type: "text", text: stub }] },
    });
  }
  return approxTokens(actualSavedChars) >= minSavings ? drafts : [];
}
