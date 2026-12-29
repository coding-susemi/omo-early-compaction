import { estimateTokens } from "@code-yeongyu/senpi";
import type { Api, AssistantMessage, Model, Usage } from "@earendil-works/pi-ai";
import { partitionSpanMessages } from "./chunk-plan";
import { NOTES_SECTION_TITLES } from "./constants";
import type { JobKind } from "./policy";
import type { PreparedSource } from "./prepare";

export interface ReasoningSuppressionOptions {
  preferDisabledThinking?: boolean;
  reasoningEffort?: "minimal" | "low" | "medium" | "high" | "xhigh" | "max";
  thinkingEnabled?: boolean;
  thinking?: { enabled: boolean };
}

type ThinkingLevelMapLike = Readonly<Record<string, string | null | undefined>>;

interface ModelReasoningMeta {
  readonly thinkingLevelMap?: ThinkingLevelMapLike;
  readonly compat?: {
    readonly supportsDisabledThinking?: boolean;
  };
}

function lowestSupportedEffort(
  levelMap: ThinkingLevelMapLike | undefined,
): "minimal" | "low" | undefined {
  if (!levelMap) return undefined;
  if (typeof levelMap.minimal === "string") return "minimal";
  if (typeof levelMap.low === "string") return "low";
  return undefined;
}

export type ReasoningSuppressionMode = "out-of-band" | "in-band";

export interface ResolveReasoningSuppressionOptions {
  readonly mode?: ReasoningSuppressionMode | undefined;
}

export function resolveReasoningSuppressionOptions(
  model: Model<Api>,
  options: ResolveReasoningSuppressionOptions = {},
): ReasoningSuppressionOptions {
  if (options.mode === "in-band") return {};
  if (!model.reasoning) return {};

  const meta = model as unknown as ModelReasoningMeta;
  const levelMap = meta.thinkingLevelMap;
  const supportsDisabledThinking = meta.compat?.supportsDisabledThinking;

  switch (model.api) {
    case "openai-completions": {
      const canDisable =
        supportsDisabledThinking !== false && levelMap?.off !== null;
      if (canDisable) {
        return { preferDisabledThinking: true };
      }
      const effort = lowestSupportedEffort(levelMap);
      return effort ? { reasoningEffort: effort } : {};
    }
    case "openai-responses":
    case "azure-openai-responses":
    case "openai-codex-responses": {
      if (levelMap) {
        if (typeof levelMap.off === "string") return {};
        const effort = lowestSupportedEffort(levelMap);
        return effort ? { reasoningEffort: effort } : {};
      }
      return { reasoningEffort: "low" };
    }
    case "anthropic-messages":
      return { thinkingEnabled: false };
    case "google-generative-ai":
    case "google-gemini-cli":
    case "google-vertex":
      return { thinking: { enabled: false } };
    default:
      return {};
  }
}

function estimatePlainTextTokens(text: string): number {
  if (text === "") return 0;
  return estimateTokens({
    role: "user",
    content: [{ type: "text", text }],
    timestamp: 0,
  });
}

function thinkingBlockTokens(response: AssistantMessage): number {
  let total = 0;
  for (const block of response.content) {
    if (
      block.type === "thinking" &&
      typeof block.thinking === "string" &&
      block.thinking.length > 0
    ) {
      total += estimatePlainTextTokens(block.thinking);
    }
  }
  return total;
}

function reportedReasoningTokens(usage: Usage | undefined): number {
  if (!usage) return 0;
  const value = usage.reasoning;
  return typeof value === "number" && Number.isFinite(value) && value > 0 ? value : 0;
}

export function extractEffectiveReasoningTokens(response: AssistantMessage): number {
  const reportedReasoning = reportedReasoningTokens(response.usage);
  const blockReasoning = thinkingBlockTokens(response);
  return Math.max(reportedReasoning, blockReasoning);
}

export type ReasoningExhaustedResult =
  | { readonly exhausted: true; readonly reasoningTokens: number }
  | { readonly exhausted: false; readonly reasoningTokens: number };

export function isReasoningExhaustedEmpty(
  response: AssistantMessage,
  rawText: string,
): ReasoningExhaustedResult {
  const reasoningTokens = extractEffectiveReasoningTokens(response);
  if (response.stopReason === "aborted" || response.stopReason === "error") {
    return { exhausted: false, reasoningTokens };
  }
  if (rawText.trim() === "" && reasoningTokens > 0) {
    return { exhausted: true, reasoningTokens };
  }
  return { exhausted: false, reasoningTokens };
}

function hasUnclosedCodeFence(text: string): boolean {
  let openFence: "`" | "~" | null = null;
  for (const line of text.split(/\r?\n/)) {
    const trimmed = line.trimStart();
    if (openFence === null) {
      if (trimmed.startsWith("```")) openFence = "`";
      else if (trimmed.startsWith("~~~")) openFence = "~";
    } else if (
      (openFence === "`" && /^`{3,}\s*$/.test(trimmed)) ||
      (openFence === "~" && /^~{3,}\s*$/.test(trimmed))
    ) {
      openFence = null;
    }
  }
  return openFence !== null;
}

function escapeRegExp(literal: string): string {
  return literal.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
}

export function isSummaryStructurallyComplete(rawText: string, kind: JobKind): boolean {
  const trimmed = rawText.trim();
  if (trimmed === "") return false;
  if (hasUnclosedCodeFence(trimmed)) return false;

  const openTaskIntent = /<task[-_]intent>/i.exec(trimmed);
  if (openTaskIntent) {
    const closeTaskIntent = /<\/task[-_]intent>/i.exec(trimmed.slice(openTaskIntent.index));
    if (!closeTaskIntent) return false;
  }

  const openSummary = /<summary>/i.exec(trimmed);
  if (openSummary) {
    const closeSummary = /<\/summary>/i.exec(trimmed.slice(openSummary.index));
    if (!closeSummary) return false;
    const inner = trimmed
      .slice(openSummary.index + openSummary[0].length, openSummary.index + closeSummary.index)
      .trim();
    if (inner === "") return false;
  }

  if (kind === "notes" || kind === "cliff-leaf") {
    for (const title of NOTES_SECTION_TITLES) {
      const headingRe = new RegExp(`^##\\s+${escapeRegExp(title)}\\b`, "im");
      if (!headingRe.test(trimmed)) return false;
    }
    const lastTitle = NOTES_SECTION_TITLES[NOTES_SECTION_TITLES.length - 1];
    const lastRe = new RegExp(`^##\\s+${escapeRegExp(lastTitle)}[^\\n]*\\n([\\s\\S]*)$`, "im");
    const lastMatch = lastRe.exec(trimmed);
    return lastMatch !== null && lastMatch[1]!.trim().length > 0;
  }

  const hasNumberedSections = /^##\s*1\./m.test(trimmed);
  if (hasNumberedSections) {
    const sec7 = /^##\s*7\.[^\n]*\n([\s\S]*)$/im.exec(trimmed);
    if (!sec7) return false;
    const afterSec7 = sec7[1]!.replace(/<\/summary>\s*$/i, "").trim();
    if (afterSec7.length === 0) return false;
  }

  return openSummary !== null || hasNumberedSections;
}

export function isResponseTruncated(input: {
  readonly response: AssistantMessage;
  readonly rawText: string;
  readonly maxTokens: number;
  readonly truncationRatio: number;
  readonly kind: JobKind;
}): boolean {
  const { response, rawText, maxTokens, truncationRatio, kind } = input;
  if (response.stopReason === "length") return true;
  if (rawText === "") return false;

  const usage = response.usage as Usage | undefined;
  const reportedOutput =
    usage && Number.isFinite(usage.output) && usage.output > 0 ? usage.output : 0;
  const visibleTextTokens = estimatePlainTextTokens(rawText);
  const totalOutputTokens = reportedOutput > 0 ? reportedOutput : visibleTextTokens;
  const threshold = truncationRatio * maxTokens;

  if (totalOutputTokens < threshold) return false;

  const reportedReasoning = reportedReasoningTokens(usage);
  const effectiveReasoning = extractEffectiveReasoningTokens(response);

  if (effectiveReasoning <= 0) return true;

  const visibleOutputTokens =
    reportedReasoning > 0
      ? Math.max(0, totalOutputTokens - reportedReasoning)
      : visibleTextTokens;
  if (visibleOutputTokens >= threshold) return true;

  return !isSummaryStructurallyComplete(rawText, kind);
}

type SpanMessages = PreparedSource["spanMessages"];

export function splitSpanMessages(
  spanMessages: SpanMessages,
): readonly [SpanMessages, SpanMessages] | null {
  const parts = partitionSpanMessages(spanMessages, 2);
  if (!parts || parts.length < 2) return null;
  return [parts[0]!, parts[1]!];
}
