/**
 * Unified 3-level LCM convergence orchestrator (L1 direct -> L2 safe K-chunk map-reduce -> L3 deterministic fallback).
 * Enforces hard MAX_LLM_CALLS = 6 and passes through abort/auth/rate-limit/unavailable/rejected without fallback masking.
 */
import { summaryTokens } from "./constants";
import { partitionSpanMessages } from "./chunk-plan";
import { synthesizeDeterministicFallback } from "./deterministic-summary";
import type { VerbatimManifestV3 } from "./manifest-v3";
import type { PreparedSource } from "./prepare";

export const DEFAULT_MAX_LLM_CALLS = 6;
export type EscalationLevel = 1 | 2 | 3;
export type PassThroughError = "aborted" | "auth" | "rate-limited" | "unavailable" | "rejected";
export type ConvergenceReason = PassThroughError | "truncated" | "reasoning-exhausted" | "no-reduction" | "error";

export type LevelAttemptResult =
  | { readonly status: "ok"; readonly text: string; readonly usageTokens?: number }
  | { readonly status: "error"; readonly reason: ConvergenceReason; readonly usageTokens?: number };

export interface ConvergenceInput {
  readonly kind: "notes" | "cliff-leaf" | "rewrite" | "rewrite-first" | "rewrite-consolidate";
  readonly spanMessages: PreparedSource["spanMessages"];
  readonly replacedTokens: number;
  readonly maxTokens: number;
  readonly fitsLevel1: boolean;
  readonly maxLlmCalls?: number;
  readonly remainingMs: () => number;
  readonly allowLevel3Fallback: boolean;
  readonly inheritedTaskIntent?: string;
  readonly manifestV3?: VerbatimManifestV3;
  readonly lastAssistantSnippet?: string;
  readonly runDirect: (opts: { readonly concise: boolean; readonly maxTokensCap: number }) => Promise<LevelAttemptResult>;
  readonly runChunk: (chunk: PreparedSource["spanMessages"], idx: number, total: number) => Promise<LevelAttemptResult>;
  readonly runReduce: (partials: readonly string[]) => Promise<LevelAttemptResult>;
  readonly assembleFullSummary?: (body: string) => string;
}

export type ConvergenceOutcome =
  | { readonly status: "ok"; readonly text: string; readonly escalationLevel: EscalationLevel; readonly attempts: number; readonly totalUsageTokens: number }
  | { readonly status: "failed"; readonly reason: ConvergenceReason; readonly escalationLevel: EscalationLevel; readonly attempts: number; readonly totalUsageTokens: number };

const PASS_THROUGH = new Set<ConvergenceReason>(["aborted", "auth", "rate-limited", "unavailable", "rejected"]);

export function verifyAssembledFallbackReduction(input: {
  readonly fullAssembledSummary: string;
  readonly replacedTokens: number;
}): { readonly ok: boolean; readonly assembledTokens: number } {
  const assembledTokens = summaryTokens(input.fullAssembledSummary);
  return { ok: Number.isFinite(input.replacedTokens) && assembledTokens < input.replacedTokens, assembledTokens };
}

export async function runConvergence(input: ConvergenceInput): Promise<ConvergenceOutcome> {
  const maxCalls = Math.min(DEFAULT_MAX_LLM_CALLS, Math.max(1, input.maxLlmCalls ?? DEFAULT_MAX_LLM_CALLS));
  let attempts = 0;
  let totalUsageTokens = 0;
  let lastLevel: EscalationLevel = 1;

  const tryL3 = (fallbackReason: ConvergenceReason): ConvergenceOutcome => {
    if (!input.allowLevel3Fallback) {
      return { status: "failed", reason: fallbackReason, escalationLevel: lastLevel, attempts, totalUsageTokens };
    }
    const l3 = synthesizeDeterministicFallback({
      kind: input.kind,
      replacedTokens: input.replacedTokens,
      ...(input.inheritedTaskIntent ? { inheritedTaskIntent: input.inheritedTaskIntent } : {}),
      ...(input.manifestV3 ? { manifestV3: input.manifestV3 } : {}),
      ...(input.lastAssistantSnippet ? { lastAssistantSnippet: input.lastAssistantSnippet } : {}),
    });
    if (!l3.ok) {
      return { status: "failed", reason: "no-reduction", escalationLevel: 3, attempts, totalUsageTokens };
    }
    // R2 note: validate positive token reduction on the fully assembled fallback (headers + inherited summary + manifest).
    if (input.assembleFullSummary) {
      const assembled = input.assembleFullSummary(l3.summary);
      if (!verifyAssembledFallbackReduction({ fullAssembledSummary: assembled, replacedTokens: input.replacedTokens }).ok) {
        return { status: "failed", reason: "no-reduction", escalationLevel: 3, attempts, totalUsageTokens };
      }
    }
    return { status: "ok", text: l3.summary, escalationLevel: 3, attempts, totalUsageTokens };
  };

  if (input.remainingMs() < 15_000) return tryL3("truncated");

  if (input.fitsLevel1 && attempts < maxCalls) {
    lastLevel = 1;
    attempts += 1;
    const first = await input.runDirect({ concise: false, maxTokensCap: input.maxTokens });
    totalUsageTokens += first.usageTokens ?? 0;
    if (first.status === "ok") return { status: "ok", text: first.text, escalationLevel: 1, attempts, totalUsageTokens };
    if (PASS_THROUGH.has(first.reason)) return { status: "failed", reason: first.reason, escalationLevel: 1, attempts, totalUsageTokens };
    if (first.reason === "reasoning-exhausted") return tryL3("reasoning-exhausted");

    const retryCap = Math.min(Math.floor(input.maxTokens * 0.75), Math.floor(input.replacedTokens * 0.6));
    if (attempts < maxCalls && retryCap > 0 && retryCap < input.maxTokens && input.remainingMs() >= 15_000) {
      attempts += 1;
      const retry = await input.runDirect({ concise: true, maxTokensCap: retryCap });
      totalUsageTokens += retry.usageTokens ?? 0;
      if (retry.status === "ok") return { status: "ok", text: retry.text, escalationLevel: 1, attempts, totalUsageTokens };
      if (PASS_THROUGH.has(retry.reason)) return { status: "failed", reason: retry.reason, escalationLevel: 1, attempts, totalUsageTokens };
      if (retry.reason === "reasoning-exhausted") return tryL3("reasoning-exhausted");
    }
  }

  const kEff = Math.min(4, maxCalls - attempts - 1);
  if (kEff >= 2 && input.remainingMs() >= 30_000) {
    const chunks = partitionSpanMessages(input.spanMessages, Math.min(4, kEff) as 2 | 3 | 4);
    if (chunks && chunks.length >= 2 && chunks.length + 1 <= maxCalls - attempts) {
      lastLevel = 2;
      const partials = new Array<string>(chunks.length);
      for (let i = 0; i < chunks.length; i += 2) {
        const batch = chunks.slice(i, i + 2);
        attempts += batch.length;
        const results = await Promise.all(batch.map((c, j) => input.runChunk(c, i + j, chunks.length)));
        for (let j = 0; j < results.length; j++) {
          const r = results[j]!;
          totalUsageTokens += r.usageTokens ?? 0;
          if (r.status === "error") {
            if (PASS_THROUGH.has(r.reason)) return { status: "failed", reason: r.reason, escalationLevel: 2, attempts, totalUsageTokens };
            return tryL3(r.reason);
          }
          partials[i + j] = r.text;
        }
      }
      if (attempts < maxCalls && input.remainingMs() >= 15_000) {
        attempts += 1;
        const reduced = await input.runReduce(partials);
        totalUsageTokens += reduced.usageTokens ?? 0;
        if (reduced.status === "ok") return { status: "ok", text: reduced.text, escalationLevel: 2, attempts, totalUsageTokens };
        if (PASS_THROUGH.has(reduced.reason)) return { status: "failed", reason: reduced.reason, escalationLevel: 2, attempts, totalUsageTokens };
        return tryL3(reduced.reason);
      }
    }
  }

  return tryL3("truncated");
}
