import { createHash } from "node:crypto";
import { estimateTokens } from "@code-yeongyu/senpi";
import { summaryTokens } from "../constants";
import { countNotesBlocks, DETAILS_ORIGIN, SUMMARY_SCHEMA, type GenerateInput, type GenerateOutcome } from "../generate";
import type { SnapCompactFallbackReason, SnapCompactMetricMode } from "../metrics";
import { computeCompactionAccounting } from "../token-accounting";
import { sealVerbatimManifest, stripFormattedManifest, verifyVerbatimManifest } from "../verbatim-manifest";
import type { SnapCompactConfig } from "./config";
import { partitionForSnapCompact, sealSnapCompactDescriptor, SNAPCOMPACT_ANCHOR_HEADER, type PartitionFailureReason } from "./plan";
import { checkRequestMediaBudget, evaluateSnapCompactGateA, formatProfileTupleKey, isValidVisionMaxDim, resolveVisionProfile, VISION_PROFILES } from "./profiles";
import type { SnapCompactProjectContext, SnapCompactProjectorOptions } from "./project";
import { renderSnapCompactPages } from "./renderer";
import { redactForSnapshot, type SnapshotPageRef, type SnapshotStore } from "./store";

type Success = Extract<GenerateOutcome, { status: "ok" }>;
export interface SnapshotRenderMetric {
  readonly mode: SnapCompactMetricMode;
  readonly profile: string;
  readonly pages: number;
  readonly rawBytes: number;
  readonly renderMs: number;
  readonly displacedTokens: number;
  readonly estimatedImageTokens: number;
  readonly savedTokens: number;
}
export interface SnapshotFallbackMetric {
  readonly mode: SnapCompactMetricMode;
  readonly profile: string;
  readonly reason: SnapCompactFallbackReason;
}
export interface SnapshotGeneration {
  readonly config: SnapCompactConfig;
  readonly store: Pick<SnapshotStore, "sessionHash" | "writePage">;
  readonly registryOverride?: SnapCompactProjectorOptions["registryOverride"];
  readonly render?: typeof renderSnapCompactPages;
  readonly now?: () => number;
  readonly onRender?: (event: SnapshotRenderMetric) => void;
  readonly onFallback?: (event: SnapshotFallbackMetric) => void;
}
export type SnapshotAttempt =
  | { readonly status: "sealed"; readonly outcome: Success; readonly flushMetric: () => void }
  | { readonly status: "fallback"; readonly flushMetric: () => void }
  | { readonly status: "cancelled" };

// Provider API aliases must match the transport used for context projection.
export function snapshotTransport(model: NonNullable<SnapCompactProjectContext["model"]>) {
  if (model.transport !== undefined) return model.transport;
  switch (`${model.provider}/${model.api}`) {
    case "dori-google/dori-agy": return "dori-acp";
    case "dori-codex/dori-codex-app-server": return "dori-codex-rpc";
    case "google-generative-ai/google-generative-ai": return "google-shared";
    default: return model.api;
  }
}

export function knownSnapCompactProfile(
  model: SnapCompactProjectContext["model"],
  layout: SnapCompactConfig["fontPreset"],
): string {
  if (!model) return "unknown";
  const key = formatProfileTupleKey({
    provider: model.provider, modelId: model.id, transport: snapshotTransport(model) ?? "", layout,
  });
  return Object.hasOwn(VISION_PROFILES, key) ? key : "unknown";
}

export function formatSnapCompactStatus(input: {
  readonly config: SnapCompactConfig;
  readonly model?: SnapCompactProjectContext["model"];
  readonly blockImages?: boolean;
  readonly registryOverride?: SnapCompactProjectorOptions["registryOverride"];
}): string {
  const { config, model, blockImages = false, registryOverride } = input;
  let profileStatus = "none";
  if (model && blockImages) {
    profileStatus = "ineligible(images-blocked)";
  } else if (model) {
    const resolved = resolveVisionProfile({
      provider: model.provider, modelId: model.id, transport: snapshotTransport(model) ?? "",
      modelInput: model.input, layout: config.fontPreset,
      allowStatefulDirectProviders: config.allowStatefulDirectProviders,
      enabledProfiles: config.enabledProfiles, registryOverride,
    });
    profileStatus = resolved.eligible
      ? (isValidVisionMaxDim(resolved.profile.maxDim) ? "eligible" : "ineligible(profile)")
      : `ineligible(${resolved.reason})`;
  }
  return `mode=${config.mode} layout=${config.fontPreset} maxPages=${config.maxPages} profile=${profileStatus} statefulDirect=${config.allowStatefulDirectProviders ? "on" : "off"}`;
}

function mapPartitionReason(reason: PartitionFailureReason): SnapCompactFallbackReason {
  switch (reason) {
    case "invalid-input": return "invalid-input";
    case "bidi-control": return "bidi-control";
    case "row-cap-overflow": return "row-cap-overflow";
    case "no-reduction": return "no-reduction";
    case "residual-secret":
    case "incomplete-private-key": return "redaction";
    case "invalid-mode":
    case "empty-body":
    case "manifest-truncated": return "plan";
    default: reason satisfies never; return "plan";
  }
}

type CandidateResult =
  | { readonly ok: false; readonly reason: SnapCompactFallbackReason }
  | { readonly ok: true; readonly text: Success; readonly plan: Extract<ReturnType<typeof partitionForSnapCompact>, { ok: true }> };

function deterministic(input: GenerateInput, config: SnapCompactConfig): CandidateResult {
  const { source, kind, jobId, inheritedTaskIntent } = input;
  const previousSummaryTokens = source.previousSummaryTokens ?? summaryTokens(source.previousSummary ?? "");
  const spanTokens = source.spanTokens ?? source.spanMessages.reduce((sum, msg) => sum + estimateTokens(msg), 0);
  const replacedTokens = spanTokens + previousSummaryTokens;
  const plan = partitionForSnapCompact({
    mode: "snapcompact", layout: config.fontPreset, maxPages: config.maxPages, manifestMaxChars: input.manifestMaxChars,
    spanMessages: source.spanMessages, previousManifest: source.previousManifest, previousManifestV3: source.previousManifestV3,
    kind, inheritedTaskIntent, replacedTokens,
  });
  if (!plan.ok) return { ok: false, reason: mapPartitionReason(plan.reason) };
  // A new raster only represents the new span. Keep the earlier handoff in
  // canonical text, with the merged manifest replacing the old formatted one.
  const prior = stripFormattedManifest(source.previousSummary);
  const summary = prior ? `${prior}\n\n${plan.canonicalSummary}` : plan.canonicalSummary;
  if (prior) {
    const checked = redactForSnapshot(summary);
    if (!checked.ok || checked.text !== summary) return { ok: false, reason: "redaction" };
  }
  const accounting = computeCompactionAccounting({
    spanTokens, previousSummaryTokens, keptTokens: source.keptTokens ?? Math.max(0, source.tokensBefore - replacedTokens),
    projectedTokensBefore: source.tokensBefore, newSummaryTokens: summaryTokens(summary),
  });
  if (!accounting.beneficial) return { ok: false, reason: "no-reduction" };
  const sealed = sealVerbatimManifest(plan.manifest, {
    sessionId: input.ctx.sessionManager?.getSessionId?.() ?? jobId, spanIndex: source.compactionSpanIndex ?? 0,
    notesText: stripFormattedManifest(summary), generatorArm: "snapcompact",
  });
  if (!verifyVerbatimManifest(sealed).ok) return { ok: false, reason: "anchor" };
  const text: Success = {
    status: "ok",
    result: {
      summary, firstKeptEntryId: source.firstKeptEntryId, tokensBefore: source.tokensBefore,
      estimatedTokensAfter: accounting.estimatedTokensAfter,
      details: {
        schema: SUMMARY_SCHEMA, origin: DETAILS_ORIGIN, taskIntent: inheritedTaskIntent,
        verbatimManifest: plan.manifest, verbatimManifestSealed: sealed,
        structuralYield: accounting.structuralYield,
        earlyCompaction: { v: 1, jobId, kind, notesBlocks: countNotesBlocks(summary), manifest: true },
      },
    },
  };
  return {
    ok: true, text, plan: prior ? {
      ...plan, summarySha256: createHash("sha256").update(summary).digest("hex"),
      wrapperEstimatedTokens: summaryTokens(`${SNAPCOMPACT_ANCHOR_HEADER}\n\n${summary}`),
    } : plan,
  };
}

function hybrid(text: Success, config: SnapCompactConfig): CandidateResult {
  const plan = partitionForSnapCompact({
    mode: "hybrid", canonicalSummary: text.result.summary, layout: config.fontPreset, maxPages: config.maxPages,
  });
  if (!plan.ok) return { ok: false, reason: mapPartitionReason(plan.reason) };
  // A redaction changing canonical text cannot describe the existing EC result.
  return plan.canonicalSummary === text.result.summary ? { ok: true, text, plan } : { ok: false, reason: "redaction" };
}

/** Optional enhancement only: metrics stay staged in flushMetric until the job validates branch freshness. */
export async function trySnapshot(
  session: SnapshotGeneration,
  input: GenerateInput,
  run: { readonly isCurrent: () => boolean; readonly text?: Success },
): Promise<SnapshotAttempt> {
  const { config, store, registryOverride, render = renderSnapCompactPages, now = Date.now } = session;
  if (config.mode === "text" || !run.isCurrent()) return { status: "cancelled" };
  const mode: SnapCompactMetricMode = config.mode;
  let activeProfile = "unknown";
  let metricEmitted = false;
  const stage = (emit: () => void) => () => {
    if (metricEmitted) return;
    metricEmitted = true;
    try { emit(); } catch (error) { // no-excuse-ok: catch - diagnostic observer must never fail generation.
      void error;
    }
  };
  const fallback = (reason: SnapCompactFallbackReason): SnapshotAttempt => {
    const event: SnapshotFallbackMetric = { mode, profile: activeProfile, reason };
    return { status: "fallback", flushMetric: stage(() => session.onFallback?.(event)) };
  };
  try {
    const { model } = input.ctx;
    activeProfile = knownSnapCompactProfile(model, config.fontPreset);
    if (!model?.input?.includes("image")) return fallback("model-no-image-input");
    if (input.ctx.getImageSettings?.().blockImages) return fallback("images-blocked");
    const resolved = resolveVisionProfile({
      provider: model.provider, modelId: model.id, transport: snapshotTransport(model) ?? "", modelInput: model.input,
      layout: config.fontPreset, allowStatefulDirectProviders: config.allowStatefulDirectProviders,
      enabledProfiles: config.enabledProfiles, registryOverride,
    });
    if (!resolved.eligible) return fallback(resolved.reason);
    if (!isValidVisionMaxDim(resolved.profile.maxDim)) return fallback("profile");
    activeProfile = formatProfileTupleKey(resolved.profile);
    const candidate = run.text ? hybrid(run.text, config) : deterministic(input, config);
    if (!candidate.ok) return fallback(candidate.reason);
    if (!candidate.text.result.details) return fallback("plan");
    const { plan, text } = candidate;
    const gate = evaluateSnapCompactGateA({
      displacedTextTokens: plan.displacedTextTokens, wrapperEstimatedTokens: plan.wrapperEstimatedTokens,
      pageCount: plan.estimatedPages, tokensPerPage: resolved.profile.tokensPerPage,
      minSavingsTokens: config.minSavingsTokens, minSavingsRatioBps: config.minSavingsRatioBps,
    });
    if (!gate.eligible) return fallback(gate.reason === "invalid-numeric" ? "invalid-input" : "insufficient-savings");
    if (!run.isCurrent()) return { status: "cancelled" };
    const spanIndex = input.source.compactionSpanIndex ?? 0;
    const renderStarted = now();
    const rendered = await render({
      text: plan.renderBody, span: spanIndex, layout: plan.layout, maxPages: config.maxPages,
    }, { signal: input.signal, pythonPath: config.pythonPath });
    if (!run.isCurrent()) return { status: "cancelled" };
    if (!rendered.ok) return fallback(rendered.code);
    if (rendered.pages.length !== plan.estimatedPages) return fallback("protocol-error");
    const sizes = rendered.pages.map(page => page.byteLength);
    const budget = checkRequestMediaBudget({
      profile: resolved.profile, snapshotPageRawBytes: sizes,
      existingUserImageRawBytes: 0, existingUserImageBase64Bytes: 0, existingNonMediaRpcBytes: 0,
    });
    if (!budget.eligible || budget.snapshotRawBytes > config.maxTotalBytes ||
        sizes.some(size => size > config.maxPageBytes)) return fallback("media");
    const pages: SnapshotPageRef[] = [];
    for (const png of rendered.pages) {
      const written = store.writePage(png);
      if (!written.ok) return fallback("store");
      pages.push(written.page);
    }
    const sealed = sealSnapCompactDescriptor({
      sessionHash: store.sessionHash, spanIndex, firstKeptEntryId: text.result.firstKeptEntryId,
      summarySha256: plan.summarySha256, bodySha256: plan.bodySha256, layout: plan.layout,
      rendererFingerprint: rendered.rendererFingerprint, pages,
    });
    if (!sealed.ok) return fallback("descriptor");
    const elapsed = now() - renderStarted;
    const renderMs = Number.isFinite(elapsed) && elapsed > 0 ? Math.min(Number.MAX_SAFE_INTEGER, Math.trunc(elapsed)) : 0;
    const event: SnapshotRenderMetric = {
      mode, profile: activeProfile, pages: rendered.pages.length, rawBytes: budget.snapshotRawBytes, renderMs,
      displacedTokens: plan.displacedTextTokens, estimatedImageTokens: gate.estimatedImageTokens, savedTokens: gate.savedTokens,
    };
    return {
      status: "sealed",
      outcome: { ...text, result: { ...text.result, details: { ...candidate.text.result.details, snapcompact: sealed.descriptor } } },
      flushMetric: stage(() => session.onRender?.(event)),
    };
  } catch (error) { // no-excuse-ok: catch - optional renderer, host settings and filesystem failures are not EC failures.
    void error;
    return run.isCurrent() ? fallback("error") : { status: "cancelled" };
  }
}
