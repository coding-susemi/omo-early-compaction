// allow: SIZE_OK — Todo 6 confines context projection, pin-state management, and base64 cache enforcement to this single module.
import { createHash } from "node:crypto";
import { convertToLlm, type ContextEvent } from "@code-yeongyu/senpi";
import { summaryTokens } from "../constants";
import { verifyVerbatimManifest } from "../verbatim-manifest";
import { verifyVerbatimManifestV3 } from "../manifest-v3";
import type { SnapCompactConfig } from "./config";
import { partitionForSnapCompact, SNAPCOMPACT_ANCHOR_HEADER, verifySnapCompactDescriptor, type SnapCompactDescriptor } from "./plan";
import { assertSafeDomainInt, checkRequestMediaBudget, evaluateSnapCompactGateA, formatProfileTupleKey, isValidVisionMaxDim, resolveVisionProfile, VISION_PROFILES, type VisionProfile } from "./profiles";
import type { SnapshotStore } from "./store";

export const SNAPCOMPACT_CUSTOM_TYPE = "early-compaction.snapcompact" as const;
export const MAX_SESSION_CACHE_BYTES = 16 * 1024 * 1024;
// Senpi elides historical images above this base64 limit, even on uncapped routes.
const TRANSPORT_IMAGE_BUDGET_BYTES = 24 * 1024 * 1024;
// Before == the last sextet must end in four zero bits; before = it must end in two.
const CANONICAL_BASE64 = /^[A-Za-z0-9+/]+(?:[AQgw]==|[AEIMQUYcgkosw048]=)?$/;

type Message = ContextEvent["messages"][number] & { readonly firstKeptEntryId?: string };
type Summary = Extract<Message, { role: "compactionSummary" }> & { readonly details: Record<string, unknown> };
type Pin = "image" | "text";
type ActiveMode = Exclude<SnapCompactConfig["mode"], "text">;
type Fallback = "ambiguous" | "chunk-log" | "profile" | "descriptor" | "anchor" | "savings" | "media" | "store" | "invalid-input";
type FallbackMetric = { readonly mode: ActiveMode; readonly profile: string; readonly reason: Fallback };
export interface SnapCompactProjectEvent {
  readonly type?: "context";
  readonly source?: ContextEvent["source"];
  readonly messages: readonly Message[];
}
export interface ActiveCompactionSummary {
  readonly summary: string;
  readonly tokensBefore: number;
  readonly firstKeptEntryId?: string;
  readonly details: Record<string, unknown>;
  readonly timestamp?: number;
}
export interface SnapCompactProjectContext {
  readonly model?: {
    readonly provider: string; readonly id: string; readonly api?: string;
    readonly transport?: string; readonly input?: readonly string[];
  };
  readonly dormant?: boolean;
  readonly blockImages?: boolean;
  readonly settings?: { readonly blockImages?: boolean };
  /** Active branch compaction entry used when an earlier context handler already ran convertToLlm. */
  readonly activeCompaction?: ActiveCompactionSummary;
}
type Model = NonNullable<SnapCompactProjectContext["model"]>;
export interface SnapCompactProjectorOptions {
  readonly config?: SnapCompactConfig;
  readonly store: Pick<SnapshotStore, "sessionHash" | "readPageSet">;
  readonly registryOverride?: Readonly<Record<string, VisionProfile>>;
  readonly resolveTransport?: (model: Model) => string | undefined;
  readonly now?: () => number;
  readonly metrics?: {
    readonly onFallback?: (event: FallbackMetric) => void;
    readonly onProject?: (event: {
      readonly mode: ActiveMode; readonly profile: string;
      readonly pages: number; readonly rawBytes: number; readonly displacedTokens: number;
      readonly estimatedImageTokens: number; readonly savedTokens: number; readonly projectMs: number;
    }) => void;
  };
}
export interface SnapCompactProjector {
  readonly onContext: (event: SnapCompactProjectEvent, ctx: SnapCompactProjectContext) => Required<Pick<ContextEvent, "messages">> | undefined;
  readonly invalidate: (reason?: string) => void;
  readonly disableForSession: (reason?: string) => void;
  readonly getPinState: (summarySha256: string) => Pin | undefined;
  readonly getCacheBytes: () => number;
}

function record(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null;
}
function candidate(message: Message): message is Summary {
  return message.role === "compactionSummary" && record(message.details) && "snapcompact" in message.details;
}
function convertedSummaryText(entry: ActiveCompactionSummary): string | undefined {
  const out = convertToLlm([{
    role: "compactionSummary",
    summary: entry.summary,
    tokensBefore: entry.tokensBefore,
    timestamp: 0,
  }])[0];
  if (!out || out.role !== "user" || !Array.isArray(out.content) || out.content.length !== 1) return undefined;
  const block = out.content[0];
  return block?.type === "text" && typeof block.text === "string" ? block.text : undefined;
}
function matchesConvertedSummary(message: Message, expectedText: string): boolean {
  if (message.role !== "user") return false;
  if (message.content === expectedText) return true;
  return Array.isArray(message.content) && message.content.length === 1 &&
    message.content[0]?.type === "text" && message.content[0].text === expectedText;
}
function defaultTransport(model: Model) {
  if (model.transport !== undefined) return model.transport;
  if (model.provider === "dori-google" && model.api === "dori-agy") return "dori-acp";
  if (model.provider === "dori-codex" && model.api === "dori-codex-app-server") return "dori-codex-rpc";
  if (model.provider === "google-generative-ai" && model.api === "google-generative-ai") return "google-shared";
  return model.api;
}

function measureAnchor(entry: Summary, descriptor: SnapCompactDescriptor, config: SnapCompactConfig) {
  const { summary, details } = entry;
  const tokensBefore = assertSafeDomainInt(entry.tokensBefore, undefined, 1);
  if (!tokensBefore.ok) return;
  switch (config.mode) {
    case "text": return;
    case "hybrid": {
      const part = partitionForSnapCompact({ mode: "hybrid", canonicalSummary: summary,
        layout: descriptor.layout, maxPages: config.maxPages });
      if (part.ok && part.bodySha256 === descriptor.bodySha256 && part.summarySha256 === descriptor.summarySha256) return part;
      return;
    }
    case "snapcompact": {
      // The original span is no longer in context. Recover its accounted size, never
      // crediting the retained tail or treating tokensBefore as displaced prose.
      const yieldInfo = details.structuralYield;
      if (!record(yieldInfo) || typeof yieldInfo.savedTokens !== "number" ||
          !Number.isSafeInteger(yieldInfo.savedTokens) || yieldInfo.savedTokens <= 0) return;
      const displacedTextTokens = yieldInfo.savedTokens + summaryTokens(summary);
      if (displacedTextTokens > tokensBefore.value) return;
      const textAnchor = `${SNAPCOMPACT_ANCHOR_HEADER}\n\n${summary}`;
      return { textAnchor, displacedTextTokens, wrapperEstimatedTokens: summaryTokens(textAnchor) };
    }
    default: config.mode satisfies never; return;
  }
}

function retainsManifest(details: Summary["details"], anchor: string, spanIndex: number) {
  if (details.verbatimManifestSealed !== undefined) {
    const sealed = verifyVerbatimManifest(details.verbatimManifestSealed, { expectedSpanIndex: spanIndex });
    if (!sealed.ok || sealed.manifest.entries.some(e => !anchor.includes(e.value))) return false;
  }
  if (details.verbatimManifestV3Sealed !== undefined) {
    const sealed = verifyVerbatimManifestV3(details.verbatimManifestV3Sealed);
    if (!sealed.ok || sealed.manifest.spanIndex !== spanIndex || sealed.manifest.entries.some(e =>
      e.section !== "failedCommands" && e.section !== "verifiedChecks" && !anchor.includes(e.value))) return false;
  }
  return true;
}

function requestBudget(messages: readonly Message[], profile: VisionProfile, descriptor: SnapCompactDescriptor) {
  let raw = 0, encoded = 0;
  for (const message of messages) {
    if (!("content" in message) || !Array.isArray(message.content)) continue;
    for (const block of message.content) {
      if (block.type !== "image") continue;
      const data = block.data;
      if (typeof data !== "string" || !data.length || data.length % 4 ||
          (encoded += data.length) > TRANSPORT_IMAGE_BUDGET_BYTES || !CANONICAL_BASE64.test(data)) return;
      raw += data.length / 4 * 3 - (data.endsWith("==") ? 2 : data.endsWith("=") ? 1 : 0);
    }
  }
  const frame = JSON.stringify(messages, function (key, value: unknown) {
    return key === "data" && this.type === "image" ? "" : value;
  });
  const result = checkRequestMediaBudget({
    profile, snapshotPageRawBytes: descriptor.pages.map(page => page.byteLength),
    existingUserImageRawBytes: raw, existingUserImageBase64Bytes: encoded, existingNonMediaRpcBytes: Buffer.byteLength(frame),
  });
  if (result.eligible && result.totalBase64Bytes <= TRANSPORT_IMAGE_BUDGET_BYTES) return result;
}

export function createSnapCompactProjector(options: SnapCompactProjectorOptions): SnapCompactProjector {
  const { store, config, registryOverride, resolveTransport = defaultTransport, now = Date.now } = options;
  let metrics = options.metrics;
  const pins = new Map<string, Pin>();
  const cache = new Map<string, { readonly bytes: number; readonly data: readonly string[] }>();
  let cacheBytes = 0, disabled = false;
  function invalidate() {
    pins.clear();
    cache.clear();
    cacheBytes = 0;
  }
  function fallback(digest: string, event: FallbackMetric) {
    pins.set(digest, "text");
    try { metrics?.onFallback?.(event); }
    catch (error) { // no-excuse-ok: catch - retire a faulty observer, never expose its payload.
      metrics = undefined;
    }
    return undefined;
  }
  function load(descriptor: SnapCompactDescriptor, bytes: number) {
    const key = descriptor.descriptorSha256;
    const cached = cache.get(key);
    if (cached) {
      cache.delete(key);
      cacheBytes -= cached.bytes;
    }
    // Always recheck index, on-disk identity and content, even on a base64 cache hit.
    const read = store.readPageSet(descriptor);
    if (!read.ok) return;
    const item = cached ?? { bytes, data: read.pages.map(p => Buffer.from(p.bytes).toString("base64")) };
    for (const [oldest, pageSet] of cache) {
      if (cacheBytes + bytes <= MAX_SESSION_CACHE_BYTES) break;
      cache.delete(oldest);
      cacheBytes -= pageSet.bytes;
    }
    cache.set(key, item);
    cacheBytes += bytes;
    return item.data;
  }
  function onContext(event: SnapCompactProjectEvent, ctx: SnapCompactProjectContext) {
    if (!config || config.mode === "text" || disabled || ctx.dormant || event.source === "projection") return;
    const mode: ActiveMode = config.mode;
    const { messages } = event, { model } = ctx;
    const blocked = !model || !Array.isArray(model.input) || !model.input.includes("image") ||
      ctx.blockImages === true || ctx.settings?.blockImages === true;
    let index = -1, ambiguous = false, digest: string | undefined, profile = "unknown";
    let entry: Summary | undefined;
    const drop = (hash: string, reason: Fallback) => fallback(hash, { mode, profile, reason });
    try {
      for (let i = 0; i < messages.length; i++) {
        const msg = messages[i];
        if (msg.role === "custom" && msg.customType === SNAPCOMPACT_CUSTOM_TYPE) ambiguous = true;
        if (!candidate(msg)) continue;
        if (blocked || index >= 0) {
          if (index >= 0) ambiguous = true;
          // A denied turn must bind the same canonical text even if the descriptor lies.
          if (typeof msg.summary === "string") pins.set(createHash("sha256").update(msg.summary).digest("hex"), "text");
        } else {
          index = i;
          entry = msg;
        }
      }
      // Vanilla Senpi's <builtin:compaction> context handler runs before user extensions
      // and calls convertToLlm, turning compactionSummary into a single-text user message.
      if (index < 0 && ctx.activeCompaction && typeof ctx.activeCompaction.summary === "string" &&
          record(ctx.activeCompaction.details) && "snapcompact" in ctx.activeCompaction.details) {
        const active = ctx.activeCompaction;
        const expectedText = convertedSummaryText(active);
        if (expectedText !== undefined) {
          for (let i = 0; i < messages.length; i++) {
            const msg = messages[i];
            if (!matchesConvertedSummary(msg, expectedText)) continue;
            if (blocked || index >= 0) {
              if (index >= 0) ambiguous = true;
              pins.set(createHash("sha256").update(active.summary).digest("hex"), "text");
            } else {
              index = i;
              entry = {
                role: "compactionSummary",
                summary: active.summary,
                tokensBefore: active.tokensBefore,
                ...(active.firstKeptEntryId !== undefined ? { firstKeptEntryId: active.firstKeptEntryId } : {}),
                details: active.details,
                timestamp: typeof msg.timestamp === "number" ? msg.timestamp : (active.timestamp ?? 0),
              };
            }
          }
        }
      }
      if (index < 0 || !model || !entry || typeof entry.summary !== "string") return;
      digest = createHash("sha256").update(entry.summary).digest("hex");
      if (pins.get(digest) === "text") return;
      const transport = resolveTransport(model) ?? "";
      const key = formatProfileTupleKey({ provider: model.provider, modelId: model.id, transport, layout: config.fontPreset });
      profile = Object.hasOwn(VISION_PROFILES, key) ? key : "unknown";
      if (ambiguous) return drop(digest, "ambiguous");
      const { chunkLog, snapcompact } = entry.details;
      if (record(chunkLog) && chunkLog.schema === "senpi.compaction.chunk-log.v1") return drop(digest, "chunk-log");
      const started = now();
      const resolved = resolveVisionProfile({
        provider: model.provider, modelId: model.id, transport, layout: config.fontPreset,
        modelInput: model.input, allowStatefulDirectProviders: config.allowStatefulDirectProviders,
        enabledProfiles: config.enabledProfiles, registryOverride,
      });
      if (!resolved.eligible || !isValidVisionMaxDim(resolved.profile.maxDim)) return drop(digest, "profile");
      profile = formatProfileTupleKey(resolved.profile);
      const verified = verifySnapCompactDescriptor(snapcompact, {
        canonicalSummary: entry.summary, sessionHash: store.sessionHash, firstKeptEntryId: entry.firstKeptEntryId,
      });
      if (!entry.summary.trim() || !verified.ok || verified.descriptor.layout !== config.fontPreset) return drop(digest, "descriptor");
      const { descriptor } = verified, { pages } = descriptor;
      if (pages.length > config.maxPages || pages.some(p => p.byteLength > config.maxPageBytes)) return drop(digest, "media");
      const plan = measureAnchor(entry, descriptor, config);
      if (!plan || !retainsManifest(entry.details, plan.textAnchor, descriptor.spanIndex)) return drop(digest, "anchor");
      const gate = evaluateSnapCompactGateA({
        displacedTextTokens: plan.displacedTextTokens, wrapperEstimatedTokens: plan.wrapperEstimatedTokens,
        pageCount: pages.length, tokensPerPage: resolved.profile.tokensPerPage,
        minSavingsTokens: config.minSavingsTokens, minSavingsRatioBps: config.minSavingsRatioBps,
      });
      if (!gate.eligible) return drop(digest, "savings");
      const budget = requestBudget(messages, resolved.profile, descriptor);
      if (!budget || budget.snapshotRawBytes > config.maxTotalBytes) return drop(digest, "media");
      const data = load(descriptor, budget.snapshotRawBytes + budget.snapshotBase64Bytes);
      if (!data) return drop(digest, "store");
      const copy = messages.slice();
      copy[index] = {
        role: "custom", customType: SNAPCOMPACT_CUSTOM_TYPE, display: false, timestamp: entry.timestamp,
        content: [{ type: "text", text: plan.textAnchor }, ...data.map(data => ({ type: "image" as const, data, mimeType: "image/png" }))],
      };
      pins.set(digest, "image");
      try {
        metrics?.onProject?.({
          mode, profile,
          pages: pages.length, rawBytes: budget.snapshotRawBytes, displacedTokens: plan.displacedTextTokens,
          estimatedImageTokens: gate.estimatedImageTokens, savedTokens: gate.savedTokens,
          projectMs: Math.max(0, Math.min(60_000, Math.trunc(now() - started) || 0)),
        });
      } catch (error) { // no-excuse-ok: catch - metrics cannot change the prefix.
        metrics = undefined;
      }
      return { messages: copy };
    } catch (error) { // no-excuse-ok: catch - context boundary, including unreadable descriptors and cyclic RPC data.
      if (digest) return drop(digest, "invalid-input");
      return undefined;
    }
  }
  return { onContext, invalidate, disableForSession() { disabled = true; invalidate(); },
    getPinState: digest => pins.get(digest), getCacheBytes: () => cacheBytes };
}
