/**
 * Extension factory and event wiring for early compaction.
 *
 * The `bindCore` override is installed at factory/load time, before any handler
 * is registered. Each `session_start` re-evaluates the gate, activates the
 * override entry for the session, opens metrics, creates the visible surface,
 * and starts the per-session job controller (idle timer + user-activity
 * subscription).
 *
 * Handlers only delegate. `turn_end`/`agent_settled` never await generation;
 * the input handler awaits the apply promise (not the generation promise) so a
 * threshold handoff lands before the submitted prompt is built.
 */
import { readFileSync } from "node:fs";
import { join } from "node:path";
import { getLatestCompactionEntry, VERSION } from "@code-yeongyu/senpi";
import type {
  ExtensionAPI,
  ExtensionContext,
  SessionEntry,
  SessionManager,
} from "@code-yeongyu/senpi";
import { Type } from "@earendil-works/pi-ai";
import { existsSync, readdirSync, rmSync, statSync } from "node:fs";
import { createArchiveTools } from "./archive-tools";
import { planLiveContextEdits, type ProjectedEntryLike } from "./observation";
import { OFFLOAD_DIR_NAME, OffloadStore } from "./offload-store";
import { CACHE_WARM_PING_EVENT, createCacheStateTracker } from "./cache-state";
import { parseV2FeatureConfig, type V2FeatureConfig } from "./feature-config";
import { createRealSessionGate, type GateResult } from "./gate";
import { createRotation } from "./rotation";
import { formatSnapCompactStatus, snapshotTransport, type SnapshotGeneration } from "./snapcompact/generation";
import { createSnapCompactProjector, type SnapCompactProjector, type SnapCompactProjectorOptions } from "./snapcompact/project";
import { SnapshotStore, type SnapshotStoreOptions } from "./snapcompact/store";
import {
  JobController,
  type JobCache,
  type JobContext,
  type JobMetricsWriter,
  type JobSnapshot,
  type JobTimers,
  type PrepareFn,
  type GenerateFn,
} from "./job";
import {
  createMetricsWriter,
  hashSessionId,
  type MetricsFieldsFor,
  type OverrideState,
} from "./metrics";
import {
  activate,
  deactivate,
  installOverride,
  type ActivateResult,
  type InstallOverrideResult,
} from "./override";
import {
  resolvePolicyConfig,
  type CompactionMode,
  type PolicyConfig,
} from "./policy";
import {
  createSurface,
  type SurfaceOptions,
  type VisibleSurface,
} from "./surface";

/** `<agentDir>/early-compaction/config.json`, defaults applied. */
export interface ExtensionConfig {
  mode: CompactionMode;
  manifest?: boolean;
  manifestMaxChars?: number;
  policy: PolicyConfig;
  allowRpcInteractive: boolean;
  /** Optional schema-1 v2 feature flags; omitted when absent in config.json. */
  v2?: V2FeatureConfig;
  v2Issues?: string[];
  /** Set when a config file existed but could not be used in full. */
  configIssue?: "unreadable" | "invalid" | undefined;
}

/** Test seams; production uses every default. */
export interface EarlyCompactionOptions {
  snapcompact?: Pick<SnapshotGeneration, "registryOverride" | "render"> & {
    readonly createStore?: (options: SnapshotStoreOptions) => SnapshotStore;
    readonly metrics?: SnapCompactProjectorOptions["metrics"];
  };
  rotationRoot?: string;
  installOverride?: () => InstallOverrideResult;
  gate?: (ctx: JobContext, config: ExtensionConfig) => GateResult;
  activateOverride?: (sessionManager: SessionManager, ctx: JobContext) => ActivateResult;
  deactivateOverride?: (sessionManager: SessionManager) => void;
  createMetrics?: (ctx: JobContext) => JobMetricsWriter | null;
  createSurface?: (options: SurfaceOptions) => VisibleSurface;
  createCache?: (now: () => number) => JobCache;
  config?: ExtensionConfig;
  now?: () => number;
  random?: () => number;
  timers?: JobTimers;
  prepare?: PrepareFn;
  generate?: GenerateFn;
}

export interface EarlyCompactionHandle {
  getSession(): JobSnapshot | undefined;
  dispose(): void;
}

interface CurrentSession {
  projector?: SnapCompactProjector;
  contextEpoch: number;
  controller: JobController;
  sessionManager: SessionManager;
  latestCtx: JobContext;
  config: ExtensionConfig;
  cache: Pick<JobCache, "state">;
  gateActive: boolean;
  activated: boolean;
  cacheWarmUnsubscribe: (() => void) | undefined;
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function defaultConfig(): ExtensionConfig {
  return {
    mode: "notes",
    manifest: false,
    policy: resolvePolicyConfig({}),
    allowRpcInteractive: false,
  };
}

/** Validate the config file; a bad file falls back to defaults, never throws. */
export function resolveExtensionConfig(value: unknown): ExtensionConfig {
  const defaults = defaultConfig();
  if (!isRecord(value)) return { ...defaults, configIssue: "invalid" };
  if (value.schema !== undefined && value.schema !== 1) {
    return { ...defaults, configIssue: "invalid" };
  }

  let configIssue: ExtensionConfig["configIssue"];
  let mode: CompactionMode = "notes";
  if (value.mode === "rewrite" || value.mode === "notes+manifest" || value.mode === "notes" || value.mode === "cliff") {
    mode = value.mode;
  } else if (value.mode !== undefined) {
    configIssue = "invalid";
  }

  let manifest = mode === "notes+manifest" || mode === "cliff";
  if (typeof value.manifest === "boolean") {
    manifest = value.manifest;
  } else if (value.manifest !== undefined) {
    configIssue = "invalid";
  }

  let manifestMaxChars: number | undefined;
  if (
    typeof value.manifestMaxChars === "number" &&
    Number.isFinite(value.manifestMaxChars) &&
    value.manifestMaxChars >= 0
  ) {
    manifestMaxChars = Math.floor(value.manifestMaxChars);
  } else if (value.manifestMaxChars !== undefined) {
    configIssue = "invalid";
  }

  let policy = defaults.policy;
  try {
    policy = resolvePolicyConfig(value.policy ?? {});
  } catch {
    policy = defaults.policy;
    configIssue = "invalid";
  }
  let v2: V2FeatureConfig | undefined;
  let v2Issues: string[] | undefined;
  if (value.v2 !== undefined) {
    const parsedV2 = parseV2FeatureConfig(value);
    v2 = parsedV2.config;
    if (parsedV2.v2Issues.length > 0) v2Issues = parsedV2.v2Issues;
    if (parsedV2.configIssue !== undefined) configIssue = "invalid";
  }
  return {
    mode,
    manifest,
    ...(manifestMaxChars !== undefined ? { manifestMaxChars } : {}),
    policy,
    allowRpcInteractive: value.allowRpcInteractive === true,
    ...(v2 !== undefined ? { v2 } : {}),
    ...(v2Issues !== undefined ? { v2Issues } : {}),
    configIssue,
  };
}

/**
 * Read `<agentDir>/early-compaction/config.json`. A missing file is normal
 * (defaults, no issue); an unreadable or malformed file falls back to defaults
 * and sets `configIssue` so the session can warn once.
 */
export function readExtensionConfig(agentDir: string): ExtensionConfig {
  let text: string;
  try {
    text = readFileSync(join(agentDir, "early-compaction", "config.json"), "utf8");
  } catch (error) {
    if ((error as NodeJS.ErrnoException)?.code === "ENOENT") return defaultConfig();
    return { ...defaultConfig(), configIssue: "unreadable" };
  }
  try {
    return resolveExtensionConfig(JSON.parse(text) as unknown);
  } catch {
    return { ...defaultConfig(), configIssue: "invalid" };
  }
}

function createSessionMetrics(ctx: JobContext): JobMetricsWriter | null {
  try {
    const sessionId = ctx.sessionManager.getSessionId();
    const modelLabel = ctx.model ? `${ctx.model.provider}/${ctx.model.id}` : "unknown";
    return createMetricsWriter({
      agentDir: ctx.agentDir,
      sessionHash: hashSessionId(sessionId),
      modelLabel,
    });
  } catch {
    return null;
  }
}

function installForLoad(options: EarlyCompactionOptions): InstallOverrideResult {
  try {
    return (options.installOverride ?? installOverride)();
  } catch {
    return { state: "skipped", reason: "shape-mismatch" };
  }
}

/**
 * Register the extension. Returns a small handle for QA to observe the phase
 * and to dispose deterministically; the loader ignores the return value.
 */
export function createEarlyCompactionExtension(
  pi: ExtensionAPI,
  options: EarlyCompactionOptions = {},
): EarlyCompactionHandle {
  // MUST run before handlers: the gate's self-test and every per-session
  // activation depend on the prototype patch being in place.
  const install = installForLoad(options);
  const installUsable =
    install.state === "installed" ||
    (install.state === "skipped" && install.reason === "already-wrapped");

  const now = options.now ?? Date.now;
  const rotation = createRotation(pi, now, options.rotationRoot);
  let current: CurrentSession | undefined;

  const jobContext = (ctx: ExtensionContext): JobContext => ctx;

  function summarizeV2Flags(config: ExtensionConfig): string | undefined {
    const v2 = config.v2;
    if (!v2) return undefined;
    return [
      `obs=${v2.observation.mode}`,
      `manifest=v${v2.manifestVersion}`,
      `conv=${v2.convergence.enabled ? "on" : "off"}`,
      `traj=${v2.trajectory}`,
      `arch=${v2.archive.enabled ? "on" : "off"}`,
      `defer=${v2.cacheScheduling.deferBoundaryWhileWarm ? "on" : "off"}`,
      `inBand=${v2.cacheScheduling.inBandSummary ? "on" : "off"}`,
    ].join(" ");
  }

  function countSessionOffloadBlobs(agentDir: string | undefined, sessionId: string | undefined): number | undefined {
    if (!agentDir || !sessionId) return undefined;
    try {
      const store = new OffloadStore({ agentDir, sessionId });
      if (!existsSync(store.blobsDir)) return 0;
      return readdirSync(store.blobsDir).filter((n) => n.endsWith(".txt")).length;
    } catch {
      return undefined;
    }
  }

  function gcSiblingOffloadDirs(agentDir: string | undefined, activeSessionId: string | undefined, retentionDays: number): void {
    if (!agentDir || !activeSessionId) return;
    try {
      const activeStore = new OffloadStore({ agentDir, sessionId: activeSessionId });
      const root = join(agentDir, "early-compaction", OFFLOAD_DIR_NAME);
      if (!existsSync(root)) return;
      const cutoffMs = now() - Math.max(1, retentionDays) * 86_400_000;
      for (const entry of readdirSync(root, { withFileTypes: true })) {
        if (!entry.isDirectory() || entry.name === activeStore.sessionHash) continue;
        const dirPath = join(root, entry.name);
        try {
          const st = statSync(dirPath);
          if (st.mtimeMs < cutoffMs) rmSync(dirPath, { recursive: true, force: true });
        } catch {
          // Best-effort sibling cleanup.
        }
      }
    } catch {
      // Never fail session_start over GC.
    }
  }

  function disposeCurrent(): void {
    const prior = current;
    current = undefined;
    if (!prior) return;
    prior.projector?.invalidate();
    try {
      prior.controller.sessionShutdown();
    } catch {
      // Teardown is best-effort.
    }
    try {
      prior.cacheWarmUnsubscribe?.();
    } catch {
      // The bus may already be gone.
    }
    if (prior.activated) {
      try {
        (options.deactivateOverride ?? deactivate)(prior.sessionManager);
      } catch {
        // WeakSet deletion cannot fail, but a host seam might.
      }
    }
  }

  function evaluateGate(ctx: JobContext, config: ExtensionConfig): GateResult {
    try {
      if (options.gate) return options.gate(ctx, config);
      const gate = createRealSessionGate({
        pi: { sessionKind: pi.sessionKind },
        ctx,
        config: { allowRpcInteractive: config.allowRpcInteractive },
        overrideSelfTest: installUsable,
        // Warning dormancy is emitted once by the surface, not twice.
        warn: () => {},
      });
      return gate.evaluate();
    } catch {
      return { state: "dormant", reason: "capability" };
    }
  }

  function makeSurface(
    ctx: JobContext,
    gate: GateResult,
    config: ExtensionConfig,
  ): VisibleSurface {
    const factory = options.createSurface ?? createSurface;
    const surfaceOptions: SurfaceOptions = {
      ui: ctx.ui,
      hasUI: ctx.hasUI,
      gate,
      mode: config.mode,
      ...(config.v2
        ? {
            v2Summary: summarizeV2Flags(config),
            ...(config.v2.snapcompact
              ? {
                  snapcompactSummary: () => {
                    const snapConfig = config.v2?.snapcompact;
                    if (!snapConfig) return undefined;
                    const liveCtx = current?.latestCtx ?? ctx;
                    let blockImages = false;
                    try {
                      blockImages = liveCtx.getImageSettings?.().blockImages === true;
                    } catch (error) { // no-excuse-ok: catch - host image settings are optional for read-only status.
                      void error;
                    }
                    return formatSnapCompactStatus({
                      config: snapConfig,
                      model: liveCtx.model,
                      blockImages,
                      registryOverride: options.snapcompact?.registryOverride,
                    });
                  },
                }
              : {}),
            offloadCount: countSessionOffloadBlobs(ctx.agentDir, ctx.sessionManager.getSessionId()),
          }
        : {}),
      registerCommand: (name, command) => {
        try {
          pi.registerCommand(name, {
            description: command.description,
            handler: async (args, commandCtx) => {
              await command.handler(args, { ui: commandCtx.ui });
            },
          });
        } catch {
          // A duplicate registration after a repeated session_start is fine.
        }
      },
      now: () => new Date(now()),
    };
    try {
      return factory(surfaceOptions);
    } catch {
      // An unusable UI keeps the machinery silent rather than failing loading.
      return createSurface({
        ui: ctx.ui,
        hasUI: false,
        gate: { state: "active" },
        mode: config.mode,
        now: () => new Date(now()),
      });
    }
  }

  function createSession(ctx: ExtensionContext): void {
    disposeCurrent();

    const sessionManager = ctx.sessionManager as unknown as SessionManager;
    let activated = false;
    let controller: JobController | undefined;
    try {
      const context = jobContext(ctx);
      const config = options.config ?? readExtensionConfig(ctx.agentDir);
      const gateResult = evaluateGate(context, config);
      let effectiveGate = gateResult;
      let initialOverrideState: OverrideState | undefined;
      let metrics: JobMetricsWriter | null = null;
      try {
        metrics = options.createMetrics
          ? options.createMetrics(context)
          : createSessionMetrics(context);
      } catch {
        metrics = null;
      }

      if (gateResult.state === "active") {
        let activation: ActivateResult;
        try {
          activation = (options.activateOverride ?? activate)(sessionManager, context);
        } catch {
          try {
            (options.deactivateOverride ?? deactivate)(sessionManager);
          } catch {
            // Fail closed even if the self-test threw unexpectedly.
          }
          activation = { state: "dormant", reason: "capability" };
        }
        if (activation.state === "active") {
          initialOverrideState = "installed";
          activated = true;
        } else {
          try {
            (options.deactivateOverride ?? deactivate)(sessionManager);
          } catch {
            // activate() already removed the entry on its own failure paths.
          }
          effectiveGate = { state: "dormant", reason: "capability" };
          initialOverrideState = "self-test-failed";
        }
      }

      const surface = makeSurface(context, effectiveGate, config);
      if (config.configIssue !== undefined && effectiveGate.state === "active") {
        try {
          surface.warnConfigInvalid();
        } catch {
          // A broken UI must not stop the session; the defaults still apply.
        }
      }
      const cache = (options.createCache ?? ((clock) => createCacheStateTracker({ now: clock })))(
        now,
      );

      let snapshotGeneration: SnapshotGeneration | undefined;
      let projector: SnapCompactProjector | undefined;
      const snap = config.v2?.snapcompact;
      if (effectiveGate.state === "active" && snap && snap.mode !== "text") {
        try {
          const storeOptions = { agentDir: ctx.agentDir, sessionId: sessionManager.getSessionId() };
          const store = options.snapcompact?.createStore?.(storeOptions) ?? new SnapshotStore(storeOptions);
          const registryOverride = options.snapcompact?.registryOverride;
          const emitSnapMetric = <E extends "snapcompact_render" | "snapcompact_project" | "snapcompact_fallback">(
            event: E,
            fields: MetricsFieldsFor<E>,
          ) => {
            if (!metrics) return;
            try {
              metrics.write(event, fields);
            } catch (error) { // no-excuse-ok: catch - metrics are best-effort diagnostics.
              void error;
            }
          };
          const customMetrics = options.snapcompact?.metrics;
          projector = createSnapCompactProjector({
            store, config: snap, registryOverride, resolveTransport: snapshotTransport, now,
            metrics: {
              onProject: (ev) => {
                emitSnapMetric("snapcompact_project", {
                  mode: ev.mode, profile: ev.profile, pages: ev.pages, rawBytes: ev.rawBytes,
                  displacedTokens: ev.displacedTokens, estimatedImageTokens: ev.estimatedImageTokens,
                  savedTokens: ev.savedTokens,
                });
                customMetrics?.onProject?.(ev);
              },
              onFallback: (ev) => {
                emitSnapMetric("snapcompact_fallback", {
                  mode: ev.mode, profile: ev.profile, reason: ev.reason,
                });
                customMetrics?.onFallback?.(ev);
              },
            },
          });
          snapshotGeneration = {
            store, config: snap, registryOverride, render: options.snapcompact?.render, now,
            onRender: (ev) => emitSnapMetric("snapcompact_render", ev),
            onFallback: (ev) => emitSnapMetric("snapcompact_fallback", ev),
          };
          // SnapshotStore owns the cross-session daily throttle and 14-day retention.
          store.gcSiblingSessions();
        } catch {
          // Snapshot setup is optional. Never retire text EC over a store failure.
          projector = undefined;
          snapshotGeneration = undefined;
        }
      }
      controller = new JobController({
        snapshotGeneration,
        busy: rotation.busy,
        inFlightTools: () => rotation.inFlightTools,
        gate: effectiveGate,
        config: {
          mode: config.mode,
          manifest: config.manifest,
          ...(config.manifestMaxChars !== undefined
            ? { manifestMaxChars: config.manifestMaxChars }
            : {}),
          policy: config.policy,
          ...(config.v2 !== undefined ? { v2: config.v2 } : {}),
        },
        metrics,
        surface,
        cache,
        initialOverrideState,
        now,
        random: options.random,
        timers: options.timers,
        prepare: options.prepare,
        generate: options.generate,
      });
      controller.sessionStart(context);

      let cacheWarmUnsubscribe: (() => void) | undefined;
      try {
        cacheWarmUnsubscribe = pi.events.on(CACHE_WARM_PING_EVENT, () =>
          controller?.observeWarmPing(),
        );
      } catch {
        cacheWarmUnsubscribe = undefined;
      }

      current = {
        projector,
        contextEpoch: 0,
        controller,
        sessionManager,
        latestCtx: context,
        config,
        cache,
        gateActive: effectiveGate.state === "active",
        activated,
        cacheWarmUnsubscribe,
      };
      if (config.v2 && (config.v2.archive.enabled || config.v2.observation.mode !== "off")) {
        gcSiblingOffloadDirs(
          ctx.agentDir,
          sessionManager.getSessionId(),
          config.v2.archive.retentionDays,
        );
      }
    } catch {
      try {
        controller?.sessionShutdown();
      } catch {
        // Nothing else to clean.
      }
      if (activated) {
        try {
          (options.deactivateOverride ?? deactivate)(sessionManager);
        } catch {
          // Fail closed; the session is not being served.
        }
      }
      current = undefined;
    }
  }

  // -------------------------------------------------------------------------
  // Lazy read-only archive retrieval tools (ec_grep, ec_expand).
  // -------------------------------------------------------------------------
  if (typeof pi.registerTool === "function") {
    const archiveTools = createArchiveTools({
      isEnabled: () => {
        if (!current || !current.gateActive) return false;
        const v2 = (options.config ?? current.config).v2;
        return Boolean(v2 && (v2.archive.enabled || v2.observation.mode !== "off"));
      },
    });
    for (const tool of archiveTools) {
      pi.registerTool(tool as unknown as Parameters<typeof pi.registerTool>[0]);
    }
  }

  // -------------------------------------------------------------------------
  // Event wiring. Every handler delegates; none awaits generation.
  // -------------------------------------------------------------------------

  pi.on("session_start", (_event, ctx) => {
    if (current) rotation.reset();
    createSession(ctx);
  });

  pi.on("context", (event, ctx) => {
    const session = current;
    const projector = session?.projector;
    if (!session || !projector || session.sessionManager !== ctx.sessionManager || event.source === "projection" ||
        process.env.PIOMO_EARLY_COMPACTION === "0") return;
    try {
      if (!ctx.getCompactionSettings().enabled) return;
      const blockImages = ctx.getImageSettings().blockImages;
      if (event.messages.some(m => m.role === "compactionSummary")) {
        return projector.onContext(event, { model: ctx.model, blockImages });
      }
      const projectWithBranch = (branch: readonly SessionEntry[] | undefined) => {
        if (!Array.isArray(branch)) return undefined;
        const latest = getLatestCompactionEntry([...branch]);
        if (!latest || !isRecord(latest.details) || !("snapcompact" in latest.details)) return undefined;
        return projector.onContext(event, {
          model: ctx.model,
          blockImages: ctx.getImageSettings().blockImages,
          activeCompaction: {
            summary: latest.summary,
            tokensBefore: latest.tokensBefore,
            firstKeptEntryId: latest.firstKeptEntryId,
            details: latest.details,
            timestamp: Date.parse(latest.timestamp) || 0,
          },
        });
      };
      const epochBefore = session.contextEpoch;
      const modelBefore = ctx.model;
      const branchRead = ctx.sessionManager.getBranch() as readonly SessionEntry[] | Promise<readonly SessionEntry[]>;
      if (Array.isArray(branchRead)) return projectWithBranch(branchRead);
      if (branchRead && typeof (branchRead as PromiseLike<unknown>).then === "function") {
        return (branchRead as Promise<readonly SessionEntry[]>).then(
          (branch) => {
            try {
              if (current !== session || current.projector !== projector ||
                  current.sessionManager !== ctx.sessionManager ||
                  session.contextEpoch !== epochBefore ||
                  ctx.model !== modelBefore ||
                  !ctx.getCompactionSettings().enabled) {
                return undefined;
              }
              return projectWithBranch(branch);
            } catch {
              return undefined;
            }
          },
          () => undefined,
        );
      }
      return undefined;
    } catch {
      // An unavailable host image policy must fail closed to canonical text.
      return undefined;
    }
  }, { mutatesMessages: false });

  pi.on("tool_execution_start", event => { rotation.tools.add(event.toolCallId); });
  pi.on("tool_execution_end", (event, ctx) => {
    rotation.tools.delete(event.toolCallId);
    if (rotation.tools.size === 0) current?.controller.onToolsDrained(jobContext(ctx));
  });

  pi.on("turn_end", (event, ctx) => {
    if (current && process.env.PIOMO_EARLY_COMPACTION !== "0") rotation.observe(ctx);
    if (
      current &&
      current.gateActive &&
      current.config.v2?.observation.mode === "hybrid" &&
      current.controller.getPhase() === "EMPTY" &&
      rotation.tools.size === 0 &&
      ctx.agentDir
    ) {
      const evCtx = (event as { context?: { contextEntries?: readonly ProjectedEntryLike[] } })?.context;
      const projectionEntries = evCtx?.contextEntries;
      const usage = ctx.getContextUsage?.();
      if (Array.isArray(projectionEntries) && projectionEntries.length > 0 && usage && usage.tokens !== null && usage.contextWindow > 0) {
        try {
          const store = new OffloadStore({
            agentDir: ctx.agentDir,
            sessionId: ctx.sessionManager.getSessionId(),
            maxBlobBytes: current.config.v2.archive.maxBlobBytes,
            maxSessionBytes: current.config.v2.archive.maxSessionBytes,
            maxBlobs: current.config.v2.archive.maxBlobs,
            retentionDays: current.config.v2.archive.retentionDays,
          });
          const cacheState = current.cache.state(ctx.model, {
            keepAliveEnabled: ctx.getPromptCacheKeepAliveSettings?.()?.enabled === true,
          });
          const drafts = planLiveContextEdits({
            projectionEntries,
            cacheState,
            usageTokens: usage.tokens,
            contextWindow: usage.contextWindow,
            minChars: current.config.v2.observation.minChars,
            keepRecentTurns: current.config.v2.observation.recentTurns,
            keepRecentMinTokens: current.config.v2.observation.recentMinTokens,
            stageAMaskRatio: current.config.v2.observation.stageAMaskRatio,
            batchMinSavingsTokens: current.config.v2.observation.batchMinSavingsTokens,
            offload: (raw, meta) => store.write("obs", raw, meta),
          });
          if (drafts.length > 0) {
            // Skip controller.turnEnd on this turn to avoid immediate context-edit self-discard.
            return {
              entries: drafts.map((d) => ({
                type: d.type,
                targetId: d.targetId,
                replacement: { content: [...d.replacement.content] },
              })),
            };
          }
        } catch {
          // Best-effort live masking; fall through to normal turnEnd.
        }
      }
    }
    current?.controller.turnEnd(jobContext(ctx));
    return undefined;
  });

  pi.on("agent_end", (event, ctx) => {
    current?.controller.agentEnd(jobContext(ctx), event);
  });

  pi.on("agent_settled", (_event, ctx) => {
    if (ctx.isIdle() && rotation.tools.size > 0) {
      const branch = ctx.sessionManager.getBranch();
      if (Array.isArray(branch)) {
        for (const entry of branch) {
          if (entry.type === "message" && entry.message.role === "toolResult") {
            rotation.tools.delete(entry.message.toolCallId);
          }
        }
      }
    }
    if (current && process.env.PIOMO_EARLY_COMPACTION !== "0") rotation.observe(ctx, current.controller.snapshot().phase);
    current?.controller.agentSettled(jobContext(ctx));
  });

  pi.on("input", async (event, ctx) => {
    try {
      await current?.controller.handleInput(jobContext(ctx), event);
    } catch {
      // The prompt continues even if the job seam failed.
    }
    return undefined;
  });

  pi.on("session_before_compact", (_event, ctx) => {
    try {
      current?.controller.sessionBeforeCompact(jobContext(ctx));
    } catch {
      // Always continue with stock compaction.
    }
    return undefined;
  });

  pi.on("session_compact", (event, ctx) => {
    if (current) current.contextEpoch += 1;
    current?.projector?.invalidate();
    current?.controller.sessionCompact(jobContext(ctx), event);
  });

  pi.on("session_tree", (_event, ctx) => {
    if (current) current.contextEpoch += 1;
    current?.projector?.invalidate();
    rotation.tools.clear();
    current?.controller.sessionTree(jobContext(ctx));
  });

  pi.on("model_select", (_event, ctx) => {
    if (current && current.sessionManager === ctx.sessionManager) {
      current.latestCtx = jobContext(ctx);
      current.contextEpoch += 1;
    }
    current?.projector?.invalidate();
    current?.controller.modelSelect(jobContext(ctx));
  });

  pi.on("message_end", (event, ctx) => {
    current?.controller.messageEnd(jobContext(ctx), event);
  });

  pi.on("after_provider_response", (_event, ctx) => {
    current?.controller.afterProviderResponse(jobContext(ctx));
  });

  pi.on("before_provider_request", (event, ctx) => {
    try {
      current?.controller.beforeProviderRequest(jobContext(ctx), event);
    } catch {
      // This handler must always return undefined.
    }
    return undefined;
  });

  pi.on("session_shutdown", () => {
    rotation.reset();
    disposeCurrent();
  });

  return {
    getSession: () => current?.controller.snapshot(),
    dispose: () => {
      rotation.unsubscribe();
      disposeCurrent();
    },
  };
}

export default function earlyCompaction(pi: ExtensionAPI): void {
  // Both runtime imports stay referenced so the bundle keeps the extension
  // loader's two externals (smoke.test.ts).
  void VERSION;
  void Type;
  createEarlyCompactionExtension(pi);
}
