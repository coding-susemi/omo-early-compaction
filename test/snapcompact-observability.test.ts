// allow: SIZE_OK — single-file Todo 10 observability suite (metrics allowlist table, read-only status, and extension emission)
import { afterEach, describe, expect, test } from "bun:test";
import { existsSync, mkdtempSync, readFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { crc32, deflateSync } from "node:zlib";
import type { ExtensionAPI } from "@code-yeongyu/senpi";
import type { Api, Model } from "@earendil-works/pi-ai";
import { createCacheStateTracker } from "../src/cache-state";
import { summaryTokens } from "../src/constants";
import { createEarlyCompactionExtension, type EarlyCompactionHandle, type ExtensionConfig } from "../src/extension";
import { DEFAULT_V2_CONFIG } from "../src/feature-config";
import { DETAILS_ORIGIN, SUMMARY_SCHEMA, type GenerateInput, type GenerateOutcome } from "../src/generate";
import {
  MetricsError, SNAPCOMPACT_FALLBACK_REASONS, SNAPCOMPACT_MODES, SNAPCOMPACT_PROFILES,
  createMetricsWriter, hashSessionId, metricsPath, type MetricsErrorCode, type MetricsWriter,
} from "../src/metrics";
import { resolvePolicyConfig } from "../src/policy";
import type { PreparedSource } from "../src/prepare";
import { DEFAULT_SNAPCOMPACT_CONFIG, type SnapCompactConfig, type SnapCompactMode } from "../src/snapcompact/config";
import { formatSnapCompactStatus, trySnapshot, type SnapshotFallbackMetric } from "../src/snapcompact/generation";
import { VISION_PROFILES, type VisionProfile } from "../src/snapcompact/profiles";
import { SnapshotStore } from "../src/snapcompact/store";
import { COMMAND_NAME, createSurface, type SurfaceCommandContext } from "../src/surface";

const SESSION_HASH = "0123456789abcdef";
const MODEL_LABEL = "opencode-go/deepseek-v4.1-flash";
const FIXED_ISO = "2026-12-30T12:00:00.000Z";
const PROFILE_FLASH = "opencode-go/deepseek-v4.1-flash@openai-completions#snap-v1";
const PROFILE_NEON = "dori-google/gemini-4-neon@dori-acp#snap-v1";
const ALLOWED_KEYS = new Set([
  "v", "ts", "session", "model", "event", "mode", "profile", "reason",
  "pages", "rawBytes", "renderMs", "displacedTokens", "estimatedImageTokens", "savedTokens",
]);
const VALID_RENDER = { mode: "snapcompact", profile: PROFILE_FLASH, pages: 2, rawBytes: 84_320, renderMs: 47, displacedTokens: 6_400, estimatedImageTokens: 2_048, savedTokens: 4_100 } as const;
const VALID_PROJECT = { mode: "hybrid", profile: PROFILE_FLASH, pages: 1, rawBytes: 41_200, displacedTokens: 4_200, estimatedImageTokens: 1_024, savedTokens: 2_900 } as const;
const VALID_FALLBACK = { mode: "snapcompact", profile: PROFILE_FLASH, reason: "timeout" } as const;

const dirs: string[] = [];
const handles: EarlyCompactionHandle[] = [];
const tempDir = () => { const d = mkdtempSync(join(tmpdir(), "ec-snap-obs-")); dirs.push(d); return d; };
afterEach(() => {
  while (handles.length) handles.pop()?.dispose();
  for (let d = dirs.pop(); d; d = dirs.pop()) rmSync(d, { recursive: true, force: true });
});

const writerFor = (agentDir: string) =>
  createMetricsWriter({ agentDir, sessionHash: SESSION_HASH, modelLabel: MODEL_LABEL, now: () => new Date(FIXED_ISO) });
const writeRaw = (w: MetricsWriter, event: string, fields: Record<string, unknown>) =>
  (w.write as unknown as (e: string, f: Record<string, unknown>) => void)(event, fields);
const readJsonl = (file: string) =>
  readFileSync(file, "utf8").split("\n").filter(Boolean).map(line => JSON.parse(line) as Record<string, unknown>);
const flush = async () => { for (let i = 0; i < 6; i++) await Promise.resolve(); };
const envRow = (event: string, fields: Record<string, unknown>) =>
  ({ v: 1, ts: FIXED_ISO, session: SESSION_HASH, model: MODEL_LABEL, event, ...fields });
function requireProfile(key: string): VisionProfile {
  const p = VISION_PROFILES[key];
  if (!p) throw new Error(`missing profile ${key}`);
  return p;
}
function expectMetricsError(action: () => void, code: MetricsErrorCode, part?: string) {
  try { action(); } catch (err) {
    expect(err).toBeInstanceOf(MetricsError);
    expect((err as MetricsError).code).toBe(code);
    if (part) expect((err as MetricsError).message).toContain(part);
    return;
  }
  throw new Error(`expected MetricsError(${code})`);
}
function makePng(seed = 7): Buffer {
  const chunk = (type: string, data: Buffer) => {
    const out = Buffer.alloc(data.length + 12);
    out.writeUInt32BE(data.length, 0); out.write(type, 4, "ascii"); data.copy(out, 8);
    out.writeUInt32BE(crc32(out.subarray(4, -4)), out.length - 4);
    return out;
  };
  const raw = Buffer.alloc(1536 * 1537);
  raw[1] = seed & 0xff;
  return Buffer.concat([
    Buffer.from("89504e470d0a1a0a", "hex"), chunk("IHDR", Buffer.from("00000600000006000800000000", "hex")),
    chunk("IDAT", deflateSync(raw)), chunk("IEND", Buffer.alloc(0)),
  ]);
}

describe("snapcompact metrics schema and fail-closed validation", () => {
  test("writes valid bounded JSONL lines for snapcompact_render, snapcompact_project, and snapcompact_fallback", () => {
    const dir = tempDir(), w = writerFor(dir);
    w.write("snapcompact_render", VALID_RENDER);
    w.write("snapcompact_render", { mode: "hybrid", profile: PROFILE_NEON, pages: 1, rawBytes: 32_768, renderMs: 0 });
    w.write("snapcompact_project", VALID_PROJECT);
    w.write("snapcompact_fallback", VALID_FALLBACK);
    w.write("snapcompact_fallback", { mode: "hybrid", profile: "unknown", reason: "profile-uncalibrated" });
    w.close();
    const rows = readJsonl(metricsPath(dir));
    expect(rows).toEqual([
      envRow("snapcompact_render", VALID_RENDER),
      envRow("snapcompact_render", { mode: "hybrid", profile: PROFILE_NEON, pages: 1, rawBytes: 32_768, renderMs: 0 }),
      envRow("snapcompact_project", VALID_PROJECT),
      envRow("snapcompact_fallback", VALID_FALLBACK),
      envRow("snapcompact_fallback", { mode: "hybrid", profile: "unknown", reason: "profile-uncalibrated" }),
    ]);
    expect("displacedTokens" in (rows[1] ?? {})).toBe(false);
    for (const row of rows) for (const key of Object.keys(row)) expect(ALLOWED_KEYS.has(key)).toBe(true);
    expect(SNAPCOMPACT_MODES).toEqual(["snapcompact", "hybrid"]);
    expect(SNAPCOMPACT_PROFILES).toEqual(Object.keys(VISION_PROFILES));
    expect(SNAPCOMPACT_FALLBACK_REASONS.length).toBeGreaterThan(0);
  });

  const rejections: readonly (readonly [string, string, Record<string, unknown>, MetricsErrorCode, string])[] = [
    ["unlisted path", "snapcompact_render", { ...VALID_RENDER, path: "C:\\secret\\p.png" }, "unknown-field", "path"],
    ["unlisted base64", "snapcompact_render", { ...VALID_RENDER, base64: "iVBORw0KGgo=" }, "unknown-field", "base64"],
    ["unlisted stderr", "snapcompact_fallback", { ...VALID_FALLBACK, stderr: "Traceback" }, "unknown-field", "stderr"],
    ["unlisted text", "snapcompact_project", { ...VALID_PROJECT, text: "raw summary" }, "unknown-field", "text"],
    ["unlisted projectMs", "snapcompact_project", { ...VALID_PROJECT, projectMs: 12 }, "unknown-field", "projectMs"],
    ["unlisted pythonPath", "snapcompact_fallback", { ...VALID_FALLBACK, pythonPath: "C:\\py\\python.exe" }, "unknown-field", "pythonPath"],
    ["own __proto__ key", "snapcompact_fallback", JSON.parse('{"mode":"snapcompact","profile":"unknown","reason":"store","__proto__":{"x":1}}') as Record<string, unknown>, "unknown-field", "__proto__"],
    ["oversized profile", "snapcompact_fallback", { ...VALID_FALLBACK, profile: "p".repeat(201) }, "string-too-long", "201"],
    ["oversized reason", "snapcompact_fallback", { ...VALID_FALLBACK, reason: "r".repeat(201) }, "string-too-long", "201"],
    ["control char in reason", "snapcompact_fallback", { ...VALID_FALLBACK, reason: "timeout\ninjected" }, "invalid-string", "reason"],
    ["text mode on render", "snapcompact_render", { ...VALID_RENDER, mode: "text" }, "invalid-enum", "mode"],
    ["arbitrary mode", "snapcompact_project", { ...VALID_PROJECT, mode: "auto" }, "invalid-enum", "mode"],
    ["unknown profile on render", "snapcompact_render", { ...VALID_RENDER, profile: "unknown" }, "invalid-enum", "profile"],
    ["unknown profile on project", "snapcompact_project", { ...VALID_PROJECT, profile: "unknown" }, "invalid-enum", "profile"],
    ["arbitrary profile on fallback", "snapcompact_fallback", { ...VALID_FALLBACK, profile: "evil/model@http#snap-v1" }, "invalid-enum", "profile"],
    ["wildcard profile", "snapcompact_fallback", { ...VALID_FALLBACK, profile: "*" }, "invalid-enum", "profile"],
    ["non-enum reason", "snapcompact_fallback", { ...VALID_FALLBACK, reason: "stderr: crash /tmp/x" }, "invalid-enum", "reason"],
    ["NaN rawBytes", "snapcompact_render", { ...VALID_RENDER, rawBytes: Number.NaN }, "invalid-number", "rawBytes"],
    ["Infinity renderMs", "snapcompact_render", { ...VALID_RENDER, renderMs: Number.POSITIVE_INFINITY }, "invalid-number", "renderMs"],
    ["-Infinity savedTokens", "snapcompact_project", { ...VALID_PROJECT, savedTokens: Number.NEGATIVE_INFINITY }, "invalid-number", "savedTokens"],
    ["negative displacedTokens", "snapcompact_project", { ...VALID_PROJECT, displacedTokens: -1 }, "invalid-number", "displacedTokens"],
    ["unsafe huge integer", "snapcompact_render", { ...VALID_RENDER, rawBytes: 1e20 }, "invalid-number", "rawBytes"],
    ["fractional renderMs", "snapcompact_render", { ...VALID_RENDER, renderMs: 12.5 }, "invalid-number", "renderMs"],
    ["pages 0", "snapcompact_render", { ...VALID_RENDER, pages: 0 }, "invalid-number", "pages"],
    ["pages 5", "snapcompact_project", { ...VALID_PROJECT, pages: 5 }, "invalid-number", "pages"],
    ["missing reason", "snapcompact_fallback", { mode: "snapcompact", profile: PROFILE_FLASH }, "missing-field", "reason"],
    ["missing savedTokens", "snapcompact_project", { mode: "hybrid", profile: PROFILE_FLASH, pages: 1, rawBytes: 10, displacedTokens: 100, estimatedImageTokens: 50 }, "missing-field", "savedTokens"],
  ];

  test.each(rejections)("rejects fail-closed: %s", (_label, event, fields, code, part) => {
    const dir = tempDir(), w = writerFor(dir);
    expectMetricsError(() => writeRaw(w, event, fields), code, part);
    expect(existsSync(join(dir, "early-compaction"))).toBe(false);
    w.close();
  });

  test("rejection after a valid write leaves existing JSONL byte-identical", () => {
    const dir = tempDir(), w = writerFor(dir);
    w.write("snapcompact_fallback", VALID_FALLBACK);
    const before = readFileSync(metricsPath(dir), "utf8");
    expectMetricsError(() => writeRaw(w, "snapcompact_render", { ...VALID_RENDER, base64: "secret" }), "unknown-field", "base64");
    expect(readFileSync(metricsPath(dir), "utf8")).toBe(before);
    w.close();
  });
});

type AppliedResult = { summary: string; firstKeptEntryId: string; tokensBefore: number; estimatedTokensAfter?: number; details?: Record<string, unknown> };
type ApplyOutcome = { readonly applied: boolean; readonly reason: "ok" | "stale" | "rejected" };
type TestModel = { provider: string; id: string; api: string; input: string[]; contextWindow: number; maxTokens: number } | undefined;

function makeHarness(agentDir: string) {
  const handlers = new Map<string, Array<(e: unknown, ctx: unknown) => unknown>>();
  const busListeners = new Map<string, Array<(data: unknown) => void>>();
  const commands = new Map<string, { readonly handler: (args: string, ctx: SurfaceCommandContext) => Promise<void> | void }>();
  const statusCalls: Array<{ readonly key: string; readonly text: string | undefined }> = [];
  const applyCalls: Array<{ readonly result: AppliedResult }> = [];
  const sessionId = "obs-session-1";
  const branch: Array<Record<string, unknown>> = [
    { type: "message", id: "u1", parentId: null, message: { role: "user", content: [{ type: "text", text: "old" }], timestamp: 0 } },
    { type: "message", id: "a1", parentId: "u1", message: { role: "assistant", content: [{ type: "text", text: "old" }], stopReason: "stop", timestamp: 0 } },
    { type: "message", id: "u2", parentId: "a1", message: { role: "user", content: [{ type: "text", text: "new" }], timestamp: 1 } },
    { type: "message", id: "a2", parentId: "u2", message: { role: "assistant", content: [{ type: "text", text: "new" }], stopReason: "stop", timestamp: 1 } },
  ];
  const state = {
    model: { provider: "opencode-go", id: "deepseek-v4.1-flash", api: "openai-completions", input: ["text", "image"], contextWindow: 100_000, maxTokens: 8_192 } as TestModel,
    blockImages: false, nowMs: Date.parse(FIXED_ISO), revision: 1, hasPendingMessages: false,
    getBranch: (() => branch) as () => readonly Record<string, unknown>[] | Promise<readonly Record<string, unknown>[]>,
    getMessageRevision: undefined as (() => number) | undefined,
    applyCompaction: undefined as ((result: AppliedResult) => Promise<ApplyOutcome>) | undefined,
  };
  const sessionManager = { getSessionId: () => sessionId, getBranch: () => state.getBranch(), getLeafId: () => String(branch[branch.length - 1]?.id ?? "a2") };
  const pi = {
    sessionKind: "interactive",
    on: (ev: string, fn: (e: unknown, ctx: unknown) => unknown) => { handlers.set(ev, [...(handlers.get(ev) ?? []), fn]); },
    events: {
      on: (ev: string, fn: (data: unknown) => void) => {
        busListeners.set(ev, [...(busListeners.get(ev) ?? []), fn]);
        return () => {
          busListeners.set(ev, (busListeners.get(ev) ?? []).filter(f => f !== fn));
        };
      },
      emit: (ev: string, data: unknown) => {
        for (const fn of busListeners.get(ev) ?? []) fn(data);
      },
    },
    registerCommand: (name: string, opts: { readonly handler: (args: string, ctx: SurfaceCommandContext) => Promise<void> | void }) => { commands.set(name, opts); },
  } as unknown as ExtensionAPI;
  const ctx = {
    agentDir, hasUI: true, sessionManager,
    get model() { return state.model; },
    ui: { notify() {}, setStatus: (key: string, text: string | undefined) => statusCalls.push({ key, text }) },
    getCompactionSettings: () => ({ enabled: true, reserveTokens: 16_384, keepRecentTokens: 20_000 }),
    getImageSettings: () => ({ blockImages: state.blockImages }),
    getPromptCacheKeepAliveSettings: () => ({ enabled: false }),
    getContextUsage: () => ({ tokens: 82_000, contextWindow: state.model?.contextWindow ?? 100_000 }),
    isIdle: () => true, hasPendingMessages: () => state.hasPendingMessages, isCompacting: () => false,
    getMessageRevision: () => (state.getMessageRevision ? state.getMessageRevision() : state.revision),
    applyCompaction: (result: AppliedResult): Promise<ApplyOutcome> => {
      applyCalls.push({ result });
      return state.applyCompaction ? state.applyCompaction(result) : Promise.resolve({ applied: true as const, reason: "ok" as const });
    },
  };
  const emit = async (ev: string, payload: unknown = {}) => {
    let last: unknown;
    for (const fn of handlers.get(ev) ?? []) last = await fn(payload, ctx);
    return last;
  };
  const runStatus = async () => {
    const cmd = commands.get(COMMAND_NAME);
    if (!cmd) throw new Error("command not registered");
    const out: Array<{ readonly message: string; readonly type?: string }> = [];
    await cmd.handler("", { ui: { notify: (message, type) => out.push({ message, type }) } });
    expect(out).toHaveLength(1);
    expect(out[0]?.type).toBe("info");
    return out[0]?.message ?? "";
  };
  return { pi, ctx, state, branch, statusCalls, applyCalls, sessionId, emit, runStatus };
}

const makeConfig = (v2?: ExtensionConfig["v2"]): ExtensionConfig => ({
  mode: "notes", policy: resolvePolicyConfig({ startJitterMaxMs: 0, benefitMinTokens: 512, benefitRatio: 0.01 }),
  allowRpcInteractive: false, ...(v2 ? { v2 } : {}),
});
const activeOpts = (nowMs: () => number) => ({
  installOverride: () => ({ state: "installed" as const }), gate: () => ({ state: "active" as const }),
  activateOverride: () => ({ state: "active" as const }), deactivateOverride: () => {}, now: nowMs, random: () => 0,
});

describe("/early-compaction read-only SnapCompact status line", () => {
  test("absent v2.snapcompact leaves /early-compaction byte-identical with and without v2", async () => {
    for (const [v2, v2Summary, offloadCount] of [
      [undefined, undefined, undefined],
      [{ ...DEFAULT_V2_CONFIG }, "obs=off manifest=v2 conv=off traj=off arch=off defer=off inBand=off", 0],
    ] as const) {
      const h = makeHarness(tempDir());
      handles.push(createEarlyCompactionExtension(h.pi, { ...activeOpts(() => h.state.nowMs), config: makeConfig(v2) }));
      await h.emit("session_start");
      const actual = await h.runStatus();
      const legacy = createSurface({
        ui: { notify() {}, setStatus() {} }, hasUI: true, gate: { state: "active" }, mode: "notes",
        v2Summary, offloadCount, now: () => new Date(h.state.nowMs),
      }).statusText();
      expect(actual).toBe(legacy);
      expect(actual).not.toContain("snapcompact:");
    }
  });

  test("configured v2.snapcompact renders separate read-only line, updates on model_select, and leaks zero paths/secrets", async () => {
    const h = makeHarness(tempDir());
    const compactFlash = "opencode-go/deepseek-v4.1-flash@openai-completions#snap-v1-compact";
    const compactNeon = "dori-google/gemini-4-neon@dori-acp#snap-v1-compact";
    const snap: SnapCompactConfig = {
      ...DEFAULT_SNAPCOMPACT_CONFIG, mode: "snapcompact", maxPages: 3, fontPreset: "snap-v1-compact",
      pythonPath: "C:\\Users\\AliceSecret\\Python312\\python.exe", allowStatefulDirectProviders: false, enabledProfiles: [compactFlash, compactNeon],
    };
    handles.push(createEarlyCompactionExtension(h.pi, {
      ...activeOpts(() => h.state.nowMs), config: makeConfig({ ...DEFAULT_V2_CONFIG, snapcompact: snap }),
      snapcompact: {
        registryOverride: {
          [compactFlash]: { ...requireProfile(PROFILE_FLASH), layout: "snap-v1-compact", status: "qualified" },
          [compactNeon]: { ...requireProfile(PROFILE_NEON), layout: "snap-v1-compact", status: "qualified" },
        },
      },
    }));
    await h.emit("session_start");
    const statusBefore = h.statusCalls.length;
    const eligible = await h.runStatus();
    expect(eligible).toContain("v2: obs=off manifest=v2 conv=off traj=off arch=off defer=off inBand=off");
    expect(eligible).toContain("snapcompact: mode=snapcompact layout=snap-v1-compact maxPages=3 profile=eligible statefulDirect=off");
    expect(eligible).not.toMatch(/AliceSecret|python\.exe|iVBOR/);
    expect(h.statusCalls).toHaveLength(statusBefore);
    const transitions: readonly [TestModel, boolean, string][] = [
      [{ provider: "dori-google", id: "gemini-4-neon", api: "dori-agy", input: ["text", "image"], contextWindow: 100_000, maxTokens: 8_192 }, false, "profile=ineligible(stateful-direct-disallowed)"],
      [{ provider: "opencode-go", id: "deepseek-v4-pro", api: "openai-completions", input: ["text"], contextWindow: 100_000, maxTokens: 8_192 }, false, "profile=ineligible(model-no-image-input)"],
      [{ provider: "opencode-go", id: "deepseek-v4.1-flash", api: "openai-completions", input: ["text", "image"], contextWindow: 100_000, maxTokens: 8_192 }, true, "profile=ineligible(images-blocked)"],
      [undefined, false, "profile=none"],
    ];
    for (const [model, blockImages, expected] of transitions) {
      h.state.model = model; h.state.blockImages = blockImages;
      await h.emit("model_select");
      expect(await h.runStatus()).toContain(expected);
    }
    expect(formatSnapCompactStatus({
      config: { ...DEFAULT_SNAPCOMPACT_CONFIG, mode: "text", allowStatefulDirectProviders: true },
      model: { provider: "opencode-go", id: "deepseek-v4-pro", api: "openai-completions", input: ["text", "image"] },
    })).toBe("mode=text layout=snap-v1 maxPages=4 profile=ineligible(profile-disabled) statefulDirect=on");
  });
});

describe("end-to-end SnapCompact metric emission via real MetricsWriter", () => {
  const qualifiedFlash = { ...requireProfile(PROFILE_FLASH), status: "qualified" as const, tokensPerPage: 32 };
  const fakePng = makePng(7);
  const longProse = Array.from({ length: 18 }, (_, i) => `Step ${i}: investigated module_${i}.ts and confirmed handler output stays deterministic without side effects.`).join("\n");
  const canonicalHybrid = `## Goal\nKeep tests green\n\n## Progress\n${longProse}`;
  const doneAgent = { messages: [{ role: "assistant", content: [{ type: "text", text: "done" }], stopReason: "stop" }] };

  const okRender = () => ({
    ok: true as const, pythonExe: "C:\\Python312\\python.exe", pythonVersion: "3.12.0", pillowVersion: "11.0.0",
    layoutEngine: "BASIC" as const, fonts: { mono: { name: "consola.ttf", sha256: "a".repeat(64) }, wide: { name: "malgun.ttf", sha256: "b".repeat(64) } },
    rendererFingerprint: "c".repeat(64), pages: [fakePng], rowCount: 24,
  });

  function build(opts: {
    readonly dir: string; readonly mode: SnapCompactMode | undefined; readonly trajectory?: "off" | "patch";
    readonly render?: NonNullable<NonNullable<Parameters<typeof createEarlyCompactionExtension>[1]>["snapcompact"]>["render"];
    readonly generate?: () => Promise<GenerateOutcome>;
    readonly throwingMetrics?: boolean;
  }) {
    const h = makeHarness(opts.dir), gate = Promise.withResolvers<void>(), genGate = Promise.withResolvers<void>(), saved = 2_200 - summaryTokens(canonicalHybrid);
    const prepared: PreparedSource = {
      spanMessages: [{ role: "user", content: [{ type: "text", text: longProse }], timestamp: 0 }, { role: "assistant", content: [{ type: "text", text: "Confirmed deterministic result across all modules." }], timestamp: 0 }] as unknown as PreparedSource["spanMessages"],
      firstKeptEntryId: "u2", tokensBefore: 82_000, spanTokens: 2_200, keptTokens: 79_800, compactionSpanIndex: 1, firstSpanEntryId: "u1", lastSpanEntryId: "a1", isSplitTurn: false, keepRecentEff: 1_024,
    };
    const generate = async (): Promise<GenerateOutcome> => {
      const out: GenerateOutcome = opts.generate ? await opts.generate() : {
        status: "ok", result: {
          summary: canonicalHybrid, firstKeptEntryId: "u2", tokensBefore: 82_000, estimatedTokensAfter: 82_000 - saved,
          details: { schema: SUMMARY_SCHEMA, origin: DETAILS_ORIGIN, structuralYield: { savedTokens: saved, savingsRatio: saved / 82_000 }, earlyCompaction: { v: 1, jobId: "j1", kind: "notes", notesBlocks: 1, manifest: false } },
        },
      };
      genGate.resolve();
      return out;
    };
    const handle = createEarlyCompactionExtension(h.pi, {
      ...activeOpts(() => h.state.nowMs),
      config: makeConfig({ ...DEFAULT_V2_CONFIG, trajectory: opts.trajectory ?? "off", ...(opts.mode ? { snapcompact: { ...DEFAULT_SNAPCOMPACT_CONFIG, mode: opts.mode } } : {}) }),
      createMetrics: ctx => opts.throwingMetrics
        ? { write: () => { throw new Error("disk full"); }, close: () => {} }
        : createMetricsWriter({ agentDir: ctx.agentDir, sessionHash: hashSessionId(ctx.sessionManager.getSessionId()), modelLabel: ctx.model ? `${ctx.model.provider}/${ctx.model.id}` : "unknown", now: () => new Date(h.state.nowMs) }),
      createCache: clock => createCacheStateTracker({ now: clock }), prepare: () => prepared, generate,
      snapcompact: {
        registryOverride: { [PROFILE_FLASH]: qualifiedFlash },
        render: async (req, ro) => {
          const out = opts.render ? await opts.render(req, ro) : okRender();
          h.state.nowMs += 35; gate.resolve(); return out;
        },
      },
    });
    handles.push(handle);
    return { h, handle, rendered: gate.promise, generated: genGate.promise };
  }

  const snapEvents = (dir: string) => readJsonl(metricsPath(dir)).filter(e => String(e.event).startsWith("snapcompact_"));
  const okOutcome = (): GenerateOutcome => {
    const saved = 2_200 - summaryTokens(canonicalHybrid);
    return {
      status: "ok", result: {
        summary: canonicalHybrid, firstKeptEntryId: "u2", tokensBefore: 82_000, estimatedTokensAfter: 82_000 - saved,
        details: { schema: SUMMARY_SCHEMA, origin: DETAILS_ORIGIN, structuralYield: { savedTokens: saved, savingsRatio: saved / 82_000 }, earlyCompaction: { v: 1, jobId: "j1", kind: "notes", notesBlocks: 1, manifest: false } },
      },
    };
  };
  const pushInFlightTool = async (h: ReturnType<typeof makeHarness>, toolCallId: string) => {
    await h.emit("tool_execution_start", { toolCallId });
    h.branch.push({
      type: "message", id: `call-${toolCallId}`, parentId: String(h.branch[h.branch.length - 1]?.id ?? "a2"),
      message: { role: "assistant", content: [{ type: "toolCall", id: toolCallId, name: "read", arguments: {} }], stopReason: "toolUse", timestamp: 2 },
    });
  };
  const finishInFlightTool = async (
    h: ReturnType<typeof makeHarness>,
    toolCallId: string,
    opts: { readonly withResult?: boolean; readonly appendAfterResult?: Record<string, unknown> } = {},
  ) => {
    if (opts.withResult !== false) {
      h.branch.push({
        type: "message", id: `res-${toolCallId}`, parentId: `call-${toolCallId}`,
        message: { role: "toolResult", toolCallId, content: [{ type: "text", text: "ok" }], timestamp: 2 },
      });
    }
    if (opts.appendAfterResult) h.branch.push(opts.appendAfterResult);
    await h.emit("tool_execution_end", { toolCallId });
  };

  test.each(["snapcompact", "hybrid"] as const)("%s emits snapcompact_render, snapcompact_project, and store fallback without leaks", async mode => {
    const dir = tempDir(), { h, rendered } = build({ dir, mode });
    await h.emit("session_start"); await h.emit("turn_end"); await rendered; await flush();
    await h.emit("agent_end", doneAgent); await h.emit("agent_settled"); await flush();
    const applied = h.applyCalls[0]?.result;
    if (!applied) throw new Error("expected apply call");
    const msg = { role: "compactionSummary", summary: applied.summary, details: applied.details, tokensBefore: applied.tokensBefore, firstKeptEntryId: applied.firstKeptEntryId, timestamp: 1 };
    expect(await h.emit("context", { type: "context", messages: [msg] })).toBeDefined();
    rmSync(new SnapshotStore({ agentDir: dir, sessionId: h.sessionId }).pagesDir, { recursive: true, force: true });
    await h.emit("session_tree");
    expect(await h.emit("context", { type: "context", messages: [msg] })).toBeUndefined();

    expect(readFileSync(metricsPath(dir), "utf8")).not.toMatch(/iVBOR|python\.exe|investigated module_0\.ts|obs-session-1/);
    const events = readJsonl(metricsPath(dir));
    expect(events.find(e => e.event === "snapcompact_render")).toMatchObject({ event: "snapcompact_render", mode, profile: PROFILE_FLASH, pages: 1, rawBytes: fakePng.byteLength, renderMs: 35 });
    const proj = events.find(e => e.event === "snapcompact_project");
    expect(proj).toMatchObject({ event: "snapcompact_project", mode, profile: PROFILE_FLASH, pages: 1, rawBytes: fakePng.byteLength });
    expect("projectMs" in (proj ?? {})).toBe(false);
    expect(events.find(e => e.event === "snapcompact_fallback")).toEqual({ v: 1, ts: expect.any(String), session: hashSessionId(h.sessionId), model: MODEL_LABEL, event: "snapcompact_fallback", mode, profile: PROFILE_FLASH, reason: "store" });
  });

  test.each(["snapcompact", "hybrid"] as const)("%s renderer timeout on fresh branch emits bounded snapcompact_fallback(timeout) without leaking detail/path", async mode => {
    const dir = tempDir(), { h, handle, rendered, generated } = build({ dir, mode, render: async () => ({ ok: false, code: "timeout", detail: "C:\\secret\\leak" }) });
    await h.emit("session_start"); await h.emit("turn_end"); await rendered; await generated; await flush();
    expect(handle.getSession()?.phase).toBe("READY");
    expect(readFileSync(metricsPath(dir), "utf8")).not.toContain("secret");
    expect(readJsonl(metricsPath(dir)).filter(e => String(e.event).startsWith("snapcompact_"))).toEqual([
      { v: 1, ts: expect.any(String), session: hashSessionId(h.sessionId), model: MODEL_LABEL, event: "snapcompact_fallback", mode, profile: PROFILE_FLASH, reason: "timeout" },
    ]);
  });

  test.each([
    ["failed", { status: "failed", reason: "unavailable" } as GenerateOutcome, "failed", "unavailable"],
    ["skipped", { status: "skipped", reason: "source-too-large" } as GenerateOutcome, "skipped", "source-too-large"],
  ] as const)("snapcompact timeout with %s fallback text generation on fresh branch still emits snapcompact_fallback", async (_label, outcome, jobOutcome, jobReason) => {
    const dir = tempDir(), { h, handle, rendered, generated } = build({
      dir, mode: "snapcompact",
      render: async () => ({ ok: false, code: "timeout", detail: "timed out" }),
      generate: async () => outcome,
    });
    await h.emit("session_start"); await h.emit("turn_end"); await rendered; await generated; await flush();
    expect(handle.getSession()?.phase).toBe("EMPTY");
    const events = readJsonl(metricsPath(dir));
    expect(snapEvents(dir)).toEqual([
      { v: 1, ts: expect.any(String), session: hashSessionId(h.sessionId), model: MODEL_LABEL, event: "snapcompact_fallback", mode: "snapcompact", profile: PROFILE_FLASH, reason: "timeout" },
    ]);
    expect(events.some(e => e.event === "job_end" && e.outcome === jobOutcome && e.reason === jobReason)).toBe(true);
  });

  test.each([
    ["snapcompact", "success", "ok", "during-render", "context-edit"],
    ["snapcompact", "timeout", "ok", "during-render", "stale"],
    ["snapcompact", "timeout", "failed", "during-render", "context-edit"],
    ["snapcompact", "timeout", "skipped", "during-render", "context-edit"],
    ["snapcompact", "timeout", "ok", "during-fallback-generate", "stale"],
    ["hybrid", "success", "ok", "during-render", "stale"],
    ["hybrid", "timeout", "ok", "during-render", "context-edit"],
  ] as const)(
    "stale branch (%s / %s / gen=%s / %s / %s) discards job and emits zero snapcompact metrics",
    async (mode, renderKind, genKind, staleAt, mutationKind) => {
      const dir = tempDir(), started = Promise.withResolvers<void>(), release = Promise.withResolvers<void>();
      const mutateBranch = (branch: Array<Record<string, unknown>>) => {
        if (mutationKind === "context-edit") branch.push({ type: "context_edit", id: "ce1", parentId: "a2" });
        else branch.pop();
      };
      const { h, handle, rendered, generated } = build({
        dir, mode,
        render: async () => {
          if (staleAt === "during-render") { started.resolve(); await release.promise; }
          return renderKind === "success" ? okRender() : { ok: false, code: "timeout", detail: "timed out" };
        },
        ...(genKind !== "ok" || staleAt === "during-fallback-generate" ? {
          generate: async (): Promise<GenerateOutcome> => {
            if (staleAt === "during-fallback-generate") { started.resolve(); await release.promise; }
            if (genKind === "failed") return { status: "failed", reason: "unavailable" };
            if (genKind === "skipped") return { status: "skipped", reason: "source-too-large" };
            return okOutcome();
          },
        } : {}),
      });
      await h.emit("session_start"); await h.emit("turn_end");
      await started.promise;
      mutateBranch(h.branch);
      release.resolve();
      await rendered;
      if (mode === "hybrid" || renderKind === "timeout") await generated;
      await flush();
      expect(handle.getSession()?.phase).toBe("EMPTY");
      expect(h.applyCalls).toHaveLength(0);
      const events = readJsonl(metricsPath(dir));
      expect(events.some(e => e.event === "discard" && e.reason === mutationKind)).toBe(true);
      expect(snapEvents(dir)).toEqual([]);
    },
  );

  test.each([
    ["snapcompact", "success", "ok"],
    ["snapcompact", "timeout", "ok"],
    ["snapcompact", "timeout", "failed"],
    ["snapcompact", "timeout", "skipped"],
    ["hybrid", "success", "ok"],
    ["hybrid", "timeout", "ok"],
  ] as const)(
    "B1a: async getBranch crossing a revision boundary onto a mutated branch (%s / %s / gen=%s) emits zero snapcompact metrics",
    async (mode, renderKind, genKind) => {
      const dir = tempDir();
      const branchRequested = Promise.withResolvers<void>();
      const branchRead = Promise.withResolvers<readonly Record<string, unknown>[]>();
      let hRef: ReturnType<typeof makeHarness> | undefined;
      const armAsyncBranch = () => {
        if (!hRef) throw new Error("missing harness");
        hRef.state.getBranch = () => {
          branchRequested.resolve();
          return branchRead.promise;
        };
      };
      const armInGenerate = mode === "snapcompact" && renderKind === "timeout";
      const { h, handle, rendered, generated } = build({
        dir, mode,
        render: async () => {
          if (!armInGenerate) armAsyncBranch();
          return renderKind === "success" ? okRender() : { ok: false, code: "timeout", detail: "timed out" };
        },
        ...(armInGenerate ? {
          generate: async (): Promise<GenerateOutcome> => {
            armAsyncBranch();
            if (genKind === "failed") return { status: "failed", reason: "unavailable" };
            if (genKind === "skipped") return { status: "skipped", reason: "source-too-large" };
            return okOutcome();
          },
        } : {}),
      });
      hRef = h;
      await h.emit("session_start"); await h.emit("turn_end");
      await rendered;
      if (mode === "hybrid" || renderKind === "timeout") await generated;
      await branchRequested.promise;

      const staleSnapshot = [...h.branch];
      h.state.revision = 2;
      h.branch.push({ type: "context_edit", id: "ce-async", parentId: "a2" });
      h.state.getBranch = () => h.branch;
      branchRead.resolve(staleSnapshot);
      await flush();

      expect(snapEvents(dir)).toEqual([]);
      if (genKind === "ok") {
        expect(handle.getSession()?.phase).toBe("READY");
        await h.emit("agent_end", doneAgent); await h.emit("agent_settled"); await flush();
        expect(handle.getSession()?.phase).toBe("EMPTY");
        expect(h.applyCalls).toHaveLength(0);
        expect(readJsonl(metricsPath(dir)).some(e => e.event === "discard" && e.reason === "context-edit")).toBe(true);
        expect(snapEvents(dir)).toEqual([]);
      } else {
        expect(handle.getSession()?.phase).toBe("EMPTY");
        expect(h.applyCalls).toHaveLength(0);
        expect(snapEvents(dir)).toEqual([]);
      }
    },
  );

  test.each([
    ["snapcompact", "success", "snapcompact_render"],
    ["hybrid", "timeout", "snapcompact_fallback"],
  ] as const)(
    "B1b: async getBranch with unchanged revision (%s / %s) emits %s immediately on completion",
    async (mode, renderKind, expectedEvent) => {
      const dir = tempDir();
      const branchRequested = Promise.withResolvers<void>();
      const branchRead = Promise.withResolvers<readonly Record<string, unknown>[]>();
      let hRef: ReturnType<typeof makeHarness> | undefined;
      const { h, handle, rendered, generated } = build({
        dir, mode,
        render: async () => {
          if (!hRef) throw new Error("missing harness");
          hRef.state.getBranch = () => {
            branchRequested.resolve();
            return branchRead.promise;
          };
          return renderKind === "success" ? okRender() : { ok: false, code: "timeout", detail: "timed out" };
        },
      });
      hRef = h;
      await h.emit("session_start"); await h.emit("turn_end");
      await rendered;
      if (mode === "hybrid") await generated;
      await branchRequested.promise;

      h.state.getBranch = () => h.branch;
      branchRead.resolve([...h.branch]);
      await flush();

      expect(handle.getSession()?.phase).toBe("READY");
      expect(snapEvents(dir).map(e => e.event)).toEqual([expectedEvent]);
    },
  );

  test.each([
    ["snapcompact", "success", "snapcompact_render"],
    ["hybrid", "timeout", "snapcompact_fallback"],
  ] as const)(
    "B1c: async getBranch crossing revision onto a still-valid branch (%s / %s) defers %s until apply validation and emits at-most-once",
    async (mode, renderKind, expectedEvent) => {
      const dir = tempDir();
      const branchRequested = Promise.withResolvers<void>();
      const branchRead = Promise.withResolvers<readonly Record<string, unknown>[]>();
      let hRef: ReturnType<typeof makeHarness> | undefined;
      const { h, handle, rendered, generated } = build({
        dir, mode,
        render: async () => {
          if (!hRef) throw new Error("missing harness");
          hRef.state.getBranch = () => {
            branchRequested.resolve();
            return branchRead.promise;
          };
          return renderKind === "success" ? okRender() : { ok: false, code: "timeout", detail: "timed out" };
        },
      });
      hRef = h;
      await h.emit("session_start"); await h.emit("turn_end");
      await rendered;
      if (mode === "hybrid") await generated;
      await branchRequested.promise;

      const staleSnapshot = [...h.branch];
      h.state.revision = 2;
      h.branch.push(
        { type: "message", id: "u3", parentId: "a2", message: { role: "user", content: [{ type: "text", text: "follow-up" }], timestamp: 2 } },
        { type: "message", id: "a3", parentId: "u3", message: { role: "assistant", content: [{ type: "text", text: "ack" }], stopReason: "stop", timestamp: 2 } },
      );
      h.state.getBranch = () => h.branch;
      branchRead.resolve(staleSnapshot);
      await flush();

      expect(handle.getSession()?.phase).toBe("READY");
      expect(snapEvents(dir)).toEqual([]);

      // First validated apply check (route=none via pending messages) flushes once.
      h.state.hasPendingMessages = true;
      await h.emit("agent_end", doneAgent); await h.emit("agent_settled"); await flush();
      expect(handle.getSession()?.phase).toBe("READY");
      expect(h.applyCalls).toHaveLength(0);
      expect(snapEvents(dir).map(e => e.event)).toEqual([expectedEvent]);

      // Second validated apply check actually applies without double-emitting.
      h.state.hasPendingMessages = false;
      await h.emit("agent_settled"); await flush();
      expect(h.applyCalls).toHaveLength(1);
      expect(snapEvents(dir).map(e => e.event)).toEqual([expectedEvent]);
    },
  );

  test.each([
    ["snapcompact", "success", "session_tree"],
    ["snapcompact", "timeout", "model_select"],
    ["hybrid", "success", "split-tool-pair"],
    ["hybrid", "timeout", "context-edit"],
  ] as const)(
    "B2a: transient in-flight tool tail (%s / %s) preserves READY with zero premature metrics and emits zero on %s discard",
    async (mode, renderKind, discardTrigger) => {
      const dir = tempDir(), started = Promise.withResolvers<void>(), release = Promise.withResolvers<void>();
      const { h, handle, rendered, generated } = build({
        dir, mode,
        render: async () => {
          started.resolve();
          await release.promise;
          return renderKind === "success" ? okRender() : { ok: false, code: "timeout", detail: "timed out" };
        },
      });
      await h.emit("session_start"); await h.emit("turn_end");
      await started.promise;
      await pushInFlightTool(h, "tc-live-1");
      release.resolve();
      await rendered;
      if (mode === "hybrid" || renderKind === "timeout") await generated;
      await flush();

      expect(handle.getSession()?.phase).toBe("READY");
      expect(snapEvents(dir)).toEqual([]);

      // Apply check while tool is still in-flight remains transient and emits nothing.
      await h.emit("agent_settled"); await flush();
      expect(handle.getSession()?.phase).toBe("READY");
      expect(snapEvents(dir)).toEqual([]);

      if (discardTrigger === "session_tree") {
        await h.emit("session_tree");
      } else if (discardTrigger === "model_select") {
        await h.emit("model_select");
      } else if (discardTrigger === "split-tool-pair") {
        await finishInFlightTool(h, "tc-live-1", { withResult: false });
      } else {
        await finishInFlightTool(h, "tc-live-1", {
          withResult: true,
          appendAfterResult: { type: "context_edit", id: "ce-after-tool", parentId: "res-tc-live-1" },
        });
      }
      await flush();

      expect(handle.getSession()?.phase).toBe("EMPTY");
      expect(h.applyCalls).toHaveLength(0);
      expect(snapEvents(dir)).toEqual([]);
    },
  );

  test.each([
    ["snapcompact", "success", "off", ["snapcompact_render"]],
    ["snapcompact", "success", "patch", ["snapcompact_render", "snapcompact_fallback"]],
    ["hybrid", "timeout", "off", ["snapcompact_fallback"]],
  ] as const)(
    "B2b: transient in-flight tool tail (%s / %s / traj=%s) flushes staged metric once upon settle-to-valid apply",
    async (mode, renderKind, trajectory, expectedEvents) => {
      const dir = tempDir(), started = Promise.withResolvers<void>(), release = Promise.withResolvers<void>();
      const { h, handle, rendered, generated } = build({
        dir, mode, trajectory,
        render: async () => {
          started.resolve();
          await release.promise;
          return renderKind === "success" ? okRender() : { ok: false, code: "timeout", detail: "timed out" };
        },
      });
      await h.emit("session_start"); await h.emit("turn_end");
      await started.promise;
      await pushInFlightTool(h, "tc-live-2");
      release.resolve();
      await rendered;
      if (mode === "hybrid" || renderKind === "timeout") await generated;
      await flush();

      expect(handle.getSession()?.phase).toBe("READY");
      expect(snapEvents(dir)).toEqual([]);

      await h.emit("agent_end", doneAgent);
      await finishInFlightTool(h, "tc-live-2", {
        withResult: true,
        ...(trajectory === "patch" ? {
          appendAfterResult: {
            type: "message", id: "u-dir", parentId: "res-tc-live-2",
            message: { role: "user", content: [{ type: "text", text: "Actually switch direction: focus exclusively on fixing the billing parser instead." }], timestamp: 3 },
          },
        } : {}),
      });
      await h.emit("agent_settled");
      await flush();

      expect(h.applyCalls).toHaveLength(1);
      const emitted = snapEvents(dir);
      expect(emitted.map(e => e.event)).toEqual([...expectedEvents]);
      if (trajectory === "patch") {
        expect(emitted[1]?.reason).toBe("trajectory-patch");
        expect(h.applyCalls[0]?.result.details).not.toHaveProperty("snapcompact");
      }
    },
  );

  test.each([
    ["failed", { status: "failed", reason: "unavailable" } as GenerateOutcome],
    ["skipped", { status: "skipped", reason: "source-too-large" } as GenerateOutcome],
  ] as const)(
    "B2c: transient in-flight tool tail with %s fallback text generation emits zero snapcompact metrics",
    async (expectedOutcome, outcome) => {
      const dir = tempDir(), started = Promise.withResolvers<void>(), release = Promise.withResolvers<void>();
      const { h, handle, rendered, generated } = build({
        dir, mode: "snapcompact",
        render: async () => {
          started.resolve();
          await release.promise;
          return { ok: false, code: "timeout", detail: "timed out" };
        },
        generate: async () => outcome,
      });
      await h.emit("session_start"); await h.emit("turn_end");
      await started.promise;
      await pushInFlightTool(h, "tc-live-3");
      release.resolve();
      await rendered; await generated; await flush();

      expect(handle.getSession()?.phase).toBe("EMPTY");
      expect(readJsonl(metricsPath(dir)).some(e => e.event === "job_end" && e.outcome === expectedOutcome)).toBe(true);
      expect(snapEvents(dir)).toEqual([]);
    },
  );

  test("unregistered model maps fallback profile to unknown", async () => {
    const dir = tempDir(), { h } = build({ dir, mode: "snapcompact" });
    h.state.model = { provider: "custom", id: "unregistered", api: "openai-completions", input: ["text", "image"], contextWindow: 100_000, maxTokens: 8_192 };
    await h.emit("session_start"); await h.emit("turn_end"); await flush();
    expect(readJsonl(metricsPath(dir)).filter(e => e.event === "snapcompact_fallback")).toEqual([
      { v: 1, ts: expect.any(String), session: hashSessionId(h.sessionId), model: "custom/unregistered", event: "snapcompact_fallback", mode: "snapcompact", profile: "unknown", reason: "profile-uncalibrated" },
    ]);
  });

  test("post-render trajectory patch dropping stale descriptor emits trajectory-patch fallback", async () => {
    const dir = tempDir(), { h, rendered } = build({ dir, mode: "snapcompact", trajectory: "patch" });
    await h.emit("session_start"); await h.emit("turn_end"); await rendered; await flush();
    h.branch.push({ type: "message", id: "u3", parentId: "a2", message: { role: "user", content: [{ type: "text", text: "Actually switch direction: focus exclusively on fixing the billing parser instead." }], timestamp: 2 } });
    await h.emit("agent_end", doneAgent); await h.emit("agent_settled"); await flush();
    expect(h.applyCalls[0]?.result.details).not.toHaveProperty("snapcompact");
    expect(readJsonl(metricsPath(dir)).filter(e => e.event === "snapcompact_fallback")).toEqual([
      { v: 1, ts: expect.any(String), session: hashSessionId(h.sessionId), model: MODEL_LABEL, event: "snapcompact_fallback", mode: "snapcompact", profile: PROFILE_FLASH, reason: "trajectory-patch" },
    ]);
  });

  const directionChangeEntry = {
    type: "message", id: "u3", parentId: "a2",
    message: { role: "user", content: [{ type: "text", text: "Actually switch direction: focus exclusively on fixing the billing parser instead." }], timestamp: 2 },
  };

  test.each(["snapcompact", "hybrid"] as const)(
    "B3a: %s busy() deferral under trajectory-patch emits zero trajectory-patch fallbacks across repeated agent_settled and session_tree discard",
    async mode => {
      const dir = tempDir(), { h, handle, rendered, generated } = build({ dir, mode, trajectory: "patch" });
      await h.emit("session_start"); await h.emit("turn_end");
      await rendered;
      if (mode === "hybrid") await generated;
      await flush();
      expect(handle.getSession()?.phase).toBe("READY");

      h.pi.events.emit("wake_source_state", { kind: "children", source: "senpi-task", activeCount: 1 });
      h.branch.push({ ...directionChangeEntry });
      await h.emit("agent_end", doneAgent);
      await h.emit("agent_settled"); await flush();
      await h.emit("agent_settled"); await flush();
      await h.emit("agent_settled"); await flush();

      expect(handle.getSession()?.phase).toBe("READY");
      expect(h.applyCalls).toHaveLength(0);
      expect(snapEvents(dir).map(e => e.event)).toEqual(["snapcompact_render"]);

      await h.emit("session_tree"); await flush();
      expect(handle.getSession()?.phase).toBe("EMPTY");
      expect(h.applyCalls).toHaveLength(0);
      expect(snapEvents(dir).map(e => e.event)).toEqual(["snapcompact_render"]);
    },
  );

  test.each(["snapcompact", "hybrid"] as const)(
    "B3b: %s busy() deferral then clear applies once and emits exactly one trajectory-patch fallback right before apply(ok)",
    async mode => {
      const dir = tempDir(), { h, handle, rendered, generated } = build({ dir, mode, trajectory: "patch" });
      await h.emit("session_start"); await h.emit("turn_end");
      await rendered;
      if (mode === "hybrid") await generated;
      await flush();

      h.pi.events.emit("wake_source_state", { kind: "children", source: "senpi-task", activeCount: 1 });
      h.branch.push({ ...directionChangeEntry });
      await h.emit("agent_end", doneAgent);
      await h.emit("agent_settled"); await flush();
      await h.emit("agent_settled"); await flush();
      expect(handle.getSession()?.phase).toBe("READY");
      expect(h.applyCalls).toHaveLength(0);
      expect(snapEvents(dir).map(e => e.event)).toEqual(["snapcompact_render"]);

      h.pi.events.emit("wake_source_state", { kind: "children", source: "senpi-task", activeCount: 0 });
      await h.emit("agent_settled"); await flush();
      expect(handle.getSession()?.phase).toBe("EMPTY");
      expect(h.applyCalls).toHaveLength(1);
      expect(h.applyCalls[0]?.result.details).not.toHaveProperty("snapcompact");
      const all = readJsonl(metricsPath(dir));
      expect(
        all
          .filter(e => e.event === "snapcompact_fallback" || e.event === "apply")
          .map(e => `${e.event}:${String(e.reason ?? e.result)}`),
      ).toEqual(["snapcompact_fallback:trajectory-patch", "apply:ok"]);
      expect(snapEvents(dir).filter(e => e.event === "snapcompact_fallback")).toEqual([
        { v: 1, ts: expect.any(String), session: hashSessionId(h.sessionId), model: MODEL_LABEL, event: "snapcompact_fallback", mode, profile: PROFILE_FLASH, reason: "trajectory-patch" },
      ]);
    },
  );

  test.each([
    "revision-throws",
    "apply-stale",
    "apply-rejected",
    "apply-sync-throws",
    "apply-async-rejects",
    "mid-apply-session-tree",
  ] as const)(
    "B3c: trajectory-patch emits zero snapcompact_fallback when #performApply exits via %s",
    async failureKind => {
      const dir = tempDir(), { h, handle, rendered } = build({ dir, mode: "snapcompact", trajectory: "patch" });
      await h.emit("session_start"); await h.emit("turn_end"); await rendered; await flush();
      h.branch.push({ ...directionChangeEntry });
      await h.emit("agent_end", doneAgent);

      const deferred = Promise.withResolvers<ApplyOutcome>();
      switch (failureKind) {
        case "revision-throws":
          h.state.getMessageRevision = () => { throw new Error("revision unavailable"); };
          break;
        case "apply-stale":
          h.state.applyCompaction = async () => ({ applied: false, reason: "stale" });
          break;
        case "apply-rejected":
          h.state.applyCompaction = async () => ({ applied: false, reason: "rejected" });
          break;
        case "apply-sync-throws":
          h.state.applyCompaction = () => { throw new Error("sync apply throw"); };
          break;
        case "apply-async-rejects":
          h.state.applyCompaction = async () => { throw new Error("async apply reject"); };
          break;
        case "mid-apply-session-tree":
          h.state.applyCompaction = () => deferred.promise;
          break;
        default: {
          const exhaustive: never = failureKind;
          throw new Error(`unhandled failureKind: ${String(exhaustive)}`);
        }
      }

      await h.emit("agent_settled"); await flush();
      switch (failureKind) {
        case "revision-throws":
          await h.emit("agent_settled"); await flush();
          expect(handle.getSession()?.phase).toBe("READY");
          expect(h.applyCalls).toHaveLength(0);
          break;
        case "mid-apply-session-tree":
          expect(handle.getSession()?.phase).toBe("APPLYING");
          await h.emit("session_tree");
          deferred.resolve({ applied: true, reason: "ok" });
          await flush();
          expect(handle.getSession()?.phase).toBe("EMPTY");
          expect(readJsonl(metricsPath(dir)).filter(e => e.event === "apply")).toEqual([]);
          break;
        case "apply-stale":
        case "apply-rejected":
        case "apply-sync-throws":
        case "apply-async-rejects": {
          expect(handle.getSession()?.phase).toBe("EMPTY");
          const expectedApplyResult = failureKind === "apply-stale" ? "stale" : "rejected";
          expect(readJsonl(metricsPath(dir)).filter(e => e.event === "apply").map(e => e.result)).toEqual([expectedApplyResult]);
          break;
        }
        default: {
          const exhaustive: never = failureKind;
          throw new Error(`unhandled failureKind: ${String(exhaustive)}`);
        }
      }

      expect(snapEvents(dir).map(e => e.event)).toEqual(["snapcompact_render"]);
    },
  );

  test("mid-render model_select cancellation emits zero snapcompact events", async () => {
    const dir = tempDir(), started = Promise.withResolvers<void>(), release = Promise.withResolvers<void>();
    const { h } = build({ dir, mode: "snapcompact", render: async () => { started.resolve(); await release.promise; return { ok: false, code: "aborted", detail: "aborted" }; } });
    await h.emit("session_start"); await h.emit("turn_end"); await started.promise;
    await h.emit("model_select"); release.resolve(); await flush();
    expect(readJsonl(metricsPath(dir)).filter(e => String(e.event).startsWith("snapcompact_"))).toEqual([]);
  });

  test("throwing metrics writer never disrupts SnapCompact generation or context projection", async () => {
    const dir = tempDir(), { h, rendered } = build({ dir, mode: "snapcompact", throwingMetrics: true });
    await h.emit("session_start"); await h.emit("turn_end"); await rendered; await flush();
    await h.emit("agent_end", doneAgent); await h.emit("agent_settled"); await flush();
    const res = h.applyCalls[0]?.result;
    if (!res) throw new Error("expected apply call");
    expect(await h.emit("context", { type: "context", messages: [{ role: "compactionSummary", summary: res.summary, details: res.details, tokensBefore: res.tokensBefore, firstKeptEntryId: res.firstKeptEntryId, timestamp: 1 }] })).toBeDefined();
  });

  test.each([undefined, "text"] as const)("mode %s emits zero snapcompact metric events", async mode => {
    const dir = tempDir(), { h } = build({ dir, mode });
    await h.emit("session_start"); await h.emit("turn_end"); await flush();
    await h.emit("agent_end", doneAgent); await h.emit("agent_settled"); await flush();
    expect(readJsonl(metricsPath(dir)).filter(e => String(e.event).startsWith("snapcompact_"))).toEqual([]);
  });
});

describe("maxDim numeric fail-closed boundary in status and generation", () => {
  const invalidMaxDims: number[] = [NaN, Infinity, -Infinity, -1, 1535, 1536.5, 65_537, 1e20, Number.MAX_SAFE_INTEGER + 1];
  const flashProfile = { ...requireProfile(PROFILE_FLASH), status: "qualified" as const, tokensPerPage: 32 };
  const flashModel: Model<Api> = {
    id: "deepseek-v4.1-flash", name: "deepseek-v4.1-flash", api: "openai-completions", provider: "opencode-go",
    baseUrl: "https://api.example.test/v1", input: ["text", "image"],
    cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 }, contextWindow: 100_000, maxTokens: 8_192, reasoning: false,
  };
  const snapConfig: SnapCompactConfig = { ...DEFAULT_SNAPCOMPACT_CONFIG, mode: "snapcompact" };
  const prose = Array.from({ length: 18 }, (_, i) => `Step ${i}: investigated module_${i}.ts and confirmed handler output stays deterministic without side effects.`).join("\n");
  const noopRegistry: GenerateInput["ctx"]["modelRegistry"] = {
    find: () => undefined,
    getApiKeyAndHeaders: async () => ({ ok: false, error: "unused" }),
    complete: async () => { throw new Error("unexpected complete call"); },
  };
  const makeInput = (): GenerateInput => ({
    ctx: {
      model: flashModel,
      getImageSettings: () => ({ blockImages: false }),
      getCompactionSettings: () => ({ reserveTokens: 16_384 }),
      modelRegistry: noopRegistry,
      sessionManager: { getBranch: () => [], getSessionId: () => "maxdim-session" },
    },
    kind: "notes",
    jobId: "j-maxdim",
    source: {
      spanMessages: [{ role: "user", content: [{ type: "text", text: prose }], timestamp: 0 }],
      firstKeptEntryId: "u2", tokensBefore: 82_000, spanTokens: 2_200, keptTokens: 79_800,
      compactionSpanIndex: 1, firstSpanEntryId: "u1", lastSpanEntryId: "a1", isSplitTurn: false, keepRecentEff: 1_024,
    },
  });
  const secondReadOverride = (bad: number): Readonly<Record<string, VisionProfile>> => {
    let reads = 0;
    const profile: VisionProfile = { ...flashProfile };
    Object.defineProperty(profile, "maxDim", { enumerable: true, get: () => (reads++ === 0 ? 2048 : bad) });
    return { [PROFILE_FLASH]: profile };
  };

  test.each(invalidMaxDims)("formatSnapCompactStatus reports ineligible(profile) for maxDim=%p", (maxDim) => {
    const expected = "mode=snapcompact layout=snap-v1 maxPages=4 profile=ineligible(profile) statefulDirect=off";
    expect(formatSnapCompactStatus({
      config: snapConfig, model: flashModel,
      registryOverride: { [PROFILE_FLASH]: { ...flashProfile, maxDim } },
    })).toBe(expected);
    expect(formatSnapCompactStatus({
      config: snapConfig, model: flashModel, registryOverride: secondReadOverride(maxDim),
    })).toBe(expected);
  });

  test.each([1536, 65_536])("formatSnapCompactStatus accepts exact maxDim boundary %i", (maxDim) => {
    expect(formatSnapCompactStatus({
      config: snapConfig, model: flashModel,
      registryOverride: { [PROFILE_FLASH]: { ...flashProfile, maxDim } },
    })).toBe("mode=snapcompact layout=snap-v1 maxPages=4 profile=eligible statefulDirect=off");
  });

  test.each(invalidMaxDims)("trySnapshot falls back with profile and zero renderer spawns for maxDim=%p", async (maxDim) => {
    for (const registryOverride of [{ [PROFILE_FLASH]: { ...flashProfile, maxDim } }, secondReadOverride(maxDim)]) {
      let renderSpawns = 0;
      const fallbacks: SnapshotFallbackMetric[] = [];
      const store = new SnapshotStore({ agentDir: tempDir(), sessionId: "maxdim-session" });
      const attempt = await trySnapshot({
        config: snapConfig, store, registryOverride,
        render: async () => { renderSpawns++; throw new Error("renderer must not spawn"); },
        onFallback: event => fallbacks.push(event),
      }, makeInput(), { isCurrent: () => true });
      expect(attempt.status).toBe("fallback");
      expect(renderSpawns).toBe(0);
      if (attempt.status === "fallback") attempt.flushMetric();
      expect(fallbacks).toEqual([{ mode: "snapcompact", profile: PROFILE_FLASH, reason: "profile" }]);
    }
  });

  test("trySnapshot control with maxDim=1536 spawns renderer and seals", async () => {
    let renderSpawns = 0;
    const store = new SnapshotStore({ agentDir: tempDir(), sessionId: "maxdim-control" });
    const attempt = await trySnapshot({
      config: snapConfig, store,
      registryOverride: { [PROFILE_FLASH]: { ...flashProfile, maxDim: 1536 } },
      render: async () => {
        renderSpawns++;
        return {
          ok: true, pythonExe: "C:\\Python312\\python.exe", pythonVersion: "3.12.0", pillowVersion: "11.0.0",
          layoutEngine: "BASIC", fonts: { mono: { name: "consola.ttf", sha256: "a".repeat(64) }, wide: { name: "malgun.ttf", sha256: "b".repeat(64) } },
          rendererFingerprint: "c".repeat(64), pages: [makePng(9)], rowCount: 24,
        };
      },
    }, makeInput(), { isCurrent: () => true });
    expect(renderSpawns).toBe(1);
    expect(attempt.status).toBe("sealed");
  });
});
