// allow: SIZE_OK — Todo 11 end-to-end SnapCompact integration, stateful-direct replay, and coexistence suite
import { afterEach, describe, expect, test } from "bun:test";
import { createHash } from "node:crypto";
import { existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, unlinkSync, utimesSync, writeFileSync } from "node:fs";
import { homedir, tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";
import { crc32, deflateSync } from "node:zlib";
import {
  VERSION,
  convertToLlm,
  engineBuildIdentity,
  type ContextEvent,
  type ExtensionAPI,
  type SessionEntry,
} from "@code-yeongyu/senpi";
import {
  captureContentBlocks,
  captureProviderRequestMessages,
  startSession,
  summarizeOutboundBlocks,
  type SessionKit,
  type SessionKitModelSpec,
} from "../qa/session-kit";
import { createCacheStateTracker } from "../src/cache-state";
import { summaryTokens } from "../src/constants";
import {
  createEarlyCompactionExtension,
  type EarlyCompactionHandle,
  type EarlyCompactionOptions,
  type ExtensionConfig,
} from "../src/extension";
import { DEFAULT_V2_CONFIG, type V2FeatureConfig } from "../src/feature-config";
import { readInstalledFingerprints } from "../src/gate";
import { DETAILS_ORIGIN, SUMMARY_SCHEMA, generateCompaction, type GenerateOutcome } from "../src/generate";
import { extractVerbatimManifestV3, sealVerbatimManifestV3 } from "../src/manifest-v3";
import { createMetricsWriter, hashSessionId, metricsPath } from "../src/metrics";
import { OFFLOAD_DIR_NAME, OffloadStore } from "../src/offload-store";
import { resolvePolicyConfig } from "../src/policy";
import { prepareSource, type PreparedSource } from "../src/prepare";
import { analyzeSafeCuts, snapToSafeCut } from "../src/safe-cut";
import { DEFAULT_SNAPCOMPACT_CONFIG, type SnapCompactConfig, type SnapCompactMode } from "../src/snapcompact/config";
import { trySnapshot } from "../src/snapcompact/generation";
import {
  SNAPCOMPACT_ANCHOR_HEADER,
  SNAPCOMPACT_DESCRIPTOR_SCHEMA,
  partitionForSnapCompact,
  sealSnapCompactDescriptor,
} from "../src/snapcompact/plan";
import { VISION_PROFILES, resolveVisionProfile, type VisionProfile } from "../src/snapcompact/profiles";
import { SNAPCOMPACT_CUSTOM_TYPE, createSnapCompactProjector } from "../src/snapcompact/project";
import { SnapshotStore } from "../src/snapcompact/store";
import {
  MANIFEST_SCHEMA,
  formatVerbatimManifest,
  sealVerbatimManifest,
} from "../src/verbatim-manifest";

const HERE = fileURLToPath(new URL(".", import.meta.url));
const REPO = resolve(HERE, "..");
const EXT_MODULE_URL = pathToFileURL(resolve(REPO, "src", "extension.ts")).href;
const HOOK_SYMBOL = Symbol.for("piomo.snapcompact.integration.hook.v1");

const PROFILE_FLASH = "opencode-go/deepseek-v4.1-flash@openai-completions#snap-v1";
const PROFILE_FLASH_FAST = "opencode-go/deepseek-v4.1-flash-fast@openai-completions#snap-v1";
const PROFILE_PRO = "opencode-go/deepseek-v4-pro@openai-completions#snap-v1";
const PROFILE_NEON = "dori-google/gemini-4-neon@dori-acp#snap-v1";
const PROFILE_CODEX = "dori-codex/gpt-6.3-astra@dori-codex-rpc#snap-v1";

const LITERAL_WIN_PATH = String.raw`C:\work\piomo\snapcompact\guard_01.ts`;
const LITERAL_UNC_PATH = String.raw`\\fileserver\shared\audit\ledger_01.json`;
const LITERAL_SHA256 = "0123456789abcdef".repeat(4);
const LITERAL_KOREAN = "원본 설정과 감사 로그는 절대 삭제하지 마세요.";
const LITERAL_OBS_HANDLE = "obs_0007_abcdef123456";
const ALL_LITERALS = [
  LITERAL_WIN_PATH,
  LITERAL_UNC_PATH,
  LITERAL_SHA256,
  LITERAL_KOREAN,
  LITERAL_OBS_HANDLE,
] as const;

const dirs: string[] = [];
const handles: EarlyCompactionHandle[] = [];
const kits: SessionKit[] = [];

function makeTempDir(prefix = "ec-snap-int-"): string {
  const dir = mkdtempSync(join(tmpdir(), prefix));
  dirs.push(dir);
  return dir;
}

afterEach(async () => {
  delete (globalThis as Record<symbol, unknown>)[HOOK_SYMBOL];
  while (kits.length) {
    const kit = kits.pop();
    if (kit) await kit.dispose();
  }
  while (handles.length) {
    handles.pop()?.dispose();
  }
  while (dirs.length) {
    const dir = dirs.pop();
    if (dir) rmSync(dir, { recursive: true, force: true });
  }
});

function requireProfile(key: string): VisionProfile {
  const profile = VISION_PROFILES[key];
  if (!profile) throw new Error(`missing profile ${key}`);
  return profile;
}

function makeGrayscalePng(seed: number): Buffer {
  const chunk = (type: string, data: Buffer) => {
    const out = Buffer.alloc(data.length + 12);
    out.writeUInt32BE(data.length, 0);
    out.write(type, 4, "ascii");
    data.copy(out, 8);
    out.writeUInt32BE(crc32(out.subarray(4, -4)), out.length - 4);
    return out;
  };
  const raw = Buffer.alloc(1536 * 1537);
  raw[1] = seed & 0xff;
  raw[1538] = (seed * 17) & 0xff;
  return Buffer.concat([
    Buffer.from("89504e470d0a1a0a", "hex"),
    chunk("IHDR", Buffer.from("00000600000006000800000000", "hex")),
    chunk("IDAT", deflateSync(raw)),
    chunk("IEND", Buffer.alloc(0)),
  ]);
}

function sha256Bytes(bytes: Uint8Array): string {
  return createHash("sha256").update(bytes).digest("hex");
}

const PNG_PAGE_1 = makeGrayscalePng(11);
const PNG_PAGE_2 = makeGrayscalePng(29);
const PNG_PAGE_1_SHA = sha256Bytes(PNG_PAGE_1);
const PNG_PAGE_1_B64 = PNG_PAGE_1.toString("base64");
const PNG_PAGE_2_SHA = sha256Bytes(PNG_PAGE_2);
const PNG_PAGE_2_B64 = PNG_PAGE_2.toString("base64");

function makeRenderStub(options: { readonly onCall?: () => void; readonly pages?: readonly Buffer[] } = {}) {
  const pagePool = options.pages ?? [PNG_PAGE_1, PNG_PAGE_2];
  return async (req: { readonly text: string; readonly layout: "snap-v1" | "snap-v1-compact"; readonly maxPages: number }) => {
    options.onCall?.();
    // Estimate pages matching plan.ts so rendered.pages.length equals plan.estimatedPages.
    const cols = req.layout === "snap-v1" ? 120 : 144;
    const rowsPerPage = req.layout === "snap-v1" ? 48 : 60;
    const lines = req.text.replace(/\r\n?/g, "\n").split("\n");
    let rows = 0;
    for (const line of lines) {
      let width = 0;
      for (const ch of line) {
        const cp = ch.codePointAt(0) ?? 0;
        width += cp >= 0x1100 ? 2 : 1;
      }
      rows += Math.max(1, Math.ceil(width / cols));
    }
    const pageCount = Math.min(req.maxPages, Math.max(1, Math.ceil(rows / rowsPerPage)));
    const pages = Array.from({ length: pageCount }, (_, idx) => pagePool[idx % pagePool.length]!);
    return {
      ok: true as const,
      pythonExe: "C:\\Python312\\python.exe",
      pythonVersion: "3.12.0",
      pillowVersion: "11.0.0",
      layoutEngine: "BASIC" as const,
      fonts: {
        mono: { name: "consola.ttf", sha256: "a".repeat(64) },
        wide: { name: "malgun.ttf", sha256: "b".repeat(64) },
      },
      rendererFingerprint: "c".repeat(64),
      pages,
      rowCount: rows,
    };
  };
}

const QUALIFIED_FLASH: VisionProfile = { ...requireProfile(PROFILE_FLASH), status: "qualified", tokensPerPage: 120 };
const QUALIFIED_NEON: VisionProfile = { ...requireProfile(PROFILE_NEON), status: "qualified", tokensPerPage: 120 };
const QUALIFIED_CODEX: VisionProfile = { ...requireProfile(PROFILE_CODEX), status: "qualified", tokensPerPage: 120 };

const LONG_PROSE = Array.from(
  { length: 28 },
  (_, idx) =>
    `Audit paragraph ${idx}: examined pipeline stage_${idx}.ts, verified deterministic buffer sizing, confirmed boundary alignment across archived turns without mutating prior inputs.`,
).join("\n");

const RICH_PROMPT_1 = [
  "## Constraints",
  `- Must preserve ${LITERAL_WIN_PATH}`,
  `- Must preserve ${LITERAL_UNC_PATH}`,
  `- Digest ${LITERAL_SHA256}`,
  `- ${LITERAL_KOREAN}`,
  `- Offload handle ${LITERAL_OBS_HANDLE}`,
  "",
  "## Detailed Audit Notes",
  LONG_PROSE,
].join("\n");

const RICH_ASSISTANT_1 = [
  `Recorded ${LITERAL_WIN_PATH}, ${LITERAL_UNC_PATH}, ${LITERAL_SHA256}, and ${LITERAL_OBS_HANDLE}.`,
  LITERAL_KOREAN,
  LONG_PROSE,
].join("\n");

const HYBRID_NOTES_RESPONSE = [
  "<summary>",
  "## New user requests",
  `- Verify SnapCompact round-trip with ${LITERAL_WIN_PATH}`,
  "## New constraints",
  `- ${LITERAL_KOREAN}`,
  `- Never drop ${LITERAL_UNC_PATH}`,
  `- Digest ${LITERAL_SHA256}`,
  `- Handle ${LITERAL_OBS_HANDLE}`,
  "## Work done",
  LONG_PROSE,
  "## Current next steps",
  "- Run verification turn.",
  "</summary>",
].join("\n");

const EXTRA_MODELS: readonly SessionKitModelSpec[] = [
  {
    provider: "opencode-go",
    id: "deepseek-v4.1-flash",
    api: "openai-completions",
    input: ["text", "image"],
    contextWindow: 100_000,
    maxTokens: 8_192,
  },
  {
    provider: "opencode-go",
    id: "deepseek-v4-pro",
    api: "openai-completions",
    input: ["text"],
    contextWindow: 100_000,
    maxTokens: 8_192,
  },
  {
    provider: "dori-google",
    id: "gemini-4-neon",
    api: "dori-agy",
    input: ["text", "image"],
    contextWindow: 100_000,
    maxTokens: 8_192,
  },
  {
    provider: "dori-codex",
    id: "gpt-6.3-astra",
    api: "dori-codex-app-server",
    input: ["text", "image"],
    contextWindow: 100_000,
    maxTokens: 8_192,
  },
];

function writeQualifiedJson(agentDir: string): void {
  const ecDir = join(agentDir, "early-compaction");
  mkdirSync(ecDir, { recursive: true });
  writeFileSync(
    join(ecDir, "qualified.json"),
    JSON.stringify({
      schema: 1,
      versions: {
        [VERSION]: {
          identity: engineBuildIdentity().text,
          fingerprints: readInstalledFingerprints(),
        },
      },
    }),
    "utf8",
  );
}

function makeExtensionConfig(v2?: V2FeatureConfig): ExtensionConfig {
  return {
    mode: "notes+manifest",
    manifest: true,
    policy: resolvePolicyConfig({
      startRatio: 0.4,
      growthMinTokens: 0,
      growthWindowRatio: 0,
      startJitterMaxMs: 0,
      benefitMinTokens: 1,
      benefitRatio: 0,
      boundaryGrowthMinTokens: 1,
      boundaryGrowthRatio: 0,
    }),
    allowRpcInteractive: false,
    ...(v2 ? { v2 } : {}),
  };
}

function writeWrapperExtension(agentDir: string): string {
  const extFile = join(agentDir, "snapcompact-integration-ext.mjs");
  writeFileSync(
    extFile,
    [
      `import { createEarlyCompactionExtension } from ${JSON.stringify(EXT_MODULE_URL)};`,
      `const HOOK = Symbol.for("piomo.snapcompact.integration.hook.v1");`,
      `export default function snapcompactIntegrationExt(pi) {`,
      `  const state = globalThis[HOOK];`,
      `  const handle = createEarlyCompactionExtension(pi, state?.options ?? {});`,
      `  if (state) state.handles.push(handle);`,
      `}`,
      "",
    ].join("\n"),
    "utf8",
  );
  return extFile;
}

interface LiveSessionSetup {
  readonly initialModel: { readonly provider: string; readonly id: string };
  readonly config: ExtensionConfig;
  readonly registryOverride?: Readonly<Record<string, VisionProfile>>;
  readonly render?: NonNullable<NonNullable<EarlyCompactionOptions["snapcompact"]>["render"]>;
  readonly sessionDir?: string;
  readonly now?: () => number;
  readonly extraChats?: number;
}

async function openLiveSession(setup: LiveSessionSetup) {
  let clockMs = 1_767_100_000_000;
  const now = setup.now ?? (() => clockMs);
  let renderCalls = 0;
  let renderResolved = Promise.withResolvers<void>();
  const baseRender = setup.render ?? makeRenderStub();
  const wrappedRender: NonNullable<NonNullable<EarlyCompactionOptions["snapcompact"]>["render"]> = async (req, opts) => {
    renderCalls += 1;
    const out = await baseRender(req, opts);
    renderResolved.resolve();
    return out;
  };

  const hookState: { options: EarlyCompactionOptions; handles: EarlyCompactionHandle[] } = {
    handles: [],
    options: {
      config: setup.config,
      now,
      random: () => 0,
      snapcompact: {
        registryOverride: setup.registryOverride,
        render: wrappedRender,
      },
    },
  };
  (globalThis as Record<symbol, unknown>)[HOOK_SYMBOL] = hookState;

  const extraChatCount = setup.extraChats ?? 6;
  const kit = await startSession({
    cwd: REPO,
    mode: "tui",
    sessionKind: "interactive",
    extraModels: EXTRA_MODELS,
    initialModel: setup.initialModel,
    compaction: {
      enabled: true,
      keepRecentTokens: 1_024,
      reserveTokens: 8_192,
      speculativeEnabled: false,
      idleCompactionEnabled: false,
    },
    ...(setup.sessionDir ? { sessionDir: setup.sessionDir } : {}),
    agentDirSetup: (agentDir) => {
      writeQualifiedJson(agentDir);
    },
    extensionsFor: (agentDir) => [writeWrapperExtension(agentDir)],
    chat: [
      {
        text: RICH_ASSISTANT_1,
        usage: { input: 24_000, output: 1_200, cacheRead: 0, cacheWrite: 0, totalTokens: 25_200 },
      },
      {
        text: "Turn 2 kept reply: continuing audit sequence with recent context intact.",
        usage: { input: 72_000, output: 900, cacheRead: 0, cacheWrite: 0, totalTokens: 72_900 },
      },
      ...Array.from({ length: extraChatCount }, (_, i) => ({
        text: `Follow-up response ${i + 3}.`,
        usage: { input: 18_000, output: 120, cacheRead: 0, cacheWrite: 0, totalTokens: 18_120 },
      })),
    ],
    summaryResponse: HYBRID_NOTES_RESPONSE,
    notesResponse: HYBRID_NOTES_RESPONSE,
  });
  kits.push(kit);

  const driveCompaction = async () => {
    await kit.prompt(RICH_PROMPT_1);
    await kit.prompt("Proceed to turn 2 and record recent context.");
    const latestHandle = () => hookState.handles.at(-1);
    const settled = await kit.waitFor(
      () => kit.compactionEvents.length > 0 || latestHandle()?.getSession()?.phase === "READY",
      800,
    );
    expect(settled).toBe(true);
    if (kit.compactionEvents.length === 0) {
      await kit.emit("agent_settled");
      const applied = await kit.waitFor(() => kit.compactionEvents.length > 0, 800);
      expect(applied).toBe(true);
    }
    expect(kit.compactionEvents[0]?.accepted).toBe(true);
    expect(kit.compactionEvents[0]?.fromExtension).toBe(true);
  };

  return {
    kit,
    hookState,
    driveCompaction,
    getRenderCalls: () => renderCalls,
    waitRender: () => renderResolved.promise,
    advanceClock: (deltaMs: number) => {
      clockMs += deltaMs;
    },
  };
}

function assertAllLiteralsPresent(text: string): void {
  for (const literal of ALL_LITERALS) {
    expect(text).toContain(literal);
  }
}

function readMetricsEvents(kit: SessionKit): Array<Record<string, unknown>> {
  return kit.readMetrics() as Array<Record<string, unknown>>;
}

function makeFakePiHarness(agentDir: string, initialModel: Record<string, unknown>) {
  const handlers = new Map<string, Array<(...args: unknown[]) => unknown>>();
  const commands = new Map<string, (args: string, ctx: unknown) => Promise<void>>();
  const state = {
    nowMs: 1_767_100_000_000,
    model: initialModel,
    blockImages: false,
    usageTokens: 78_000,
    revision: 1,
    idle: true,
  };
  const applyCalls: Array<{ result: Record<string, unknown>; options: Record<string, unknown> }> = [];
  const notices: string[] = [];
  const sessionId = "fake-harness-session-1";
  const branch: Array<Record<string, unknown>> = [
    { type: "message", id: "u1", parentId: null, timestamp: "2026-12-30T10:00:00.000Z", message: { role: "user", content: [{ type: "text", text: RICH_PROMPT_1 }], timestamp: 1 } },
    { type: "message", id: "a1", parentId: "u1", timestamp: "2026-12-30T10:00:01.000Z", message: { role: "assistant", content: [{ type: "text", text: RICH_ASSISTANT_1 }], stopReason: "stop", timestamp: 2 } },
    { type: "message", id: "u2", parentId: "a1", timestamp: "2026-12-30T10:00:02.000Z", message: { role: "user", content: [{ type: "text", text: "Keep this recent turn." }], timestamp: 3 } },
  ];
  const sessionManager = {
    getSessionId: () => sessionId,
    getBranch: () => branch,
    getEntries: () => branch,
    getLeafId: () => String(branch.at(-1)?.id ?? "u2"),
    getHeader: () => ({ id: sessionId }),
  };
  const ctx = {
    agentDir,
    mode: "tui",
    hasUI: true,
    ui: {
      notify(msg: string) { notices.push(msg); },
      setStatus() {},
    },
    get model() { return state.model; },
    sessionManager,
    getCompactionSettings: () => ({ enabled: true, keepRecentTokens: 1_024, reserveTokens: 8_192 }),
    getImageSettings: () => ({ blockImages: state.blockImages }),
    getPromptCacheKeepAliveSettings: () => ({ enabled: false }),
    getContextUsage: () => ({ tokens: state.usageTokens, contextWindow: 100_000 }),
    getMessageRevision: () => state.revision,
    isIdle: () => state.idle,
    isCompacting: () => false,
    hasPendingMessages: () => false,
    onUserActivity: () => () => {},
    applyCompaction: async (result: Record<string, unknown>, options: Record<string, unknown>) => {
      applyCalls.push({ result, options });
      state.revision += 1;
      branch.push({
        type: "compaction",
        id: `c-${applyCalls.length}`,
        parentId: String(branch.at(-1)?.id ?? "u2"),
        timestamp: "2026-12-30T10:00:05.000Z",
        summary: result.summary,
        firstKeptEntryId: result.firstKeptEntryId,
        tokensBefore: result.tokensBefore,
        details: result.details,
      });
      return { applied: true, reason: "ok" };
    },
  };
  const pi = {
    sessionKind: "interactive",
    events: { on: () => () => {}, emit: () => {} },
    registerTool: () => {},
    registerCommand(name: string, def: { handler: (args: string, c: unknown) => Promise<void> }) {
      commands.set(name, def.handler);
    },
    on(event: string, fn: (...args: unknown[]) => unknown) {
      const list = handlers.get(event) ?? [];
      list.push(fn);
      handlers.set(event, list);
    },
  } as unknown as ExtensionAPI;

  const emit = async (event: string, payload: Record<string, unknown> = {}) => {
    let last: unknown;
    for (const fn of handlers.get(event) ?? []) {
      const res = await fn(payload, ctx);
      if (res !== undefined) last = res;
    }
    return last;
  };
  const runStatus = async () => {
    notices.length = 0;
    const cmd = commands.get("early-compaction");
    if (!cmd) throw new Error("missing /early-compaction command");
    await cmd("", ctx);
    return notices.at(-1) ?? "";
  };
  return { pi, ctx, state, branch, sessionId, applyCalls, emit, runStatus };
}

// ---------------------------------------------------------------------------
// 0. qa/session-kit.ts outbound block capture & backward compatibility
// ---------------------------------------------------------------------------
describe("qa/session-kit outbound block capture", () => {
  test("captures text, raw base64 image, data-URI image_url, and inlineData with exact SHA-256 while preserving role/text", () => {
    const dataUri = `data:image/webp;base64,${PNG_PAGE_2_B64}`;
    const captured = captureProviderRequestMessages([
      { role: "system", content: "System instructions." },
      {
        role: "user",
        content: [
          { type: "text", text: "Inspect attached pages." },
          { type: "image", data: PNG_PAGE_1_B64, mimeType: "image/png" },
          { type: "image_url", image_url: { url: dataUri } },
          { type: "image", inlineData: { data: PNG_PAGE_1_B64, mimeType: "image/jpeg" } },
          { type: "toolCall", id: "tc1" },
        ],
      },
    ]);

    expect(captured.messages[0]).toEqual({
      role: "system",
      text: "System instructions.",
      blocks: [{ type: "text", byteLength: Buffer.byteLength("System instructions.", "utf8") }],
    });
    expect(captured.messages[1]?.role).toBe("user");
    expect(captured.messages[1]?.text).toBe("Inspect attached pages.");
    expect(captured.messages[1]?.blocks).toEqual([
      { type: "text", byteLength: Buffer.byteLength("Inspect attached pages.", "utf8") },
      { type: "image", mimeType: "image/png", byteLength: PNG_PAGE_1.byteLength, sha256: PNG_PAGE_1_SHA },
      { type: "image_url", mimeType: "image/webp", byteLength: PNG_PAGE_2.byteLength, sha256: PNG_PAGE_2_SHA },
      { type: "image", mimeType: "image/jpeg", byteLength: PNG_PAGE_1.byteLength, sha256: PNG_PAGE_1_SHA },
      { type: "toolCall" },
    ]);
    expect(captured.blockSummary).toEqual({
      total: 6,
      byType: { image: 2, image_url: 1, text: 2, toolCall: 1 },
      mimeTypes: ["image/jpeg", "image/png", "image/webp"],
      binarySha256s: [PNG_PAGE_1_SHA, PNG_PAGE_2_SHA, PNG_PAGE_1_SHA],
    });
    expect(summarizeOutboundBlocks(captured.messages)).toEqual(captured.blockSummary);
    expect(captureContentBlocks(null)).toEqual([]);
  });

  test("live startSession captures outbound image attachment blocks and SHA-256 through real Senpi provider pipeline", async () => {
    const kit = await startSession({
      cwd: REPO,
      mode: "tui",
      extraModels: EXTRA_MODELS,
      initialModel: { provider: "opencode-go", id: "deepseek-v4.1-flash" },
      chat: [
        {
          text: "Observed image attachment.",
          usage: { input: 2_000, output: 20, cacheRead: 0, cacheWrite: 0, totalTokens: 2_020 },
        },
      ],
      summaryResponse: "<summary>ok</summary>",
    });
    kits.push(kit);

    await kit.prompt("Describe this PNG.", {
      images: [{ type: "image", data: PNG_PAGE_1_B64, mimeType: "image/png" }],
    });

    const req = kit.lastChatRequest();
    expect(req).toBeDefined();
    expect(req?.blockSummary.byType.image).toBe(1);
    expect(req?.blockSummary.mimeTypes).toContain("image/png");
    expect(req?.blockSummary.binarySha256s).toEqual([PNG_PAGE_1_SHA]);
  });
});

// ---------------------------------------------------------------------------
// 1. Requirement (1) & IS-1: text / absent = 0 spawns, 0 dirs, 0 extra copies
// ---------------------------------------------------------------------------
describe("requirement (1): mode text and absent v2.snapcompact zero overhead", () => {
  test.each([
    ["absent v2.snapcompact", undefined],
    ["explicit mode:text", { ...DEFAULT_SNAPCOMPACT_CONFIG, mode: "text" as const }],
  ] as const)("%s performs 0 renderer spawns, creates 0 snapshot dirs, and makes 0 context message copies", async (_label, snapConfig) => {
    const dir = makeTempDir("ec-zero-");
    let renderCalls = 0;
    let createStoreCalls = 0;
    const h = makeFakePiHarness(dir, {
      provider: "opencode-go",
      id: "deepseek-v4.1-flash",
      api: "openai-completions",
      input: ["text", "image"],
      contextWindow: 100_000,
      maxTokens: 8_192,
    });
    const saved = 2_400 - summaryTokens(HYBRID_NOTES_RESPONSE);
    const prepared: PreparedSource = {
      spanMessages: [
        { role: "user", content: [{ type: "text", text: RICH_PROMPT_1 }], timestamp: 1 },
        { role: "assistant", content: [{ type: "text", text: RICH_ASSISTANT_1 }], timestamp: 2 },
      ] as unknown as PreparedSource["spanMessages"],
      firstKeptEntryId: "u2",
      tokensBefore: 78_000,
      spanTokens: 2_400,
      keptTokens: 75_600,
      compactionSpanIndex: 1,
      firstSpanEntryId: "u1",
      lastSpanEntryId: "a1",
      isSplitTurn: false,
      keepRecentEff: 1_024,
    };
    const genDone = Promise.withResolvers<void>();
    const handle = createEarlyCompactionExtension(h.pi, {
      installOverride: () => ({ state: "installed" }),
      gate: () => ({ state: "active" }),
      activateOverride: () => ({ state: "active" }),
      deactivateOverride: () => {},
      now: () => h.state.nowMs,
      random: () => 0,
      config: makeExtensionConfig(snapConfig ? { ...DEFAULT_V2_CONFIG, snapcompact: snapConfig } : undefined),
      prepare: () => prepared,
      generate: async (): Promise<GenerateOutcome> => {
        genDone.resolve();
        return {
          status: "ok",
          result: {
            summary: HYBRID_NOTES_RESPONSE,
            firstKeptEntryId: "u2",
            tokensBefore: 78_000,
            estimatedTokensAfter: 78_000 - saved,
            details: {
              schema: SUMMARY_SCHEMA,
              origin: DETAILS_ORIGIN,
              structuralYield: { savedTokens: saved, savingsRatio: saved / 78_000 },
              earlyCompaction: { v: 1, jobId: "j-text", kind: "notes", notesBlocks: 1, manifest: true },
            },
          },
        };
      },
      snapcompact: {
        registryOverride: { [PROFILE_FLASH]: QUALIFIED_FLASH },
        createStore: (opts) => {
          createStoreCalls += 1;
          return new SnapshotStore(opts);
        },
        render: async (req, opts) => {
          renderCalls += 1;
          return makeRenderStub()(req);
        },
      },
    });
    handles.push(handle);

    await h.emit("session_start");
    await h.emit("turn_end");
    await genDone.promise;
    for (let i = 0; i < 6; i++) await Promise.resolve();
    await h.emit("agent_end", { messages: [{ role: "assistant", content: [{ type: "text", text: "ok" }], stopReason: "stop" }] });
    await h.emit("agent_settled");
    for (let i = 0; i < 6; i++) await Promise.resolve();

    expect(h.applyCalls).toHaveLength(1);
    const applied = h.applyCalls[0]!.result;
    expect((applied.details as Record<string, unknown>).snapcompact).toBeUndefined();

    const inputMessages = Object.freeze([
      Object.freeze({
        role: "compactionSummary",
        summary: applied.summary,
        details: applied.details,
        tokensBefore: applied.tokensBefore,
        firstKeptEntryId: applied.firstKeptEntryId,
        timestamp: 5,
      }),
    ]);
    const contextResult = await h.emit("context", { type: "context", messages: inputMessages });
    expect(contextResult).toBeUndefined();
    expect(renderCalls).toBe(0);
    expect(createStoreCalls).toBe(0);
    expect(existsSync(join(dir, "early-compaction", "snapshots"))).toBe(false);

    const status = await h.runStatus();
    if (snapConfig === undefined) {
      expect(status).not.toContain("snapcompact:");
    } else {
      expect(status).toContain("snapcompact: mode=text");
    }
  });

  test("real Senpi session with absent v2.snapcompact compacts as pure text with 0 snapshot dirs and 0 outbound images", async () => {
    const live = await openLiveSession({
      initialModel: { provider: "opencode-go", id: "deepseek-v4.1-flash" },
      config: makeExtensionConfig(undefined),
      registryOverride: { [PROFILE_FLASH]: QUALIFIED_FLASH },
    });

    await live.driveCompaction();
    await live.kit.prompt("Verify text-only outbound request after compaction.");

    const req = live.kit.lastChatRequest();
    expect(req).toBeDefined();
    expect(req?.blockSummary.byType.image).toBeUndefined();
    expect(req?.blockSummary.binarySha256s).toEqual([]);
    expect(live.getRenderCalls()).toBe(0);
    expect(existsSync(join(live.kit.tempAgentDir, "early-compaction", "snapshots"))).toBe(false);
    const joined = req!.messages.map((m) => m.text).join("\n");
    assertAllLiteralsPresent(joined);
  });
});

// ---------------------------------------------------------------------------
// 2. Requirement (2) & IS-3: snapcompact & hybrid end-to-end round-trip
// ---------------------------------------------------------------------------
describe("requirement (2): snapcompact and hybrid full Senpi round-trip", () => {
  test.each(["snapcompact", "hybrid"] as const)(
    "%s round-trips applyCompaction -> context -> convertToLlm with identical base64 and intact textAnchor literals",
    async (mode: Exclude<SnapCompactMode, "text">) => {
      const live = await openLiveSession({
        initialModel: { provider: "opencode-go", id: "deepseek-v4.1-flash" },
        config: makeExtensionConfig({
          ...DEFAULT_V2_CONFIG,
          snapcompact: { ...DEFAULT_SNAPCOMPACT_CONFIG, mode },
        }),
        registryOverride: { [PROFILE_FLASH]: QUALIFIED_FLASH },
      });

      await live.driveCompaction();

      const entries = await live.kit.getEntries();
      const compactionEntry = entries.find(
        (e): e is Extract<SessionEntry, { type: "compaction" }> => e.type === "compaction",
      );
      expect(compactionEntry).toBeDefined();
      if (!compactionEntry) return;
      const details = compactionEntry.details as Record<string, unknown>;
      const descriptor = details.snapcompact as {
        schema: string;
        sessionHash: string;
        pages: ReadonlyArray<{ pageId: string; sha256: string; byteLength: number }>;
      };
      expect(descriptor.schema).toBe(SNAPCOMPACT_DESCRIPTOR_SCHEMA);
      expect(descriptor.pages.length).toBeGreaterThanOrEqual(1);

      // Durable session details must never contain raw base64 or filesystem paths.
      const serializedDetails = JSON.stringify(details);
      expect(serializedDetails).not.toContain("iVBOR");
      expect(serializedDetails).not.toContain(live.kit.tempAgentDir);

      // Read exact PNG bytes stored on disk by SnapshotStore.
      const store = new SnapshotStore({
        agentDir: live.kit.tempAgentDir,
        sessionId: live.kit.session.sessionManager.getSessionId(),
      });
      const storedPages = store.readPageSet(descriptor);
      expect(storedPages.ok).toBe(true);
      if (!storedPages.ok) return;
      const expectedShas = storedPages.pages.map((p) => p.sha256);
      const expectedBase64s = storedPages.pages.map((p) => Buffer.from(p.bytes).toString("base64"));

      // Turn 3 sends a real prompt through Senpi buildSessionContext -> context hook -> convertToLlm -> provider.
      await live.kit.prompt("Run verification turn after SnapCompact compaction.");
      const req1 = live.kit.lastChatRequest();
      expect(req1).toBeDefined();
      expect(req1?.blockSummary.byType.image).toBe(storedPages.pages.length);
      expect(req1?.blockSummary.mimeTypes).toContain("image/png");
      expect(req1?.blockSummary.binarySha256s).toEqual(expectedShas);

      const anchorMsg = req1!.messages.find(
        (m) => m.role === "user" && m.text.includes(SNAPCOMPACT_ANCHOR_HEADER),
      );
      expect(anchorMsg).toBeDefined();
      assertAllLiteralsPresent(anchorMsg!.text);

      // Turn 4 verifies identical projection on a second turn (cache hit + on-disk recheck).
      await live.kit.prompt("Run second verification turn to confirm stable base64.");
      const req2 = live.kit.lastChatRequest();
      expect(req2?.blockSummary.byType.image).toBe(storedPages.pages.length);
      expect(req2?.blockSummary.binarySha256s).toEqual(expectedShas);

      // Verify character-for-character identical base64 directly through projector -> vanilla convertToLlm.
      const directProjector = createSnapCompactProjector({
        store,
        config: { ...DEFAULT_SNAPCOMPACT_CONFIG, mode },
        registryOverride: { [PROFILE_FLASH]: QUALIFIED_FLASH },
      });
      const summaryMsg = {
        role: "compactionSummary" as const,
        summary: compactionEntry.summary as string,
        tokensBefore: compactionEntry.tokensBefore as number,
        firstKeptEntryId: compactionEntry.firstKeptEntryId as string,
        details,
        timestamp: 50,
      };
      const inputFrozen = Object.freeze([summaryMsg]);
      const p1 = directProjector.onContext(
        { type: "context", messages: inputFrozen },
        { model: { provider: "opencode-go", id: "deepseek-v4.1-flash", api: "openai-completions", input: ["text", "image"] } },
      );
      const p2 = directProjector.onContext(
        { type: "context", messages: inputFrozen },
        { model: { provider: "opencode-go", id: "deepseek-v4.1-flash", api: "openai-completions", input: ["text", "image"] } },
      );
      expect(p1).toBeDefined();
      expect(p2).toBeDefined();
      expect(p1!.messages).not.toBe(inputFrozen);
      expect(p1!.messages[0]).toMatchObject({ role: "custom", customType: SNAPCOMPACT_CUSTOM_TYPE, display: false });

      const llm1 = convertToLlm(p1!.messages as ContextEvent["messages"]);
      const llm2 = convertToLlm(p2!.messages as ContextEvent["messages"]);
      expect(llm1[0]?.role).toBe("user");
      const imgs1 = Array.isArray(llm1[0]?.content)
        ? llm1[0].content.filter((b): b is { type: "image"; data: string; mimeType: string } => b.type === "image")
        : [];
      const imgs2 = Array.isArray(llm2[0]?.content)
        ? llm2[0].content.filter((b): b is { type: "image"; data: string; mimeType: string } => b.type === "image")
        : [];
      expect(imgs1.map((b) => b.data)).toEqual(expectedBase64s);
      expect(imgs2.map((b) => b.data)).toEqual(expectedBase64s);
      expect(imgs1.every((b) => b.mimeType === "image/png")).toBe(true);

      // Verify bounded metrics emission without leaking paths, base64, or prompt prose.
      const metrics = readMetricsEvents(live.kit);
      expect(metrics.some((e) => e.event === "snapcompact_render" && e.mode === mode && e.profile === PROFILE_FLASH)).toBe(true);
      expect(metrics.some((e) => e.event === "snapcompact_project" && e.mode === mode && e.profile === PROFILE_FLASH)).toBe(true);
      const rawMetrics = live.kit.readAgentFile("early-compaction/metrics.jsonl") ?? "";
      expect(rawMetrics).not.toMatch(/iVBOR|python\.exe|Audit paragraph/);
    },
  );
});

// ---------------------------------------------------------------------------
// 3. Requirement (3) & IS-5: model_select vision -> deepseek-v4-pro -> vision
// ---------------------------------------------------------------------------
describe("requirement (3): model_select vision -> deepseek-v4-pro -> vision", () => {
  test("switches cleanly to deepseek-v4-pro with 0 images and restores PNGs on return to vision model", async () => {
    const live = await openLiveSession({
      initialModel: { provider: "opencode-go", id: "deepseek-v4.1-flash" },
      config: makeExtensionConfig({
        ...DEFAULT_V2_CONFIG,
        snapcompact: { ...DEFAULT_SNAPCOMPACT_CONFIG, mode: "snapcompact" },
      }),
      registryOverride: { [PROFILE_FLASH]: QUALIFIED_FLASH },
    });

    await live.driveCompaction();

    // 1) Vision model receives projected PNG(s).
    await live.kit.prompt("Turn on vision model before switch.");
    const visionReq1 = live.kit.lastChatRequest();
    expect(visionReq1?.blockSummary.byType.image).toBeGreaterThanOrEqual(1);
    const projectedShas = visionReq1!.blockSummary.binarySha256s;
    expect(projectedShas.length).toBeGreaterThanOrEqual(1);

    // 2) Switch to deepseek-v4-pro (text-only, permanently disabled): 0 images, 100% literals intact, 0 crashes.
    await live.kit.setModel("opencode-go", "deepseek-v4-pro");
    await live.kit.prompt("Turn on deepseek-v4-pro text-only model.");
    const proReq = live.kit.lastChatRequest();
    expect(proReq?.blockSummary.byType.image).toBeUndefined();
    expect(proReq?.blockSummary.binarySha256s).toEqual([]);
    const proText = proReq!.messages.map((m) => m.text).join("\n");
    assertAllLiteralsPresent(proText);

    // 3) Switch back to vision model: real model_select invalidates text pin and restores identical PNG(s).
    await live.kit.setModel("opencode-go", "deepseek-v4.1-flash");
    await live.kit.prompt("Turn after returning to vision model.");
    const visionReq2 = live.kit.lastChatRequest();
    expect(visionReq2?.blockSummary.byType.image).toBe(projectedShas.length);
    expect(visionReq2?.blockSummary.binarySha256s).toEqual(projectedShas);
    const restoredAnchor = visionReq2!.messages.find(
      (m) => m.role === "user" && m.text.includes(SNAPCOMPACT_ANCHOR_HEADER),
    );
    expect(restoredAnchor).toBeDefined();
    assertAllLiteralsPresent(restoredAnchor!.text);

    // 4) Non-propagation and permanent disable invariant for deepseek-v4-pro and siblings.
    const maliciousOverride: Record<string, VisionProfile> = {
      [PROFILE_FLASH]: QUALIFIED_FLASH,
      [PROFILE_PRO]: { ...requireProfile(PROFILE_PRO), status: "qualified", visionSupported: true },
    };
    expect(
      resolveVisionProfile({
        provider: "opencode-go",
        modelId: "deepseek-v4-pro",
        transport: "openai-completions",
        layout: "snap-v1",
        modelInput: ["text", "image"],
        allowStatefulDirectProviders: true,
        registryOverride: maliciousOverride,
      }),
    ).toEqual({ eligible: false, reason: "profile-disabled" });

    expect(
      resolveVisionProfile({
        provider: "opencode-go",
        modelId: "deepseek-v4.1-flash-fast",
        transport: "openai-completions",
        layout: "snap-v1",
        modelInput: ["text", "image"],
        allowStatefulDirectProviders: true,
        registryOverride: { [PROFILE_FLASH]: QUALIFIED_FLASH },
      }),
    ).toEqual({ eligible: false, reason: "profile-uncalibrated" });
    expect(VISION_PROFILES[PROFILE_FLASH_FAST]?.status).toBe("uncalibrated");
  });
});

// ---------------------------------------------------------------------------
// 4. Requirement (4) & IS-6: /reload, session_tree, warm-miss text pin,
//    deleted PNG post-reload, 26 MiB existing user image, tamper, 14-day GC
// ---------------------------------------------------------------------------
describe("requirement (4): /reload, session_tree, warm-miss pin, and media/store faults", () => {
  test("/reload restores PNG projection; deleted PNG post-reload fails closed and pins text until explicit invalidation", async () => {
    const sessionDir = makeTempDir("ec-reload-sess-");
    const live = await openLiveSession({
      initialModel: { provider: "opencode-go", id: "deepseek-v4.1-flash" },
      config: makeExtensionConfig({
        ...DEFAULT_V2_CONFIG,
        snapcompact: { ...DEFAULT_SNAPCOMPACT_CONFIG, mode: "snapcompact" },
      }),
      registryOverride: { [PROFILE_FLASH]: QUALIFIED_FLASH },
      sessionDir,
      extraChats: 10,
    });

    await live.driveCompaction();

    // Baseline before reload: PNG projected.
    await live.kit.prompt("Prompt before /reload.");
    const beforeReload = live.kit.lastChatRequest();
    expect(beforeReload?.blockSummary.byType.image).toBeGreaterThanOrEqual(1);
    const expectedShas = beforeReload!.blockSummary.binarySha256s;

    // Real /reload reloads the extension fresh and restores PNG pages from disk.
    await live.kit.reload();
    await live.kit.prompt("Prompt after /reload with intact store.");
    const afterReload = live.kit.lastChatRequest();
    expect(afterReload?.blockSummary.byType.image).toBe(expectedShas.length);
    expect(afterReload?.blockSummary.binarySha256s).toEqual(expectedShas);

    // Delete on-disk PNG file (save bytes first so we can restore it to test warm-miss pin).
    const store = new SnapshotStore({
      agentDir: live.kit.tempAgentDir,
      sessionId: live.kit.session.sessionManager.getSessionId(),
    });
    const firstSha = expectedShas[0]!;
    const pngPath = join(store.pagesDir, `${firstSha}.png`);
    const savedBytes = readFileSync(pngPath);
    unlinkSync(pngPath);

    // Reload after deletion: fails closed with 0 crashes, 0 images, 100% literals, store fallback metric.
    await live.kit.reload();
    await live.kit.prompt("Prompt after /reload with deleted PNG.");
    const deletedReq = live.kit.lastChatRequest();
    expect(deletedReq?.blockSummary.byType.image).toBeUndefined();
    expect(deletedReq?.blockSummary.binarySha256s).toEqual([]);
    assertAllLiteralsPresent(deletedReq!.messages.map((m) => m.text).join("\n"));
    expect(
      readMetricsEvents(live.kit).some((e) => e.event === "snapcompact_fallback" && e.reason === "store"),
    ).toBe(true);

    // Restore the PNG bytes back to disk WITHOUT invalidation: warm-miss text pin must hold!
    writeFileSync(pngPath, savedBytes);
    await live.kit.prompt("Prompt with PNG restored on disk but warm-miss text pin still active.");
    const pinnedReq = live.kit.lastChatRequest();
    expect(pinnedReq?.blockSummary.byType.image).toBeUndefined();
    expect(pinnedReq?.blockSummary.binarySha256s).toEqual([]);

    // Explicit invalidation via session_tree clears the warm-miss text pin and restores PNG projection.
    await live.kit.emit("session_tree");
    await live.kit.prompt("Prompt after session_tree invalidation restores PNG.");
    const unpinnedReq = live.kit.lastChatRequest();
    expect(unpinnedReq?.blockSummary.byType.image).toBe(expectedShas.length);
    expect(unpinnedReq?.blockSummary.binarySha256s).toEqual(expectedShas);
  });

  test("real session_tree navigation clears stale state on earlier branch and restores PNG when returning to compacted leaf", async () => {
    const sessionDir = makeTempDir("ec-tree-sess-");
    const live = await openLiveSession({
      initialModel: { provider: "opencode-go", id: "deepseek-v4.1-flash" },
      config: makeExtensionConfig({
        ...DEFAULT_V2_CONFIG,
        snapcompact: { ...DEFAULT_SNAPCOMPACT_CONFIG, mode: "snapcompact" },
      }),
      registryOverride: { [PROFILE_FLASH]: QUALIFIED_FLASH },
      sessionDir,
      extraChats: 8,
    });

    await live.driveCompaction();
    await live.kit.prompt("Confirm projection on compacted leaf.");
    const onCompactedLeaf = live.kit.lastChatRequest();
    expect(onCompactedLeaf?.blockSummary.byType.image).toBeGreaterThanOrEqual(1);
    const expectedShas = onCompactedLeaf!.blockSummary.binarySha256s;

    const entries = (await live.kit.getEntries()) as Array<{ id: string; type: string; message?: { role?: string } }>;
    const firstAssistant = entries.find((e) => e.type === "message" && e.message?.role === "assistant");
    const compactedLeafId = live.kit.session.sessionManager.getLeafId() as string;
    expect(firstAssistant?.id).toBeTruthy();

    // Navigate back before compaction: triggers real session_tree, 0 snapshot images on pre-compaction branch.
    await live.kit.session.navigateTree(firstAssistant!.id, { summarize: false });
    await live.kit.prompt("Branch before compaction has no snapshot images.");
    const preCompactReq = live.kit.lastChatRequest();
    expect(preCompactReq?.blockSummary.byType.image).toBeUndefined();

    // Navigate back to the compacted branch leaf: triggers real session_tree and restores PNG projection from disk.
    await live.kit.session.navigateTree(compactedLeafId, { summarize: false });
    await live.kit.prompt("Back on compacted branch leaf after session_tree.");
    const restoredReq = live.kit.lastChatRequest();
    expect(restoredReq?.blockSummary.byType.image).toBe(expectedShas.length);
    expect(restoredReq?.blockSummary.binarySha256s).toEqual(expectedShas);
    assertAllLiteralsPresent(restoredReq!.messages.map((m) => m.text).join("\n"));
  });

  test("26 MiB existing user image and tampered PNG fail closed with 0 crashes and 100% literal retention; 14-day GC removes stale siblings only", () => {
    const dir = makeTempDir("ec-faults-");
    let nowMs = 1_767_100_000_000;
    const store = new SnapshotStore({ agentDir: dir, sessionId: "active-session", now: () => nowMs });
    const part = partitionForSnapCompact({
      mode: "snapcompact",
      layout: "snap-v1",
      spanMessages: [
        { role: "user", content: RICH_PROMPT_1 },
        { role: "assistant", content: RICH_ASSISTANT_1 },
      ],
    });
    expect(part.ok).toBe(true);
    if (!part.ok) return;

    const written = store.writePage(PNG_PAGE_1);
    expect(written.ok).toBe(true);
    if (!written.ok) return;

    const sealed = sealSnapCompactDescriptor({
      sessionHash: store.sessionHash,
      spanIndex: 1,
      firstKeptEntryId: "u2",
      summarySha256: part.summarySha256,
      bodySha256: part.bodySha256,
      layout: part.layout,
      rendererFingerprint: "c".repeat(64),
      pages: [written.page],
    });
    expect(sealed.ok).toBe(true);
    if (!sealed.ok) return;

    const fallbacks: Array<{ readonly reason: string }> = [];
    const projector = createSnapCompactProjector({
      store,
      config: { ...DEFAULT_SNAPCOMPACT_CONFIG, mode: "snapcompact" },
      registryOverride: { [PROFILE_FLASH]: QUALIFIED_FLASH },
      metrics: { onFallback: (ev) => fallbacks.push(ev) },
    });

    const summaryMsg = {
      role: "compactionSummary" as const,
      summary: part.canonicalSummary,
      tokensBefore: 12_000,
      firstKeptEntryId: "u2",
      timestamp: 10,
      details: {
        snapcompact: sealed.descriptor,
        structuralYield: { savedTokens: 4_000, savingsRatio: 0.33 },
      },
    };
    const modelCtx = {
      model: { provider: "opencode-go", id: "deepseek-v4.1-flash", api: "openai-completions", input: ["text", "image"] },
    };

    // 1) 26 MiB existing user image (27,262,976 canonical base64 bytes > 24 MiB transport cap): fail closed.
    const hugeUserBase64 = "A".repeat(26 * 1024 * 1024);
    const hugeUserMsg = {
      role: "user" as const,
      timestamp: 20,
      content: [
        { type: "text" as const, text: "Inspect this 26 MiB screenshot." },
        { type: "image" as const, data: hugeUserBase64, mimeType: "image/png" },
      ],
    };
    const mediaBlocked = projector.onContext({ type: "context", messages: [summaryMsg, hugeUserMsg] }, modelCtx);
    expect(mediaBlocked).toBeUndefined();
    expect(fallbacks.at(-1)?.reason).toBe("media");
    // Canonical text fallback converted by Senpi keeps 100% literals intact.
    const canonicalLlm = convertToLlm([summaryMsg, hugeUserMsg] as ContextEvent["messages"]);
    const canonicalText = canonicalLlm
      .flatMap((m): readonly unknown[] => (Array.isArray(m.content) ? m.content : []))
      .filter((b): b is { type: "text"; text: string } => typeof b === "object" && b !== null && (b as { type?: unknown }).type === "text" && typeof (b as { text?: unknown }).text === "string")
      .map((b) => b.text)
      .join("\n");
    assertAllLiteralsPresent(canonicalText);

    // 2) Tampered PNG on disk (1-byte flip): fail closed after invalidation, 0 crashes, 100% literals intact.
    projector.invalidate();
    const pngFile = join(store.pagesDir, `${written.page.sha256}.png`);
    const tampered = Buffer.from(readFileSync(pngFile));
    tampered[tampered.length - 5] = (tampered[tampered.length - 5]! ^ 0xff) & 0xff;
    writeFileSync(pngFile, tampered);

    const tamperBlocked = projector.onContext({ type: "context", messages: [summaryMsg] }, modelCtx);
    expect(tamperBlocked).toBeUndefined();
    expect(fallbacks.at(-1)?.reason).toBe("store");

    // 3) 14-day GC with fake clock: deletes stale unlocked sibling only; keeps active, fresh, and locked siblings.
    const DAY_MS = 86_400_000;
    const staleSibling = new SnapshotStore({ agentDir: dir, sessionId: "stale-sibling", now: () => nowMs });
    const freshSibling = new SnapshotStore({ agentDir: dir, sessionId: "fresh-sibling", now: () => nowMs });
    const lockedSibling = new SnapshotStore({ agentDir: dir, sessionId: "locked-sibling", now: () => nowMs });
    expect(staleSibling.writePage(PNG_PAGE_1).ok).toBe(true);
    expect(freshSibling.writePage(PNG_PAGE_1).ok).toBe(true);
    expect(lockedSibling.writePage(PNG_PAGE_1).ok).toBe(true);

    const staleMtime = new Date(nowMs - 15 * DAY_MS);
    const freshMtime = new Date(nowMs - 5 * DAY_MS);
    utimesSync(staleSibling.sessionDir, staleMtime, staleMtime);
    utimesSync(freshSibling.sessionDir, freshMtime, freshMtime);
    utimesSync(lockedSibling.sessionDir, staleMtime, staleMtime);
    writeFileSync(lockedSibling.lockPath, `${process.pid}:${nowMs}`, "utf8");

    const removed = store.gcSiblingSessions({ nowMs, force: true });
    expect(removed).toEqual([staleSibling.sessionHash]);
    expect(existsSync(staleSibling.sessionDir)).toBe(false);
    expect(existsSync(store.sessionDir)).toBe(true);
    expect(existsSync(freshSibling.sessionDir)).toBe(true);
    expect(existsSync(lockedSibling.sessionDir)).toBe(true);
  });
});

// ---------------------------------------------------------------------------
// 5. Requirement (5) & IS-5: dori-google & dori-codex stateful-direct gate,
//    last-assistant slicing, fresh session, and real recovery.mjs stripping
// ---------------------------------------------------------------------------
describe("requirement (5): stateful-direct gate, slicing, fresh session, and recovery.mjs stripping", () => {
  test.each([
    ["dori-google", "gemini-4-neon", PROFILE_NEON, QUALIFIED_NEON],
    ["dori-codex", "gpt-6.3-astra", PROFILE_CODEX, QUALIFIED_CODEX],
  ] as const)(
    "%s/%s is blocked when allowStatefulDirectProviders=false even when qualified, and projects when opted in",
    async (provider, modelId, profileKey, qualifiedProfile) => {
      // Blocked when allowStatefulDirectProviders: false (default).
      const blockedLive = await openLiveSession({
        initialModel: { provider, id: modelId },
        config: makeExtensionConfig({
          ...DEFAULT_V2_CONFIG,
          snapcompact: {
            ...DEFAULT_SNAPCOMPACT_CONFIG,
            mode: "snapcompact",
            allowStatefulDirectProviders: false,
          },
        }),
        registryOverride: { [profileKey]: qualifiedProfile },
      });

      await blockedLive.driveCompaction();
      await blockedLive.kit.prompt("Verify stateful-direct blocked by default.");
      const blockedReq = blockedLive.kit.lastChatRequest();
      expect(blockedReq?.blockSummary.byType.image).toBeUndefined();
      expect(blockedReq?.blockSummary.binarySha256s).toEqual([]);
      expect(blockedLive.getRenderCalls()).toBe(0);
      assertAllLiteralsPresent(blockedReq!.messages.map((m) => m.text).join("\n"));
      expect(
        readMetricsEvents(blockedLive.kit).some(
          (e) => e.event === "snapcompact_fallback" && e.reason === "stateful-direct-disallowed",
        ),
      ).toBe(true);

      // Allowed when allowStatefulDirectProviders: true AND explicitly qualified.
      const allowedLive = await openLiveSession({
        initialModel: { provider, id: modelId },
        config: makeExtensionConfig({
          ...DEFAULT_V2_CONFIG,
          snapcompact: {
            ...DEFAULT_SNAPCOMPACT_CONFIG,
            mode: "snapcompact",
            allowStatefulDirectProviders: true,
          },
        }),
        registryOverride: { [profileKey]: qualifiedProfile },
      });

      await allowedLive.driveCompaction();
      await allowedLive.kit.prompt("Verify stateful-direct projects PNGs when explicitly enabled.");
      const allowedReq = allowedLive.kit.lastChatRequest();
      expect(allowedReq?.blockSummary.byType.image).toBeGreaterThanOrEqual(1);
      expect(allowedReq?.blockSummary.mimeTypes).toContain("image/png");
      const anchor = allowedReq!.messages.find(
        (m) => m.role === "user" && m.text.includes(SNAPCOMPACT_ANCHOR_HEADER),
      );
      expect(anchor).toBeDefined();
      assertAllLiteralsPresent(anchor!.text);
    },
  );

  test("last-assistant slicing, fresh session, and real dori-google/dori-codex recovery.mjs image stripping retain 100% literals", async () => {
    const dir = makeTempDir("ec-stateful-replay-");
    const store = new SnapshotStore({ agentDir: dir, sessionId: "stateful-replay" });
    const part = partitionForSnapCompact({
      mode: "snapcompact",
      layout: "snap-v1",
      spanMessages: [
        { role: "user", content: RICH_PROMPT_1 },
        { role: "assistant", content: RICH_ASSISTANT_1 },
      ],
    });
    expect(part.ok).toBe(true);
    if (!part.ok) return;

    const written = store.writePage(PNG_PAGE_1);
    expect(written.ok).toBe(true);
    if (!written.ok) return;

    const sealed = sealSnapCompactDescriptor({
      sessionHash: store.sessionHash,
      spanIndex: 1,
      firstKeptEntryId: "u2",
      summarySha256: part.summarySha256,
      bodySha256: part.bodySha256,
      layout: part.layout,
      rendererFingerprint: "c".repeat(64),
      pages: [written.page],
    });
    expect(sealed.ok).toBe(true);
    if (!sealed.ok) return;

    const projector = createSnapCompactProjector({
      store,
      config: { ...DEFAULT_SNAPCOMPACT_CONFIG, mode: "snapcompact", allowStatefulDirectProviders: true },
      registryOverride: { [PROFILE_NEON]: QUALIFIED_NEON, [PROFILE_CODEX]: QUALIFIED_CODEX },
    });

    const summaryMsg = {
      role: "compactionSummary" as const,
      summary: part.canonicalSummary,
      tokensBefore: 10_000,
      firstKeptEntryId: "u2",
      timestamp: 10,
      details: { snapcompact: sealed.descriptor, structuralYield: { savedTokens: 3_200, savingsRatio: 0.32 } },
    };
    const keptAssistant = {
      role: "assistant" as const,
      api: "dori-agy" as const,
      provider: "dori-google",
      model: "gemini-4-neon",
      stopReason: "toolUse" as const,
      timestamp: 20,
      usage: { input: 100, output: 20, cacheRead: 0, cacheWrite: 0, totalTokens: 120, cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 } },
      content: [{ type: "toolCall" as const, id: "tc-recover-1", name: "read", arguments: { path: LITERAL_WIN_PATH } }],
    };
    const completedToolResult = {
      role: "toolResult" as const,
      toolCallId: "tc-recover-1",
      toolName: "read",
      isError: false,
      timestamp: 30,
      content: [{ type: "text" as const, text: "Tool completed cleanly on host." }],
    };
    const freshUserMsg = { role: "user" as const, timestamp: 40, content: [{ type: "text" as const, text: "Continue after compaction." }] };

    // Project for dori-google (stateful-direct opted in) and run vanilla Senpi convertToLlm.
    const projectedWarm = projector.onContext(
      { type: "context", messages: [summaryMsg, keptAssistant, completedToolResult, freshUserMsg] },
      { model: { provider: "dori-google", id: "gemini-4-neon", api: "dori-agy", input: ["text", "image"] } },
    );
    expect(projectedWarm).toBeDefined();
    const llmWarm = convertToLlm(projectedWarm!.messages as ContextEvent["messages"]);
    expect(llmWarm[0]?.role).toBe("user");

    // 1) Last-assistant slicing (existing live stateful session): drops history up to last assistant, forwards only fresh user.
    const sliceAfterLastAssistant = (msgs: readonly { role?: string; content?: unknown }[]) => {
      const idx = msgs.findLastIndex((m) => m.role === "assistant");
      return msgs
        .slice(idx + 1)
        .filter((m) => m.role === "user")
        .flatMap((m) => (Array.isArray(m.content) ? m.content : typeof m.content === "string" ? [{ type: "text", text: m.content }] : []));
    };
    const warmBlocks = sliceAfterLastAssistant(llmWarm);
    expect(warmBlocks).toEqual([{ type: "text", text: "Continue after compaction." }]);

    // 2) Fresh session after compaction (no assistant after compaction summary): forwards both textAnchor + PNG + fresh user.
    projector.invalidate();
    const projectedFresh = projector.onContext(
      { type: "context", messages: [summaryMsg, freshUserMsg] },
      { model: { provider: "dori-codex", id: "gpt-6.3-astra", api: "dori-codex-app-server", input: ["text", "image"] } },
    );
    expect(projectedFresh).toBeDefined();
    const llmFresh = convertToLlm(projectedFresh!.messages as ContextEvent["messages"]);
    const freshBlocks = sliceAfterLastAssistant(llmFresh) as Array<{ type: string; text?: string; data?: string; mimeType?: string }>;
    expect(freshBlocks.some((b) => b.type === "image" && b.data === PNG_PAGE_1_B64 && b.mimeType === "image/png")).toBe(true);
    const freshText = freshBlocks.filter((b) => b.type === "text").map((b) => b.text ?? "").join("\n");
    expect(freshText).toContain(SNAPCOMPACT_ANCHOR_HEADER);
    assertAllLiteralsPresent(freshText);

    // 3) Real dori-google/recovery.mjs & dori-codex/recovery.mjs image stripping -> 0 crashes, 0 historical PNGs, 100% literals.
    const doriGoogleRecoveryPath = join(homedir(), ".dori", "direct", "recovery.mjs");
    const doriCodexRecoveryPath = join(homedir(), ".dori", "codex-direct", "recovery.mjs");
    expect(existsSync(doriGoogleRecoveryPath)).toBe(true);
    expect(existsSync(doriCodexRecoveryPath)).toBe(true);

    const googleMod = (await import(pathToFileURL(doriGoogleRecoveryPath).href)) as {
      buildRecoveryPrompt: (args: Record<string, unknown>) => Array<{ type: string; text?: string; data?: string }>;
    };
    const codexMod = (await import(pathToFileURL(doriCodexRecoveryPath).href)) as {
      buildRecoveryPrompt: (args: Record<string, unknown>) => Array<{ type: string; text?: string; url?: string }>;
    };

    const googleRecovered = googleMod.buildRecoveryPrompt({
      messages: llmWarm,
      awaiting: { id: "tc-recover-1", name: "read", arguments: { path: LITERAL_WIN_PATH } },
      result: completedToolResult,
    });
    expect(googleRecovered.some((p) => p.type === "image")).toBe(false);
    const googleRecoveryText = googleRecovered
      .filter((p) => p.type === "text")
      .map((p) => p.text ?? "")
      .join("\n");
    expect(googleRecoveryText).toContain("[1 image attachment(s)]");
    expect(googleRecoveryText).toContain(SNAPCOMPACT_ANCHOR_HEADER);
    assertAllLiteralsPresent(googleRecoveryText);

    const codexRecovered = codexMod.buildRecoveryPrompt({
      messages: llmWarm,
      completedCalls: [
        {
          awaiting: { id: "tc-recover-1", name: "read", arguments: { path: LITERAL_WIN_PATH } },
          result: completedToolResult,
        },
      ],
      reason: "session_lost",
      extraUserBlocks: [{ type: "text", text: "Continue after codex recovery." }],
    });
    expect(codexRecovered.some((p) => p.type === "image" || p.type === "image_url" || p.type === "input_image")).toBe(false);
    const codexRecoveryText = codexRecovered
      .filter((p) => typeof p.text === "string")
      .map((p) => p.text ?? "")
      .join("\n");
    expect(codexRecoveryText).toContain("[1 image(s) omitted]");
    expect(codexRecoveryText).toContain(SNAPCOMPACT_ANCHOR_HEADER);
    assertAllLiteralsPresent(codexRecoveryText);
  });
});

// ---------------------------------------------------------------------------
// 6. Requirement (6) & IS-6: OffloadStore / VerbatimManifest / safe-cut /
//    CacheStateTracker / wantInBand coexistence
// ---------------------------------------------------------------------------
describe("requirement (6): v2 subsystem coexistence with SnapCompact", () => {
  test("OffloadStore and VerbatimManifest (v1 & v3) coexist cleanly with SnapshotStore and fail closed if a sealed literal is lost", () => {
    const dir = makeTempDir("ec-coexist-store-");
    const sessionId = "coexist-session-1";
    const offloadStore = new OffloadStore({ agentDir: dir, sessionId });
    const snapshotStore = new SnapshotStore({ agentDir: dir, sessionId });

    const blob = offloadStore.write("obs", `Archived tool output referencing ${LITERAL_WIN_PATH} and ${LITERAL_SHA256}`, {
      tool: "read",
    });
    expect(blob.ok).toBe(true);
    if (!blob.ok) return;
    expect(blob.handle).toMatch(/^obs_/);
    expect(existsSync(join(dir, "early-compaction", OFFLOAD_DIR_NAME, offloadStore.sessionHash))).toBe(true);

    const written = snapshotStore.writePage(PNG_PAGE_1);
    expect(written.ok).toBe(true);
    if (!written.ok) return;

    // Separate storage namespaces; GC on SnapshotStore does not touch OffloadStore.
    expect(snapshotStore.sessionDir).not.toBe(offloadStore.blobsDir);
    snapshotStore.gcSiblingSessions({ nowMs: Date.now() + 30 * 86_400_000, force: true });
    const readBack = offloadStore.read(blob.handle);
    expect(readBack.ok).toBe(true);
    if (readBack.ok) expect(readBack.text).toContain(LITERAL_WIN_PATH);

    const manifestV1 = {
      schema: MANIFEST_SCHEMA,
      windowsPaths: [LITERAL_WIN_PATH, LITERAL_UNC_PATH],
      sha256Digests: [LITERAL_SHA256],
      koreanSentences: [LITERAL_KOREAN],
    } as const;
    const formattedV1 = formatVerbatimManifest(manifestV1);
    const canonicalHybrid = `## Constraints\nKeep ${blob.handle}\n- ${LITERAL_KOREAN}\n## Progress\n${LONG_PROSE}\n## Next Steps\nVerify ${blob.handle}\n\n${formattedV1}`;

    const part = partitionForSnapCompact({
      mode: "hybrid",
      layout: "snap-v1",
      canonicalSummary: canonicalHybrid,
    });
    expect(part.ok).toBe(true);
    if (!part.ok) return;
    expect(part.textAnchor).toContain(blob.handle);

    const sealedV1 = sealVerbatimManifest(manifestV1, {
      sessionId,
      spanIndex: 2,
      notesText: canonicalHybrid,
      generatorArm: "hybrid",
    });
    const extractedV3 = extractVerbatimManifestV3([
      { role: "user", content: `${LITERAL_WIN_PATH}\n${LITERAL_SHA256}\n${LITERAL_KOREAN}` },
    ]);
    const sealedV3 = sealVerbatimManifestV3(extractedV3, {
      sessionId,
      spanIndex: 2,
      notesText: canonicalHybrid,
    });
    const written2 = snapshotStore.writePage(PNG_PAGE_2);
    expect(written2.ok).toBe(true);
    if (!written2.ok) return;
    const pageRefs = Array.from(
      { length: part.estimatedPages },
      (_, i) => (i % 2 === 0 ? written.page : written2.page),
    );
    const sealedDesc = sealSnapCompactDescriptor({
      sessionHash: snapshotStore.sessionHash,
      spanIndex: 2,
      firstKeptEntryId: "u2",
      summarySha256: part.summarySha256,
      bodySha256: part.bodySha256,
      layout: part.layout,
      rendererFingerprint: "c".repeat(64),
      pages: pageRefs,
    });
    expect(sealedDesc.ok).toBe(true);
    if (!sealedDesc.ok) return;

    const fallbacks: Array<{ readonly reason: string }> = [];
    const projector = createSnapCompactProjector({
      store: snapshotStore,
      config: { ...DEFAULT_SNAPCOMPACT_CONFIG, mode: "hybrid" },
      registryOverride: { [PROFILE_FLASH]: QUALIFIED_FLASH },
      metrics: { onFallback: (ev) => fallbacks.push(ev) },
    });
    const modelCtx = {
      model: { provider: "opencode-go", id: "deepseek-v4.1-flash", api: "openai-completions", input: ["text", "image"] },
    };

    // Intact sealed v1 + v3 manifests pass and retain the OffloadStore handle.
    const okProj = projector.onContext(
      {
        type: "context",
        messages: [
          {
            role: "compactionSummary",
            summary: canonicalHybrid,
            tokensBefore: 10_000,
            firstKeptEntryId: "u2",
            timestamp: 10,
            details: {
              snapcompact: sealedDesc.descriptor,
              verbatimManifestSealed: sealedV1,
              verbatimManifestV3Sealed: sealedV3,
            },
          },
        ],
      },
      modelCtx,
    );
    expect(okProj).toBeDefined();
    const okLlm = convertToLlm(okProj!.messages as ContextEvent["messages"]);
    const okText = Array.isArray(okLlm[0]?.content)
      ? okLlm[0].content.filter((b): b is { type: "text"; text: string } => b.type === "text").map((b) => b.text).join("\n")
      : "";
    expect(okText).toContain(blob.handle);
    expect(okText).toContain(LITERAL_WIN_PATH);
    expect(okText).toContain(LITERAL_SHA256);

    // Missing literal in sealed manifest forces fail-closed fallback ("anchor") with 0 images.
    projector.invalidate();
    const tamperedManifest = sealVerbatimManifest(
      {
        schema: MANIFEST_SCHEMA,
        windowsPaths: [String.raw`C:\missing\not-in-anchor.ts`],
        sha256Digests: [],
        koreanSentences: [],
      },
      { sessionId, spanIndex: 2, notesText: canonicalHybrid, generatorArm: "hybrid" },
    );
    const badProj = projector.onContext(
      {
        type: "context",
        messages: [
          {
            role: "compactionSummary",
            summary: canonicalHybrid,
            tokensBefore: 10_000,
            firstKeptEntryId: "u2",
            timestamp: 10,
            details: {
              snapcompact: sealedDesc.descriptor,
              verbatimManifestSealed: tamperedManifest,
            },
          },
        ],
      },
      modelCtx,
    );
    expect(badProj).toBeUndefined();
    expect(fallbacks.at(-1)?.reason).toBe("anchor");
  });

  test("safe-cut preserves toolCall/toolResult atomicity when sealing and verifying SnapCompact descriptors", async () => {
    const dir = makeTempDir("ec-coexist-safecut-");
    const store = new SnapshotStore({ agentDir: dir, sessionId: "safecut-session" });

    // Build a branch where a toolCall + toolResult pair sits near the keepRecent boundary.
    const branch = [
      {
        type: "message",
        id: "e-u1",
        parentId: null,
        timestamp: "2026-12-30T10:00:00.000Z",
        message: { role: "user", content: [{ type: "text", text: RICH_PROMPT_1 }], timestamp: 1 },
      },
      {
        type: "message",
        id: "e-a1",
        parentId: "e-u1",
        timestamp: "2026-12-30T10:00:01.000Z",
        message: { role: "assistant", content: [{ type: "text", text: RICH_ASSISTANT_1 }], stopReason: "stop", timestamp: 2 },
      },
      {
        type: "message",
        id: "e-u2",
        parentId: "e-a1",
        timestamp: "2026-12-30T10:00:02.000Z",
        message: { role: "user", content: [{ type: "text", text: "Run read tool on target file." }], timestamp: 3 },
      },
      {
        type: "message",
        id: "e-tc",
        parentId: "e-u2",
        timestamp: "2026-12-30T10:00:03.000Z",
        message: {
          role: "assistant",
          content: [{ type: "toolCall", id: "call-safe-1", name: "read", arguments: { path: LITERAL_WIN_PATH } }],
          stopReason: "toolUse",
          timestamp: 4,
        },
      },
      {
        type: "message",
        id: "e-tr",
        parentId: "e-tc",
        timestamp: "2026-12-30T10:00:04.000Z",
        message: {
          role: "toolResult",
          toolCallId: "call-safe-1",
          toolName: "read",
          isError: false,
          content: [{ type: "text", text: "Result payload ".repeat(350) }],
          timestamp: 5,
        },
      },
      {
        type: "message",
        id: "e-a2",
        parentId: "e-tr",
        timestamp: "2026-12-30T10:00:05.000Z",
        message: { role: "assistant", content: [{ type: "text", text: "Completed tool inspection." }], stopReason: "stop", timestamp: 6 },
      },
    ] as unknown as SessionEntry[];

    // Confirm directly that cutting at e-tr (index 4) is unsafe and snapToSafeCut snaps away from splitting the tool pair.
    const analysis = analyzeSafeCuts(branch);
    expect(analysis.isSafeCut[4]).toBe(0);
    const snapped = snapToSafeCut(analysis, 4, {
      keepRecentEff: 1_024,
      contextWindow: 100_000,
      isSpanMessage: (e) => e.type === "message",
      estimateEntryTokens: () => 500,
    });
    expect(snapped.ok).toBe(true);
    if (snapped.ok) expect(snapped.index).not.toBe(4);

    // Run real prepareSource -> trySnapshot and verify firstKeptEntryId is safe and sealed into details.snapcompact.
    const prepared = prepareSource({
      branchEntries: branch,
      contextWindow: 100_000,
      thresholdRatio: 0.6,
      settings: { keepRecentTokens: 1_024, reserveTokens: 8_192 },
    });
    expect(prepared).not.toBeNull();
    if (!prepared) return;
    expect(prepared.firstKeptEntryId).not.toBe("e-tr");

    const attempt = await trySnapshot(
      {
        config: { ...DEFAULT_SNAPCOMPACT_CONFIG, mode: "snapcompact" },
        store,
        registryOverride: { [PROFILE_FLASH]: QUALIFIED_FLASH },
        render: makeRenderStub(),
      },
      {
        ctx: {
          model: { provider: "opencode-go", id: "deepseek-v4.1-flash", api: "openai-completions", input: ["text", "image"] },
          sessionManager: { getSessionId: () => "safecut-session" },
          getImageSettings: () => ({ blockImages: false }),
        } as unknown as Parameters<typeof trySnapshot>[1]["ctx"],
        kind: "notes",
        source: prepared,
        jobId: "j-safecut",
        manifest: true,
        signal: new AbortController().signal,
      },
      { isCurrent: () => true },
    );
    expect(attempt.status).toBe("sealed");
    if (attempt.status !== "sealed") return;

    const desc = (attempt.outcome.result.details as unknown as Record<string, unknown>).snapcompact as { firstKeptEntryId: string };
    expect(desc.firstKeptEntryId).toBe(prepared.firstKeptEntryId);

    // Mismatched firstKeptEntryId on compactionSummary must fail closed ("descriptor").
    const projector = createSnapCompactProjector({
      store,
      config: { ...DEFAULT_SNAPCOMPACT_CONFIG, mode: "snapcompact" },
      registryOverride: { [PROFILE_FLASH]: QUALIFIED_FLASH },
    });
    const wrongEntryProj = projector.onContext(
      {
        type: "context",
        messages: [
          {
            role: "compactionSummary",
            summary: attempt.outcome.result.summary,
            tokensBefore: attempt.outcome.result.tokensBefore,
            firstKeptEntryId: "e-wrong-cut",
            details: attempt.outcome.result.details,
            timestamp: 10,
          },
        ],
      },
      { model: { provider: "opencode-go", id: "deepseek-v4.1-flash", api: "openai-completions", input: ["text", "image"] } },
    );
    expect(wrongEntryProj).toBeUndefined();
  });

  test("CacheStateTracker warm deferral coexists with SnapCompact generation and applies once cache cools", async () => {
    const dir = makeTempDir("ec-coexist-cache-");
    const h = makeFakePiHarness(dir, {
      provider: "opencode-go",
      id: "deepseek-v4.1-flash",
      api: "openai-completions",
      input: ["text", "image"],
      contextWindow: 100_000,
      maxTokens: 8_192,
    });
    // Use 58% utilization so threshold route does not fire immediately, isolating warm boundary deferral.
    h.state.usageTokens = 58_000;

    let nextTimerId = 1;
    const scheduled = new Map<number, { fn: () => void; fireAt: number }>();
    const fakeTimers = {
      setTimeout(fn: () => void, ms: number) {
        const id = nextTimerId++;
        scheduled.set(id, { fn, fireAt: h.state.nowMs + ms });
        return id as unknown as ReturnType<typeof setTimeout>;
      },
      clearTimeout(id: ReturnType<typeof setTimeout>) {
        scheduled.delete(id as unknown as number);
      },
      setInterval(fn: () => void, ms: number) {
        const id = nextTimerId++;
        scheduled.set(id, { fn, fireAt: h.state.nowMs + ms });
        return id as unknown as ReturnType<typeof setInterval>;
      },
      clearInterval(id: ReturnType<typeof setInterval>) {
        scheduled.delete(id as unknown as number);
      },
    };
    const advanceAndFlushTimers = (deltaMs: number) => {
      h.state.nowMs += deltaMs;
      for (const [id, entry] of [...scheduled.entries()]) {
        if (entry.fireAt <= h.state.nowMs) {
          scheduled.delete(id);
          entry.fn();
        }
      }
    };

    const renderGate = Promise.withResolvers<void>();
    const prepared: PreparedSource = {
      spanMessages: [
        { role: "user", content: [{ type: "text", text: RICH_PROMPT_1 }], timestamp: 1 },
        { role: "assistant", content: [{ type: "text", text: RICH_ASSISTANT_1 }], timestamp: 2 },
      ] as unknown as PreparedSource["spanMessages"],
      firstKeptEntryId: "u2",
      tokensBefore: 58_000,
      spanTokens: 2_600,
      keptTokens: 55_400,
      compactionSpanIndex: 1,
      firstSpanEntryId: "u1",
      lastSpanEntryId: "a1",
      isSplitTurn: false,
      keepRecentEff: 1_024,
    };

    const handle = createEarlyCompactionExtension(h.pi, {
      installOverride: () => ({ state: "installed" }),
      gate: () => ({ state: "active" }),
      activateOverride: () => ({ state: "active" }),
      deactivateOverride: () => {},
      now: () => h.state.nowMs,
      random: () => 0,
      timers: fakeTimers,
      createCache: (clock) => createCacheStateTracker({ now: clock }),
      createMetrics: (ctx) =>
        createMetricsWriter({
          agentDir: ctx.agentDir,
          sessionHash: hashSessionId(ctx.sessionManager.getSessionId()),
          modelLabel: "opencode-go/deepseek-v4.1-flash",
          now: () => new Date(h.state.nowMs),
        }),
      config: makeExtensionConfig({
        ...DEFAULT_V2_CONFIG,
        cacheScheduling: {
          deferBoundaryWhileWarm: true,
          warmBoundaryMaxDeferMs: 360_000,
          inBandSummary: false,
        },
        snapcompact: { ...DEFAULT_SNAPCOMPACT_CONFIG, mode: "snapcompact" },
      }),
      prepare: () => prepared,
      snapcompact: {
        registryOverride: { [PROFILE_FLASH]: QUALIFIED_FLASH },
        render: async (req) => {
          const out = await makeRenderStub()(req);
          renderGate.resolve();
          return out;
        },
      },
    });
    handles.push(handle);

    await h.emit("session_start");
    // Prime CacheStateTracker as warm via a recent provider response (within 5-min TTL).
    await h.emit("after_provider_response");
    await h.emit("turn_end");
    await renderGate.promise;
    for (let i = 0; i < 6; i++) await Promise.resolve();
    expect(handle.getSession()?.phase).toBe("READY");

    // While warm, agent_settled defers boundary apply and arms wake timer.
    await h.emit("agent_end", { messages: [{ role: "assistant", content: [{ type: "text", text: "done" }], stopReason: "stop" }] });
    await h.emit("agent_settled");
    for (let i = 0; i < 6; i++) await Promise.resolve();
    expect(h.applyCalls).toHaveLength(0);
    expect(scheduled.size).toBeGreaterThan(0);

    // Advance fake clock past warm TTL + 30s grace (340s): wake timer fires and applies sealed SnapCompact result!
    advanceAndFlushTimers(340_000);
    for (let i = 0; i < 10; i++) await Promise.resolve();
    expect(h.applyCalls).toHaveLength(1);
    const applied = h.applyCalls[0]!.result;
    expect((applied.details as Record<string, unknown>).snapcompact).toBeDefined();

    // Context hook projects PNG from the deferred apply.
    const projected = await h.emit("context", {
      type: "context",
      messages: [
        {
          role: "compactionSummary",
          summary: applied.summary,
          details: applied.details,
          tokensBefore: applied.tokensBefore,
          firstKeptEntryId: applied.firstKeptEntryId,
          timestamp: 100,
        },
      ],
    });
    expect(projected).toBeDefined();
    const llm = convertToLlm((projected as { messages: ContextEvent["messages"] }).messages);
    expect(
      Array.isArray(llm[0]?.content) && llm[0].content.some((b) => b.type === "image" && b.mimeType === "image/png"),
    ).toBe(true);
  });

  test("wantInBand guard allows warm plain-text prefix reuse but blocks both durable and projected SnapCompact prefixes", async () => {
    let prefixCalls = 0;
    const claudeModel = {
      id: "claude-sonnet-4-5",
      name: "Claude",
      api: "anthropic-messages",
      provider: "anthropic",
      baseUrl: "https://api.anthropic.com",
      reasoning: false,
      input: ["text", "image"],
      cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
      contextWindow: 200_000,
      maxTokens: 16_384,
    };
    const makeCtx = () => ({
      model: claudeModel as any,
      getCompactionSettings: () => ({ reserveTokens: 16_384 }),
      getPromptCachePrefixRequest: async () => {
        prefixCalls += 1;
        return {
          status: "ready" as const,
          request: {
            model: claudeModel as any,
            context: { systemPrompt: "SYS", tools: [], messages: [] } as any,
            options: { cacheRetention: "short" as const },
          },
        };
      },
      modelRegistry: {
        find: () => claudeModel as any,
        getApiKeyAndHeaders: async () => ({ ok: true, apiKey: "offline-key" }),
        complete: async () => ({
          role: "assistant" as const,
          api: "anthropic-messages",
          provider: "anthropic",
          model: claudeModel.id,
          stopReason: "stop" as const,
          timestamp: 1,
          usage: { input: 100, output: 20, cacheRead: 0, cacheWrite: 0, totalTokens: 120, cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 } },
          content: [{ type: "text" as const, text: "<summary>\n## New user requests\n- Keep invariant.\n</summary>" }],
        }),
      },
    });
    const baseSource = (prefixMessagesToCut: PreparedSource["prefixMessagesToCut"]): PreparedSource => ({
      spanMessages: [{ role: "user", content: [{ type: "text", text: "plain span message" }], timestamp: 1 }] as unknown as PreparedSource["spanMessages"],
      prefixMessagesToCut,
      firstKeptEntryId: "u2",
      tokensBefore: 80_000,
      spanTokens: 2_000,
      keptTokens: 78_000,
      compactionSpanIndex: 1,
      firstSpanEntryId: "u1",
      lastSpanEntryId: "a1",
      isSplitTurn: false,
      keepRecentEff: 1_024,
    });
    const v2InBand = {
      ...DEFAULT_V2_CONFIG,
      cacheScheduling: { ...DEFAULT_V2_CONFIG.cacheScheduling, inBandSummary: true },
      snapcompact: { ...DEFAULT_SNAPCOMPACT_CONFIG, mode: "hybrid" as const },
    };

    // 1) Plain text prefix -> wantInBand admits prefix reuse.
    const plainRes = await generateCompaction({
      ctx: makeCtx() as any,
      kind: "notes",
      source: baseSource([{ role: "user", content: [{ type: "text", text: "plain prefix" }], timestamp: 1 }]),
      jobId: "ib-plain",
      cacheState: "warm",
      v2: v2InBand,
    });
    expect(plainRes.status).toBe("ok");
    expect(prefixCalls).toBe(1);
    if (plainRes.status === "ok") expect(plainRes.diagnostics?.inBandUsed).toBe(true);

    // 2) Durable compactionSummary carrying details.snapcompact -> blocked by wantInBand guard.
    const durableRes = await generateCompaction({
      ctx: makeCtx() as any,
      kind: "notes",
      source: baseSource([
        { role: "compactionSummary", summary: "prior", tokensBefore: 5_000, timestamp: 1, details: { snapcompact: { schema: SNAPCOMPACT_DESCRIPTOR_SCHEMA } } },
      ]),
      jobId: "ib-durable-snap",
      cacheState: "warm",
      v2: v2InBand,
    });
    expect(durableRes.status).toBe("ok");
    expect(prefixCalls).toBe(1);
    if (durableRes.status === "ok") expect(durableRes.diagnostics?.inBandUsed).toBeUndefined();

    // 3) Projected custom early-compaction.snapcompact message -> blocked by wantInBand guard.
    const customRes = await generateCompaction({
      ctx: makeCtx() as any,
      kind: "notes",
      source: baseSource([
        { role: "custom", customType: SNAPCOMPACT_CUSTOM_TYPE, display: false, content: [{ type: "text", text: SNAPCOMPACT_ANCHOR_HEADER }], timestamp: 1 },
      ]),
      jobId: "ib-projected-snap",
      cacheState: "warm",
      v2: v2InBand,
    });
    expect(customRes.status).toBe("ok");
    expect(prefixCalls).toBe(1);
    if (customRes.status === "ok") expect(customRes.diagnostics?.inBandUsed).toBeUndefined();
  });

  test("post-builtin converted compactionSummary handles duplicate ambiguity and async getBranch epoch races fail-closed", async () => {
    const dir = makeTempDir("ec-post-builtin-");
    const store = new SnapshotStore({ agentDir: dir, sessionId: "post-builtin-sess" });
    const part = partitionForSnapCompact({
      mode: "snapcompact",
      layout: "snap-v1",
      spanMessages: [
        { role: "user", content: RICH_PROMPT_1 },
        { role: "assistant", content: RICH_ASSISTANT_1 },
      ],
    });
    expect(part.ok).toBe(true);
    if (!part.ok) return;
    const written = store.writePage(PNG_PAGE_1);
    expect(written.ok).toBe(true);
    if (!written.ok) return;
    const sealed = sealSnapCompactDescriptor({
      sessionHash: store.sessionHash,
      spanIndex: 1,
      firstKeptEntryId: "u2",
      summarySha256: part.summarySha256,
      bodySha256: part.bodySha256,
      layout: part.layout,
      rendererFingerprint: "c".repeat(64),
      pages: [written.page],
    });
    expect(sealed.ok).toBe(true);
    if (!sealed.ok) return;

    const convertedSummary = convertToLlm([
      { role: "compactionSummary", summary: part.canonicalSummary, tokensBefore: 10_000, timestamp: 10 },
    ])[0]!;
    const activeCompaction = {
      summary: part.canonicalSummary,
      tokensBefore: 10_000,
      firstKeptEntryId: "u2",
      timestamp: 10,
      details: { snapcompact: sealed.descriptor, structuralYield: { savedTokens: 3_500, savingsRatio: 0.35 } },
    };
    const modelCtx = {
      model: { provider: "opencode-go", id: "deepseek-v4.1-flash", api: "openai-completions", input: ["text", "image"] },
      activeCompaction,
    };

    // 1) Duplicate identical converted user messages fail closed (never guess which message is the summary).
    const projector = createSnapCompactProjector({
      store,
      config: { ...DEFAULT_SNAPCOMPACT_CONFIG, mode: "snapcompact" },
      registryOverride: { [PROFILE_FLASH]: QUALIFIED_FLASH },
    });
    const dupRes = projector.onContext(
      { type: "context", messages: [convertedSummary, convertedSummary] as ContextEvent["messages"] },
      modelCtx,
    );
    expect(dupRes).toBeUndefined();

    // 2) Async getBranch race: if model_select fires while getBranch() is pending, context handler fails closed.
    const h = makeFakePiHarness(dir, {
      provider: "opencode-go",
      id: "deepseek-v4.1-flash",
      api: "openai-completions",
      input: ["text", "image"],
      contextWindow: 100_000,
      maxTokens: 8_192,
    });
    const pendingBranch = Promise.withResolvers<readonly SessionEntry[]>();
    const compactionBranch = [
      {
        type: "compaction",
        id: "c-async",
        parentId: "u1",
        timestamp: "2026-12-30T10:00:05.000Z",
        summary: part.canonicalSummary,
        firstKeptEntryId: "u2",
        tokensBefore: 10_000,
        details: activeCompaction.details,
      },
    ] as unknown as SessionEntry[];
    (h.ctx.sessionManager as { getBranch: () => unknown }).getBranch = () => pendingBranch.promise;

    const handle = createEarlyCompactionExtension(h.pi, {
      installOverride: () => ({ state: "installed" }),
      gate: () => ({ state: "active" }),
      activateOverride: () => ({ state: "active" }),
      deactivateOverride: () => {},
      now: () => h.state.nowMs,
      random: () => 0,
      config: makeExtensionConfig({
        ...DEFAULT_V2_CONFIG,
        snapcompact: { ...DEFAULT_SNAPCOMPACT_CONFIG, mode: "snapcompact" },
      }),
      snapcompact: {
        registryOverride: { [PROFILE_FLASH]: QUALIFIED_FLASH },
        createStore: () => store,
      },
    });
    handles.push(handle);
    await h.emit("session_start");

    const contextPromise = h.emit("context", { type: "context", messages: [convertedSummary] });
    // Trigger session_tree while getBranch() is still unresolved -> increments contextEpoch.
    await h.emit("session_tree");
    pendingBranch.resolve(compactionBranch);
    expect(await contextPromise).toBeUndefined();
  });
});
