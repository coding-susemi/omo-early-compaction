// allow: SIZE_OK — single-file SnapCompact projector, cache/pin, and maxDim fail-closed suite.
import { afterEach, expect, test } from "bun:test";
import { mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { crc32, deflateSync } from "node:zlib";
import { convertToLlm, type ContextEvent, type ContextEventResult, type ExtensionHandler } from "@code-yeongyu/senpi";
import { MANIFEST_SCHEMA, formatVerbatimManifest } from "../src/verbatim-manifest";
import { DEFAULT_SNAPCOMPACT_CONFIG } from "../src/snapcompact/config";
import { partitionForSnapCompact, sealSnapCompactDescriptor, SNAPCOMPACT_ANCHOR_HEADER } from "../src/snapcompact/plan";
import { VISION_PROFILES, type VisionProfile } from "../src/snapcompact/profiles";
import { createSnapCompactProjector, MAX_SESSION_CACHE_BYTES, SNAPCOMPACT_CUSTOM_TYPE } from "../src/snapcompact/project";
import { SnapshotStore } from "../src/snapcompact/store";

function deepFreeze<T>(value: T): T {
  if (!value || typeof value !== "object") return value;
  for (const child of Object.values(value)) deepFreeze(child);
  return Object.freeze(value);
}
const event = (...messages: ContextEvent["messages"]) => deepFreeze({ type: "context", messages } satisfies ContextEvent);
const dirs: string[] = [];
afterEach(() => dirs.splice(0).forEach(dir => rmSync(dir, { recursive: true, force: true })));
function chunk(type: string, data: Buffer) {
  const bytes = Buffer.alloc(data.length + 12);
  bytes.writeUInt32BE(data.length);
  bytes.write(type, 4);
  data.copy(bytes, 8);
  bytes.writeUInt32BE(crc32(bytes.subarray(4, -4)), bytes.length - 4);
  return bytes;
}
function png(seed: number, pixels = 1) {
  const raw = Buffer.alloc(1536 * 1537);
  let state = seed;
  for (let i = 1; i <= pixels; i++) {
    state = Math.imul(state, 1664525) + 1013904223;
    if (i % 1537) raw[i] = state >>> 24;
  }
  return Buffer.concat([Buffer.from("89504e470d0a1a0a", "hex"),
    chunk("IHDR", Buffer.from("00000600000006000800000000", "hex")),
    chunk("IDAT", deflateSync(raw)), chunk("IEND", Buffer.alloc(0))]);
}
const images = [png(1), png(5000)];
const config = { ...DEFAULT_SNAPCOMPACT_CONFIG, mode: "hybrid" } as const;
const key = "opencode-go/deepseek-v4.1-flash@openai-completions#snap-v1";
const qualified: VisionProfile = { ...VISION_PROFILES[key], status: "qualified", tokensPerPage: 180 };
const registryOverride = { [key]: qualified };
const model = { provider: qualified.provider, id: qualified.modelId, api: qualified.transport, input: ["text", "image"] };
const ctx = { model };
const user = { role: "user", timestamp: 80, content: "continue" } as const;
const literals = [String.raw`C:\work\file.ts`, String.raw`\\share\repo\file.ts`, "a1".repeat(32), "원본을 절대 삭제하지 마세요."];
const manifest = formatVerbatimManifest({
  schema: MANIFEST_SCHEMA, windowsPaths: literals.slice(0, 2), sha256Digests: [literals[2]], koreanSentences: [literals[3]],
});
const prose = "Older completed processing details. ".repeat(210);
const summary = `## Constraints\nNever publish.\n## Progress\n${prose} obs_0001_123456789abc\n## Next Steps\nVerify now.\n\n${manifest}`;

function fixture() {
  const agentDir = mkdtempSync(join(tmpdir(), "ec-project-"));
  dirs.push(agentDir);
  let reads = 0;
  const store = new class extends SnapshotStore {
    override readPageSet(input: Parameters<SnapshotStore["readPageSet"]>[0]) {
      reads++;
      return super.readPageSet(input);
    }
  }({ agentDir, sessionId: "projector" });
  const options = { store, config, registryOverride };
  return { options, projector: createSnapCompactProjector(options), reads: () => reads };
}
function entry(store: SnapshotStore, bytes = images, text = summary) {
  const part = partitionForSnapCompact(text === "fast"
    ? { mode: "snapcompact", layout: "snap-v1", spanMessages: [{ role: "user", content: `${prose}\n${literals.join("\n")}` }] }
    : { mode: "hybrid", layout: "snap-v1", canonicalSummary: text });
  if (!part.ok) throw new TypeError(part.reason);
  const pages = bytes.map(b => {
    const saved = store.writePage(b);
    if (!saved.ok) throw new TypeError(saved.reason);
    return saved.page;
  });
  const sealed = sealSnapCompactDescriptor({
    sessionHash: store.sessionHash, firstKeptEntryId: "e7", spanIndex: 2, layout: part.layout, pages,
    rendererFingerprint: "test-renderer", summarySha256: part.summarySha256, bodySha256: part.bodySha256,
  });
  if (!sealed.ok) throw new TypeError(sealed.reason);
  return { role: "compactionSummary" as const, timestamp: 77, summary: part.canonicalSummary, tokensBefore: 3000,
    details: { snapcompact: sealed.descriptor, structuralYield: { savedTokens: 1500, savingsRatio: 0.5 } } };
}
test.each(["hybrid", "snapcompact"] as const)("%s projects stable PNGs and literal text through Senpi, sharing only untouched entries", mode => {
  const { options } = fixture();
  const projector = createSnapCompactProjector({ ...options, config: { ...config, mode } });
  const msg = entry(options.store, images, mode === "hybrid" ? summary : "fast");
  const input = event(user, msg, user);
  const handle = projector.onContext satisfies ExtensionHandler<ContextEvent, ContextEventResult>;
  for (let i = 0; i < 2; i++) {
    const projected = handle(input, ctx);
    if (!projected) throw new TypeError("expected image projection");
    expect(projected.messages).not.toBe(input.messages);
    expect(projected.messages[0]).toBe(user);
    expect(projected.messages[2]).toBe(user);
    const custom = projected.messages[1];
    const converted = convertToLlm(projected.messages)[1];
    if (converted.role !== "user" || !Array.isArray(converted.content)) throw new TypeError("expected user blocks");
    const [anchor, ...blocks] = converted.content;
    if (anchor.type !== "text") throw new TypeError("expected text first");
    expect(custom).toEqual({ role: "custom", customType: "early-compaction.snapcompact", display: false,
      timestamp: 77, content: converted.content });
    for (const literal of [SNAPCOMPACT_ANCHOR_HEADER, ...literals]) expect(anchor.text).toContain(literal);
    if (mode === "hybrid") {
      for (const literal of ["Never publish.", "Verify now.", "obs_0001_123456789abc"]) expect(anchor.text).toContain(literal);
      expect(anchor.text).not.toContain(prose);
    } else expect(anchor.text).toContain(msg.summary);
    expect(blocks).toEqual(images.map(b => ({ type: "image", mimeType: "image/png", data: b.toString("base64") })));
    expect(projector.getPinState(msg.details.snapcompact.summarySha256)).toBe("image");
  }
});

test("absent/text config, dormant and prepared hooks bypass even the array scan", () => {
  const { options, projector, reads } = fixture();
  const msg = entry(options.store);
  const input = event(msg);
  let visits = 0;
  const guarded = Object.freeze({ ...input, get messages() { visits++; return input.messages; } });
  for (const config of [undefined, DEFAULT_SNAPCOMPACT_CONFIG]) {
    expect(createSnapCompactProjector({ ...options, config }).onContext(guarded, ctx)).toBeUndefined();
  }
  expect(projector.onContext(guarded, { ...ctx, dormant: true })).toBeUndefined();
  expect(projector.onContext(Object.freeze({ source: "projection", get messages() { return guarded.messages; } } as const), ctx)).toBeUndefined();
  expect(visits).toBe(0);
  expect(projector.onContext(event(user, { ...msg, details: {} }), ctx)).toBeUndefined();
  expect(projector.getPinState(msg.details.snapcompact.summarySha256)).toBeUndefined();
  expect(reads()).toBe(0);
});

test.each([
  { name: "missing model", context: {} },
  { name: "missing inputs", context: { model: { ...model, input: undefined } } },
  { name: "text-only deepseek-v4-pro", context: { model: { ...model, id: "deepseek-v4-pro", input: ["text"] } } },
  { name: "blockImages", context: { model, blockImages: true } },
  { name: "settings", context: { model, settings: { blockImages: true } } },
  { name: "flash sibling", context: { model: { ...model, id: "deepseek-v4.1-flash-fast" } } },
  { name: "GPT sibling", context: { model: { ...model, provider: "chatgpt-subscription", id: "gpt-6.2-sol", api: "openai-codex-responses" } } },
  { name: "wrong transport", context: { model: { ...model, api: "openai-responses" } } },
])("$name pins text without reading pages, including on subsequent eligible turns", ({ context }) => {
  const { projector, options, reads } = fixture();
  const msg = entry(options.store), input = event(msg);
  const invalid = event({ ...msg, details: { snapcompact: { summarySha256: "z".repeat(64) } } });
  for (const first of [input, invalid]) {
    projector.invalidate();
    expect(projector.onContext(first, context)).toBeUndefined();
    expect(projector.getPinState(msg.details.snapcompact.summarySha256)).toBe("text");
    expect(projector.onContext(input, { model, blockImages: false })).toBeUndefined();
  }
  expect(reads()).toBe(0);
  projector.invalidate();
  expect(projector.onContext(input, ctx)?.messages[0].role).toBe("custom");
});

test.each([
  ["dori-google/gemini-4-neon@dori-acp#snap-v1", "dori-agy"],
  ["dori-codex/gpt-6.3-astra@dori-codex-rpc#snap-v1", "dori-codex-app-server"],
])("measured %s needs separate stateful opt-in", (route, api) => {
  const { options } = fixture(), profile = VISION_PROFILES[route];
  const context = { model: { ...model, provider: profile.provider, id: profile.modelId, api } };
  const input = event(entry(options.store));
  const direct = { ...options, registryOverride: { [route]: { ...profile, status: "qualified", tokensPerPage: 180 } } } as const;
  expect(createSnapCompactProjector(direct).onContext(input, context)).toBeUndefined();
  const allowed = createSnapCompactProjector({ ...direct, config: { ...config, allowStatefulDirectProviders: true } });
  expect(allowed.onContext(input, context)?.messages[0].role).toBe("custom");
});

test.each([NaN, Infinity, -1, 0, 0.5, 10_000_001, 1e20])("hybrid pins text before page reads for tokensBefore=%p", tokensBefore => {
  const { options, projector, reads } = fixture(), msg = entry(options.store);
  expect(projector.onContext(event({ ...msg, tokensBefore }), ctx)).toBeUndefined();
  expect(projector.getPinState(msg.details.snapcompact.summarySha256)).toBe("text");
  expect(reads()).toBe(0);
});

test("ambiguous, mismatched and tampered sources never replace canonical text or a Senpi cache breakpoint", () => {
  const { options, projector, reads } = fixture();
  const msg = entry(options.store), ref = msg.details.snapcompact;
  const log = { ...msg, details: { ...msg.details, chunkLog: { schema: "senpi.compaction.chunk-log.v1" } } };
  const stock = convertToLlm(event(log).messages), unchanged = projector.onContext(event(log), ctx);
  expect(convertToLlm(unchanged?.messages ?? [log])).toEqual(stock);
  expect(unchanged).toBeUndefined();
  expect(projector.getPinState(ref.summarySha256)).toBe("text");
  const mismatch = { ...msg, firstKeptEntryId: "e8" };
  for (const input of [event(msg, msg), event(mismatch),
    event(msg, { role: "custom", customType: SNAPCOMPACT_CUSTOM_TYPE, content: "", display: false, timestamp: 0 }),
    event({ ...msg, details: { snapcompact: { ...ref, spanIndex: 3 } } })]) {
    projector.invalidate();
    expect(projector.onContext(input, ctx)).toBeUndefined();
    expect(projector.getPinState(ref.summarySha256)).toBe("text");
  }
  expect(reads()).toBe(0);
});

test.each(["deleted", "tampered"])("%s warm PNG evicts cache and forces text until invalidation", fault => {
  const { options, projector, reads } = fixture();
  const msg = entry(options.store), input = event(msg), ref = msg.details.snapcompact;
  const path = join(options.store.pagesDir, `${ref.pages[1].sha256}.png`);
  expect(projector.onContext(input, ctx)?.messages[0].role).toBe("custom");
  const bad = Buffer.from(images[1]);
  bad[35] ^= 1;
  if (fault === "deleted") rmSync(path);
  else writeFileSync(path, bad);
  expect(projector.onContext(input, ctx)).toBeUndefined();
  expect(projector.getCacheBytes()).toBe(0);
  expect(projector.getPinState(ref.summarySha256)).toBe("text");
  writeFileSync(path, images[1]);
  expect(projector.onContext(input, ctx)).toBeUndefined();
  expect(reads()).toBe(2);
  projector.invalidate("session_tree");
  expect(projector.onContext(input, ctx)?.messages[0].role).toBe("custom");
  projector.disableForSession();
  expect(projector.getCacheBytes()).toBe(0);
  expect(projector.getPinState(ref.summarySha256)).toBeUndefined();
  projector.invalidate();
  expect(projector.onContext(input, ctx)).toBeUndefined();
  expect(reads()).toBe(3);
});

test("Gate A and request-wide caps reject without dropping user, toolResult or custom images", () => {
  const { options, reads } = fixture();
  const msg = entry(options.store);
  const huge = "A".repeat(26 * 1024 * 1024);
  for (const [profile, data, expected, source = user] of [
    [{ tokensPerPage: 3000 }, "YQ==", "savings"], [{ maxRpcFrameBytes: 1000 }, "YQ==", "media"],
    [{ maxRequestMediaRawBytes: images[0].length + images[1].length + 1 }, "YQ==", "media"],
    [{}, "!bad", "media"], [{}, huge, "media"], [{}, "", "media"], [{}, 12345, "media"],
    [{}, "YQ", "media"], [{}, "YQ=", "media"], [{}, "YR==", "media"], [{}, "YWJ=", "media"],
    [{}, huge, "media", { role: "toolResult", toolCallId: "1", toolName: "read", isError: false, timestamp: 1 }],
    [{}, huge, "media", { role: "custom", customType: "photo", display: true, timestamp: 1 }],
  ] as const) {
    const reasons: string[] = [];
    const projector = createSnapCompactProjector({ ...options, registryOverride: { [key]: { ...qualified, ...profile } },
      metrics: { onFallback: e => reasons.push(e.reason) } });
    const block = { type: "image" as const, mimeType: "image/png", data: "" };
    Object.assign(block, { data }); // Exercise malformed runtime input outside the SDK's string contract.
    const photo = { ...source, content: [block] };
    const input = event(photo, msg, photo);
    expect(projector.onContext(input, ctx)).toBeUndefined();
    expect(reasons).toEqual([expected]);
    expect(projector.getPinState(msg.details.snapcompact.summarySha256)).toBe("text");
    expect(input.messages[0]).toBe(photo);
  }
  expect(reads()).toBe(0);
});

test("LRU charges raw and padded data and evicts the least recently used set", () => {
  const { options, projector } = fixture();
  const sets = [810_000, 870_000, 920_000].map((size, i) => {
    const bytes = [0, 1, 2].map(n => png(1 + n + i * 3, size));
    const cost = bytes.reduce((sum, b) => sum + b.length + b.toString("base64").length, 0);
    return { input: event(entry(options.store, bytes, summary + i)), cost };
  });
  for (const i of [0, 1, 0, 2]) {
    expect(projector.onContext(sets[i].input, ctx)?.messages[0].role).toBe("custom");
    expect(projector.getCacheBytes()).toBeLessThanOrEqual(MAX_SESSION_CACHE_BYTES);
  }
  expect(projector.getCacheBytes()).toBe(sets[0].cost + sets[2].cost);
});

test.each([NaN, Infinity, -Infinity, -1, 1535, 1536.5, 65_537, 1e20, Number.MAX_SAFE_INTEGER + 1])(
  "projector pins text with profile fallback and zero page reads for maxDim=%p",
  (maxDim) => {
    const { options, reads } = fixture();
    const msg = entry(options.store), input = event(msg);
    let getterReads = 0;
    const secondRead: VisionProfile = { ...qualified };
    Object.defineProperty(secondRead, "maxDim", { enumerable: true, get: () => (getterReads++ === 0 ? 2048 : maxDim) });
    for (const profileOverride of [{ ...qualified, maxDim }, secondRead]) {
      const reasons: string[] = [];
      const projector = createSnapCompactProjector({
        ...options,
        registryOverride: { [key]: profileOverride },
        metrics: { onFallback: e => reasons.push(e.reason) },
      });
      expect(projector.onContext(input, ctx)).toBeUndefined();
      expect(reasons).toEqual(["profile"]);
      expect(projector.getPinState(msg.details.snapcompact.summarySha256)).toBe("text");
    }
    expect(reads()).toBe(0);
  },
);

test.each([1536, 65_536])("projector accepts exact maxDim boundary %i", (maxDim) => {
  const { options } = fixture();
  const projector = createSnapCompactProjector({ ...options, registryOverride: { [key]: { ...qualified, maxDim } } });
  expect(projector.onContext(event(entry(options.store)), ctx)?.messages[0].role).toBe("custom");
});
