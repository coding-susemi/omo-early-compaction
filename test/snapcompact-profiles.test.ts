// allow: SIZE_OK — single-file SnapCompact profile registry, Gate A, media budget, and maxDim boundary suite.
import { describe, expect, test } from "bun:test";
import {
  VISION_PROFILES,
  assertSafeDomainInt,
  checkRequestMediaBudget,
  evaluateSnapCompactGateA,
  formatProfileTupleKey,
  resolveVisionProfile,
} from "../src/snapcompact/profiles";
import type { MediaBudgetInput, VisionProfileTuple } from "../src/snapcompact/profiles";

const flash = {
  provider: "opencode-go", modelId: "deepseek-v4.1-flash", transport: "openai-completions", layout: "snap-v1",
} as const;
const chat = {
  provider: "chatgpt-subscription", modelId: "gpt-6.3-astra", transport: "openai-codex-responses", layout: "snap-v1",
} as const;
const gemini = {
  provider: "dori-google", modelId: "gemini-4-neon", transport: "dori-acp", layout: "snap-v1",
} as const;
const codex = {
  provider: "dori-codex", modelId: "gpt-6.3-astra", transport: "dori-codex-rpc", layout: "snap-v1",
} as const;
const image = { modelInput: ["text", "image"], allowStatefulDirectProviders: true } as const;
const flashKey = "opencode-go/deepseek-v4.1-flash@openai-completions#snap-v1";

function qualify(tuple: VisionProfileTuple) {
  const key = formatProfileTupleKey(tuple);
  return { [key]: { ...VISION_PROFILES[key], status: "qualified" } } as const;
}

describe("Stage 0 production registry (no overrides)", () => {
  const targets = [flash, chat, gemini] as const;
  const siblings = [
    { ...flash, modelId: "deepseek-v4.1-flash-fast" },
    { ...chat, modelId: "gpt-6.2-sol" },
    { ...chat, modelId: "gpt-6.2-astra" },
    { ...gemini, modelId: "gemini-helium" },
    codex,
    { ...gemini, provider: "google-generative-ai", modelId: "gemini-2.5-pro", transport: "google-shared" },
  ] as const;
  const textOnly = [
    { ...flash, modelId: "deepseek-v4-pro" },
    { ...flash, provider: "opencode", modelId: "deepseek-v4-flash-free" },
  ] as const;

  // Pinned independently of the ignored qa/out report, so a clean checkout runs these checks.
  test.each([
    { tuple: flash, verdict: "INCONCLUSIVE", status: "uncalibrated", tokensPerPage: 1024 },
    { tuple: chat, verdict: "FAIL", status: "disabled", tokensPerPage: 2840 },
    { tuple: gemini, verdict: "INCONCLUSIVE", status: "uncalibrated", tokensPerPage: 1120 },
  ] as const)("$tuple.modelId: $verdict stays on text", ({ tuple, status, tokensPerPage }) => {
    const key = formatProfileTupleKey(tuple);
    expect(VISION_PROFILES[key]).toMatchObject({ ...tuple, status, tokensPerPage });
    for (const allowStatefulDirectProviders of [false, true]) {
      expect(resolveVisionProfile({ ...tuple, ...image, allowStatefulDirectProviders, enabledProfiles: [key] }))
        .toEqual({ eligible: false, reason: `profile-${status}` });
    }
  });

  test("no Stage 0 tuple passed and no wildcard was registered", () => {
    const keys = Object.keys(VISION_PROFILES);
    expect(keys).toHaveLength(2 * (targets.length + siblings.length + textOnly.length));
    expect(keys.filter(key => key.includes("*") || VISION_PROFILES[key].status === "qualified")).toEqual([]);
  });

  for (const layout of ["snap-v1", "snap-v1-compact"] as const) {
    test(`${layout} unmeasured routes retain default costs and text fallback`, () => {
      const unmeasured = layout === "snap-v1" ? siblings : [...siblings, ...targets];
      for (const tuple of unmeasured) {
        const request = { ...tuple, layout, ...image };
        const key = formatProfileTupleKey(request);
        expect(VISION_PROFILES[key]).toMatchObject({
          status: "uncalibrated", tokensPerPage: tuple.modelId.startsWith("gemini-") ? 1120 : 1024,
        });
        expect(resolveVisionProfile({ ...request, enabledProfiles: [key] })).toEqual({
          eligible: false, reason: "profile-uncalibrated",
        });
      }
    });

    test(`${layout} text-only routes stay disabled even with advertised image input`, () => {
      for (const tuple of textOnly) {
        const request = { ...tuple, layout, ...image };
        expect(VISION_PROFILES[formatProfileTupleKey(request)]).toMatchObject({
          status: "disabled", visionSupported: false,
        });
        expect(resolveVisionProfile(request)).toEqual({ eligible: false, reason: "profile-disabled" });
      }
    });
  }
});

describe("exact vision qualification", () => {
  const registryOverride = { ...qualify(flash), ...qualify(chat), ...qualify(gemini), ...qualify(codex) };
  const request = { ...image, ...flash, registryOverride };

  test("a qualified override cannot re-enable a measured failure", () => {
    expect(resolveVisionProfile({ ...request, ...chat })).toEqual({ eligible: false, reason: "profile-disabled" });
  });

  test("allows an exact measured profile on the enabled list", () => {
    expect(resolveVisionProfile({ ...request, enabledProfiles: [flashKey] })).toMatchObject({
      eligible: true, profile: { maxDim: 2000, maxRequestMediaBase64Bytes: 18_874_368 },
    });
  });

  test.each([
    { ...flash, modelId: "deepseek-v4.1-flash-fast" },
    { ...chat, modelId: "gpt-6.2-sol" },
    { ...chat, modelId: "gpt-6.2-astra" },
    { ...chat, modelId: "gpt-4o" },
    { ...gemini, modelId: "gemini-helium" },
    { ...flash, layout: "snap-v1-compact" },
    { ...flash, provider: "unknown" },
    { ...flash, transport: "openai-responses" },
    { ...flash, modelId: "*" },
  ] as const)("does not transfer qualification to %o", (tuple) => {
    expect(resolveVisionProfile({ ...request, ...tuple })).toEqual({
      eligible: false, reason: "profile-uncalibrated",
    });
  });

  test("a mismatched profile filed under a sibling key cannot qualify it", () => {
    const sibling = { ...flash, modelId: "deepseek-v4.1-flash-fast" };
    const misplaced = { [formatProfileTupleKey(sibling)]: registryOverride[flashKey] };
    expect(resolveVisionProfile({ ...image, ...sibling, registryOverride: misplaced })).toEqual({
      eligible: false, reason: "profile-uncalibrated",
    });
  });

  test.each([
    { ...flash, modelId: "deepseek-v4-pro" },
    { ...flash, provider: "opencode", modelId: "deepseek-v4-flash-free" },
  ])("cannot override the text-only restriction on $modelId", (tuple) => {
    const key = formatProfileTupleKey(tuple);
    const override = { [key]: { ...qualify(tuple)[key], visionSupported: true } };
    expect(resolveVisionProfile({ ...image, ...tuple, registryOverride: override })).toEqual({
      eligible: false, reason: "profile-disabled",
    });
  });

  for (const modelInput of [undefined, "image", ["text"]]) {
    test(`requires image capability as an array, got ${JSON.stringify(modelInput)}`, () => {
      expect(resolveVisionProfile({ ...request, modelInput })).toEqual({
        eligible: false, reason: "model-no-image-input",
      });
    });
  }

  for (const enabledProfiles of [["*"], [flashKey, "opencode-go/*"], [formatProfileTupleKey(chat)]]) {
    test(`rejects invalid or nonmatching enabled list ${enabledProfiles}`, () => {
      expect(resolveVisionProfile({ ...request, enabledProfiles })).toEqual({
        eligible: false, reason: "profile-not-enabled",
      });
    });
  }

  test.each([NaN, Infinity, -Infinity, -1, 1535, 1536.5, 65_537, 1e20, Number.MAX_SAFE_INTEGER + 1])(
    "rejects out-of-domain maxDim=%p",
    (maxDim) => {
      const override = { [flashKey]: { ...registryOverride[flashKey], maxDim } };
      expect(resolveVisionProfile({ ...request, registryOverride: override })).toEqual({
        eligible: false, reason: "profile",
      });
    },
  );

  test.each([1536, 65_536])("accepts exact maxDim boundary %i", (maxDim) => {
    const override = { [flashKey]: { ...registryOverride[flashKey], maxDim } };
    expect(resolveVisionProfile({ ...request, registryOverride: override })).toMatchObject({
      eligible: true, profile: { maxDim },
    });
  });

  for (const direct of [gemini, codex]) {
    test.each([
      { measured: false, allowed: true, expected: { eligible: false, reason: "profile-uncalibrated" } },
      { measured: true, allowed: false, expected: { eligible: false, reason: "stateful-direct-disallowed" } },
      { measured: true, allowed: true, expected: { eligible: true } },
    ])(`${direct.provider} measured=$measured, allowed=$allowed`, ({ measured, allowed, expected }) => {
      expect(resolveVisionProfile({
        ...direct, ...image, allowStatefulDirectProviders: allowed,
        registryOverride: measured ? registryOverride : undefined,
      })).toMatchObject(expected);
    });
  }
});

const malformed = [
  NaN, Infinity, -Infinity, -1, 0.5, 1e-20, Number.MAX_SAFE_INTEGER - 1,
  Number.MAX_SAFE_INTEGER, Number.MAX_SAFE_INTEGER + 1, 1e20,
];
const invalid = { eligible: false, reason: "invalid-numeric" } as const;

describe("Gate A", () => {
  const base = { displacedTextTokens: 1216, pageCount: 1, tokensPerPage: 1024, wrapperEstimatedTokens: 0 };
  for (const [name, tokensPerPage, costTokens, minDisplacedTextTokens] of [
    ["GPT-5.1", 630, 694, 822],
    ["GPT-4o", 765, 829, 957],
    ["DeepSeek Flash", 1024, 1088, 1216],
    ["Gemini 3/4 high", 1120, 1184, 1316],
    ["GPT-5.4 patch", 2765, 2829, 3144],
  ] as const) {
    test.each([-1, 0, 1])(`${name} at Tmin + %i`, (delta) => {
      const displacedTextTokens = minDisplacedTextTokens + delta;
      expect(evaluateSnapCompactGateA({ ...base, tokensPerPage, displacedTextTokens })).toMatchObject({
        eligible: delta >= 0, costTokens, minDisplacedTextTokens, savedTokens: displacedTextTokens - costTokens,
      });
    });
  }

  test.each([
    { pageCount: 4, wrapperEstimatedTokens: 0, minSavingsRatioBps: 5000, minSavingsTokens: 1, threshold: 8416 },
    { pageCount: 2, wrapperEstimatedTokens: 512, minSavingsRatioBps: 1, minSavingsTokens: 100_000, threshold: 102_560 },
    { pageCount: 1, wrapperEstimatedTokens: 0, minSavingsRatioBps: 9999, minSavingsTokens: 1, threshold: 10_880_000 },
  ])("uses both configured floors at $minSavingsRatioBps bps", ({ threshold, ...settings }) => {
    expect(evaluateSnapCompactGateA({ ...base, ...settings, displacedTextTokens: 10_000_000 })).toMatchObject({
      eligible: threshold <= 10_000_000, minDisplacedTextTokens: threshold,
    });
  });

  test.each([1, 1088])("never admits expansion or break-even at T=%i", (displacedTextTokens) => {
    expect(evaluateSnapCompactGateA({ ...base, displacedTextTokens })).toMatchObject({
      eligible: false, reason: "insufficient-savings", savedTokens: displacedTextTokens - 1088,
    });
  });

  for (const [field, max] of Object.entries({
    displacedTextTokens: 10_000_000, tokensPerPage: 10_000_000, wrapperEstimatedTokens: 10_000_000,
    pageCount: 4, minSavingsTokens: 100_000, minSavingsRatioBps: 9999,
  })) {
    const bad = field === "wrapperEstimatedTokens" ? malformed : [0, ...malformed];
    test.each([...bad, max + 1])(`rejects ${field}=%s`, (value) => {
      expect(evaluateSnapCompactGateA({ ...base, [field]: value })).toEqual(invalid);
    });
  }

  for (const value of [...malformed, 10_000_001, "128", null, undefined]) {
    test(`default integer domain rejects ${value}`, () => {
      expect(assertSafeDomainInt(value)).toEqual({ ok: false, reason: "invalid-numeric" });
    });
  }
});

describe("non-evicting media budgets", () => {
  const MiB = 1_048_576;
  const profile = VISION_PROFILES[formatProfileTupleKey(codex)];
  const request: MediaBudgetInput = Object.freeze({
    profile, snapshotPageRawBytes: Object.freeze(Array(4).fill(MiB / 2)),
    existingUserImageRawBytes: MiB, existingUserImageBase64Bytes: 1_398_104, existingNonMediaRpcBytes: 0,
  });

  test("pads each snapshot separately and retains the existing 1 MiB photo", () => {
    expect(checkRequestMediaBudget(request)).toMatchObject({
      eligible: true, snapshotRawBytes: 2 * MiB, snapshotBase64Bytes: 2_796_208,
      totalRawBytes: 3 * MiB, totalBase64Bytes: 4_194_312,
    });
  });

  test.each([
    { change: { existingUserImageRawBytes: 26 * MiB, existingUserImageBase64Bytes: 36_350_636 }, reason: "request-raw-limit" },
    { change: { existingUserImageBase64Bytes: 27 * MiB - 2_796_207 }, reason: "request-base64-limit" },
    { change: { existingNonMediaRpcBytes: 38 * MiB - 4_194_311 }, reason: "rpc-frame-limit" },
    { change: { snapshotPageRawBytes: [MiB + 1], profile: { ...profile, maxPageBytes: 2 * MiB } }, reason: "page-limit" },
    { change: { profile: { ...profile, maxPageBytes: MiB / 2 - 1 } }, reason: "page-limit" },
    { change: { profile: { ...profile, maxTotalRawBytes: 2 * MiB - 1 } }, reason: "snapshot-raw-limit" },
    { change: { snapshotPageRawBytes: [1, 1, 1, 1, 1] }, reason: "invalid-numeric" },
    { change: { snapshotPageRawBytes: [] }, reason: "invalid-numeric" },
  ])("rejects %o rather than removing user images", ({ change, reason }) => {
    expect(checkRequestMediaBudget({ ...request, ...change })).toEqual({ eligible: false, reason });
  });

  test("permits exact page, snapshot, request and RPC ceilings", () => {
    expect(checkRequestMediaBudget({
      profile, snapshotPageRawBytes: [MiB, MiB, MiB, MiB], existingUserImageRawBytes: 14 * MiB,
      existingUserImageBase64Bytes: 27 * MiB - 5_592_416, existingNonMediaRpcBytes: 11 * MiB,
    })).toMatchObject({ eligible: true, totalRpcFrameBytes: 38 * MiB });
  });

  test.each(malformed)("rejects malformed byte counts and caps (%s)", (value) => {
    for (const change of [
      { snapshotPageRawBytes: [value] }, { existingUserImageRawBytes: value },
      { existingUserImageBase64Bytes: value }, { existingNonMediaRpcBytes: value },
      ...["maxPageBytes", "maxTotalRawBytes", "maxRequestMediaRawBytes", "maxRequestMediaBase64Bytes", "maxRpcFrameBytes"]
        .map((key) => ({ profile: { ...profile, [key]: value } })),
    ]) {
      expect(checkRequestMediaBudget({ ...request, ...change })).toEqual(invalid);
    }
  });
});
