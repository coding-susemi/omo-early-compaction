import { describe, expect, test } from "bun:test";
import { DEFAULT_SNAPCOMPACT_CONFIG, parseSnapCompactConfig } from "../src/snapcompact/config";
import type { SnapCompactConfig } from "../src/snapcompact/config";
import { DEFAULT_V2_CONFIG, parseV2FeatureConfig } from "../src/feature-config";
import { resolveExtensionConfig } from "../src/extension";

const PROFILE_A = "opencode-go/deepseek-v4.1-flash@openai-completions#snap-v1";
const PROFILE_B = "chatgpt-subscription/gpt-6.3-astra@openai-codex-responses#snap-v1";

function okConfig(raw: unknown): Readonly<SnapCompactConfig> {
  const result = parseSnapCompactConfig(raw);
  if (!result.ok) throw new Error(`expected valid config, got: ${result.issues.join("; ")}`);
  return result.config;
}

function failIssues(raw: unknown): readonly string[] {
  const result = parseSnapCompactConfig(raw);
  if (result.ok) throw new Error("expected invalid config");
  return result.issues;
}

describe("DEFAULT_SNAPCOMPACT_CONFIG", () => {
  test("is an opt-in text default with frozen profiles", () => {
    expect(DEFAULT_SNAPCOMPACT_CONFIG).toEqual({
      mode: "text", maxPages: 4, maxPageBytes: 1_048_576, maxTotalBytes: 4_194_304,
      minSavingsTokens: 128, minSavingsRatioBps: 1000, fontPreset: "snap-v1",
      allowStatefulDirectProviders: false, enabledProfiles: [],
    });
    expect(Object.isFrozen(DEFAULT_SNAPCOMPACT_CONFIG)).toBe(true);
    expect(Object.isFrozen(DEFAULT_SNAPCOMPACT_CONFIG.enabledProfiles)).toBe(true);
    expect("pythonPath" in DEFAULT_SNAPCOMPACT_CONFIG).toBe(false);
  });
});

describe("parseSnapCompactConfig valid input", () => {
  test("an empty object returns the frozen defaults", () => {
    const config = okConfig({});
    expect(config).toEqual(DEFAULT_SNAPCOMPACT_CONFIG);
    expect(Object.isFrozen(config)).toBe(true);
    expect(Object.isFrozen(config.enabledProfiles)).toBe(true);
  });

  test("a full valid payload is preserved and frozen without sharing input arrays", () => {
    const profiles = [PROFILE_A, PROFILE_B];
    const config = okConfig({
      mode: "hybrid", maxPages: 2, maxPageBytes: 131_072, maxTotalBytes: 262_144,
      minSavingsTokens: 256, minSavingsRatioBps: 2_500, fontPreset: "snap-v1-compact",
      pythonPath: "C:/Python/python.exe", allowStatefulDirectProviders: true, enabledProfiles: profiles,
    });
    expect(config).toEqual({
      mode: "hybrid", maxPages: 2, maxPageBytes: 131_072, maxTotalBytes: 262_144,
      minSavingsTokens: 256, minSavingsRatioBps: 2_500, fontPreset: "snap-v1-compact",
      pythonPath: "C:/Python/python.exe", allowStatefulDirectProviders: true,
      enabledProfiles: [PROFILE_A, PROFILE_B],
    });
    expect(Object.isFrozen(config)).toBe(true);
    expect(Object.isFrozen(config.enabledProfiles)).toBe(true);
    profiles.push("mutated-after-parse");
    expect(config.enabledProfiles).toEqual([PROFILE_A, PROFILE_B]);
  });

  test("a partial payload merges over defaults and omits pythonPath", () => {
    const config = okConfig({ mode: "snapcompact", maxPages: 1 });
    expect(config).toEqual({ ...DEFAULT_SNAPCOMPACT_CONFIG, mode: "snapcompact", maxPages: 1 });
    expect("pythonPath" in config).toBe(false);
  });

  test("numeric boundaries, null-proto objects, and every mode/font preset are accepted", () => {
    for (const mode of ["text", "snapcompact", "hybrid"] as const) expect(okConfig({ mode }).mode).toBe(mode);
    for (const fontPreset of ["snap-v1", "snap-v1-compact"] as const) {
      expect(okConfig({ fontPreset }).fontPreset).toBe(fontPreset);
    }
    for (const raw of [
      { maxPages: 1 }, { maxPages: 4 }, { maxPageBytes: 65_536, maxTotalBytes: 65_536 },
      { maxPageBytes: 1_048_576, maxTotalBytes: 4_194_304 }, { minSavingsTokens: 1 },
      { minSavingsTokens: 100_000 }, { minSavingsRatioBps: 1 }, { minSavingsRatioBps: 9_999 },
      { enabledProfiles: [] }, { pythonPath: "/usr/bin/python3" }, { allowStatefulDirectProviders: true },
      { pythonPath: "C:/Program Files/~py/python.exe" }, { enabledProfiles: [`${PROFILE_A}~1\u00a0x`] },
    ]) {
      const parsed = okConfig(raw);
      expect(parsed).toEqual({ ...DEFAULT_SNAPCOMPACT_CONFIG, ...raw });
      expect(Object.isFrozen(parsed)).toBe(true);
    }
    const nullProto = Object.assign(Object.create(null) as Record<string, unknown>, { mode: "hybrid", maxPages: 3 });
    expect(okConfig(nullProto)).toEqual({ ...DEFAULT_SNAPCOMPACT_CONFIG, mode: "hybrid", maxPages: 3 });
  });
});

describe("parseSnapCompactConfig rejects malformed input", () => {
  test("non-objects and non-plain objects are rejected", () => {
    for (const raw of [null, undefined, [], "snapcompact", 7, true, new Date(), new Map()]) {
      expect(failIssues(raw)).toEqual(["v2.snapcompact: expected an object"]);
    }
  });

  test("invalid mode and fontPreset are rejected", () => {
    for (const mode of ["vision", "TEXT", "", 1, null, true]) {
      expect(failIssues({ mode })).toContain("v2.snapcompact.mode: expected text, snapcompact, or hybrid");
    }
    for (const fontPreset of ["snap-v2", "", 1, null]) {
      expect(failIssues({ fontPreset })).toContain("v2.snapcompact.fontPreset: expected snap-v1 or snap-v1-compact");
    }
  });

  test("out-of-range, non-integer, and non-finite numbers are rejected", () => {
    const integerCases: readonly { field: string; min: number; max: number; values: readonly unknown[] }[] = [
      { field: "maxPages", min: 1, max: 4, values: [0, 5, -1, 1.5, NaN, Infinity, -Infinity, 1e20, "4", null] },
      { field: "maxPageBytes", min: 65_536, max: 1_048_576, values: [65_535, 1_048_577, 0, -1, 1.5, NaN, Infinity, -Infinity, 1e20, "65536"] },
      { field: "maxTotalBytes", min: 65_536, max: 4_194_304, values: [65_535, 4_194_305, 0, -1, 1.5, NaN, Infinity, -Infinity, 1e20, "65536"] },
      { field: "minSavingsTokens", min: 1, max: 100_000, values: [0, 100_001, -1, 1.5, NaN, Infinity, -Infinity, 1e20, "128"] },
      { field: "minSavingsRatioBps", min: 1, max: 9_999, values: [0, 10_000, -1, 1.5, NaN, Infinity, -Infinity, 1e20, "1000"] },
    ];
    for (const { field, min, max, values } of integerCases) {
      for (const value of values) {
        expect(failIssues({ [field]: value })).toContain(
          `v2.snapcompact.${field}: expected an integer in [${min}, ${max}]`,
        );
      }
    }
  });

  test("maxTotalBytes below maxPageBytes is rejected", () => {
    for (const raw of [
      { maxPageBytes: 1_048_576, maxTotalBytes: 65_536 }, { maxTotalBytes: 65_536 },
      { maxPageBytes: 131_072, maxTotalBytes: 131_071 },
    ]) expect(failIssues(raw)).toContain("v2.snapcompact.maxTotalBytes: expected >= maxPageBytes");
  });

  test("enabledProfiles rejects wildcards, empty strings, control chars, non-strings, and non-arrays", () => {
    for (const enabledProfiles of ["*", "profile", null, {}]) {
      expect(failIssues({ enabledProfiles })).toEqual([
        "v2.snapcompact.enabledProfiles: expected an array of exact profile strings",
      ]);
    }
    for (const enabledProfiles of [["*"], ["*", "*"], ["opencode-go/*"], [PROFILE_A, "a*b"]]) {
      expect(failIssues({ enabledProfiles })).toEqual([
        "v2.snapcompact.enabledProfiles: wildcard entries are not allowed",
      ]);
    }
    for (const enabledProfiles of [[""], ["   "], [1], [null], [`${PROFILE_A}\n`], [`${PROFILE_A}\0`]]) {
      expect(failIssues({ enabledProfiles })).toEqual([
        "v2.snapcompact.enabledProfiles: expected non-empty string entries",
      ]);
    }
  });

  test("pythonPath and allowStatefulDirectProviders reject wrong types and blank values", () => {
    for (const pythonPath of ["", "   ", "/usr/bin/python3\0bad", "/usr/bin/python3\nbad", 123, null, {}, []]) {
      expect(failIssues({ pythonPath })).toContain("v2.snapcompact.pythonPath: expected a non-empty string");
    }
    for (const allowStatefulDirectProviders of ["false", 0, 1, null, {}]) {
      expect(failIssues({ allowStatefulDirectProviders })).toContain(
        "v2.snapcompact.allowStatefulDirectProviders: expected boolean",
      );
    }
  });

  test("pythonPath and enabledProfiles reject ASCII C0, DEL, and C1 control chars without raw echo", () => {
    const controlSamples = [
      "\0", "\x01", "\x07", "\t", "\n", "\x0b", "\x0c", "\r", "\x1b", "\x1b[31m", "\x1f", "\x7f", "\u0080", "\u0085", "\u009b", "\u009f",
    ] as const;
    for (const control of controlSamples) {
      expect(failIssues({ pythonPath: `/usr/bin/python3${control}RAW_PY` })).toEqual([
        "v2.snapcompact.pythonPath: expected a non-empty string",
      ]);
      expect(failIssues({ enabledProfiles: [`${PROFILE_A}${control}RAW_PROF`] })).toEqual([
        "v2.snapcompact.enabledProfiles: expected non-empty string entries",
      ]);
    }
  });

  test("unknown keys fail closed without echoing untrusted values or key names", () => {
    const issues = failIssues({
      mode: "UNTRUSTED_MODE_VALUE", maxPages: "UNTRUSTED_PAGES", pythonPath: "UNTRUSTED_PATH\n",
      enabledProfiles: ["UNTRUSTED_PROFILE*"], extraUntrustedKey: "UNTRUSTED_EXTRA", secondKey: 1,
    });
    const joined = issues.join("; ");
    expect(issues.filter((issue) => issue === "v2.snapcompact: unknown key")).toHaveLength(1);
    for (const leaked of [
      "UNTRUSTED_MODE_VALUE", "UNTRUSTED_PAGES", "UNTRUSTED_PATH",
      "UNTRUSTED_PROFILE", "UNTRUSTED_EXTRA", "extraUntrustedKey", "secondKey",
    ]) expect(joined).not.toContain(leaked);
  });

  test("prototype-pollution keys and inherited fields cannot opt in", () => {
    const polluted: unknown = JSON.parse('{"__proto__":{"mode":"snapcompact"},"maxPages":2}');
    expect(failIssues(polluted)).toContain("v2.snapcompact: unknown key");
    const nonEnumProto = Object.defineProperty({}, "__proto__", { value: { mode: "snapcompact" }, enumerable: false });
    expect(failIssues(nonEnumProto)).toEqual(["v2.snapcompact: unknown key"]);
    expect(failIssues({ [Symbol("hidden")]: 1 })).toEqual(["v2.snapcompact: unknown key"]);
    const inherited: Record<string, unknown> = Object.create({ mode: "hybrid" });
    inherited.maxPages = 2;
    expect(failIssues(inherited)).toEqual(["v2.snapcompact: expected an object"]);
  });
});

describe("parseV2FeatureConfig snapcompact wiring", () => {
  test("absent or inherited snapcompact is not attached and preserves DEFAULT_V2_CONFIG", () => {
    const inheritedV2: Record<string, unknown> = Object.create({ snapcompact: { mode: "snapcompact" } });
    for (const raw of [
      { schema: 1 }, { schema: 1, v2: {} }, { schema: 1, v2: { snapcompact: undefined } },
      { schema: 1, v2: { observation: { mode: "summary" } } }, { schema: 1, v2: inheritedV2 },
    ]) {
      const result = parseV2FeatureConfig(raw);
      expect(result.v2Issues).toEqual([]);
      expect(result.configIssue).toBeUndefined();
      expect("snapcompact" in result.config).toBe(false);
    }
    expect(parseV2FeatureConfig({ schema: 1, v2: {} }).config).toEqual(DEFAULT_V2_CONFIG);
    expect("snapcompact" in DEFAULT_V2_CONFIG).toBe(false);
    expect(Object.isFrozen(DEFAULT_V2_CONFIG)).toBe(true);
  });

  test("valid snapcompact attaches a frozen config alongside valid siblings", () => {
    const result = parseV2FeatureConfig({
      schema: 1,
      v2: { snapcompact: { mode: "hybrid", maxPages: 2, enabledProfiles: [PROFILE_A] }, trajectory: "patch" },
    });
    expect(result.v2Issues).toEqual([]);
    expect(result.configIssue).toBeUndefined();
    expect(result.config.trajectory).toBe("patch");
    expect(result.config.snapcompact).toEqual({
      ...DEFAULT_SNAPCOMPACT_CONFIG, mode: "hybrid", maxPages: 2, enabledProfiles: [PROFILE_A],
    });
    expect(Object.isFrozen(result.config.snapcompact)).toBe(true);
    expect(Object.isFrozen(result.config.snapcompact?.enabledProfiles)).toBe(true);
  });

  test("invalid snapcompact is omitted, reported in v2Issues, and marks the config invalid", () => {
    const badSnapcompacts: readonly unknown[] = [
      { mode: "vision" }, { maxPages: 9 }, { maxPages: 0 }, { maxPages: -1 }, { maxPages: 1.5 },
      { maxPages: NaN }, { maxPages: Infinity }, { maxPages: -Infinity }, { maxPages: 1e20 },
      { maxPageBytes: 1_048_577 }, { maxTotalBytes: 65_536 },
      { maxPageBytes: 1_048_576, maxTotalBytes: 65_536 }, { minSavingsTokens: 0 },
      { minSavingsRatioBps: 10_000 }, { fontPreset: "snap-v2" }, { enabledProfiles: ["*"] },
      { extra: true }, { pythonPath: "   " }, { allowStatefulDirectProviders: "yes" },
      { pythonPath: "/usr/bin/python3\x1b[31m" }, { enabledProfiles: [`${PROFILE_A}\x07`] },
      { enabledProfiles: [`${PROFILE_A}\u009b`] },
      null, "bad", [], 7,
    ];
    const defaultSnapshot = JSON.stringify(DEFAULT_V2_CONFIG);
    for (const snapcompact of badSnapcompacts) {
      const result = parseV2FeatureConfig({ schema: 1, v2: { snapcompact, trajectory: "patch" } });
      expect(result.v2Issues.length).toBeGreaterThan(0);
      expect(result.configIssue).toBe(result.v2Issues.join("; "));
      expect(result.config.snapcompact).toBeUndefined();
      expect("snapcompact" in result.config).toBe(false);
      expect(result.config.trajectory).toBe("patch");

      const resolved = resolveExtensionConfig({ schema: 1, mode: "notes", v2: { snapcompact } });
      expect(resolved.configIssue).toBe("invalid");
      expect(resolved.v2?.snapcompact).toBeUndefined();
      expect(resolved.v2Issues?.length).toBeGreaterThan(0);
    }
    expect(JSON.stringify(DEFAULT_V2_CONFIG)).toBe(defaultSnapshot);
    expect("snapcompact" in DEFAULT_V2_CONFIG).toBe(false);
    expect(Object.isFrozen(DEFAULT_V2_CONFIG)).toBe(true);
  });
});
