import { describe, expect, test } from "bun:test";
import {
  DEFAULT_V2_CONFIG,
  V2_RECOMMENDED_CONFIG,
  parseV2FeatureConfig,
} from "../src/feature-config";

describe("v2 feature config presets", () => {
  test("DEFAULT_V2_CONFIG preserves legacy defaults", () => {
    expect(DEFAULT_V2_CONFIG).toEqual({
      fastModel: undefined,
      enforcePositiveReduction: false,
      observation: {
        mode: "off",
        minChars: 2_400,
        recentTurns: 2,
        recentMinTokens: 8_192,
        stageAMaskRatio: 0.55,
        batchMinSavingsTokens: 4_096,
      },
      convergence: { enabled: false, maxLlmCalls: 6, allowLevel3Fallback: true },
      manifestVersion: 2,
      trajectory: "off",
      archive: {
        enabled: false,
        maxBlobBytes: 2 * 1024 * 1024,
        maxSessionBytes: 32 * 1024 * 1024,
        maxBlobs: 500,
        retentionDays: 14,
      },
      cacheScheduling: {
        deferBoundaryWhileWarm: false,
        warmBoundaryMaxDeferMs: 360_000,
        inBandSummary: false,
      },
    });
    expect(DEFAULT_V2_CONFIG.fastModel).toBeUndefined();
    expect(Object.isFrozen(DEFAULT_V2_CONFIG)).toBe(true);
  });

  test("V2_RECOMMENDED_CONFIG enables the v2 feature set", () => {
    expect(V2_RECOMMENDED_CONFIG).toEqual({
      fastModel: undefined,
      enforcePositiveReduction: true,
      observation: {
        mode: "summary",
        minChars: 2_400,
        recentTurns: 2,
        recentMinTokens: 8_192,
        stageAMaskRatio: 0.55,
        batchMinSavingsTokens: 4_096,
      },
      convergence: { enabled: true, maxLlmCalls: 6, allowLevel3Fallback: true },
      manifestVersion: 3,
      trajectory: "patch",
      archive: {
        enabled: true,
        maxBlobBytes: 2 * 1024 * 1024,
        maxSessionBytes: 32 * 1024 * 1024,
        maxBlobs: 500,
        retentionDays: 14,
      },
      cacheScheduling: {
        deferBoundaryWhileWarm: true,
        warmBoundaryMaxDeferMs: 360_000,
        inBandSummary: false,
      },
    });
  });
});

describe("parseV2FeatureConfig defaults", () => {
  test("absent v2 returns legacy defaults with no issues", () => {
    const result = parseV2FeatureConfig({ schema: 1, mode: "notes", manifest: true, policy: {} });
    expect(result.config).toEqual(DEFAULT_V2_CONFIG);
    expect(result.v2Issues).toEqual([]);
    expect(result.configIssue).toBeUndefined();
  });

  test("non-object raw input is treated as absent v2", () => {
    for (const raw of [undefined, null, "text", 42, []]) {
      const result = parseV2FeatureConfig(raw);
      expect(result.config).toEqual(DEFAULT_V2_CONFIG);
      expect(result.v2Issues).toEqual([]);
      expect(result.configIssue).toBeUndefined();
    }
  });

  test("empty v2 object returns defaults with no issues", () => {
    const result = parseV2FeatureConfig({ schema: 1, v2: {} });
    expect(result.config).toEqual(DEFAULT_V2_CONFIG);
    expect(result.v2Issues).toEqual([]);
    expect(result.configIssue).toBeUndefined();
  });

  test("parsed config is a fresh copy and leaves input and defaults untouched", () => {
    const raw = Object.freeze({
      schema: 1,
      v2: Object.freeze({
        observation: Object.freeze({ mode: "summary" }),
        convergence: Object.freeze({ enabled: true }),
      }),
    });
    const result = parseV2FeatureConfig(raw);
    expect(result.config.observation.mode).toBe("summary");
    expect(result.config.convergence.enabled).toBe(true);
    result.config.observation.mode = "hybrid";
    result.config.archive.maxBlobs = 1;
    expect(DEFAULT_V2_CONFIG.observation.mode).toBe("off");
    expect(DEFAULT_V2_CONFIG.archive.maxBlobs).toBe(500);
  });
});

describe("parseV2FeatureConfig valid configs", () => {
  test("full valid v2 config parses to the recommended preset with zero issues", () => {
    const result = parseV2FeatureConfig({
      schema: 1,
      mode: "notes",
      manifest: false,
      policy: {},
      v2: V2_RECOMMENDED_CONFIG,
    });
    expect(result.config).toEqual(V2_RECOMMENDED_CONFIG);
    expect(result.v2Issues).toEqual([]);
    expect(result.configIssue).toBeUndefined();
  });

  test("valid fastModel and partial overrides merge over defaults", () => {
    const result = parseV2FeatureConfig({
      schema: 1,
      v2: {
        fastModel: { provider: "anthropic", modelId: "claude-haiku" },
        observation: { mode: "hybrid", minChars: 1_024 },
        manifestVersion: 3,
      },
    });
    expect(result.v2Issues).toEqual([]);
    expect(result.configIssue).toBeUndefined();
    expect(result.config.fastModel).toEqual({ provider: "anthropic", modelId: "claude-haiku" });
    expect(result.config.observation).toEqual({
      mode: "hybrid",
      minChars: 1_024,
      recentTurns: 2,
      recentMinTokens: 8_192,
      stageAMaskRatio: 0.55,
      batchMinSavingsTokens: 4_096,
    });
    expect(result.config.manifestVersion).toBe(3);
    expect(result.config.convergence).toEqual(DEFAULT_V2_CONFIG.convergence);
    expect(result.config.trajectory).toBe("off");
  });

  test("boundary values are accepted", () => {
    const result = parseV2FeatureConfig({
      schema: 1,
      v2: {
        convergence: { enabled: true, maxLlmCalls: 1, allowLevel3Fallback: false },
        observation: { stageAMaskRatio: 1, minChars: 0 },
        cacheScheduling: { deferBoundaryWhileWarm: true, warmBoundaryMaxDeferMs: 0, inBandSummary: true },
        archive: { retentionDays: 1, maxBlobs: 1 },
      },
    });
    expect(result.v2Issues).toEqual([]);
    expect(result.config.convergence.maxLlmCalls).toBe(1);
    expect(result.config.convergence.allowLevel3Fallback).toBe(false);
    expect(result.config.observation.stageAMaskRatio).toBe(1);
    expect(result.config.observation.minChars).toBe(0);
    expect(result.config.cacheScheduling).toEqual({
      deferBoundaryWhileWarm: true,
      warmBoundaryMaxDeferMs: 0,
      inBandSummary: true,
    });
    expect(result.config.archive.retentionDays).toBe(1);
    expect(result.config.archive.maxBlobs).toBe(1);
  });
});

describe("parseV2FeatureConfig fail-closed validation", () => {
  test("non-object v2 returns defaults with an issue", () => {
    for (const v2 of [null, [], "bad", 7, true]) {
      const result = parseV2FeatureConfig({ schema: 1, v2 });
      expect(result.config).toEqual(DEFAULT_V2_CONFIG);
      expect(result.v2Issues.length).toBeGreaterThan(0);
      expect(result.configIssue).toBe(result.v2Issues.join("; "));
    }
  });

  test("invalid convergence maxLlmCalls disables only convergence", () => {
    for (const maxLlmCalls of [99, 0, -1, 6.5, "3"]) {
      const result = parseV2FeatureConfig({
        schema: 1,
        v2: {
          observation: { mode: "summary" },
          convergence: { enabled: true, maxLlmCalls },
          manifestVersion: 3,
          archive: { enabled: true },
        },
      });
      expect(result.config.convergence).toEqual(DEFAULT_V2_CONFIG.convergence);
      expect(result.config.observation.mode).toBe("summary");
      expect(result.config.manifestVersion).toBe(3);
      expect(result.config.archive.enabled).toBe(true);
      expect(result.v2Issues.some((issue) => issue.includes("maxLlmCalls"))).toBe(true);
      expect(result.configIssue).toBeDefined();
    }
  });

  test("invalid observation mode disables only observation", () => {
    const result = parseV2FeatureConfig({
      schema: 1,
      v2: {
        observation: { mode: "live-unsafe", minChars: 500 },
        convergence: { enabled: true },
        archive: { enabled: true },
      },
    });
    expect(result.config.observation).toEqual(DEFAULT_V2_CONFIG.observation);
    expect(result.config.observation.mode).toBe("off");
    expect(result.config.convergence.enabled).toBe(true);
    expect(result.config.archive.enabled).toBe(true);
    expect(result.v2Issues.some((issue) => issue.includes("observation.mode"))).toBe(true);
    expect(result.configIssue).toBe(result.v2Issues.join("; "));
  });

  test("invalid observation sub-fields fail the whole observation feature closed", () => {
    const result = parseV2FeatureConfig({
      schema: 1,
      v2: {
        observation: {
          mode: "summary",
          minChars: -1,
          timezone: "utc",
        },
        trajectory: "shadow",
      },
    });
    expect(result.config.observation).toEqual(DEFAULT_V2_CONFIG.observation);
    expect(result.config.trajectory).toBe("shadow");
    expect(result.v2Issues.some((issue) => issue.includes("observation.minChars"))).toBe(true);
    expect(result.v2Issues.some((issue) => issue.includes("observation.timezone"))).toBe(true);
    expect(result.configIssue).toBeDefined();
  });

  test("invalid fastModel values disable only fastModel", () => {
    for (const fastModel of [
      "bare",
      null,
      [],
      { provider: "openai" },
      { provider: "openai", modelId: 7 },
      { provider: "  ", modelId: "m" },
      { provider: "openai", modelId: "m", extra: true },
    ]) {
      const result = parseV2FeatureConfig({
        schema: 1,
        v2: { fastModel, trajectory: "patch", manifestVersion: 3 },
      });
      expect(result.config.fastModel).toBeUndefined();
      expect(result.config.trajectory).toBe("patch");
      expect(result.config.manifestVersion).toBe(3);
      expect(result.v2Issues.length).toBeGreaterThan(0);
      expect(result.v2Issues.every((issue) => issue.includes("fastModel"))).toBe(true);
      expect(result.configIssue).toBeDefined();
    }
  });

  test("invalid archive maxBlobs <= 0 disables only archive", () => {
    for (const maxBlobs of [0, -5, 1.5, "10"]) {
      const result = parseV2FeatureConfig({
        schema: 1,
        v2: {
          observation: { mode: "hybrid" },
          archive: { enabled: true, maxBlobs, retentionDays: 30 },
          trajectory: "patch",
        },
      });
      expect(result.config.archive).toEqual(DEFAULT_V2_CONFIG.archive);
      expect(result.config.archive.enabled).toBe(false);
      expect(result.config.observation.mode).toBe("hybrid");
      expect(result.config.trajectory).toBe("patch");
      expect(result.v2Issues.some((issue) => issue.includes("archive.maxBlobs"))).toBe(true);
      expect(result.configIssue).toBe(result.v2Issues.join("; "));
    }
  });

  test("invalid scalar fields fall back individually while valid siblings stay", () => {
    const result = parseV2FeatureConfig({
      schema: 1,
      v2: {
        enforcePositiveReduction: "yes",
        manifestVersion: 4,
        trajectory: "fast",
        cacheScheduling: { deferBoundaryWhileWarm: true, warmBoundaryMaxDeferMs: -1, inBandSummary: "no" },
        convergence: { enabled: true, maxLlmCalls: 6 },
      },
    });
    expect(result.config.enforcePositiveReduction).toBe(false);
    expect(result.config.manifestVersion).toBe(2);
    expect(result.config.trajectory).toBe("off");
    expect(result.config.cacheScheduling).toEqual(DEFAULT_V2_CONFIG.cacheScheduling);
    expect(result.config.convergence).toEqual({ enabled: true, maxLlmCalls: 6, allowLevel3Fallback: true });
    expect(result.v2Issues.length).toBe(5);
    expect(result.configIssue).toBe(result.v2Issues.join("; "));
  });

  test("multiple invalid features disable independently and report every issue", () => {
    const result = parseV2FeatureConfig({
      schema: 1,
      v2: {
        observation: { mode: "live-unsafe" },
        archive: { maxBlobs: -5 },
        convergence: { enabled: true },
        manifestVersion: 3,
      },
    });
    expect(result.config.observation).toEqual(DEFAULT_V2_CONFIG.observation);
    expect(result.config.archive).toEqual(DEFAULT_V2_CONFIG.archive);
    expect(result.config.convergence.enabled).toBe(true);
    expect(result.config.manifestVersion).toBe(3);
    expect(result.v2Issues).toEqual([
      "v2.observation.mode: expected off, summary, or hybrid",
      "v2.archive.maxBlobs: expected a positive integer",
    ]);
    expect(result.configIssue).toBe(result.v2Issues.join("; "));
  });

  test("unknown keys are reported without discarding valid fields", () => {
    const result = parseV2FeatureConfig({
      schema: 1,
      v2: {
        unknownRoot: true,
        trajectory: "patch",
        observation: { mode: "summary", unknownNested: 1 },
      },
    });
    expect(result.config.trajectory).toBe("patch");
    expect(result.config.observation).toEqual(DEFAULT_V2_CONFIG.observation);
    expect(result.v2Issues).toEqual([
      "v2.unknownRoot: unknown key",
      "v2.observation.unknownNested: unknown key",
    ]);
    expect(result.configIssue).toBe(result.v2Issues.join("; "));
  });
});
