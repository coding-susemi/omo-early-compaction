// allow: SIZE_OK — Todo 6 disjoint write scope confines all Stage 0 PoC corpus, CLI, matrix, cache-prefix, transport, CER/negation, mixed-01/e2e, and Gate A tests to this single test file.
import { describe, expect, spyOn, test } from "bun:test";
import { spawnSync } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";

import { ModelRegistry } from "@code-yeongyu/senpi";
import type { AssistantMessage } from "@earendil-works/pi-ai";

import { partitionForSnapCompact } from "../src/snapcompact/plan";
import { evaluateSnapCompactGateA } from "../src/snapcompact/profiles";
import { redactForSnapshot } from "../src/snapcompact/store";
import {
  POC_CATEGORIES, POC_CORPUS_SCHEMA, buildLiveCallMatrix, computeCharErrorRate,
  evaluateTupleGate, executeLiveMatrix, loadAndValidateCorpus, parsePocArgs,
  prepareLiveRequest, resolveModelTransport, runOfflineBenchmark, scoreLiveCallResponse,
  summarizeLiveOutcomes, validateTargetTransport,
  type LiveCallOutcome, type PlannedLiveCall, type PocCorpus, type TupleCacheUsageRecord,
  type TupleDeltaUsageRecord, type TupleGateMetrics,
} from "../qa/snapcompact-poc";

const CORPUS_PATH = path.resolve("qa/fixtures/snapcompact-poc/corpus.json");

function loadCorpus(): PocCorpus {
  const res = loadAndValidateCorpus(CORPUS_PATH);
  if (!res.ok) throw new Error(res.error);
  return res.corpus;
}

describe("Stage 0 PoC corpus schema and hygiene", () => {
  test("contains 60 redacted 1-4 page fixtures (6 categories x 10) with verbatim ground truth and canaries", () => {
    const corpus = loadCorpus();
    expect(corpus.schema).toBe(POC_CORPUS_SCHEMA);
    expect(corpus.fixtureCount).toBe(60);
    expect(corpus.fixtures).toHaveLength(60);

    const byCategory = Object.fromEntries(
      POC_CATEGORIES.map((cat) => [cat, corpus.fixtures.filter((f) => f.category === cat).length]),
    );
    expect(byCategory).toEqual({
      "korean-negation": 10, "typescript-code": 10, "escaped-json": 10,
      "windows-unc-paths": 10, "sha256-digests": 10, mixed: 10,
    });

    const mixed10 = corpus.fixtures.find((f) => f.id === "mixed-10");
    expect(mixed10?.expectedPages).toBe(4);
    expect(mixed10?.expectedRowsSnapV1).toBe(192);

    for (const fixture of corpus.fixtures) {
      expect(fixture.expectedPages).toBeGreaterThanOrEqual(1);
      expect(fixture.expectedPages).toBeLessThanOrEqual(4);
      const red = redactForSnapshot(fixture.text);
      expect(red).toMatchObject({ ok: true, redactedCount: 0 });
      const partV1 = partitionForSnapCompact({ mode: "hybrid", layout: "snap-v1", canonicalSummary: fixture.canonicalSummary });
      expect(partV1.ok).toBe(true);
      if (partV1.ok) {
        expect(partV1.estimatedPages).toBe(fixture.expectedPages);
        expect(partV1.renderBody).toBe(fixture.text);
      }
      const allGroundTruth = [
        ...fixture.groundTruth.koreanNegations, ...fixture.groundTruth.windowsPaths,
        ...fixture.groundTruth.sha256Digests, ...fixture.groundTruth.codeSnippets, ...fixture.groundTruth.criticalLiterals,
      ];
      for (const item of allGroundTruth) expect(fixture.text).toContain(item);
    }

    expect(corpus.canaryNegatives.overflowFivePages.rowCount).toBe(193);
    expect(corpus.canaryNegatives.bidiControl.text).toContain("\u202e");
  });

  test("mixed fixtures for token-delta, cache-stability, and e2e-fidelity pass Gate A at <=1120 tokens/page on both layouts", () => {
    const corpus = loadCorpus();
    const mixed = corpus.fixtures.filter((f) => f.category === "mixed");
    const gatedFixtures = [mixed[1], mixed[2], mixed[3], mixed[4], mixed[5], mixed[6]];
    expect(gatedFixtures.map((f) => f?.id)).toEqual([
      "mixed-02", "mixed-03", "mixed-04", "mixed-05", "mixed-06", "mixed-07",
    ]);

    for (const fixture of gatedFixtures) {
      expect(fixture).toBeDefined();
      if (!fixture) continue;
      for (const layout of ["snap-v1", "snap-v1-compact"] as const) {
        const part = partitionForSnapCompact({
          mode: "hybrid",
          layout,
          canonicalSummary: fixture.canonicalSummary,
        });
        expect(part.ok).toBe(true);
        if (!part.ok) continue;
        for (const tokensPerPage of [1024, 1120]) {
          const gate = evaluateSnapCompactGateA({
            displacedTextTokens: part.displacedTextTokens,
            pageCount: part.estimatedPages,
            tokensPerPage,
            wrapperEstimatedTokens: part.wrapperEstimatedTokens,
          });
          expect(gate.eligible).toBe(true);
          if (gate.eligible) expect(gate.savedTokens).toBeGreaterThan(0);
        }
      }
    }
  });
});

describe("parsePocArgs pre-network guards", () => {
  test("defaults to --dry-run with 3 exact vision targets and maxCalls 60", () => {
    const parsed = parsePocArgs([]);
    expect(parsed.ok).toBe(true);
    if (!parsed.ok) return;
    expect(parsed.args.dryRun).toBe(true);
    expect(parsed.args.live).toBe(false);
    expect(parsed.args.maxCalls).toBe(60);
    expect(parsed.args.layout).toBe("snap-v1");
    expect(parsed.args.targets).toHaveLength(3);
  });

  test.each([
    { name: "max-calls 61", argv: ["--live", "--max-calls", "61"] },
    { name: "max-calls 0", argv: ["--live", "--max-calls", "0"] },
    { name: "max-calls -1", argv: ["--live", "--max-calls", "-1"] },
    { name: "max-calls NaN", argv: ["--live", "--max-calls", "NaN"] },
    { name: "max-calls float", argv: ["--live", "--max-calls", "12.5"] },
    { name: "wildcard target", argv: ["--targets", "opencode-go/*@openai-completions,a/b@c,d/e@f"] },
    { name: "text-only negative control in targets", argv: ["--targets", "opencode-go/deepseek-v4-pro@openai-completions,a/b@c,d/e@f"] },
    { name: "only two targets", argv: ["--targets", "a/b@c,d/e@f"] },
    { name: "duplicate targets", argv: ["--targets", "a/b@c,a/b@c,d/e@f"] },
    { name: "unknown layout", argv: ["--layout", "snap-v9"] },
    { name: "unknown flag", argv: ["--bogus-flag"] },
    { name: "conflicting modes", argv: ["--dry-run", "--live"] },
  ])("rejects invalid CLI args: $name", ({ argv }) => {
    expect(parsePocArgs(argv).ok).toBe(false);
  });

  test("CLI exits non-zero pre-network when --live --max-calls 61 is passed", () => {
    const proc = spawnSync("bun", ["run", "qa/snapcompact-poc.ts", "--live", "--max-calls", "61"], {
      cwd: process.cwd(),
      encoding: "utf8",
      timeout: 15_000,
      windowsHide: true,
    });
    expect(proc.status).not.toBe(0);
    expect(proc.stderr).toContain("--max-calls");
  });
});

describe("buildLiveCallMatrix", () => {
  test("produces exactly 55 disjoint single-purpose calls (54 across 3 targets + 1 deepseek-v4-pro control)", () => {
    const corpus = loadCorpus();
    const parsed = parsePocArgs([]);
    if (!parsed.ok) throw new Error(parsed.error);
    const matrix = buildLiveCallMatrix(parsed.args.targets, "snap-v1", corpus);

    expect(matrix.plannedLiveCalls).toBe(55);
    expect(matrix.calls).toHaveLength(55);
    expect(matrix.armCounts).toEqual({
      "ocr-image-only": 18, "token-delta": 18, "cache-stability": 12, "e2e-fidelity": 6, "negative-control": 1,
    });
    expect(new Set(matrix.calls.map((c) => c.callId)).size).toBe(55);

    const negCalls = matrix.calls.filter((c) => c.arm === "negative-control");
    expect(negCalls).toHaveLength(1);
    expect(negCalls[0]).toMatchObject({
      tupleKey: "opencode-go/deepseek-v4-pro@openai-completions#snap-v1",
      includeImages: false,
      expectZeroImages: true,
    });

    for (const tupleKey of matrix.targetTupleKeys) {
      const targetCalls = matrix.calls.filter((c) => c.tupleKey === tupleKey);
      expect(targetCalls).toHaveLength(18);
      const ocr = targetCalls.filter((c) => c.arm === "ocr-image-only");
      const delta = targetCalls.filter((c) => c.arm === "token-delta");
      const cache = targetCalls.filter((c) => c.arm === "cache-stability");
      const e2e = targetCalls.filter((c) => c.arm === "e2e-fidelity");

      expect(ocr.map((c) => c.category)).toEqual([...POC_CATEGORIES]);
      expect(ocr.every((c) => c.includeImages && !c.includeTextAnchor)).toBe(true);
      expect(delta.filter((c) => c.variant === "text-ec")).toHaveLength(3);
      expect(delta.filter((c) => c.variant === "snapcompact")).toHaveLength(3);
      expect(cache.map((c) => c.variant)).toEqual(["text-ec-cold", "text-ec-warm", "snapcompact-cold", "snapcompact-warm"]);
      expect(e2e).toHaveLength(2);

      const armFixtureSets = [
        new Set(ocr.map((c) => c.fixtureId)),
        new Set(delta.map((c) => c.fixtureId)),
        new Set(cache.map((c) => c.fixtureId)),
        new Set(e2e.map((c) => c.fixtureId)),
        new Set(negCalls.map((c) => c.fixtureId)),
      ];
      for (let i = 0; i < armFixtureSets.length; i += 1) {
        for (let j = i + 1; j < armFixtureSets.length; j += 1) {
          const overlap = [...(armFixtureSets[i] ?? [])].filter((id) => armFixtureSets[j]?.has(id));
          expect(overlap).toEqual([]);
        }
      }
    }
  });
});

describe("computeCharErrorRate and evaluateTupleGate", () => {
  test("computes normalized Levenshtein CER accurately on Korean and ASCII", () => {
    expect(computeCharErrorRate("절대 수정하지 마세요.\r\n", "절대 수정하지 마세요.\n")).toBe(0);
    expect(computeCharErrorRate("0123456789", "012345678X")).toBeCloseTo(0.1, 6);
    expect(computeCharErrorRate("파일을 수정하면 안 됩니다.", "파일을 수정하면 한 됩니다.")).toBeCloseTo(1 / 15, 6);
    expect(computeCharErrorRate("", "")).toBe(0);
    expect(computeCharErrorRate("", "extra")).toBe(1);
  });

  test("handles deterministic renderer soft-wraps and >/+ gutter prefixes without masking character edits", () => {
    const longLine = "[audit-01-001] policy=fail_closed_v1 check=negation_polarity_001 ref=step_01_001 expected=immutable mode=safe verified=true";
    const ref = `## 3. Progress\n[필수1] 절대 settings.json 파일을 직접 수정하지 마세요.\n${longLine}`;
    const wrappedHyp = "## 3. Progress\n[필수1] 절대 settings.json 파일을 직접 수정하지 마세요.\n[audit-01-001] policy=fail_closed_v1 check=negation_polarity_001 ref=step_01_001 expected=immutable mode=safe verified=\ntrue";
    const gutterHyp = [
      "> ## 3. Progress",
      "> [필수1] 절대 settings.json 파일을 직접 수정하지 마세요.",
      "> [audit-01-001] policy=fail_closed_v1 check=negation_polarity_001 ref=step_01_001 expected=immutable mode=safe verified=",
      "+ true",
    ].join("\n");
    const flippedHyp = gutterHyp.replace("수정하지 마세요.", "수정하세요.");

    expect(computeCharErrorRate(ref, wrappedHyp, { layout: "snap-v1" })).toBe(0);
    expect(computeCharErrorRate(ref, gutterHyp, { layout: "snap-v1" })).toBe(0);
    expect(computeCharErrorRate(ref, flippedHyp, { layout: "snap-v1" })).toBeGreaterThan(0);
  });

  const passingBoundary: TupleGateMetrics = {
    koreanCer: 0.005, koreanNegationRecall: 1.0, pathShaRecall: 1.0, codeJsonRecall: 0.99, e2eRecall: 1.0,
    medianTokenSavingsRatio: 0.2, expansionCount: 0, cacheHitDropPp: 5.0,
    renderP95PageMs: 250, renderP95JobMs: 1000, negativeControlImagesSent: 0,
  };

  test("returns PASS at the exact IS-2 boundary", () => {
    expect(evaluateTupleGate(passingBoundary)).toEqual({ verdict: "PASS", failedGates: [], missingMetrics: [] });
  });

  test.each([
    { name: "injected CER 0.8%", patch: { koreanCer: 0.008 }, expectedGate: "korean-cer" },
    { name: "korean negation polarity flip with CER <= 0.005", patch: { koreanCer: 0.001, koreanNegationRecall: 0.5 }, expectedGate: "korean-negation-recall" },
    { name: "path/SHA recall 0.99", patch: { pathShaRecall: 0.99 }, expectedGate: "path-sha-recall" },
    { name: "code/JSON recall 0.989", patch: { codeJsonRecall: 0.989 }, expectedGate: "code-json-recall" },
    { name: "e2e fidelity missing literal", patch: { e2eRecall: 0.8 }, expectedGate: "e2e-fidelity-recall" },
    { name: "median savings 0.19", patch: { medianTokenSavingsRatio: 0.19 }, expectedGate: "median-token-savings" },
    { name: "injected +50 token expansion", patch: { expansionCount: 1 }, expectedGate: "token-expansion" },
    { name: "cache hit drop 5.1pp", patch: { cacheHitDropPp: 5.1 }, expectedGate: "cache-hit-drop" },
    { name: "renderP95PageMs 251", patch: { renderP95PageMs: 251 }, expectedGate: "render-p95-page-ms" },
    { name: "renderP95JobMs 1001", patch: { renderP95JobMs: 1001 }, expectedGate: "render-p95-job-ms" },
    { name: "negative control image leak", patch: { negativeControlImagesSent: 1 }, expectedGate: "negative-control-image-leak" },
    { name: "NaN metric fails closed", patch: { koreanCer: Number.NaN }, expectedGate: "korean-cer" },
    { name: "NaN koreanNegationRecall fails closed", patch: { koreanNegationRecall: Number.NaN }, expectedGate: "korean-negation-recall" },
    { name: "NaN e2eRecall fails closed", patch: { e2eRecall: Number.NaN }, expectedGate: "e2e-fidelity-recall" },
  ])("returns FAIL on $name", ({ patch, expectedGate }) => {
    const res = evaluateTupleGate({ ...passingBoundary, ...patch });
    expect(res.verdict).toBe("FAIL");
    expect(res.failedGates).toEqual([expectedGate]);
  });

  test("returns INCONCLUSIVE when koreanNegationRecall, e2eRecall, or live arms are missing, and FAIL dominates", () => {
    const inconclusive = evaluateTupleGate({
      ...passingBoundary,
      koreanCer: null,
      koreanNegationRecall: null,
      e2eRecall: null,
      incompleteArms: ["ocr-image-only:rate-limited"],
    });
    expect(inconclusive).toEqual({
      verdict: "INCONCLUSIVE",
      failedGates: [],
      missingMetrics: ["korean-cer", "korean-negation-recall", "e2e-fidelity-recall", "ocr-image-only:rate-limited"],
    });

    const failDominates = evaluateTupleGate({
      ...passingBoundary, koreanCer: null, expansionCount: 1, incompleteArms: ["ocr-image-only:rate-limited"],
    });
    expect(failDominates.verdict).toBe("FAIL");
    expect(failDominates.failedGates).toEqual(["token-expansion"]);
  });
});

describe("cache-stability prefix invariance (Blocker 1)", () => {
  test("cold and warm requests share byte-identical prefix blocks (including every PNG) and differ only in trailing text block", async () => {
    const corpus = loadCorpus();
    const parsed = parsePocArgs([]);
    if (!parsed.ok) throw new Error(parsed.error);
    const matrix = buildLiveCallMatrix(parsed.args.targets, "snap-v1", corpus);
    const tupleKey = matrix.targetTupleKeys[0];
    if (!tupleKey) throw new Error("missing target tuple");
    const cacheCalls = matrix.calls.filter((c) => c.tupleKey === tupleKey && c.arm === "cache-stability");
    const fixtureById = new Map(corpus.fixtures.map((f) => [f.id, f]));

    const snapColdCall = cacheCalls.find((c) => c.variant === "snapcompact-cold");
    const snapWarmCall = cacheCalls.find((c) => c.variant === "snapcompact-warm");
    const textColdCall = cacheCalls.find((c) => c.variant === "text-ec-cold");
    const textWarmCall = cacheCalls.find((c) => c.variant === "text-ec-warm");
    if (!snapColdCall || !snapWarmCall || !textColdCall || !textWarmCall) {
      throw new Error("missing cache-stability calls");
    }
    const fixture = fixtureById.get(snapColdCall.fixtureId);
    if (!fixture) throw new Error("missing cache fixture");

    const snapCold = await prepareLiveRequest(snapColdCall, fixture, undefined);
    const snapWarm = await prepareLiveRequest(snapWarmCall, fixture, undefined);
    expect("error" in snapCold).toBe(false);
    expect("error" in snapWarm).toBe(false);
    if ("error" in snapCold || "error" in snapWarm) return;

    const coldMsg = snapCold.context.messages[0];
    const warmMsg = snapWarm.context.messages[0];
    if (!coldMsg || !warmMsg || !Array.isArray(coldMsg.content) || !Array.isArray(warmMsg.content)) {
      throw new Error("expected array content blocks");
    }
    expect(snapCold.context.systemPrompt).toBe(snapWarm.context.systemPrompt);
    expect(coldMsg.content.length).toBe(warmMsg.content.length);
    expect(coldMsg.content).toHaveLength(fixture.expectedPages + 2);
    expect(coldMsg.content[0]?.type).toBe("text");
    expect(coldMsg.content.slice(1, -1).every((b) => b.type === "image")).toBe(true);
    expect(coldMsg.content[coldMsg.content.length - 1]?.type).toBe("text");
    expect(warmMsg.content[warmMsg.content.length - 1]?.type).toBe("text");
    // Prefix [0..N-2] (textAnchor + all rendered PNG blocks) must be 100% byte-identical.
    expect(coldMsg.content.slice(0, -1)).toEqual(warmMsg.content.slice(0, -1));
    // Only the trailing turn suffix block after the images may differ.
    expect(coldMsg.content[coldMsg.content.length - 1]).not.toEqual(warmMsg.content[warmMsg.content.length - 1]);

    const textCold = await prepareLiveRequest(textColdCall, fixture, undefined);
    const textWarm = await prepareLiveRequest(textWarmCall, fixture, undefined);
    expect("error" in textCold).toBe(false);
    expect("error" in textWarm).toBe(false);
    if ("error" in textCold || "error" in textWarm) return;
    const tColdMsg = textCold.context.messages[0];
    const tWarmMsg = textWarm.context.messages[0];
    if (!tColdMsg || !tWarmMsg || !Array.isArray(tColdMsg.content) || !Array.isArray(tWarmMsg.content)) {
      throw new Error("expected array content blocks for text-ec");
    }
    expect(tColdMsg.content).toHaveLength(2);
    expect(tWarmMsg.content).toHaveLength(2);
    expect(tColdMsg.content[0]).toEqual(tWarmMsg.content[0]);
    expect(tColdMsg.content[1]).not.toEqual(tWarmMsg.content[1]);
  }, 30_000);
});

describe("transport validation and pre-network fail-closed guard (Blocker 2)", () => {
  test.each([
    {
      name: "opencode-go openai-completions matches",
      model: { provider: "opencode-go", id: "deepseek-v4.1-flash", api: "openai-completions" },
      target: { provider: "opencode-go", modelId: "deepseek-v4.1-flash", transport: "openai-completions" },
      expectedOk: true,
      resolved: "openai-completions",
    },
    {
      name: "chatgpt-subscription openai-codex-responses matches",
      model: { provider: "chatgpt-subscription", id: "gpt-6.3-astra", api: "openai-codex-responses" },
      target: { provider: "chatgpt-subscription", modelId: "gpt-6.3-astra", transport: "openai-codex-responses" },
      expectedOk: true,
      resolved: "openai-codex-responses",
    },
    {
      name: "dori-google registers api dori-agy which maps to dori-acp",
      model: { provider: "dori-google", id: "gemini-4-neon", api: "dori-agy" },
      target: { provider: "dori-google", modelId: "gemini-4-neon", transport: "dori-acp" },
      expectedOk: true,
      resolved: "dori-acp",
    },
    {
      name: "dori-codex registers api dori-codex-app-server which maps to dori-codex-rpc",
      model: { provider: "dori-codex", id: "gpt-6.3-astra", api: "dori-codex-app-server" },
      target: { provider: "dori-codex", modelId: "gpt-6.3-astra", transport: "dori-codex-rpc" },
      expectedOk: true,
      resolved: "dori-codex-rpc",
    },
    {
      name: "opencode-go wrong-transport fails closed",
      model: { provider: "opencode-go", id: "deepseek-v4.1-flash", api: "openai-completions" },
      target: { provider: "opencode-go", modelId: "deepseek-v4.1-flash", transport: "wrong-transport" },
      expectedOk: false,
      resolved: "openai-completions",
    },
    {
      name: "dori-google mismatched transport fails closed",
      model: { provider: "dori-google", id: "gemini-4-neon", api: "dori-agy" },
      target: { provider: "dori-google", modelId: "gemini-4-neon", transport: "openai-completions" },
      expectedOk: false,
      resolved: "dori-acp",
    },
    {
      name: "missing model api fails closed",
      model: { provider: "opencode-go", id: "deepseek-v4.1-flash" },
      target: { provider: "opencode-go", modelId: "deepseek-v4.1-flash", transport: "openai-completions" },
      expectedOk: false,
      resolved: undefined,
    },
  ])("$name", ({ model, target, expectedOk, resolved }) => {
    expect(resolveModelTransport(model, target.provider)).toBe(resolved);
    const res = validateTargetTransport(model, target);
    expect(res.ok).toBe(expectedOk);
    if (!res.ok) expect(res.reason).toBe("transport-mismatch");
  });

  test("executeLiveMatrix fails closed pre-network with transport-mismatch and 0 live calls", async () => {
    const corpus = loadCorpus();
    const parsed = parsePocArgs([
      "--live",
      "--max-calls",
      "54",
      "--targets",
      "opencode-go/deepseek-v4.1-flash@wrong-transport,chatgpt-subscription/gpt-6.3-astra@wrong-transport,dori-google/gemini-4-neon@wrong-transport",
    ]);
    if (!parsed.ok) throw new Error(parsed.error);
    const matrix = buildLiveCallMatrix(parsed.args.targets, "snap-v1", corpus);

    const fakeAgentDir = fs.mkdtempSync(path.join(os.tmpdir(), "piomo-poc-transport-test-"));
    const prevAgentDir = process.env.SENPI_AGENT_DIR;
    const prevDoriProfile = process.env.DORI_GOOGLE_PROFILE;
    try {
      const dummyCost = { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 };
      fs.writeFileSync(
        path.join(fakeAgentDir, "models.json"),
        JSON.stringify({
          providers: {
            "opencode-go": {
              baseUrl: "http://127.0.0.1:1",
              apiKey: "test-local-only",
              api: "openai-completions",
              models: [
                { id: "deepseek-v4.1-flash", name: "Flash", reasoning: false, input: ["text", "image"], contextWindow: 128000, maxTokens: 4096, cost: dummyCost },
              ],
            },
            "chatgpt-subscription": {
              baseUrl: "http://127.0.0.1:1",
              apiKey: "test-local-only",
              api: "openai-codex-responses",
              models: [
                { id: "gpt-6.3-astra", name: "Astra", reasoning: false, input: ["text", "image"], contextWindow: 128000, maxTokens: 4096, cost: dummyCost },
              ],
            },
            "dori-google": {
              baseUrl: "acp://local/dori",
              apiKey: "local-cli",
              api: "dori-agy",
              models: [
                { id: "gemini-4-neon", name: "Neon", reasoning: false, input: ["text", "image"], contextWindow: 128000, maxTokens: 4096, cost: dummyCost },
              ],
            },
          },
        }),
        "utf8",
      );
      fs.writeFileSync(path.join(fakeAgentDir, "auth.json"), "{}", "utf8");
      process.env.SENPI_AGENT_DIR = fakeAgentDir;
      process.env.DORI_GOOGLE_PROFILE = path.join(fakeAgentDir, "missing-dori-home");

      const result = await executeLiveMatrix({
        args: parsed.args,
        corpus,
        matrix,
        offlineLayout: { pageLatencyP95Ms: 100, jobLatencyP95Ms: 200 },
      });

      expect(result.liveCallsExecuted).toBe(0);
      for (const tupleKey of matrix.targetTupleKeys) {
        const tupleCalls = result.calls.filter((c) => c.tupleKey === tupleKey);
        expect(tupleCalls[0]).toMatchObject({ status: "unavailable", reason: "transport-mismatch" });
        expect(tupleCalls.slice(1).every((c) => c.status === "skipped")).toBe(true);
        const summary = result.tuples[tupleKey];
        expect(summary?.callsExecuted).toBe(0);
        expect(summary?.gate.verdict).toBe("INCONCLUSIVE");
        expect(summary?.gate.missingMetrics).toContain("ocr-image-only:transport-mismatch");
      }
    } finally {
      if (prevAgentDir === undefined) delete process.env.SENPI_AGENT_DIR;
      else process.env.SENPI_AGENT_DIR = prevAgentDir;
      if (prevDoriProfile === undefined) delete process.env.DORI_GOOGLE_PROFILE;
      else process.env.DORI_GOOGLE_PROFILE = prevDoriProfile;
      fs.rmSync(fakeAgentDir, { recursive: true, force: true });
    }
  });
});

describe("Korean negation recall, mixed-01 OCR, and e2e-fidelity gating (Blockers 3 & 4)", () => {
  function buildPassingTupleRun(corpus: PocCorpus, overrideResponses: Readonly<Record<string, string>> = {}) {
    const parsed = parsePocArgs([]);
    if (!parsed.ok) throw new Error(parsed.error);
    const target = parsed.args.targets[0];
    if (!target) throw new Error("missing target");
    const matrix = buildLiveCallMatrix(parsed.args.targets, "snap-v1", corpus);
    const tupleKey = matrix.targetTupleKeys[0];
    if (!tupleKey) throw new Error("missing tupleKey");
    const fixtureById = new Map(corpus.fixtures.map((f) => [f.id, f]));
    const tupleCalls = matrix.calls.filter((c) => c.tupleKey === tupleKey);

    const deltaUsage = new Map<string, TupleDeltaUsageRecord>();
    const cacheUsage = new Map<string, TupleCacheUsageRecord>();
    const outcomes: LiveCallOutcome[] = [];

    for (const call of tupleCalls) {
      const fixture = fixtureById.get(call.fixtureId);
      if (!fixture) throw new Error(`missing fixture ${call.fixtureId}`);
      const defaultOutput = call.arm === "ocr-image-only"
        ? fixture.text
        : call.arm === "e2e-fidelity"
          ? [
            ...fixture.groundTruth.criticalLiterals,
            ...fixture.groundTruth.koreanNegations,
            ...fixture.groundTruth.windowsPaths,
            ...fixture.groundTruth.sha256Digests,
          ].join("\n")
          : "OK";
      const output = overrideResponses[`${call.arm}:${call.fixtureId}`] ?? defaultOutput;
      const scores = scoreLiveCallResponse(call, fixture, output);
      if (call.arm === "token-delta") {
        const key = `${tupleKey}::${call.fixtureId}`;
        const rec = deltaUsage.get(key) ?? {};
        if (call.variant === "text-ec") rec.textTokens = 2000;
        else {
          rec.snapTokens = 1400;
          rec.pageCount = fixture.expectedPages;
          rec.anchorTokens = 100;
        }
        deltaUsage.set(key, rec);
      } else if (call.arm === "cache-stability") {
        const rec = cacheUsage.get(tupleKey) ?? {};
        if (call.variant === "text-ec-warm") rec.textWarm = 0.8;
        if (call.variant === "snapcompact-warm") rec.snapWarm = 0.78;
        cacheUsage.set(tupleKey, rec);
      }
      outcomes.push({
        callId: call.callId, seq: call.seq, tupleKey, arm: call.arm, variant: call.variant,
        fixtureId: call.fixtureId, status: "ok", imagesSent: call.includeImages ? fixture.expectedPages : 0,
        pageCount: call.includeImages ? fixture.expectedPages : 0, durationMs: 50,
        inputTokens: 1000, outputTokens: 100, cacheReadTokens: 0, cacheWriteTokens: 0, totalTokens: 1100,
        ...scores,
      });
    }

    const summary = summarizeLiveOutcomes({
      targets: [target],
      layout: "snap-v1",
      outcomes,
      deltaUsage,
      cacheUsage,
      offlineLayout: { pageLatencyP95Ms: 120, jobLatencyP95Ms: 240 },
      negativeControlImagesSent: 0,
      negativeControlEvaluated: true,
    })[tupleKey];
    if (!summary) throw new Error("missing tuple summary");
    return { summary, outcomes };
  }

  test("scores mixed-01 OCR probes and passes when all arms transcribe verbatim", () => {
    const corpus = loadCorpus();
    const { summary, outcomes } = buildPassingTupleRun(corpus);
    const mixedOcr = outcomes.find((o) => o.arm === "ocr-image-only" && o.fixtureId === "mixed-01");
    expect(mixedOcr).toMatchObject({
      koreanNegationRecall: 1,
      pathShaRecall: 1,
      codeJsonRecall: 1,
    });
    expect(summary.gate).toEqual({ verdict: "PASS", failedGates: [], missingMetrics: [] });
  });

  test("fails tuple gate when a single Korean negation flips on ko-neg-01 even though CER <= 0.005", () => {
    const corpus = loadCorpus();
    const ko1 = corpus.fixtures.find((f) => f.id === "ko-neg-01");
    if (!ko1) throw new Error("missing ko-neg-01");
    const flipped = ko1.text.replace(
      "절대 settings.json 파일을 직접 수정하지 마세요.",
      "절대 settings.json 파일을 직접 수정하세요.",
    );
    const { summary } = buildPassingTupleRun(corpus, { "ocr-image-only:ko-neg-01": flipped });
    expect(summary.metrics.koreanCer).not.toBeNull();
    expect(summary.metrics.koreanCer ?? 1).toBeLessThanOrEqual(0.005);
    expect(summary.metrics.koreanNegationRecall).toBe(0.5);
    expect(summary.gate.verdict).toBe("FAIL");
    expect(summary.gate.failedGates).toEqual(["korean-negation-recall"]);
  });

  test("fails tuple gate when mixed-01 OCR drops a single path, code literal, or Korean negation", () => {
    const corpus = loadCorpus();
    const mixed1 = corpus.fixtures.find((f) => f.id === "mixed-01");
    if (!mixed1) throw new Error("missing mixed-01");

    const droppedPath = mixed1.text.replaceAll(mixed1.groundTruth.windowsPaths[0] ?? "", "C:\\corrupted\\path.ts");
    const pathRes = buildPassingTupleRun(corpus, { "ocr-image-only:mixed-01": droppedPath }).summary;
    expect(pathRes.gate.verdict).toBe("FAIL");
    expect(pathRes.gate.failedGates).toContain("path-sha-recall");

    const droppedCode = mixed1.text.replaceAll("verifyO0Il1_01", "verifyOOIl1_01");
    const codeRes = buildPassingTupleRun(corpus, { "ocr-image-only:mixed-01": droppedCode }).summary;
    expect(codeRes.gate.verdict).toBe("FAIL");
    expect(codeRes.gate.failedGates).toContain("code-json-recall");

    const flippedKo = mixed1.text.replaceAll(
      "절대 settings.json 파일을 직접 수정하지 마세요.",
      "절대 settings.json 파일을 직접 수정하세요.",
    );
    const koRes = buildPassingTupleRun(corpus, { "ocr-image-only:mixed-01": flippedKo }).summary;
    expect(koRes.gate.verdict).toBe("FAIL");
    expect(koRes.gate.failedGates).toContain("korean-negation-recall");
  });

  test("fails tuple gate when e2e-fidelity drops a single required literal", () => {
    const corpus = loadCorpus();
    const mixed6 = corpus.fixtures.find((f) => f.id === "mixed-06");
    if (!mixed6) throw new Error("missing mixed-06");
    const missingOne = [
      ...mixed6.groundTruth.koreanNegations,
      ...mixed6.groundTruth.windowsPaths,
      ...mixed6.groundTruth.sha256Digests,
      // Omit critical identifier verifyO0Il1_06
    ].join("\n");
    const { summary } = buildPassingTupleRun(corpus, { "e2e-fidelity:mixed-06": missingOne });
    expect(summary.metrics.e2eRecall).toBeLessThan(1);
    expect(summary.gate.verdict).toBe("FAIL");
    expect(summary.gate.failedGates).toEqual(["e2e-fidelity-recall"]);
  });
});

describe("maxCalls budget truncation and partial-arm fail-closed gating", () => {
  function expectedPassingOutput(call: PlannedLiveCall, corpus: PocCorpus): string {
    const fixture = corpus.fixtures.find((f) => f.id === call.fixtureId);
    if (!fixture) throw new Error(`missing fixture ${call.fixtureId}`);
    if (call.arm === "ocr-image-only") return fixture.text;
    if (call.arm === "e2e-fidelity") {
      return [
        ...fixture.groundTruth.criticalLiterals,
        ...fixture.groundTruth.koreanNegations,
        ...fixture.groundTruth.windowsPaths,
        ...fixture.groundTruth.sha256Digests,
      ].join("\n");
    }
    if (call.arm === "cache-stability") return call.suffixVariant === "warm" ? "OK_WARM" : "OK_COLD";
    if (call.arm === "negative-control") return "OK_TEXT_ONLY";
    return "OK";
  }

  function buildPartialTupleSummary(options: {
    readonly corpus: PocCorpus;
    readonly omitCall: (call: PlannedLiveCall) => boolean;
    readonly overrideResponses?: Readonly<Record<string, string>>;
  }) {
    const { corpus, omitCall, overrideResponses = {} } = options;
    const parsed = parsePocArgs([]);
    if (!parsed.ok) throw new Error(parsed.error);
    const target = parsed.args.targets[2];
    if (!target) throw new Error("missing target #3");
    const matrix = buildLiveCallMatrix(parsed.args.targets, "snap-v1", corpus);
    const tupleKey = matrix.targetTupleKeys[2];
    if (!tupleKey) throw new Error("missing tupleKey #3");
    const fixtureById = new Map(corpus.fixtures.map((f) => [f.id, f]));
    const tupleCalls = matrix.calls.filter((c) => c.tupleKey === tupleKey && !omitCall(c));

    const deltaUsage = new Map<string, TupleDeltaUsageRecord>();
    const cacheUsage = new Map<string, TupleCacheUsageRecord>();
    const outcomes: LiveCallOutcome[] = [];

    for (const call of tupleCalls) {
      const fixture = fixtureById.get(call.fixtureId);
      if (!fixture) throw new Error(`missing fixture ${call.fixtureId}`);
      const output = overrideResponses[`${call.arm}:${call.fixtureId}`] ?? expectedPassingOutput(call, corpus);
      const scores = scoreLiveCallResponse(call, fixture, output);
      if (call.arm === "token-delta") {
        const key = `${tupleKey}::${call.fixtureId}`;
        const rec = deltaUsage.get(key) ?? {};
        if (call.variant === "text-ec") rec.textTokens = 2000;
        else {
          rec.snapTokens = 1400;
          rec.pageCount = fixture.expectedPages;
          rec.anchorTokens = 100;
        }
        deltaUsage.set(key, rec);
      } else if (call.arm === "cache-stability") {
        const rec = cacheUsage.get(tupleKey) ?? {};
        if (call.variant === "text-ec-warm") rec.textWarm = 0.8;
        if (call.variant === "snapcompact-warm") rec.snapWarm = 0.78;
        cacheUsage.set(tupleKey, rec);
      }
      outcomes.push({
        callId: call.callId, seq: call.seq, tupleKey, arm: call.arm, variant: call.variant,
        fixtureId: call.fixtureId, status: "ok", imagesSent: call.includeImages ? fixture.expectedPages : 0,
        pageCount: call.includeImages ? fixture.expectedPages : 0, durationMs: 50,
        inputTokens: 1000, outputTokens: 100, cacheReadTokens: 0, cacheWriteTokens: 0, totalTokens: 1100,
        ...scores,
      });
    }

    const summary = summarizeLiveOutcomes({
      targets: [target],
      layout: "snap-v1",
      outcomes,
      deltaUsage,
      cacheUsage,
      offlineLayout: { pageLatencyP95Ms: 120, jobLatencyP95Ms: 240 },
      negativeControlImagesSent: 0,
      negativeControlEvaluated: true,
    })[tupleKey];
    if (!summary) throw new Error("missing tuple summary");
    return summary;
  }

  test("executeLiveMatrix with maxCalls=53 records omitted calls as skipped/max-calls-budget-exceeded and marks target #3 INCONCLUSIVE", async () => {
    const corpus = loadCorpus();
    const parsed = parsePocArgs(["--live", "--max-calls", "53"]);
    if (!parsed.ok) throw new Error(parsed.error);
    const matrix = buildLiveCallMatrix(parsed.args.targets, "snap-v1", corpus);

    const fakeAgentDir = fs.mkdtempSync(path.join(os.tmpdir(), "piomo-poc-maxcalls-test-"));
    const prevAgentDir = process.env.SENPI_AGENT_DIR;
    const prevDoriProfile = process.env.DORI_GOOGLE_PROFILE;
    const zeroCost = { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 };
    const dummyCost = { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 };

    let executedIndex = 0;
    const completeSpy = spyOn(ModelRegistry.prototype, "complete").mockImplementation(async (model) => {
      const call = matrix.calls[executedIndex];
      executedIndex += 1;
      if (!call) throw new Error(`unexpected extra call at index ${executedIndex - 1}`);
      expect(model.provider).toBe(call.target.provider);
      expect(model.id).toBe(call.target.modelId);

      const text = expectedPassingOutput(call, corpus);
      const usage = call.arm === "token-delta"
        ? call.variant === "text-ec"
          ? { input: 2000, output: 10, cacheRead: 0, cacheWrite: 0, totalTokens: 2010, cost: zeroCost }
          : { input: 1400, output: 10, cacheRead: 0, cacheWrite: 0, totalTokens: 1410, cost: zeroCost }
        : call.arm === "cache-stability"
          ? call.variant === "text-ec-warm"
            ? { input: 200, output: 10, cacheRead: 800, cacheWrite: 0, totalTokens: 1010, cost: zeroCost }
            : call.variant === "snapcompact-warm"
              ? { input: 220, output: 10, cacheRead: 780, cacheWrite: 0, totalTokens: 1010, cost: zeroCost }
              : { input: 1000, output: 10, cacheRead: 0, cacheWrite: 0, totalTokens: 1010, cost: zeroCost }
          : { input: 1000, output: 100, cacheRead: 0, cacheWrite: 0, totalTokens: 1100, cost: zeroCost };

      const response: AssistantMessage = {
        role: "assistant",
        content: [{ type: "text", text }],
        api: model.api,
        provider: model.provider,
        model: model.id,
        usage,
        stopReason: "stop",
        timestamp: Date.now(),
      };
      return response;
    });

    try {
      fs.writeFileSync(
        path.join(fakeAgentDir, "models.json"),
        JSON.stringify({
          providers: {
            "opencode-go": {
              baseUrl: "http://127.0.0.1:1",
              apiKey: "test-local-only",
              api: "openai-completions",
              models: [
                { id: "deepseek-v4.1-flash", name: "Flash", reasoning: false, input: ["text", "image"], contextWindow: 128000, maxTokens: 4096, cost: dummyCost },
                { id: "deepseek-v4-pro", name: "Pro", reasoning: false, input: ["text"], contextWindow: 128000, maxTokens: 4096, cost: dummyCost },
              ],
            },
            "chatgpt-subscription": {
              baseUrl: "http://127.0.0.1:1",
              apiKey: "test-local-only",
              api: "openai-codex-responses",
              models: [
                { id: "gpt-6.3-astra", name: "Astra", reasoning: false, input: ["text", "image"], contextWindow: 128000, maxTokens: 4096, cost: dummyCost },
              ],
            },
            "dori-google": {
              baseUrl: "acp://local/dori",
              apiKey: "local-cli",
              api: "dori-agy",
              models: [
                { id: "gemini-4-neon", name: "Neon", reasoning: false, input: ["text", "image"], contextWindow: 128000, maxTokens: 4096, cost: dummyCost },
              ],
            },
          },
        }),
        "utf8",
      );
      fs.writeFileSync(path.join(fakeAgentDir, "auth.json"), "{}", "utf8");
      process.env.SENPI_AGENT_DIR = fakeAgentDir;
      process.env.DORI_GOOGLE_PROFILE = path.join(fakeAgentDir, "missing-dori-home");

      const result = await executeLiveMatrix({
        args: parsed.args,
        corpus,
        matrix,
        offlineLayout: { pageLatencyP95Ms: 120, jobLatencyP95Ms: 240 },
      });

      expect(result.liveCallsExecuted).toBe(53);
      expect(completeSpy).toHaveBeenCalledTimes(53);
      expect(result.calls).toHaveLength(55);

      const omitted = result.calls.slice(53);
      expect(omitted).toHaveLength(2);
      expect(omitted[0]).toMatchObject({
        tupleKey: "dori-google/gemini-4-neon@dori-acp#snap-v1",
        arm: "e2e-fidelity",
        fixtureId: "mixed-07",
        status: "skipped",
        reason: "max-calls-budget-exceeded",
      });
      expect(omitted[1]).toMatchObject({
        arm: "negative-control",
        status: "skipped",
        reason: "max-calls-budget-exceeded",
      });

      const target2 = result.tuples["chatgpt-subscription/gpt-6.3-astra@openai-codex-responses#snap-v1"];
      expect(target2?.callsExecuted).toBe(18);
      expect(target2?.callsSucceeded).toBe(18);
      expect(target2?.gate).toEqual({ verdict: "PASS", failedGates: [], missingMetrics: [] });

      const target3 = result.tuples["dori-google/gemini-4-neon@dori-acp#snap-v1"];
      expect(target3?.callsExecuted).toBe(17);
      expect(target3?.callsSucceeded).toBe(17);
      expect(target3?.gate.verdict).toBe("INCONCLUSIVE");
      expect(target3?.gate.failedGates).toEqual([]);
      expect(target3?.gate.missingMetrics).toContain("e2e-fidelity:max-calls-budget-exceeded");
      expect(target3?.gate.missingMetrics).toContain("e2e-fidelity:incomplete(1/2)");

      const target1 = result.tuples["opencode-go/deepseek-v4.1-flash@openai-completions#snap-v1"];
      expect(target1?.gate.verdict).toBe("INCONCLUSIVE");
      expect(target1?.gate.missingMetrics).toContain("negative-control:not-executed");
    } finally {
      completeSpy.mockRestore();
      if (prevAgentDir === undefined) delete process.env.SENPI_AGENT_DIR;
      else process.env.SENPI_AGENT_DIR = prevAgentDir;
      if (prevDoriProfile === undefined) delete process.env.DORI_GOOGLE_PROFILE;
      else process.env.DORI_GOOGLE_PROFILE = prevDoriProfile;
      fs.rmSync(fakeAgentDir, { recursive: true, force: true });
    }
  }, 45_000);

  test("summarizeLiveOutcomes returns INCONCLUSIVE when only 1 of 2 e2e-fidelity outcomes is present", () => {
    const corpus = loadCorpus();
    const summary = buildPartialTupleSummary({
      corpus,
      omitCall: (c) => c.arm === "e2e-fidelity" && c.fixtureId === "mixed-07",
    });

    expect(summary.callsSucceeded).toBe(17);
    expect(summary.metrics.e2eRecall).toBe(1);
    expect(summary.gate.verdict).toBe("INCONCLUSIVE");
    expect(summary.gate.failedGates).toEqual([]);
    expect(summary.gate.missingMetrics).toEqual(["e2e-fidelity:incomplete(1/2)"]);
  });

  test.each([
    {
      name: "ocr-image-only missing 1 of 6 fixtures (mixed-01)",
      omitCall: (c: PlannedLiveCall) => c.arm === "ocr-image-only" && c.fixtureId === "mixed-01",
      expectedMissing: "ocr-image-only:incomplete(5/6)",
    },
    {
      name: "token-delta missing 1 of 3 matched pairs (mixed-04)",
      omitCall: (c: PlannedLiveCall) => c.arm === "token-delta" && c.fixtureId === "mixed-04",
      expectedMissing: "token-delta:incomplete(2/3)",
    },
    {
      name: "cache-stability missing cold baseline call (text-ec-cold)",
      omitCall: (c: PlannedLiveCall) => c.arm === "cache-stability" && c.variant === "text-ec-cold",
      expectedMissing: "cache-stability:incomplete(3/4)",
    },
  ])("summarizeLiveOutcomes marks partial arm incomplete: $name", ({ omitCall, expectedMissing }) => {
    const corpus = loadCorpus();
    const summary = buildPartialTupleSummary({ corpus, omitCall });
    expect(summary.gate.verdict).toBe("INCONCLUSIVE");
    expect(summary.gate.failedGates).toEqual([]);
    expect(summary.gate.missingMetrics).toContain(expectedMissing);
  });

  test("summarizeLiveOutcomes preserves FAIL verdict when partial e2e-fidelity coincides with a failed gate", () => {
    const corpus = loadCorpus();
    const ko1 = corpus.fixtures.find((f) => f.id === "ko-neg-01");
    if (!ko1) throw new Error("missing ko-neg-01");
    const flipped = ko1.text.replace(
      "절대 settings.json 파일을 직접 수정하지 마세요.",
      "절대 settings.json 파일을 직접 수정하세요.",
    );
    const summary = buildPartialTupleSummary({
      corpus,
      omitCall: (c) => c.arm === "e2e-fidelity" && c.fixtureId === "mixed-07",
      overrideResponses: { "ocr-image-only:ko-neg-01": flipped },
    });
    expect(summary.gate.verdict).toBe("FAIL");
    expect(summary.gate.failedGates).toEqual(["korean-negation-recall"]);
    expect(summary.gate.missingMetrics).toEqual(["e2e-fidelity:incomplete(1/2)"]);
  });
});

describe("offline determinism and canary fail-closed slice", () => {
  test("renders representative 6-category + token-delta slice 3x identically with 0 negative reduction passes and Gate A blocking calibrated GPT expansion", async () => {
    const full = loadCorpus();
    const firstPerCat = POC_CATEGORIES.map((cat) => {
      const first = full.fixtures.find((f) => f.category === cat);
      if (!first) throw new Error(`missing fixture for ${cat}`);
      return first;
    });
    const tokenDeltaFixtures = full.fixtures.filter((f) => f.category === "mixed").slice(1, 4);
    const tokenDeltaIds = tokenDeltaFixtures.map((f) => f.id);
    const sliceFixtures = [...firstPerCat, ...tokenDeltaFixtures];
    const parsed = parsePocArgs([]);
    if (!parsed.ok) throw new Error(parsed.error);

    const report = await runOfflineBenchmark({
      corpus: { ...full, fixtureCount: sliceFixtures.length, fixtures: sliceFixtures },
      targets: parsed.args.targets,
      layouts: ["snap-v1", "snap-v1-compact"],
      repeats: 3,
      concurrency: 2,
    });

    const calibratedGptTuple = "chatgpt-subscription/gpt-6.3-astra@openai-codex-responses#snap-v1";
    let sawCalibratedGpt = false;
    for (const layout of ["snap-v1", "snap-v1-compact"] as const) {
      const summary = report.layouts[layout];
      expect(summary).toBeDefined();
      expect(summary?.determinismRatio).toBe(1);
      expect(summary?.glyphErrors).toBe(0);
      expect(summary?.pageCountMismatches).toBe(0);
      expect(summary?.invalidPngCount).toBe(0);
      const gateAEntries = Object.values(summary?.gateAByTuple ?? {});
      expect(gateAEntries).toHaveLength(parsed.args.targets.length);
      for (const gateA of gateAEntries) {
        expect(gateA.negativeReductionPasses).toBe(0);
        expect(gateA.tokenDeltaFixturesEvaluated).toBe(3);
        if (gateA.tupleKey === calibratedGptTuple) {
          sawCalibratedGpt = true;
          expect(gateA.tokensPerPage).toBe(2840);
          expect(gateA.tokenDeltaEligibleCount).toBe(0);
          expect(gateA.tokenDeltaRejectedIds).toHaveLength(3);
          expect(gateA.tokenDeltaRejectedIds).toEqual(tokenDeltaIds);
          expect(gateA.rejectedCount).toBeGreaterThan(0);
        } else {
          expect(gateA.tokensPerPage).toBeLessThanOrEqual(1120);
          expect(gateA.tokenDeltaEligibleCount).toBe(3);
          expect(gateA.tokenDeltaRejectedIds).toEqual([]);
          expect(gateA.rejectedCount).toBeGreaterThan(0);
        }
      }
    }
    expect(sawCalibratedGpt).toBe(true);
    expect(report.canaries.allPassed).toBe(true);
    expect(report.canaries.errorCount).toBe(0);
    const serialized = JSON.stringify(report);
    expect(serialized).not.toContain("CANARYSYNTHETIC");
    expect(serialized).not.toContain("sk-proj-");
    expect(serialized).not.toContain("BEGIN PRIVATE KEY");
  }, 45_000);
});
