import { describe, expect, test } from "bun:test";
import { estimateTokens } from "@code-yeongyu/senpi";
import type { Api, AssistantMessage, Model } from "@earendil-works/pi-ai";
import {
  extractEffectiveReasoningTokens,
  isReasoningExhaustedEmpty,
  resolveReasoningSuppressionOptions,
  type ReasoningSuppressionOptions,
} from "../src/generate-tuning";
import {
  computeCompactionAccounting,
  reconcileLiveApplyAccounting,
  type CompactionAccountingInput,
  type LiveApplyAccountingInput,
} from "../src/token-accounting";

type TestModel = Model<Api> & {
  readonly thinkingLevelMap?: Readonly<Record<string, string | null | undefined>>;
};

function makeModel(overrides: Partial<TestModel> = {}): TestModel {
  return {
    id: "test-model",
    name: "test-model",
    api: "openai-completions",
    provider: "test-provider",
    baseUrl: "https://api.example.test/v1",
    input: ["text"],
    cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
    contextWindow: 200_000,
    maxTokens: 16_384,
    reasoning: true,
    ...overrides,
  };
}

function makeAssistantResponse(options: {
  readonly stopReason?: AssistantMessage["stopReason"];
  readonly text?: string;
  readonly thinking?: string;
  readonly outputTokens?: number;
  readonly reasoningTokens?: number;
}): AssistantMessage {
  const content: AssistantMessage["content"] = [];
  if (options.thinking !== undefined) {
    content.push({ type: "thinking", thinking: options.thinking });
  }
  if (options.text !== undefined) {
    content.push({ type: "text", text: options.text });
  }
  const output = options.outputTokens ?? 0;
  return {
    role: "assistant",
    content,
    api: "openai-completions",
    provider: "test-provider",
    model: "test-model",
    usage: {
      input: 100,
      output,
      cacheRead: 0,
      cacheWrite: 0,
      ...(options.reasoningTokens !== undefined ? { reasoning: options.reasoningTokens } : {}),
      totalTokens: 100 + output,
      cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
    },
    stopReason: options.stopReason ?? "stop",
    timestamp: 0,
  };
}

describe("resolveReasoningSuppressionOptions cache-safe in-band guard", () => {
  const cases: Array<{
    readonly name: string;
    readonly model: TestModel;
    readonly expectedOutOfBand: ReasoningSuppressionOptions;
  }> = [
    {
      name: "anthropic-messages reasoning model",
      model: makeModel({ api: "anthropic-messages", provider: "anthropic", id: "claude-sonnet-4-6" }),
      expectedOutOfBand: { thinkingEnabled: false },
    },
    {
      name: "openai-completions disableable reasoning model",
      model: makeModel({ api: "openai-completions", provider: "opencode-go", id: "deepseek-v4-pro" }),
      expectedOutOfBand: { preferDisabledThinking: true },
    },
    {
      name: "openai-completions effort-only reasoning model",
      model: makeModel({
        api: "openai-completions",
        provider: "opencode-go",
        id: "deepseek-v4.1-flash",
        thinkingLevelMap: { off: null, minimal: null, low: "low", high: "high" },
      }),
      expectedOutOfBand: { reasoningEffort: "low" },
    },
    {
      name: "openai-responses reasoning model",
      model: makeModel({ api: "openai-responses", provider: "openai", id: "gpt-5.4" }),
      expectedOutOfBand: { reasoningEffort: "low" },
    },
    {
      name: "azure-openai-responses reasoning model",
      model: makeModel({ api: "azure-openai-responses", provider: "azure", id: "o4-mini" }),
      expectedOutOfBand: { reasoningEffort: "low" },
    },
    {
      name: "openai-codex-responses reasoning model",
      model: makeModel({ api: "openai-codex-responses", provider: "openai", id: "codex" }),
      expectedOutOfBand: { reasoningEffort: "low" },
    },
    {
      name: "google-generative-ai reasoning model",
      model: makeModel({ api: "google-generative-ai", provider: "google", id: "gemini-2.5-pro" }),
      expectedOutOfBand: { thinking: { enabled: false } },
    },
    {
      name: "google-gemini-cli reasoning model",
      model: makeModel({ api: "google-gemini-cli", provider: "google", id: "gemini-2.5-flash" }),
      expectedOutOfBand: { thinking: { enabled: false } },
    },
    {
      name: "google-vertex reasoning model",
      model: makeModel({ api: "google-vertex", provider: "google", id: "gemini-2.5-pro" }),
      expectedOutOfBand: { thinking: { enabled: false } },
    },
  ];

  test.each(cases)(
    "returns empty options in-band while preserving out-of-band suppression: $name",
    ({ model, expectedOutOfBand }) => {
      expect(resolveReasoningSuppressionOptions(model, { mode: "in-band" })).toEqual({});
      expect(resolveReasoningSuppressionOptions(model)).toEqual(expectedOutOfBand);
      expect(resolveReasoningSuppressionOptions(model, { mode: "out-of-band" })).toEqual(
        expectedOutOfBand,
      );
      expect(Object.keys(expectedOutOfBand).length).toBeGreaterThan(0);
    },
  );
});

describe("extractEffectiveReasoningTokens and isReasoningExhaustedEmpty", () => {
  test("extracts max of reported usage.reasoning and estimated thinking blocks while ignoring invalid values", () => {
    const thinkingText = "step ".repeat(400);
    const expectedBlockTokens = estimateTokens({
      role: "user",
      content: [{ type: "text", text: thinkingText }],
      timestamp: 0,
    });

    expect(
      extractEffectiveReasoningTokens(
        makeAssistantResponse({ reasoningTokens: 13_107, outputTokens: 13_107 }),
      ),
    ).toBe(13_107);
    expect(
      extractEffectiveReasoningTokens(makeAssistantResponse({ thinking: thinkingText })),
    ).toBe(expectedBlockTokens);
    expect(
      extractEffectiveReasoningTokens(
        makeAssistantResponse({ reasoningTokens: 50, thinking: thinkingText }),
      ),
    ).toBe(expectedBlockTokens);
    expect(
      extractEffectiveReasoningTokens(
        makeAssistantResponse({ reasoningTokens: expectedBlockTokens + 500, thinking: thinkingText }),
      ),
    ).toBe(expectedBlockTokens + 500);
    expect(
      extractEffectiveReasoningTokens(makeAssistantResponse({ reasoningTokens: Number.NaN })),
    ).toBe(0);
    expect(
      extractEffectiveReasoningTokens(
        makeAssistantResponse({ reasoningTokens: Number.POSITIVE_INFINITY }),
      ),
    ).toBe(0);
    expect(extractEffectiveReasoningTokens(makeAssistantResponse({ reasoningTokens: -20 }))).toBe(0);
  });

  test.each([
    {
      name: "stopReason length with reported reasoning tokens and empty rawText",
      response: makeAssistantResponse({
        stopReason: "length",
        outputTokens: 13_107,
        reasoningTokens: 13_107,
      }),
      rawText: "",
      expectedTokens: 13_107,
    },
    {
      name: "stopReason stop with reported reasoning tokens and empty rawText",
      response: makeAssistantResponse({
        stopReason: "stop",
        outputTokens: 13_107,
        reasoningTokens: 13_107,
      }),
      rawText: "",
      expectedTokens: 13_107,
    },
    {
      name: "stopReason length with whitespace-only rawText and reported reasoning tokens",
      response: makeAssistantResponse({
        stopReason: "length",
        outputTokens: 4_200,
        reasoningTokens: 4_200,
      }),
      rawText: "   \n\t  ",
      expectedTokens: 4_200,
    },
  ])("flags reasoning-exhausted empty responses: $name", ({ response, rawText, expectedTokens }) => {
    expect(isReasoningExhaustedEmpty(response, rawText)).toEqual({
      exhausted: true,
      reasoningTokens: expectedTokens,
    });
  });

  test("flags reasoning-exhausted empty response when reasoning is present only in thinking blocks", () => {
    const thinking = "deliberating over transcript ".repeat(120);
    const expectedTokens = estimateTokens({
      role: "user",
      content: [{ type: "text", text: thinking }],
      timestamp: 0,
    });
    const response = makeAssistantResponse({ stopReason: "stop", thinking });

    expect(isReasoningExhaustedEmpty(response, "")).toEqual({
      exhausted: true,
      reasoningTokens: expectedTokens,
    });
  });

  test.each([
    {
      name: "non-empty visible summary despite high reasoning tokens",
      response: makeAssistantResponse({
        stopReason: "stop",
        text: "<summary>ok</summary>",
        outputTokens: 22_000,
        reasoningTokens: 20_000,
      }),
      rawText: "<summary>ok</summary>",
      expectedTokens: 20_000,
    },
    {
      name: "empty response with zero reasoning tokens on stop",
      response: makeAssistantResponse({ stopReason: "stop", reasoningTokens: 0 }),
      rawText: "",
      expectedTokens: 0,
    },
    {
      name: "empty response with zero reasoning tokens on length",
      response: makeAssistantResponse({ stopReason: "length", outputTokens: 0 }),
      rawText: "",
      expectedTokens: 0,
    },
    {
      name: "aborted response with partial reasoning tokens",
      response: makeAssistantResponse({ stopReason: "aborted", reasoningTokens: 5_000 }),
      rawText: "",
      expectedTokens: 5_000,
    },
    {
      name: "errored response with partial reasoning tokens",
      response: makeAssistantResponse({ stopReason: "error", reasoningTokens: 5_000 }),
      rawText: "",
      expectedTokens: 5_000,
    },
  ])("does not false-positive when not reasoning-exhausted: $name", ({
    response,
    rawText,
    expectedTokens,
  }) => {
    expect(isReasoningExhaustedEmpty(response, rawText)).toEqual({
      exhausted: false,
      reasoningTokens: expectedTokens,
    });
  });
});

describe("computeCompactionAccounting", () => {
  test("computes unit-consistent notes accounting with replacedTokens = span + previousSummary", () => {
    const accounting = computeCompactionAccounting({
      previousSummaryTokens: 5_000,
      spanTokens: 12_000,
      keptTokens: 10_000,
      projectedTokensBefore: 27_000,
      newSummaryTokens: 7_500,
    });

    expect(accounting.beneficial).toBe(true);
    if (!accounting.beneficial) return;
    expect(accounting.replacedTokens).toBe(17_000);
    expect(accounting.savedTokens).toBe(9_500);
    expect(accounting.tokensBefore).toBe(27_000);
    expect(accounting.estimatedTokensAfter).toBe(17_500);
    expect(accounting.structuralYield).toEqual({
      savedTokens: 9_500,
      savingsRatio: 9_500 / 27_000,
    });
    expect(accounting.estimatedTokensAfter).toBeGreaterThanOrEqual(0);
    expect(accounting.estimatedTokensAfter).toBeLessThan(accounting.tokensBefore);
  });

  test("fixes notes previousSummary double-count bug when newSummary exceeds span alone", () => {
    const accounting = computeCompactionAccounting({
      previousSummaryTokens: 8_000,
      spanTokens: 6_000,
      keptTokens: 10_000,
      projectedTokensBefore: 24_000,
      newSummaryTokens: 10_000,
    });

    expect(accounting.beneficial).toBe(true);
    if (!accounting.beneficial) return;
    expect(accounting.replacedTokens).toBe(14_000);
    expect(accounting.savedTokens).toBe(4_000);
    expect(accounting.estimatedTokensAfter).toBe(20_000);
    expect(accounting.structuralYield.savingsRatio).toBeCloseTo(4_000 / 24_000, 10);
  });

  test.each([
    {
      name: "rewrite-first (no previous summary)",
      input: {
        previousSummaryTokens: 0,
        spanTokens: 40_000,
        keptTokens: 15_000,
        projectedTokensBefore: 55_000,
        newSummaryTokens: 4_000,
      },
      expected: {
        replacedTokens: 40_000,
        tokensBefore: 55_000,
        savedTokens: 36_000,
        estimatedTokensAfter: 19_000,
      },
    },
    {
      name: "rewrite-consolidate (empty span shrinking prior summary)",
      input: {
        previousSummaryTokens: 9_000,
        spanTokens: 0,
        keptTokens: 12_000,
        projectedTokensBefore: 21_000,
        newSummaryTokens: 3_500,
      },
      expected: {
        replacedTokens: 9_000,
        tokensBefore: 21_000,
        savedTokens: 5_500,
        estimatedTokensAfter: 15_500,
      },
    },
    {
      name: "projection includes system prompt overhead above structural parts",
      input: {
        previousSummaryTokens: 5_000,
        spanTokens: 12_000,
        keptTokens: 10_000,
        projectedTokensBefore: 32_000,
        newSummaryTokens: 7_500,
      },
      expected: {
        replacedTokens: 17_000,
        tokensBefore: 32_000,
        savedTokens: 9_500,
        estimatedTokensAfter: 22_500,
      },
    },
    {
      name: "missing projectedTokensBefore falls back to structural before",
      input: {
        previousSummaryTokens: 5_000,
        spanTokens: 12_000,
        keptTokens: 10_000,
        projectedTokensBefore: 0,
        newSummaryTokens: 7_500,
      },
      expected: {
        replacedTokens: 17_000,
        tokensBefore: 27_000,
        savedTokens: 9_500,
        estimatedTokensAfter: 17_500,
      },
    },
  ])("handles compaction shape cleanly: $name", ({ input, expected }) => {
    const accounting = computeCompactionAccounting(input);
    expect(accounting.beneficial).toBe(true);
    if (!accounting.beneficial) return;
    expect(accounting.replacedTokens).toBe(expected.replacedTokens);
    expect(accounting.tokensBefore).toBe(expected.tokensBefore);
    expect(accounting.savedTokens).toBe(expected.savedTokens);
    expect(accounting.estimatedTokensAfter).toBe(expected.estimatedTokensAfter);
    expect(accounting.structuralYield).toEqual({
      savedTokens: expected.savedTokens,
      savingsRatio: expected.savedTokens / expected.tokensBefore,
    });
  });

  test("rejects expanding summary with no-reduction without clamping negative savings or inflating tokensBefore", () => {
    const accounting = computeCompactionAccounting({
      previousSummaryTokens: 5_000,
      spanTokens: 12_000,
      keptTokens: 10_000,
      projectedTokensBefore: 27_000,
      newSummaryTokens: 18_000,
    });

    expect(accounting).toEqual({
      beneficial: false,
      reason: "no-reduction",
      tokensBefore: 27_000,
      replacedTokens: 17_000,
      newSummaryTokens: 18_000,
      savedTokens: -1_000,
      estimatedTokensAfter: 28_000,
      structuralYield: undefined,
    });
  });

  test.each([
    {
      name: "exact break-even (newSummary === replaced)",
      input: {
        previousSummaryTokens: 5_000,
        spanTokens: 12_000,
        keptTokens: 10_000,
        projectedTokensBefore: 27_000,
        newSummaryTokens: 17_000,
      },
      expectedSaved: 0,
      expectedAfter: 27_000,
    },
    {
      name: "empty span and no prior summary with non-empty new summary",
      input: {
        previousSummaryTokens: 0,
        spanTokens: 0,
        keptTokens: 10_000,
        projectedTokensBefore: 10_000,
        newSummaryTokens: 500,
      },
      expectedSaved: -500,
      expectedAfter: 10_500,
    },
    {
      name: "non-finite NaN newSummaryTokens fails closed",
      input: {
        previousSummaryTokens: 5_000,
        spanTokens: 12_000,
        keptTokens: 10_000,
        projectedTokensBefore: 27_000,
        newSummaryTokens: Number.NaN,
      },
      expectedSaved: 0,
      expectedAfter: 27_000,
    },
    {
      name: "non-finite Infinity newSummaryTokens fails closed",
      input: {
        previousSummaryTokens: 5_000,
        spanTokens: 12_000,
        keptTokens: 10_000,
        projectedTokensBefore: 27_000,
        newSummaryTokens: Number.POSITIVE_INFINITY,
      },
      expectedSaved: 0,
      expectedAfter: 27_000,
    },
  ])("rejects non-reducing edge case: $name", ({ input, expectedSaved, expectedAfter }) => {
    const accounting = computeCompactionAccounting(input);
    expect(accounting.beneficial).toBe(false);
    if (accounting.beneficial) return;
    expect(accounting.reason).toBe("no-reduction");
    expect(accounting.savedTokens).toBe(expectedSaved);
    expect(accounting.estimatedTokensAfter).toBe(expectedAfter);
    expect(accounting.structuralYield).toBeUndefined();
  });

  test("scales beneficial savings proportionally when projectedTokensBefore is smaller than structural units", () => {
    const accounting = computeCompactionAccounting({
      previousSummaryTokens: 5_000,
      spanTokens: 12_000,
      keptTokens: 10_000,
      projectedTokensBefore: 8_000,
      newSummaryTokens: 7_500,
    });

    expect(accounting.beneficial).toBe(true);
    if (!accounting.beneficial) return;
    expect(accounting.tokensBefore).toBe(8_000);
    expect(accounting.savedTokens).toBe(2_815);
    expect(accounting.estimatedTokensAfter).toBe(5_185);
    expect(accounting.structuralYield.savingsRatio).toBeCloseTo(9_500 / 27_000, 3);
  });

  test("rejects negative newSummaryTokens instead of flooring it to fabricate savings", () => {
    const accounting = computeCompactionAccounting({
      previousSummaryTokens: 5_000,
      spanTokens: 12_000,
      keptTokens: 10_000,
      projectedTokensBefore: 27_000,
      newSummaryTokens: -500,
    });

    expect(accounting).toEqual({
      beneficial: false,
      reason: "no-reduction",
      tokensBefore: 27_000,
      replacedTokens: 17_000,
      newSummaryTokens: 0,
      savedTokens: 0,
      estimatedTokensAfter: 27_000,
      structuralYield: undefined,
    });
  });

  const invalidCompactionInputs: Array<{
    readonly field: keyof CompactionAccountingInput;
    readonly value: number;
  }> = [
    { field: "previousSummaryTokens", value: Number.NaN },
    { field: "previousSummaryTokens", value: Number.POSITIVE_INFINITY },
    { field: "previousSummaryTokens", value: -1 },
    { field: "spanTokens", value: Number.NaN },
    { field: "spanTokens", value: Number.POSITIVE_INFINITY },
    { field: "spanTokens", value: -1 },
    { field: "keptTokens", value: Number.NaN },
    { field: "keptTokens", value: Number.POSITIVE_INFINITY },
    { field: "keptTokens", value: -1 },
    { field: "projectedTokensBefore", value: Number.NaN },
    { field: "projectedTokensBefore", value: Number.POSITIVE_INFINITY },
    { field: "projectedTokensBefore", value: -1 },
  ];

  test.each(invalidCompactionInputs)(
    "fails closed on invalid $field: $value",
    ({ field, value }) => {
      const accounting = computeCompactionAccounting({
        previousSummaryTokens: 5_000,
        spanTokens: 12_000,
        keptTokens: 10_000,
        projectedTokensBefore: 27_000,
        newSummaryTokens: 7_500,
        [field]: value,
      });

      expect(accounting.beneficial).toBe(false);
      if (accounting.beneficial) return;
      expect(accounting.reason).toBe("no-reduction");
      expect(accounting.structuralYield).toBeUndefined();
    },
  );

  test("rejects compaction when subtraction stalls below the ULP of tokensBefore", () => {
    const accounting = computeCompactionAccounting({
      previousSummaryTokens: 0,
      spanTokens: 1,
      keptTokens: 0,
      projectedTokensBefore: 1e20,
      newSummaryTokens: 0,
    });

    expect(accounting.beneficial).toBe(false);
    if (accounting.beneficial) return;
    expect(accounting.reason).toBe("no-reduction");
    expect(accounting.structuralYield).toBeUndefined();
    expect(accounting.estimatedTokensAfter).toBe(accounting.tokensBefore);
  });
});

describe("reconcileLiveApplyAccounting", () => {
  test("reconciles notes accounting with 4,000-token suffix appended before apply", () => {
    const prepared = computeCompactionAccounting({
      previousSummaryTokens: 5_000,
      spanTokens: 12_000,
      keptTokens: 10_000,
      projectedTokensBefore: 27_000,
      newSummaryTokens: 7_500,
    });
    expect(prepared.beneficial).toBe(true);
    if (!prepared.beneficial) return;

    const live = reconcileLiveApplyAccounting({
      currentBranchProjectedTokens: 31_000,
      liveUsageTokens: 31_000,
      savedTokens: prepared.savedTokens,
      preparedTokensBefore: prepared.tokensBefore,
    });

    expect(live.beneficial).toBe(true);
    if (!live.beneficial) return;
    expect(live.liveTokensBefore).toBe(31_000);
    expect(live.savedTokens).toBe(9_500);
    expect(live.liveEstimatedTokensAfter).toBe(live.liveTokensBefore - 9_500);
    expect(live.structuralYield).toEqual({
      savedTokens: 9_500,
      savingsRatio: 9_500 / 31_000,
    });
    expect(live.structuralYield.savingsRatio).toBeGreaterThan(0);
    expect(live.structuralYield.savingsRatio).toBeLessThan(1);
  });

  test.each([
    {
      name: "branch re-projection exceeds stale live usage after trailing user/tool turns",
      input: {
        currentBranchProjectedTokens: 31_000,
        liveUsageTokens: 27_000,
        savedTokens: 9_500,
        preparedTokensBefore: 27_000,
      },
      expectedBefore: 31_000,
      expectedAfter: 21_500,
      expectedSaved: 9_500,
    },
    {
      name: "live usage exceeds small mock branch projection without fabricating phantom savings",
      input: {
        currentBranchProjectedTokens: 2_010,
        liveUsageTokens: 50_000,
        savedTokens: 30_000,
        preparedTokensBefore: 50_000,
      },
      expectedBefore: 50_000,
      expectedAfter: 20_000,
      expectedSaved: 30_000,
    },
    {
      name: "null liveUsageTokens falls back to currentBranchProjectedTokens",
      input: {
        currentBranchProjectedTokens: 31_000,
        liveUsageTokens: null,
        savedTokens: 9_500,
        preparedTokensBefore: 27_000,
      },
      expectedBefore: 31_000,
      expectedAfter: 21_500,
      expectedSaved: 9_500,
    },
    {
      name: "both live measurements missing falls back to preparedTokensBefore",
      input: {
        currentBranchProjectedTokens: 0,
        liveUsageTokens: undefined,
        savedTokens: 9_500,
        preparedTokensBefore: 27_000,
      },
      expectedBefore: 27_000,
      expectedAfter: 17_500,
      expectedSaved: 9_500,
    },
  ])("resolves liveTokensBefore consistently: $name", ({
    input,
    expectedBefore,
    expectedAfter,
    expectedSaved,
  }) => {
    const live = reconcileLiveApplyAccounting(input);
    expect(live.beneficial).toBe(true);
    if (!live.beneficial) return;
    expect(live.liveTokensBefore).toBe(expectedBefore);
    expect(live.liveEstimatedTokensAfter).toBe(expectedAfter);
    expect(live.savedTokens).toBe(expectedSaved);
    expect(live.structuralYield).toEqual({
      savedTokens: expectedSaved,
      savingsRatio: expectedSaved / expectedBefore,
    });
  });

  test("never masks non-beneficial outputs when suffix growth pushes live tokens higher", () => {
    const expanding = reconcileLiveApplyAccounting({
      currentBranchProjectedTokens: 31_000,
      liveUsageTokens: 35_000,
      savedTokens: -1_000,
      preparedTokensBefore: 27_000,
    });
    expect(expanding).toEqual({
      beneficial: false,
      reason: "no-reduction",
      liveTokensBefore: 35_000,
      liveEstimatedTokensAfter: 36_000,
      savedTokens: -1_000,
      structuralYield: undefined,
    });

    const zeroSavings = reconcileLiveApplyAccounting({
      currentBranchProjectedTokens: 31_000,
      liveUsageTokens: 31_000,
      savedTokens: 0,
      preparedTokensBefore: 27_000,
    });
    expect(zeroSavings).toEqual({
      beneficial: false,
      reason: "no-reduction",
      liveTokensBefore: 31_000,
      liveEstimatedTokensAfter: 31_000,
      savedTokens: 0,
      structuralYield: undefined,
    });

    const zeroBefore = reconcileLiveApplyAccounting({
      currentBranchProjectedTokens: 0,
      liveUsageTokens: null,
      savedTokens: 5_000,
      preparedTokensBefore: 0,
    });
    expect(zeroBefore).toEqual({
      beneficial: false,
      reason: "no-reduction",
      liveTokensBefore: 0,
      liveEstimatedTokensAfter: 0,
      savedTokens: 0,
      structuralYield: undefined,
    });

    const nanSaved = reconcileLiveApplyAccounting({
      currentBranchProjectedTokens: 31_000,
      liveUsageTokens: 31_000,
      savedTokens: Number.NaN,
      preparedTokensBefore: 27_000,
    });
    expect(nanSaved.beneficial).toBe(false);
    if (!nanSaved.beneficial) {
      expect(nanSaved.reason).toBe("no-reduction");
      expect(nanSaved.liveEstimatedTokensAfter).toBe(31_000);
    }
  });

  test("preserves 0 <= after < before and 0 < saved <= before when liveTokensBefore drops below savedTokens", () => {
    const live = reconcileLiveApplyAccounting({
      currentBranchProjectedTokens: 6_000,
      liveUsageTokens: 6_000,
      savedTokens: 9_500,
      preparedTokensBefore: 27_000,
    });

    expect(live.beneficial).toBe(true);
    if (!live.beneficial) return;
    expect(live.liveTokensBefore).toBe(6_000);
    expect(live.savedTokens).toBe(2_111);
    expect(live.liveEstimatedTokensAfter).toBe(3_889);
    expect(live.structuralYield.savingsRatio).toBeCloseTo(9_500 / 27_000, 3);
  });

  test("upholds unit-consistent bounds across a deterministic matrix of beneficial inputs", () => {
    const prevValues = [0, 2_000, 8_000];
    const spanValues = [4_000, 25_000];
    const keptValues = [0, 10_000];
    const projectedMultipliers = [0, 0.4, 1.0, 1.3];
    const suffixDeltas = [0, 4_000];

    for (const previousSummaryTokens of prevValues) {
      for (const spanTokens of spanValues) {
        const replaced = previousSummaryTokens + spanTokens;
        const newSummaryTokens = Math.floor(replaced * 0.45);
        for (const keptTokens of keptValues) {
          const structural = replaced + keptTokens;
          for (const mult of projectedMultipliers) {
            const projectedTokensBefore = Math.round(structural * mult);
            const prepared = computeCompactionAccounting({
              previousSummaryTokens,
              spanTokens,
              keptTokens,
              projectedTokensBefore,
              newSummaryTokens,
            });

            expect(prepared.beneficial).toBe(true);
            if (!prepared.beneficial) continue;
            expect(prepared.replacedTokens).toBe(replaced);
            expect(prepared.savedTokens).toBeGreaterThan(0);
            expect(prepared.savedTokens).toBeLessThanOrEqual(prepared.tokensBefore);
            expect(prepared.estimatedTokensAfter).toBeGreaterThanOrEqual(0);
            expect(prepared.estimatedTokensAfter).toBeLessThan(prepared.tokensBefore);
            expect(prepared.estimatedTokensAfter).toBe(
              prepared.tokensBefore - prepared.savedTokens,
            );
            expect(prepared.structuralYield.savingsRatio).toBeGreaterThan(0);
            expect(prepared.structuralYield.savingsRatio).toBeLessThanOrEqual(1);

            for (const delta of suffixDeltas) {
              const liveBefore = prepared.tokensBefore + delta;
              const live = reconcileLiveApplyAccounting({
                currentBranchProjectedTokens: liveBefore,
                liveUsageTokens: liveBefore,
                savedTokens: prepared.savedTokens,
                preparedTokensBefore: prepared.tokensBefore,
              });
              expect(live.beneficial).toBe(true);
              if (!live.beneficial) continue;
              expect(live.liveTokensBefore).toBe(liveBefore);
              expect(live.savedTokens).toBeGreaterThan(0);
              expect(live.savedTokens).toBeLessThanOrEqual(live.liveTokensBefore);
              expect(live.liveEstimatedTokensAfter).toBeGreaterThanOrEqual(0);
              expect(live.liveEstimatedTokensAfter).toBeLessThan(live.liveTokensBefore);
              expect(live.liveEstimatedTokensAfter).toBe(live.liveTokensBefore - live.savedTokens);
              expect(live.structuralYield.savingsRatio).toBeGreaterThan(0);
              expect(live.structuralYield.savingsRatio).toBeLessThanOrEqual(1);
            }
          }
        }
      }
    }
  });

  test("rejects sub-ULP savedTokens whose subtraction leaves liveTokensBefore unchanged", () => {
    const live = reconcileLiveApplyAccounting({
      currentBranchProjectedTokens: 1_000,
      liveUsageTokens: 1_000,
      savedTokens: 1e-20,
      preparedTokensBefore: 1_000,
    });

    expect(live.beneficial).toBe(false);
    if (live.beneficial) return;
    expect(live.reason).toBe("no-reduction");
    expect(live.structuralYield).toBeUndefined();
    expect(live.liveEstimatedTokensAfter).toBe(live.liveTokensBefore);
  });

  const invalidLiveInputs: Array<{
    readonly field: keyof LiveApplyAccountingInput;
    readonly value: number;
  }> = [
    { field: "currentBranchProjectedTokens", value: Number.NaN },
    { field: "currentBranchProjectedTokens", value: Number.POSITIVE_INFINITY },
    { field: "currentBranchProjectedTokens", value: -1 },
    { field: "liveUsageTokens", value: Number.NaN },
    { field: "liveUsageTokens", value: Number.POSITIVE_INFINITY },
    { field: "liveUsageTokens", value: -1 },
    { field: "savedTokens", value: Number.NaN },
    { field: "savedTokens", value: Number.POSITIVE_INFINITY },
    { field: "savedTokens", value: -1 },
    { field: "preparedTokensBefore", value: Number.NaN },
    { field: "preparedTokensBefore", value: Number.POSITIVE_INFINITY },
    { field: "preparedTokensBefore", value: -1 },
  ];

  test.each(invalidLiveInputs)(
    "fails closed on invalid $field: $value",
    ({ field, value }) => {
      const live = reconcileLiveApplyAccounting({
        currentBranchProjectedTokens: 31_000,
        liveUsageTokens: 31_000,
        savedTokens: 9_500,
        preparedTokensBefore: 27_000,
        [field]: value,
      });

      expect(live.beneficial).toBe(false);
      if (live.beneficial) return;
      expect(live.reason).toBe("no-reduction");
      expect(live.structuralYield).toBeUndefined();
    },
  );
});
