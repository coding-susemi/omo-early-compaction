/**
 * Unit-consistent token accounting for early compaction generation and live apply.
 *
 * Pure TypeScript with zero external dependencies. `replacedTokens` is always
 * `spanTokens + previousSummaryTokens` across `notes`, `cliff-leaf`, and `rewrite*`.
 */

export type NoReductionReason = "no-reduction";

export interface StructuralYield {
  readonly savedTokens: number;
  readonly savingsRatio: number;
}

export interface CompactionAccountingInput {
  readonly previousSummaryTokens: number;
  readonly spanTokens: number;
  readonly keptTokens: number;
  readonly projectedTokensBefore: number;
  readonly newSummaryTokens: number;
}

interface CompactionAccountingBase {
  readonly tokensBefore: number;
  readonly replacedTokens: number;
  readonly newSummaryTokens: number;
  readonly savedTokens: number;
  readonly estimatedTokensAfter: number;
}

export interface LiveApplyAccountingInput {
  readonly currentBranchProjectedTokens?: number | null | undefined;
  readonly liveUsageTokens?: number | null | undefined;
  readonly savedTokens: number;
  readonly preparedTokensBefore: number;
}

interface LiveApplyAccountingBase {
  readonly liveTokensBefore: number;
  readonly liveEstimatedTokensAfter: number;
  readonly savedTokens: number;
}

interface BeneficialAccounting { readonly beneficial: true; readonly structuralYield: StructuralYield; }
interface NoReductionAccounting { readonly beneficial: false; readonly reason: NoReductionReason; readonly structuralYield: undefined; }

export type CompactionAccountingResult = CompactionAccountingBase &
  (BeneficialAccounting | NoReductionAccounting);

export type LiveApplyAccountingResult = LiveApplyAccountingBase &
  (BeneficialAccounting | NoReductionAccounting);

function isNonNegativeFinite(value: number): boolean {
  return Number.isFinite(value) && value >= 0;
}

function isOptionalNonNegativeFinite(value: number | null | undefined): boolean {
  return value == null || isNonNegativeFinite(value);
}

function positiveFinite(value: number | null | undefined): number | undefined {
  return typeof value === "number" && Number.isFinite(value) && value > 0 ? value : undefined;
}

function scalePositiveSavings(rawSaved: number, targetBefore: number, sourceBefore: number): number {
  const scaled = (rawSaved * targetBefore) / sourceBefore;
  return targetBefore >= 1
    ? Math.min(targetBefore, Math.max(1, Math.round(scaled)))
    : Math.min(targetBefore, scaled);
}

function noReductionCompaction(base: CompactionAccountingBase): CompactionAccountingResult {
  return { ...base, beneficial: false, reason: "no-reduction", structuralYield: undefined };
}

function noReductionLive(base: LiveApplyAccountingBase): LiveApplyAccountingResult {
  return { ...base, beneficial: false, reason: "no-reduction", structuralYield: undefined };
}

export function computeCompactionAccounting(
  input: CompactionAccountingInput,
): CompactionAccountingResult {
  const requiredValues = [input.previousSummaryTokens, input.spanTokens, input.keptTokens, input.projectedTokensBefore];
  if (!requiredValues.every(isNonNegativeFinite)) {
    return noReductionCompaction({ tokensBefore: 0, replacedTokens: 0, newSummaryTokens: 0, savedTokens: 0, estimatedTokensAfter: 0 });
  }

  const { previousSummaryTokens, spanTokens, keptTokens, projectedTokensBefore } = input;
  const replacedTokens = spanTokens + previousSummaryTokens;
  const structuralTokensBefore = replacedTokens + keptTokens;
  const tokensBefore = projectedTokensBefore > 0 ? projectedTokensBefore : structuralTokensBefore;

  if (!isNonNegativeFinite(input.newSummaryTokens)) {
    return noReductionCompaction({ tokensBefore, replacedTokens, newSummaryTokens: 0, savedTokens: 0, estimatedTokensAfter: tokensBefore });
  }

  const newSummaryTokens = input.newSummaryTokens;
  const rawSavedTokens = replacedTokens - newSummaryTokens;
  if (newSummaryTokens >= replacedTokens) {
    return noReductionCompaction({
      tokensBefore,
      replacedTokens,
      newSummaryTokens,
      savedTokens: rawSavedTokens,
      estimatedTokensAfter: tokensBefore - rawSavedTokens,
    });
  }

  const savedTokens =
    projectedTokensBefore > 0 && projectedTokensBefore < structuralTokensBefore
      ? scalePositiveSavings(rawSavedTokens, projectedTokensBefore, structuralTokensBefore)
      : rawSavedTokens;
  const estimatedTokensAfter = tokensBefore - savedTokens;
  if (!(estimatedTokensAfter < tokensBefore)) {
    return noReductionCompaction({ tokensBefore, replacedTokens, newSummaryTokens, savedTokens, estimatedTokensAfter });
  }

  return {
    beneficial: true,
    tokensBefore,
    replacedTokens,
    newSummaryTokens,
    savedTokens,
    estimatedTokensAfter,
    structuralYield: { savedTokens, savingsRatio: savedTokens / tokensBefore },
  };
}

export function reconcileLiveApplyAccounting(
  input: LiveApplyAccountingInput,
): LiveApplyAccountingResult {
  const liveInputsValid =
    isOptionalNonNegativeFinite(input.currentBranchProjectedTokens) &&
    isOptionalNonNegativeFinite(input.liveUsageTokens) &&
    isNonNegativeFinite(input.preparedTokensBefore);
  if (!liveInputsValid) {
    return noReductionLive({ liveTokensBefore: 0, liveEstimatedTokensAfter: 0, savedTokens: 0 });
  }

  const projected = positiveFinite(input.currentBranchProjectedTokens);
  const liveUsage = positiveFinite(input.liveUsageTokens);
  const liveTokensBefore =
    projected !== undefined && liveUsage !== undefined
      ? Math.max(projected, liveUsage)
      : (projected ?? liveUsage ?? input.preparedTokensBefore);

  if (!Number.isFinite(input.savedTokens)) {
    return noReductionLive({ liveTokensBefore, liveEstimatedTokensAfter: liveTokensBefore, savedTokens: 0 });
  }
  if (input.savedTokens <= 0) {
    return noReductionLive({
      liveTokensBefore,
      liveEstimatedTokensAfter: liveTokensBefore - input.savedTokens,
      savedTokens: input.savedTokens,
    });
  }
  if (liveTokensBefore <= 0) {
    return noReductionLive({ liveTokensBefore: 0, liveEstimatedTokensAfter: 0, savedTokens: 0 });
  }

  const savedTokens =
    input.savedTokens <= liveTokensBefore
      ? input.savedTokens
      : input.preparedTokensBefore > input.savedTokens
        ? scalePositiveSavings(input.savedTokens, liveTokensBefore, input.preparedTokensBefore)
        : liveTokensBefore;
  const liveEstimatedTokensAfter = liveTokensBefore - savedTokens;
  if (!(liveEstimatedTokensAfter < liveTokensBefore)) {
    return noReductionLive({ liveTokensBefore, liveEstimatedTokensAfter, savedTokens });
  }

  return {
    beneficial: true,
    liveTokensBefore,
    liveEstimatedTokensAfter,
    savedTokens,
    structuralYield: { savedTokens, savingsRatio: savedTokens / liveTokensBefore },
  };
}
