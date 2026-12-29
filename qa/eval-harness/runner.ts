/**
 * Deterministic 25-fixture offline compaction eval CLI runner.
 * Supports `--write-baseline`, `--compare-baseline`, `--profile legacy|v2`,
 * `--src-root <path>`, `--format json|markdown|both`, and opt-in `--real-model`.
 */
import { existsSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { round4 } from "./probes";
import {
  EVAL_PROFILES,
  runAllAdaptedFixtures,
  type AdaptedFixtureRun,
  type EvalProfile,
  type FixtureRunTelemetry,
} from "./pipeline-adapter";
import { DEFAULT_EVAL_GATE, evaluateSuite } from "./rubric";
import type { FixtureEvaluation, GateViolation, StressCategory } from "./types";

export const EVAL_SCORECARD_SCHEMA = "piomo.early-compaction.eval-scorecard.v1" as const;

const REPO_ROOT = resolve(fileURLToPath(new URL("../..", import.meta.url)));
const DEFAULT_SRC_ROOT = resolve(REPO_ROOT, "src");
const DEFAULT_BASELINE_PATH = resolve(REPO_ROOT, "qa/eval-harness/baselines/db705c9.json");

export class EvalRunnerCliError extends Error {
  readonly code: "CLI_USAGE" | "BASELINE_MISSING";

  constructor(code: "CLI_USAGE" | "BASELINE_MISSING", message: string) {
    super(message);
    this.name = "EvalRunnerCliError";
    this.code = code;
  }
}

export type AggregateScorecardMetrics = {
  readonly truncatedRate: number;
  readonly splitToolPairRate: number;
  readonly negativeReductionCount: number;
  readonly meanTokenReduction: number;
  readonly artifactF1: number;
  readonly verbatimRecall: number;
  readonly driftDecay: number;
  readonly simulatedWarmCacheHitRate: number;
  readonly meanRubricScore: number;
  readonly maxDriftDecay: number;
};

export type FixtureScorecardRow = {
  readonly fixtureId: string;
  readonly kind: "replay" | "synthetic";
  readonly title: string;
  readonly stressCategory: StressCategory;
  readonly verbatimRecall: number;
  readonly prohibitionRecall: number;
  readonly artifactF1: number;
  readonly meanTokenReduction: number;
  readonly minTokenReduction: number;
  readonly negativeReductions: number;
  readonly splitToolPairDiscards: number;
  readonly truncatedCount: number;
  readonly driftDecay: number;
  readonly meanRubricScore: number;
  readonly simulatedWarmCacheHitRate: number;
  readonly checkpointScores: Readonly<Record<1 | 3 | 5, number>>;
  readonly gatePassed: boolean;
  readonly telemetry: FixtureRunTelemetry;
};

export type EvalScorecard = {
  readonly schema: typeof EVAL_SCORECARD_SCHEMA;
  readonly baselineCommit: string;
  readonly profile: EvalProfile;
  readonly realModel: boolean;
  readonly fixtureCount: number;
  readonly replayCount: number;
  readonly syntheticCount: number;
  readonly aggregate: AggregateScorecardMetrics;
  readonly fixtures: readonly FixtureScorecardRow[];
  readonly gate: {
    readonly passed: boolean;
    readonly exitCode: 0 | 1;
    readonly violationCount: number;
    readonly violations: readonly GateViolation[];
  };
};

export type MetricDiff = {
  readonly metric: keyof AggregateScorecardMetrics;
  readonly baseline: number;
  readonly current: number;
  readonly delta: number;
  readonly direction: "higher-better" | "lower-better";
  readonly status: "improved" | "unchanged" | "regressed";
};

export type BaselineComparison = {
  readonly baselineCommit: string;
  readonly currentProfile: EvalProfile;
  readonly baselineProfile: EvalProfile;
  readonly diffZero: boolean;
  readonly aggregateDiffs: readonly MetricDiff[];
  readonly regressions: readonly MetricDiff[];
  readonly fixtureDiffCount: number;
};

const AGGREGATE_POLARITY: ReadonlyArray<readonly [keyof AggregateScorecardMetrics, "higher-better" | "lower-better"]> = [
  ["truncatedRate", "lower-better"],
  ["splitToolPairRate", "lower-better"],
  ["negativeReductionCount", "lower-better"],
  ["meanTokenReduction", "higher-better"],
  ["artifactF1", "higher-better"],
  ["verbatimRecall", "higher-better"],
  ["driftDecay", "lower-better"],
  ["simulatedWarmCacheHitRate", "higher-better"],
];

function mean(values: readonly number[]): number {
  return values.length === 0 ? 0 : round4(values.reduce((acc, v) => acc + v, 0) / values.length);
}

export function buildScorecard(input: {
  readonly runs: readonly AdaptedFixtureRun[];
  readonly baselineCommit: string;
  readonly profile: EvalProfile;
  readonly realModel: boolean;
}): EvalScorecard {
  const suite = evaluateSuite(
    input.runs.map((r) => r.fixture),
    DEFAULT_EVAL_GATE,
  );
  const evalById = new Map<string, FixtureEvaluation>(suite.fixtures.map((f) => [f.fixtureId, f]));

  const rows: FixtureScorecardRow[] = input.runs.map((run) => {
    const ev = evalById.get(run.fixture.id);
    if (!ev) throw new Error(`Missing evaluation for fixture ${run.fixture.id}`);
    return {
      fixtureId: run.fixture.id,
      kind: run.kind,
      title: run.fixture.title,
      stressCategory: run.fixture.stressCategory,
      verbatimRecall: ev.aggregate.verbatimRecall,
      prohibitionRecall: ev.aggregate.prohibitionRecall,
      artifactF1: ev.aggregate.artifactF1,
      meanTokenReduction: ev.aggregate.meanReductionRatio,
      minTokenReduction: ev.aggregate.minReductionRatio,
      negativeReductions: ev.aggregate.negativeReductions + run.telemetry.negativeApplyReductions,
      splitToolPairDiscards: Math.max(ev.aggregate.splitToolPairDiscards, run.telemetry.splitToolPairDiscards),
      truncatedCount: Math.max(ev.aggregate.truncatedCount, run.telemetry.truncatedJobs),
      driftDecay: ev.aggregate.multiCompactionStabilityDecay,
      meanRubricScore: ev.aggregate.meanRubricScore,
      simulatedWarmCacheHitRate: run.telemetry.simulatedWarmCacheHitRate,
      checkpointScores: {
        1: ev.checkpoints[1].meanScore,
        3: ev.checkpoints[3].meanScore,
        5: ev.checkpoints[5].meanScore,
      },
      gatePassed: ev.gate.passed,
      telemetry: run.telemetry,
    };
  });

  const totalCheckpoints = rows.length * 3;
  const totalJobs = rows.reduce((s, r) => s + r.telemetry.jobEnds, 0);
  const totalTruncated = rows.reduce((s, r) => s + r.truncatedCount, 0);
  const totalSplitDiscards = rows.reduce((s, r) => s + r.splitToolPairDiscards, 0);
  const totalAttempts = Math.max(totalJobs + totalSplitDiscards, totalCheckpoints);

  const aggregate: AggregateScorecardMetrics = {
    truncatedRate: totalAttempts === 0 ? 0 : round4(totalTruncated / totalAttempts),
    splitToolPairRate: totalAttempts === 0 ? 0 : round4(totalSplitDiscards / totalAttempts),
    negativeReductionCount: rows.reduce((s, r) => s + r.negativeReductions, 0),
    meanTokenReduction: mean(rows.map((r) => r.meanTokenReduction)),
    artifactF1: mean(rows.map((r) => r.artifactF1)),
    verbatimRecall: mean(rows.map((r) => r.verbatimRecall)),
    driftDecay: mean(rows.map((r) => r.driftDecay)),
    simulatedWarmCacheHitRate: mean(rows.map((r) => r.simulatedWarmCacheHitRate)),
    meanRubricScore: mean(rows.map((r) => r.meanRubricScore)),
    maxDriftDecay: rows.length === 0 ? 0 : round4(Math.max(...rows.map((r) => r.driftDecay))),
  };

  return {
    schema: EVAL_SCORECARD_SCHEMA,
    baselineCommit: input.baselineCommit,
    profile: input.profile,
    realModel: input.realModel,
    fixtureCount: rows.length,
    replayCount: rows.filter((r) => r.kind === "replay").length,
    syntheticCount: rows.filter((r) => r.kind === "synthetic").length,
    aggregate,
    fixtures: rows,
    gate: {
      passed: suite.gate.passed,
      exitCode: suite.gate.exitCode,
      violationCount: suite.gate.violations.length,
      violations: suite.gate.violations,
    },
  };
}

export function compareScorecards(current: EvalScorecard, baseline: EvalScorecard): BaselineComparison {
  const aggregateDiffs: MetricDiff[] = AGGREGATE_POLARITY.map(([metric, direction]) => {
    const baseVal = baseline.aggregate[metric];
    const curVal = current.aggregate[metric];
    const delta = round4(curVal - baseVal);
    const unchanged = Math.abs(delta) <= 0.0001;
    const improved = !unchanged && (direction === "higher-better" ? delta > 0 : delta < 0);
    return {
      metric,
      baseline: baseVal,
      current: curVal,
      delta,
      direction,
      status: unchanged ? "unchanged" : improved ? "improved" : "regressed",
    };
  });

  const baseById = new Map(baseline.fixtures.map((f) => [f.fixtureId, f]));
  let fixtureDiffCount = 0;
  for (const row of current.fixtures) {
    const prev = baseById.get(row.fixtureId);
    if (!prev || JSON.stringify(row) !== JSON.stringify(prev)) fixtureDiffCount += 1;
  }
  const regressions = aggregateDiffs.filter((d) => d.status === "regressed");
  const diffZero = aggregateDiffs.every((d) => d.delta === 0) && fixtureDiffCount === 0;
  return {
    baselineCommit: baseline.baselineCommit,
    currentProfile: current.profile,
    baselineProfile: baseline.profile,
    diffZero,
    aggregateDiffs,
    regressions,
    fixtureDiffCount,
  };
}

export function formatMarkdownReport(
  scorecard: EvalScorecard,
  durationMs: number,
  comparison?: BaselineComparison,
): string {
  const a = scorecard.aggregate;
  const lines = [
    `# Early-Compaction Eval Scorecard (${scorecard.profile}, ${scorecard.fixtureCount} fixtures, ${durationMs}ms)`,
    "",
    "| Metric | Value |",
    "| --- | ---: |",
    `| truncatedRate | ${a.truncatedRate} |`,
    `| splitToolPairRate | ${a.splitToolPairRate} |`,
    `| negativeReductionCount | ${a.negativeReductionCount} |`,
    `| meanTokenReduction | ${a.meanTokenReduction} |`,
    `| artifactF1 | ${a.artifactF1} |`,
    `| verbatimRecall | ${a.verbatimRecall} |`,
    `| driftDecay | ${a.driftDecay} (max ${a.maxDriftDecay}) |`,
    `| simulatedWarmCacheHitRate | ${a.simulatedWarmCacheHitRate} |`,
    `| meanRubricScore | ${a.meanRubricScore} |`,
  ];
  if (comparison) {
    lines.push(
      "",
      `## Paired A/B Diff vs Baseline (${comparison.baselineCommit}, diffZero=${String(comparison.diffZero)}, regressions=${comparison.regressions.length})`,
      "",
      "| Metric | Baseline | Current | Delta | Status |",
      "| --- | ---: | ---: | ---: | --- |",
      ...comparison.aggregateDiffs.map(
        (d) => `| ${d.metric} | ${d.baseline} | ${d.current} | ${d.delta >= 0 ? `+${d.delta}` : d.delta} | ${d.status} |`,
      ),
    );
  }
  return lines.join("\n");
}

type RunnerCliArgs = {
  readonly profile: EvalProfile;
  readonly srcRoot: string;
  readonly baselinePath: string;
  readonly baselineCommit: string;
  readonly writeBaseline: boolean;
  readonly compareBaseline: boolean;
  readonly enforceGate: boolean;
  readonly realModel: boolean;
  readonly format: "json" | "markdown" | "both";
  readonly outPath?: string;
};

export function parseRunnerArgs(argv: readonly string[]): RunnerCliArgs {
  let profile: EvalProfile = "legacy";
  let srcRoot = process.env.EC_EVAL_SRC_ROOT ? resolve(process.env.EC_EVAL_SRC_ROOT) : DEFAULT_SRC_ROOT;
  let baselinePath = DEFAULT_BASELINE_PATH;
  let baselineCommit = "db705c9";
  let writeBaseline = false;
  let compareBaseline = false;
  let enforceGate = false;
  let realModel = false;
  let format: "json" | "markdown" | "both" = "markdown";
  let outPath: string | undefined;

  for (let i = 0; i < argv.length; i += 1) {
    const arg = argv[i];
    if (arg === "--profile") {
      const val = argv[++i];
      if (!val || !EVAL_PROFILES.includes(val as EvalProfile)) {
        throw new EvalRunnerCliError("CLI_USAGE", `--profile must be one of: ${EVAL_PROFILES.join(", ")}`);
      }
      profile = val as EvalProfile;
    } else if (arg === "--src-root") {
      const val = argv[++i];
      if (!val) throw new EvalRunnerCliError("CLI_USAGE", "Missing path after --src-root");
      srcRoot = resolve(val);
    } else if (arg === "--baseline-path") {
      const val = argv[++i];
      if (!val) throw new EvalRunnerCliError("CLI_USAGE", "Missing path after --baseline-path");
      baselinePath = resolve(val);
    } else if (arg === "--baseline-commit") {
      const val = argv[++i];
      if (!val) throw new EvalRunnerCliError("CLI_USAGE", "Missing sha after --baseline-commit");
      baselineCommit = val;
    } else if (arg === "--write-baseline") {
      writeBaseline = true;
    } else if (arg === "--compare-baseline") {
      compareBaseline = true;
    } else if (arg === "--enforce-gate") {
      enforceGate = true;
    } else if (arg === "--real-model") {
      realModel = true;
    } else if (arg === "--format") {
      const val = argv[++i];
      if (val !== "json" && val !== "markdown" && val !== "both") {
        throw new EvalRunnerCliError("CLI_USAGE", "--format must be json, markdown, or both");
      }
      format = val;
    } else if (arg === "--out") {
      const val = argv[++i];
      if (!val) throw new EvalRunnerCliError("CLI_USAGE", "Missing path after --out");
      outPath = resolve(val);
    } else {
      throw new EvalRunnerCliError("CLI_USAGE", `Unknown argument: ${arg}`);
    }
  }
  return { profile, srcRoot, baselinePath, baselineCommit, writeBaseline, compareBaseline, enforceGate, realModel, format, outPath };
}

async function runCli(): Promise<void> {
  try {
    const args = parseRunnerArgs(process.argv.slice(2));
    const started = performance.now();
    const runs = await runAllAdaptedFixtures({
      profile: args.profile,
      srcRoot: args.srcRoot,
      realModel: args.realModel,
    });
    const scorecard = buildScorecard({
      runs,
      baselineCommit: args.baselineCommit,
      profile: args.profile,
      realModel: args.realModel,
    });
    const durationMs = Math.round(performance.now() - started);

    if (args.writeBaseline) {
      mkdirSync(dirname(args.baselinePath), { recursive: true });
      writeFileSync(args.baselinePath, `${JSON.stringify(scorecard, null, 2)}\n`, "utf8");
    }
    if (args.outPath) {
      mkdirSync(dirname(args.outPath), { recursive: true });
      writeFileSync(args.outPath, `${JSON.stringify(scorecard, null, 2)}\n`, "utf8");
    }

    let comparison: BaselineComparison | undefined;
    if (args.compareBaseline) {
      if (!existsSync(args.baselinePath)) {
        throw new EvalRunnerCliError("BASELINE_MISSING", `Baseline not found: ${args.baselinePath}`);
      }
      const baseline: EvalScorecard = JSON.parse(readFileSync(args.baselinePath, "utf8"));
      comparison = compareScorecards(scorecard, baseline);
    }

    if (args.format === "json") {
      console.log(JSON.stringify({ durationMs, scorecard, ...(comparison ? { comparison } : {}) }, null, 2));
    } else if (args.format === "both") {
      console.log(formatMarkdownReport(scorecard, durationMs, comparison));
      console.log("\n```json");
      console.log(JSON.stringify({ durationMs, aggregate: scorecard.aggregate, ...(comparison ? { comparison } : {}) }, null, 2));
      console.log("```");
    } else {
      console.log(formatMarkdownReport(scorecard, durationMs, comparison));
    }

    const regressed = comparison !== undefined && comparison.regressions.length > 0;
    const gateFailed = args.enforceGate && !scorecard.gate.passed;
    process.exit(regressed || gateFailed ? 1 : 0);
  } catch (err) { // no-excuse-ok: catch
    console.error(err instanceof Error ? err.message : String(err));
    process.exit(2);
  }
}

if (import.meta.main) {
  void runCli();
}
