/**
 * Live metrics.jsonl release gate evaluator for IMPROVEMENT-ROADMAP.md §4.3.
 * Pure JSONL window evaluator + standalone CLI (`--input`, `--min-jobs`, `--window-hours`).
 */
import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { round4 } from "./probes";

export const TELEMETRY_GATE_SCHEMA = "piomo.early-compaction.telemetry-gate.v1" as const;
export const GEMINI_NEON_NEEDLE = "gemini-4-neon" as const;

export const TELEMETRY_FAILURE_CODES = [
  "INSUFFICIENT_SAMPLE",
  "TRUNCATION_RATE_EXCEEDED",
  "SPLIT_TOOL_PAIR_EXCEEDED",
  "LATENCY_P50_EXCEEDED",
  "LATENCY_P95_EXCEEDED",
  "NEGATIVE_REDUCTION_DETECTED",
  "CACHE_HIT_RATE_BELOW_THRESHOLD",
  "CACHE_HIT_SAMPLE_MISSING",
] as const;
export type TelemetryFailureCode = (typeof TELEMETRY_FAILURE_CODES)[number];

export class TelemetryGateCliError extends Error {
  readonly code: "CLI_USAGE" | "IO_ERROR";

  constructor(code: "CLI_USAGE" | "IO_ERROR", message: string) {
    super(message);
    this.name = "TelemetryGateCliError";
    this.code = code;
  }
}

export type TelemetryGateThresholds = {
  readonly minJobs: number;
  readonly windowHours: number;
  readonly maxTruncatedRate: number;
  readonly maxSplitToolPairRate: number;
  readonly maxLatencyP50Ms: number;
  readonly maxLatencyP95Ms: number;
  readonly maxNegativeReductions: number;
  readonly minGeminiNeonCacheHitP50: number;
};

export const DEFAULT_TELEMETRY_THRESHOLDS: TelemetryGateThresholds = {
  minJobs: 100,
  windowHours: 24,
  maxTruncatedRate: 0.02,
  maxSplitToolPairRate: 0,
  maxLatencyP50Ms: 15_000,
  maxLatencyP95Ms: 30_000,
  maxNegativeReductions: 0,
  minGeminiNeonCacheHitP50: 0.6,
} as const;

export type ParsedMetricRow = {
  readonly tsMs: number;
  readonly tsIso: string;
  readonly model: string;
  readonly event: string;
  readonly raw: Readonly<Record<string, unknown>>;
};

export type ParsedJsonlResult = {
  readonly rows: readonly ParsedMetricRow[];
  readonly malformedLines: number;
};

export type TelemetryGateFailure = {
  readonly code: TelemetryFailureCode;
  readonly actual: number | null;
  readonly threshold: number;
  readonly message: string;
};

export type TelemetryGateMetrics = {
  readonly totalRowsInWindow: number;
  readonly malformedLines: number;
  readonly jobEndCount: number;
  readonly readyJobCount: number;
  readonly truncatedJobCount: number;
  readonly truncatedRate: number;
  readonly discardCount: number;
  readonly splitToolPairDiscards: number;
  readonly splitToolPairRate: number;
  readonly latencyP50Ms: number | null;
  readonly latencyP95Ms: number | null;
  readonly applyOkCount: number;
  readonly negativeReductionCount: number;
  readonly geminiNeonNextUsageCount: number;
  readonly geminiNeonCacheHitP50: number | null;
};

export type TelemetryGateEvaluation = {
  readonly schema: typeof TELEMETRY_GATE_SCHEMA;
  readonly passed: boolean;
  readonly exitCode: 0 | 1;
  readonly windowFromIso: string | null;
  readonly windowToIso: string | null;
  readonly thresholds: TelemetryGateThresholds;
  readonly metrics: TelemetryGateMetrics;
  readonly failureCodes: readonly TelemetryFailureCode[];
  readonly failures: readonly TelemetryGateFailure[];
};

export type EvaluateTelemetryInput = {
  readonly parsed: ParsedJsonlResult;
  readonly thresholds?: Partial<TelemetryGateThresholds>;
  readonly asOfMs?: number;
};

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function readNum(raw: Readonly<Record<string, unknown>>, key: string): number | null {
  const val = raw[key];
  return typeof val === "number" && Number.isFinite(val) ? val : null;
}

function readStr(raw: Readonly<Record<string, unknown>>, key: string): string | null {
  const val = raw[key];
  return typeof val === "string" ? val : null;
}

export function percentile(values: readonly number[], p: number): number | null {
  if (values.length === 0) return null;
  const sorted = [...values].sort((a, b) => a - b);
  const rank = Math.min(sorted.length - 1, Math.max(0, Math.ceil((p / 100) * sorted.length) - 1));
  return sorted[rank] ?? null;
}

export function parseMetricsJsonl(content: string): ParsedJsonlResult {
  const rows: ParsedMetricRow[] = [];
  let malformedLines = 0;

  for (const rawLine of content.split(/\r?\n/)) {
    const line = rawLine.trim();
    if (line.length === 0) continue;
    let decoded: unknown;
    try {
      decoded = JSON.parse(line);
    } catch (err) {
      if (err instanceof SyntaxError) {
        malformedLines += 1;
        continue;
      }
      throw err;
    }
    if (!isRecord(decoded)) {
      malformedLines += 1;
      continue;
    }
    const tsIso = readStr(decoded, "ts");
    const event = readStr(decoded, "event");
    if (tsIso === null || event === null) {
      malformedLines += 1;
      continue;
    }
    const tsMs = Date.parse(tsIso);
    if (!Number.isFinite(tsMs)) {
      malformedLines += 1;
      continue;
    }
    rows.push({ tsMs, tsIso, model: readStr(decoded, "model") ?? "", event, raw: decoded });
  }
  return { rows, malformedLines };
}

export function evaluateTelemetryWindow(input: EvaluateTelemetryInput): TelemetryGateEvaluation {
  const thresholds: TelemetryGateThresholds = {
    ...DEFAULT_TELEMETRY_THRESHOLDS,
    ...input.thresholds,
  };
  const allRows = input.parsed.rows;
  const windowToMs =
    input.asOfMs ??
    (allRows.length > 0 ? Math.max(...allRows.map((row) => row.tsMs)) : null);
  const windowFromMs = windowToMs === null ? null : windowToMs - thresholds.windowHours * 3_600_000;
  const inWindow =
    windowFromMs === null || windowToMs === null
      ? []
      : allRows.filter((row) => row.tsMs >= windowFromMs && row.tsMs <= windowToMs);

  let jobEndCount = 0;
  let truncatedJobCount = 0;
  const readyLatencies: number[] = [];
  const allLatencies: number[] = [];
  let discardCount = 0;
  let splitToolPairDiscards = 0;
  let applyOkCount = 0;
  let negativeReductionCount = 0;
  const geminiNeonHitRates: number[] = [];

  for (const row of inWindow) {
    if (row.event === "job_end") {
      jobEndCount += 1;
      const outcome = readStr(row.raw, "outcome");
      const reason = readStr(row.raw, "reason");
      const ms = readNum(row.raw, "ms");
      if (reason === "truncated") truncatedJobCount += 1;
      if (ms !== null && ms >= 0) {
        allLatencies.push(ms);
        if (outcome === "ready") readyLatencies.push(ms);
      }
    } else if (row.event === "discard") {
      discardCount += 1;
      if (readStr(row.raw, "reason") === "split-tool-pair") splitToolPairDiscards += 1;
    } else if (row.event === "apply") {
      if (readStr(row.raw, "result") === "ok") {
        applyOkCount += 1;
        const before = readNum(row.raw, "tokensBefore");
        const after = readNum(row.raw, "estimatedTokensAfter");
        if (before !== null && after !== null && before > 0 && after > before) {
          negativeReductionCount += 1;
        }
      }
    } else if (row.event === "next_usage" && row.model.toLowerCase().includes(GEMINI_NEON_NEEDLE)) {
      const inp = readNum(row.raw, "input") ?? 0;
      const cacheRead = readNum(row.raw, "cacheRead") ?? 0;
      const cacheWrite = readNum(row.raw, "cacheWrite") ?? 0;
      const total = inp + cacheRead + cacheWrite;
      if (total > 0) geminiNeonHitRates.push(cacheRead / total);
    }
  }

  const latencySample = readyLatencies.length > 0 ? readyLatencies : allLatencies;
  const rawP50 = percentile(latencySample, 50);
  const rawP95 = percentile(latencySample, 95);
  const rawCacheP50 = percentile(geminiNeonHitRates, 50);

  const metrics: TelemetryGateMetrics = {
    totalRowsInWindow: inWindow.length,
    malformedLines: input.parsed.malformedLines,
    jobEndCount,
    readyJobCount: readyLatencies.length,
    truncatedJobCount,
    truncatedRate: jobEndCount === 0 ? 0 : round4(truncatedJobCount / jobEndCount),
    discardCount,
    splitToolPairDiscards,
    splitToolPairRate: discardCount === 0 ? 0 : round4(splitToolPairDiscards / discardCount),
    latencyP50Ms: rawP50 === null ? null : Math.round(rawP50),
    latencyP95Ms: rawP95 === null ? null : Math.round(rawP95),
    applyOkCount,
    negativeReductionCount,
    geminiNeonNextUsageCount: geminiNeonHitRates.length,
    geminiNeonCacheHitP50: rawCacheP50 === null ? null : round4(rawCacheP50),
  };

  const failures: TelemetryGateFailure[] = [];
  if (metrics.jobEndCount < thresholds.minJobs) {
    failures.push({
      code: "INSUFFICIENT_SAMPLE",
      actual: metrics.jobEndCount,
      threshold: thresholds.minJobs,
      message: `INSUFFICIENT_SAMPLE: job_end count ${metrics.jobEndCount} < minJobs ${thresholds.minJobs}`,
    });
  }
  if (metrics.truncatedRate > thresholds.maxTruncatedRate) {
    failures.push({
      code: "TRUNCATION_RATE_EXCEEDED",
      actual: metrics.truncatedRate,
      threshold: thresholds.maxTruncatedRate,
      message: `TRUNCATION_RATE_EXCEEDED: truncated rate ${(metrics.truncatedRate * 100).toFixed(2)}% (${metrics.truncatedJobCount}/${metrics.jobEndCount}) > ${(thresholds.maxTruncatedRate * 100).toFixed(2)}%`,
    });
  }
  if (metrics.splitToolPairDiscards > 0 || metrics.splitToolPairRate > thresholds.maxSplitToolPairRate) {
    failures.push({
      code: "SPLIT_TOOL_PAIR_EXCEEDED",
      actual: metrics.splitToolPairDiscards,
      threshold: thresholds.maxSplitToolPairRate,
      message: `SPLIT_TOOL_PAIR_EXCEEDED: ${metrics.splitToolPairDiscards} recoverable split-tool-pair discard(s)`,
    });
  }
  if (metrics.latencyP50Ms !== null && metrics.latencyP50Ms > thresholds.maxLatencyP50Ms) {
    failures.push({
      code: "LATENCY_P50_EXCEEDED",
      actual: metrics.latencyP50Ms,
      threshold: thresholds.maxLatencyP50Ms,
      message: `LATENCY_P50_EXCEEDED: p50 ${metrics.latencyP50Ms}ms > ${thresholds.maxLatencyP50Ms}ms`,
    });
  }
  if (metrics.latencyP95Ms !== null && metrics.latencyP95Ms > thresholds.maxLatencyP95Ms) {
    failures.push({
      code: "LATENCY_P95_EXCEEDED",
      actual: metrics.latencyP95Ms,
      threshold: thresholds.maxLatencyP95Ms,
      message: `LATENCY_P95_EXCEEDED: p95 ${metrics.latencyP95Ms}ms > ${thresholds.maxLatencyP95Ms}ms`,
    });
  }
  if (metrics.negativeReductionCount > thresholds.maxNegativeReductions) {
    failures.push({
      code: "NEGATIVE_REDUCTION_DETECTED",
      actual: metrics.negativeReductionCount,
      threshold: thresholds.maxNegativeReductions,
      message: `NEGATIVE_REDUCTION_DETECTED: ${metrics.negativeReductionCount} apply row(s) expanded context`,
    });
  }
  if (metrics.geminiNeonNextUsageCount === 0) {
    failures.push({
      code: "CACHE_HIT_SAMPLE_MISSING",
      actual: null,
      threshold: thresholds.minGeminiNeonCacheHitP50,
      message: "CACHE_HIT_SAMPLE_MISSING: no gemini-4-neon next_usage rows in window",
    });
  } else if (
    metrics.geminiNeonCacheHitP50 !== null &&
    metrics.geminiNeonCacheHitP50 < thresholds.minGeminiNeonCacheHitP50
  ) {
    failures.push({
      code: "CACHE_HIT_RATE_BELOW_THRESHOLD",
      actual: metrics.geminiNeonCacheHitP50,
      threshold: thresholds.minGeminiNeonCacheHitP50,
      message: `CACHE_HIT_RATE_BELOW_THRESHOLD: gemini-4-neon cache hit p50 ${(metrics.geminiNeonCacheHitP50 * 100).toFixed(2)}% < ${(thresholds.minGeminiNeonCacheHitP50 * 100).toFixed(2)}%`,
    });
  }

  const passed = failures.length === 0;
  return {
    schema: TELEMETRY_GATE_SCHEMA,
    passed,
    exitCode: passed ? 0 : 1,
    windowFromIso: windowFromMs === null ? null : new Date(windowFromMs).toISOString(),
    windowToIso: windowToMs === null ? null : new Date(windowToMs).toISOString(),
    thresholds,
    metrics,
    failureCodes: failures.map((f) => f.code),
    failures,
  };
}

type ParsedCliArgs = {
  readonly inputPath: string;
  readonly minJobs: number;
  readonly windowHours: number;
  readonly asOfMs?: number;
  readonly format: "json" | "text";
};

function parsePositiveNumber(flag: string, value: string | undefined): number {
  if (value === undefined) throw new TelemetryGateCliError("CLI_USAGE", `Missing value for ${flag}`);
  const parsed = Number(value);
  if (!Number.isFinite(parsed) || parsed <= 0) {
    throw new TelemetryGateCliError("CLI_USAGE", `${flag} must be a positive number, got: ${value}`);
  }
  return parsed;
}

export function parseTelemetryCliArgs(argv: readonly string[]): ParsedCliArgs {
  let inputPath: string | undefined;
  let minJobs = DEFAULT_TELEMETRY_THRESHOLDS.minJobs;
  let windowHours = DEFAULT_TELEMETRY_THRESHOLDS.windowHours;
  let asOfMs: number | undefined;
  let format: "json" | "text" = "json";

  for (let i = 0; i < argv.length; i += 1) {
    const arg = argv[i];
    if (arg === "--input") {
      inputPath = argv[++i];
    } else if (arg === "--min-jobs") {
      minJobs = Math.floor(parsePositiveNumber("--min-jobs", argv[++i]));
    } else if (arg === "--window-hours") {
      windowHours = parsePositiveNumber("--window-hours", argv[++i]);
    } else if (arg === "--as-of") {
      const raw = argv[++i];
      const parsed = raw ? Date.parse(raw) : Number.NaN;
      if (!Number.isFinite(parsed)) throw new TelemetryGateCliError("CLI_USAGE", `Invalid --as-of ISO timestamp: ${String(raw)}`);
      asOfMs = parsed;
    } else if (arg === "--format") {
      const val = argv[++i];
      if (val !== "json" && val !== "text") throw new TelemetryGateCliError("CLI_USAGE", `--format must be json or text`);
      format = val;
    } else {
      throw new TelemetryGateCliError("CLI_USAGE", `Unknown option: ${arg}`);
    }
  }
  if (!inputPath) throw new TelemetryGateCliError("CLI_USAGE", "Required option missing: --input <metrics.jsonl>");
  return { inputPath: resolve(inputPath), minJobs, windowHours, asOfMs, format };
}

export function formatTelemetryText(result: TelemetryGateEvaluation): string {
  const m = result.metrics;
  const status = result.passed ? "PASS" : `FAIL (${result.failureCodes.join(", ")})`;
  const lines = [
    `Telemetry Gate: ${status}`,
    `Window: ${result.windowFromIso ?? "n/a"} .. ${result.windowToIso ?? "n/a"} (${m.totalRowsInWindow} rows)`,
    `Jobs: ${m.jobEndCount} (min ${result.thresholds.minJobs}), truncated=${m.truncatedJobCount} (${(m.truncatedRate * 100).toFixed(2)}%)`,
    `Latency: p50=${m.latencyP50Ms ?? "n/a"}ms, p95=${m.latencyP95Ms ?? "n/a"}ms`,
    `Safety: split-tool-pair=${m.splitToolPairDiscards}/${m.discardCount}, negative-reductions=${m.negativeReductionCount}/${m.applyOkCount}`,
    `Cache (gemini-4-neon): p50=${m.geminiNeonCacheHitP50 === null ? "n/a" : `${(m.geminiNeonCacheHitP50 * 100).toFixed(2)}%`} (n=${m.geminiNeonNextUsageCount})`,
    ...result.failures.map((f) => `  - ${f.message}`),
  ];
  return lines.join("\n");
}

function runCli(): void {
  try {
    const args = parseTelemetryCliArgs(process.argv.slice(2));
    let content: string;
    try {
      content = readFileSync(args.inputPath, "utf8");
    } catch (err) {
      if (err instanceof Error) {
        throw new TelemetryGateCliError("IO_ERROR", `Failed to read ${args.inputPath}: ${err.message}`);
      }
      throw err;
    }
    const evaluation = evaluateTelemetryWindow({
      parsed: parseMetricsJsonl(content),
      thresholds: { minJobs: args.minJobs, windowHours: args.windowHours },
      ...(args.asOfMs !== undefined ? { asOfMs: args.asOfMs } : {}),
    });
    console.log(args.format === "json" ? JSON.stringify(evaluation, null, 2) : formatTelemetryText(evaluation));
    process.exit(evaluation.exitCode);
  } catch (err) { // no-excuse-ok: catch
    if (err instanceof TelemetryGateCliError) {
      console.error(`${err.code}: ${err.message}`);
      process.exit(2);
    }
    console.error(err instanceof Error ? err.message : String(err));
    process.exit(2);
  }
}

if (import.meta.main) {
  runCli();
}
