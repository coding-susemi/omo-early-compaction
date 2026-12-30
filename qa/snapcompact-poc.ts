// allow: SIZE_OK — Todo 6 confines the Stage 0 PoC CLI, offline benchmark, 55-call matrix, CER/gate scorers, and isolated 3-provider live runner to this single file.
import { createHash } from "node:crypto";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { performance } from "node:perf_hooks";
import { fileURLToPath, pathToFileURL } from "node:url";

import { AuthStorage, ModelRegistry } from "@code-yeongyu/senpi";
import type { Api, AssistantMessage, Context, ImageContent, Model, TextContent } from "@earendil-works/pi-ai";

import { partitionForSnapCompact } from "../src/snapcompact/plan";
import {
  VISION_PROFILES,
  evaluateSnapCompactGateA,
  formatProfileTupleKey,
  resolveVisionProfile,
} from "../src/snapcompact/profiles";
import {
  probeSnapCompactRenderer,
  renderSnapCompactPages,
  type SnapCompactLayout,
} from "../src/snapcompact/renderer";
import { redactForSnapshot, validateGrayscalePng } from "../src/snapcompact/store";

export const POC_CORPUS_SCHEMA = "senpi.snapcompact.poc-corpus.v1" as const;
export const POC_REPORT_SCHEMA = "senpi.snapcompact.poc-report.v1" as const;
export const MAX_LIVE_CALLS_CAP = 60 as const;
export const PLANNED_LIVE_CALLS = 55 as const;

export const POC_CATEGORIES = [
  "korean-negation",
  "typescript-code",
  "escaped-json",
  "windows-unc-paths",
  "sha256-digests",
  "mixed",
] as const;
export type PocCategory = (typeof POC_CATEGORIES)[number];

export const DEFAULT_POC_TARGET_SPECS = [
  "opencode-go/deepseek-v4.1-flash@openai-completions",
  "chatgpt-subscription/gpt-6.3-astra@openai-codex-responses",
  "dori-google/gemini-4-neon@dori-acp",
] as const;

export interface PocTargetTriple {
  readonly provider: string;
  readonly modelId: string;
  readonly transport: string;
}

export const NEGATIVE_CONTROL_TARGET: PocTargetTriple = Object.freeze({
  provider: "opencode-go",
  modelId: "deepseek-v4-pro",
  transport: "openai-completions",
});

export interface PocGroundTruth {
  readonly koreanNegations: readonly string[];
  readonly windowsPaths: readonly string[];
  readonly sha256Digests: readonly string[];
  readonly codeSnippets: readonly string[];
  readonly criticalLiterals: readonly string[];
}

export interface PocFixture {
  readonly id: string;
  readonly category: PocCategory;
  readonly title: string;
  readonly expectedPages: number;
  readonly expectedRowsSnapV1: number;
  readonly text: string;
  readonly canonicalSummary: string;
  readonly groundTruth: PocGroundTruth;
}

export interface PocCanaryFailure {
  readonly id: string;
  readonly kind: string;
  readonly text: string;
  readonly expectedFailure: string;
  readonly layout?: SnapCompactLayout;
  readonly rowCount?: number;
}

export interface PocCanaryRedacted {
  readonly id: string;
  readonly kind: string;
  readonly text: string;
  readonly expectedBehavior: "redacted-pre-raster";
  readonly forbiddenSubstring: string;
}

export interface PocCanaryNegatives {
  readonly awsSecretAccessKey: PocCanaryFailure;
  readonly openaiProjectKeyRedacted: PocCanaryRedacted;
  readonly openaiProjectKeyResidual: PocCanaryFailure;
  readonly incompletePem: PocCanaryFailure;
  readonly overflowFivePages: PocCanaryFailure;
  readonly overflowCompactFivePages: PocCanaryFailure;
  readonly bidiControl: PocCanaryFailure;
}

export interface PocCorpus {
  readonly schema: typeof POC_CORPUS_SCHEMA;
  readonly version: number;
  readonly categories: readonly PocCategory[];
  readonly fixtureCount: number;
  readonly fixtures: readonly PocFixture[];
  readonly canaryNegatives: PocCanaryNegatives;
}

export interface ParsedPocArgs {
  readonly dryRun: boolean;
  readonly live: boolean;
  readonly targets: readonly PocTargetTriple[];
  readonly layout: SnapCompactLayout;
  readonly maxCalls: number;
  readonly reportPath?: string;
  readonly corpusPath: string;
}

export type ParsePocArgsResult =
  | { readonly ok: true; readonly args: ParsedPocArgs }
  | { readonly ok: false; readonly error: string };

export type LiveCallArm =
  | "ocr-image-only"
  | "token-delta"
  | "cache-stability"
  | "e2e-fidelity"
  | "negative-control";

export type LiveCallVariant =
  | "ocr"
  | "text-ec"
  | "snapcompact"
  | "text-ec-cold"
  | "text-ec-warm"
  | "snapcompact-cold"
  | "snapcompact-warm"
  | "e2e"
  | "text-only-control";

export interface PlannedLiveCall {
  readonly callId: string;
  readonly seq: number;
  readonly target: PocTargetTriple;
  readonly tupleKey: string;
  readonly layout: SnapCompactLayout;
  readonly arm: LiveCallArm;
  readonly variant: LiveCallVariant;
  readonly fixtureId: string;
  readonly category: PocCategory;
  readonly includeImages: boolean;
  readonly includeTextAnchor: boolean;
  readonly expectZeroImages: boolean;
  readonly cacheSessionKey?: string;
  readonly suffixVariant?: "cold" | "warm";
}

export interface LiveCallMatrix {
  readonly layout: SnapCompactLayout;
  readonly plannedLiveCalls: number;
  readonly targetTupleKeys: readonly string[];
  readonly negativeControlTupleKey: string;
  readonly armCounts: Readonly<Record<LiveCallArm, number>>;
  readonly calls: readonly PlannedLiveCall[];
}

export interface TupleGateMetrics {
  readonly koreanCer: number | null;
  readonly koreanNegationRecall: number | null;
  readonly pathShaRecall: number | null;
  readonly codeJsonRecall: number | null;
  readonly e2eRecall: number | null;
  readonly medianTokenSavingsRatio: number | null;
  readonly expansionCount: number | null;
  readonly cacheHitDropPp: number | null;
  readonly renderP95PageMs: number | null;
  readonly renderP95JobMs: number | null;
  readonly incompleteArms?: readonly string[];
  readonly negativeControlImagesSent?: number | null;
}

export type TupleGateVerdict = "PASS" | "FAIL" | "INCONCLUSIVE";

export interface TupleGateEvaluation {
  readonly verdict: TupleGateVerdict;
  readonly failedGates: readonly string[];
  readonly missingMetrics: readonly string[];
}

export interface LayoutOfflineSummary {
  readonly layout: SnapCompactLayout;
  readonly rendererFingerprint: string;
  readonly pythonVersion: string;
  readonly pillowVersion: string;
  readonly fixturesRendered: number;
  readonly repeatsPerFixture: number;
  readonly totalRenders: number;
  readonly deterministicFixtures: number;
  readonly determinismRatio: number;
  readonly glyphErrors: number;
  readonly pageCountMismatches: number;
  readonly invalidPngCount: number;
  readonly maxPageBytes: number;
  readonly maxTotalBytes: number;
  readonly pageLatencyP50Ms: number;
  readonly pageLatencyP95Ms: number;
  readonly jobLatencyP50Ms: number;
  readonly jobLatencyP95Ms: number;
  readonly gateAByTuple: Readonly<Record<string, GateAOfflineSummary>>;
}

export interface GateAOfflineSummary {
  readonly tupleKey: string;
  readonly tokensPerPage: number;
  readonly fixturesEvaluated: number;
  readonly eligibleCount: number;
  readonly rejectedCount: number;
  readonly negativeReductionPasses: number;
  readonly medianEstimatedSavingsRatio: number;
  readonly minSavedTokens: number;
  readonly maxSavedTokens: number;
  readonly tokenDeltaFixturesEvaluated: number;
  readonly tokenDeltaEligibleCount: number;
  readonly tokenDeltaRejectedIds: readonly string[];
}

export interface CanaryCheckItem {
  readonly id: string;
  readonly kind: string;
  readonly passed: boolean;
  readonly outcomeCode: string;
}

export interface CanaryVerificationReport {
  readonly allPassed: boolean;
  readonly errorCount: number;
  readonly checks: readonly CanaryCheckItem[];
}

export interface OfflineBenchmarkOptions {
  readonly corpus: PocCorpus;
  readonly targets: readonly PocTargetTriple[];
  readonly layouts?: readonly SnapCompactLayout[];
  readonly repeats?: number;
  readonly concurrency?: number;
}

export interface OfflineBenchmarkReport {
  readonly layouts: Readonly<Record<SnapCompactLayout, LayoutOfflineSummary>> | Readonly<Partial<Record<SnapCompactLayout, LayoutOfflineSummary>>>;
  readonly canaries: CanaryVerificationReport;
}

export interface LiveCallScores {
  readonly cer?: number;
  readonly koreanNegationRecall?: number;
  readonly pathShaRecall?: number;
  readonly codeJsonRecall?: number;
  readonly e2eRecall?: number;
}

export interface LiveCallOutcome {
  readonly callId: string;
  readonly seq: number;
  readonly tupleKey: string;
  readonly arm: LiveCallArm;
  readonly variant: LiveCallVariant;
  readonly fixtureId: string;
  readonly status: "ok" | "unavailable" | "rate-limited" | "error" | "skipped";
  readonly reason?: string;
  readonly imagesSent: number;
  readonly pageCount: number;
  readonly durationMs: number;
  readonly inputTokens: number;
  readonly outputTokens: number;
  readonly cacheReadTokens: number;
  readonly cacheWriteTokens: number;
  readonly totalTokens: number;
  readonly responseSha256?: string;
  readonly cer?: number;
  readonly koreanNegationRecall?: number;
  readonly pathShaRecall?: number;
  readonly codeJsonRecall?: number;
  readonly e2eRecall?: number;
}

export interface LiveTupleSummary {
  readonly tupleKey: string;
  readonly provider: string;
  readonly modelId: string;
  readonly transport: string;
  readonly layout: SnapCompactLayout;
  readonly callsExecuted: number;
  readonly callsSucceeded: number;
  readonly observedTokensPerPage: number | null;
  readonly metrics: TupleGateMetrics;
  readonly gate: TupleGateEvaluation;
}

export interface ModelTransportLike {
  readonly provider?: string;
  readonly id?: string;
  readonly api?: string;
  readonly transport?: string;
}

export type TransportValidationResult =
  | { readonly ok: true; readonly resolvedTransport: string }
  | {
    readonly ok: false;
    readonly reason: "transport-mismatch";
    readonly expectedTransport: string;
    readonly resolvedTransport: string | undefined;
  };

const HERE = path.dirname(fileURLToPath(import.meta.url));
const REPO = path.resolve(HERE, "..");
const DEFAULT_CORPUS_PATH = path.join(REPO, "qa", "fixtures", "snapcompact-poc", "corpus.json");
const DEFAULT_AGENT_DIR = "C:/Users/USER/.omo-stable-500/home/.omo/agent";
const DEFAULT_DORI_HOME = "C:/Users/USER/.omo-stable-500/home";
const REGISTRY_FILES = ["models.json", "models-store.json", "auth.json", "credential-pool-state.json"] as const;
const LIVE_CALL_TIMEOUT_MS = 120_000;
const CONTROL_CHAR_RE = /[\u0000-\u001f\u007f-\u009f]/;
const TRIPLE_PART_RE = /^[A-Za-z0-9][A-Za-z0-9._:-]{0,127}$/;
const LAYOUTS = ["snap-v1", "snap-v1-compact"] as const;
const LAYOUT_COLUMNS: Readonly<Record<SnapCompactLayout, number>> = Object.freeze({
  "snap-v1": 120,
  "snap-v1-compact": 144,
});
const WIDE_CHAR_RE = /[\u1100-\u115f\u2329\u232a\u2e80-\ua4cf\uac00-\ud7a3\uf900-\ufaff\ufe10-\ufe19\ufe30-\ufe6f\uff01-\uff60\uffe0-\uffe6\u{20000}-\u{3fffd}]/u;
const HEX_64_SPAN_RE = /(?<![a-f\d])[a-f\d]{64}(?![a-f\d])/gi;
const GUTTER_LINE_RE = /^[>+] ?/;

function isPlainRecord(value: unknown): value is Record<string, unknown> {
  if (typeof value !== "object" || value === null || Array.isArray(value)) return false;
  const proto = Object.getPrototypeOf(value);
  return proto === Object.prototype || proto === null;
}

function sha256Hex(data: string | Uint8Array): string {
  return createHash("sha256").update(data).digest("hex");
}

function round4(value: number): number {
  return Math.round(value * 10_000) / 10_000;
}

function percentile(values: readonly number[], p: number): number {
  if (values.length === 0) return 0;
  const sorted = [...values].sort((a, b) => a - b);
  const idx = Math.min(sorted.length - 1, Math.max(0, Math.ceil(sorted.length * p) - 1));
  return round4(sorted[idx] ?? 0);
}

function median(values: readonly number[]): number {
  if (values.length === 0) return 0;
  const sorted = [...values].sort((a, b) => a - b);
  const mid = Math.floor(sorted.length / 2);
  const value = sorted.length % 2 === 1
    ? (sorted[mid] ?? 0)
    : ((sorted[mid - 1] ?? 0) + (sorted[mid] ?? 0)) / 2;
  return round4(value);
}

function isLayout(value: unknown): value is SnapCompactLayout {
  return value === "snap-v1" || value === "snap-v1-compact";
}

function isCategory(value: unknown): value is PocCategory {
  return typeof value === "string" && POC_CATEGORIES.some((c) => c === value);
}

function parseTargetTriple(raw: string): PocTargetTriple | undefined {
  const trimmed = raw.trim();
  if (!trimmed || trimmed.includes("*") || CONTROL_CHAR_RE.test(trimmed)) return undefined;
  const slash = trimmed.indexOf("/");
  const at = trimmed.lastIndexOf("@");
  if (slash <= 0 || at <= slash + 1 || at === trimmed.length - 1) return undefined;
  const provider = trimmed.slice(0, slash);
  const modelId = trimmed.slice(slash + 1, at);
  const transport = trimmed.slice(at + 1);
  if (modelId.includes("/") || modelId.includes("@")) return undefined;
  if (!TRIPLE_PART_RE.test(provider) || !TRIPLE_PART_RE.test(modelId) || !TRIPLE_PART_RE.test(transport)) {
    return undefined;
  }
  return Object.freeze({ provider, modelId, transport });
}

function parseTargetsCsv(csv: string): readonly PocTargetTriple[] | string {
  if (csv.includes("*")) return "targets: wildcard '*' is not allowed";
  const parts = csv.split(",").map((part) => part.trim()).filter(Boolean);
  if (parts.length !== 3) return `targets: expected exactly 3 exact provider/modelId@transport triples, got ${parts.length}`;
  const seen = new Set<string>();
  const triples: PocTargetTriple[] = [];
  for (const part of parts) {
    const parsed = parseTargetTriple(part);
    if (!parsed) return `targets: invalid triple '${part}'`;
    if (
      parsed.provider === NEGATIVE_CONTROL_TARGET.provider &&
      parsed.modelId === NEGATIVE_CONTROL_TARGET.modelId
    ) {
      return `targets: negative-control text-only model '${part}' cannot be a vision target`;
    }
    const key = `${parsed.provider}/${parsed.modelId}@${parsed.transport}`;
    if (seen.has(key)) return `targets: duplicate triple '${key}'`;
    seen.add(key);
    triples.push(parsed);
  }
  return Object.freeze(triples);
}

export function parsePocArgs(argv: readonly string[]): ParsePocArgsResult {
  let sawDryRun = false;
  let sawLive = false;
  let targetsRaw: string = DEFAULT_POC_TARGET_SPECS.join(",");
  let layout: SnapCompactLayout = "snap-v1";
  let maxCalls: number = MAX_LIVE_CALLS_CAP;
  let reportPath: string | undefined;
  let corpusPath = DEFAULT_CORPUS_PATH;

  for (let i = 0; i < argv.length; i += 1) {
    const flag = argv[i];
    const nextValue = (): string | undefined => {
      if (i + 1 >= argv.length) return undefined;
      i += 1;
      return argv[i];
    };
    switch (flag) {
      case "--dry-run":
        sawDryRun = true;
        break;
      case "--live":
        sawLive = true;
        break;
      case "--targets": {
        const val = nextValue();
        if (val === undefined) return { ok: false, error: "--targets requires a value" };
        targetsRaw = val;
        break;
      }
      case "--layout": {
        const val = nextValue();
        if (!isLayout(val)) return { ok: false, error: "--layout must be snap-v1 or snap-v1-compact" };
        layout = val;
        break;
      }
      case "--max-calls": {
        const val = nextValue();
        if (val === undefined || !/^\d+$/.test(val)) {
          return { ok: false, error: `--max-calls must be an integer in [1, ${MAX_LIVE_CALLS_CAP}]` };
        }
        const parsed = Number(val);
        if (!Number.isInteger(parsed) || parsed < 1 || parsed > MAX_LIVE_CALLS_CAP) {
          return { ok: false, error: `--max-calls must be an integer in [1, ${MAX_LIVE_CALLS_CAP}]` };
        }
        maxCalls = parsed;
        break;
      }
      case "--report": {
        const val = nextValue();
        if (!val || CONTROL_CHAR_RE.test(val)) return { ok: false, error: "--report requires a valid path" };
        reportPath = val;
        break;
      }
      case "--corpus": {
        const val = nextValue();
        if (!val || CONTROL_CHAR_RE.test(val)) return { ok: false, error: "--corpus requires a valid path" };
        corpusPath = val;
        break;
      }
      default:
        return { ok: false, error: `unknown argument: ${flag ?? ""}` };
    }
  }
  if (sawDryRun && sawLive) return { ok: false, error: "--dry-run and --live are mutually exclusive" };
  const parsedTargets = parseTargetsCsv(targetsRaw);
  if (typeof parsedTargets === "string") return { ok: false, error: parsedTargets };
  return {
    ok: true,
    args: Object.freeze({
      dryRun: !sawLive,
      live: sawLive,
      targets: parsedTargets,
      layout,
      maxCalls,
      corpusPath,
      ...(reportPath !== undefined ? { reportPath } : {}),
    }),
  };
}

function isStringArray(value: unknown): value is readonly string[] {
  return Array.isArray(value) && value.every((item) => typeof item === "string");
}

function parseGroundTruth(raw: unknown): PocGroundTruth | undefined {
  if (!isPlainRecord(raw)) return undefined;
  const { koreanNegations, windowsPaths, sha256Digests, codeSnippets, criticalLiterals } = raw;
  if (
    !isStringArray(koreanNegations) || !isStringArray(windowsPaths) ||
    !isStringArray(sha256Digests) || !isStringArray(codeSnippets) || !isStringArray(criticalLiterals)
  ) {
    return undefined;
  }
  return { koreanNegations, windowsPaths, sha256Digests, codeSnippets, criticalLiterals };
}

function parseCanaryFailure(raw: unknown): PocCanaryFailure | undefined {
  if (!isPlainRecord(raw)) return undefined;
  const { id, kind, text, expectedFailure, layout, rowCount } = raw;
  if (
    typeof id !== "string" || typeof kind !== "string" ||
    typeof text !== "string" || typeof expectedFailure !== "string"
  ) {
    return undefined;
  }
  if (layout !== undefined && !isLayout(layout)) return undefined;
  if (rowCount !== undefined && (typeof rowCount !== "number" || !Number.isInteger(rowCount))) return undefined;
  return { id, kind, text, expectedFailure, ...(layout ? { layout } : {}), ...(rowCount ? { rowCount } : {}) };
}

function parseCanaryRedacted(raw: unknown): PocCanaryRedacted | undefined {
  if (!isPlainRecord(raw)) return undefined;
  const { id, kind, text, expectedBehavior, forbiddenSubstring } = raw;
  if (
    typeof id !== "string" || typeof kind !== "string" || typeof text !== "string" ||
    expectedBehavior !== "redacted-pre-raster" || typeof forbiddenSubstring !== "string"
  ) {
    return undefined;
  }
  return { id, kind, text, expectedBehavior, forbiddenSubstring };
}

export function loadAndValidateCorpus(
  corpusPath: string,
): { readonly ok: true; readonly corpus: PocCorpus; readonly sha256: string } | { readonly ok: false; readonly error: string } {
  let rawText: string;
  try {
    rawText = fs.readFileSync(corpusPath, "utf8");
  } catch (err) {
    if (err instanceof Error) return { ok: false, error: `corpus read error: ${err.message}` };
    throw err;
  }
  let parsed: unknown;
  try {
    parsed = JSON.parse(rawText);
  } catch (err) {
    if (err instanceof Error) return { ok: false, error: `corpus JSON error: ${err.message}` };
    throw err;
  }
  if (!isPlainRecord(parsed) || parsed.schema !== POC_CORPUS_SCHEMA || !Array.isArray(parsed.fixtures)) {
    return { ok: false, error: "corpus schema mismatch" };
  }
  if (parsed.fixtures.length !== 60) {
    return { ok: false, error: `expected 60 fixtures, found ${parsed.fixtures.length}` };
  }
  const counts: Record<PocCategory, number> = {
    "korean-negation": 0,
    "typescript-code": 0,
    "escaped-json": 0,
    "windows-unc-paths": 0,
    "sha256-digests": 0,
    mixed: 0,
  };
  const ids = new Set<string>();
  const fixtures: PocFixture[] = [];
  for (const item of parsed.fixtures) {
    if (!isPlainRecord(item)) return { ok: false, error: "invalid fixture entry" };
    const { id, category, title, expectedPages, expectedRowsSnapV1, text, canonicalSummary, groundTruth } = item;
    const gt = parseGroundTruth(groundTruth);
    if (
      typeof id !== "string" || !id || ids.has(id) || !isCategory(category) || typeof title !== "string" ||
      typeof expectedPages !== "number" || !Number.isInteger(expectedPages) || expectedPages < 1 || expectedPages > 4 ||
      typeof expectedRowsSnapV1 !== "number" || !Number.isInteger(expectedRowsSnapV1) ||
      typeof text !== "string" || typeof canonicalSummary !== "string" || !gt
    ) {
      return { ok: false, error: `invalid fixture payload at ${String(id)}` };
    }
    ids.add(id);
    counts[category] += 1;
    fixtures.push({ id, category, title, expectedPages, expectedRowsSnapV1, text, canonicalSummary, groundTruth: gt });
  }
  for (const cat of POC_CATEGORIES) {
    if (counts[cat] !== 10) return { ok: false, error: `category ${cat}: expected 10 fixtures, found ${counts[cat]}` };
  }
  const rawCanaries = parsed.canaryNegatives;
  if (!isPlainRecord(rawCanaries)) return { ok: false, error: "missing canaryNegatives" };
  const awsSecretAccessKey = parseCanaryFailure(rawCanaries.awsSecretAccessKey);
  const openaiProjectKeyRedacted = parseCanaryRedacted(rawCanaries.openaiProjectKeyRedacted);
  const openaiProjectKeyResidual = parseCanaryFailure(rawCanaries.openaiProjectKeyResidual);
  const incompletePem = parseCanaryFailure(rawCanaries.incompletePem);
  const overflowFivePages = parseCanaryFailure(rawCanaries.overflowFivePages);
  const overflowCompactFivePages = parseCanaryFailure(rawCanaries.overflowCompactFivePages);
  const bidiControl = parseCanaryFailure(rawCanaries.bidiControl);
  if (
    !awsSecretAccessKey || !openaiProjectKeyRedacted || !openaiProjectKeyResidual ||
    !incompletePem || !overflowFivePages || !overflowCompactFivePages || !bidiControl
  ) {
    return { ok: false, error: "incomplete canaryNegatives" };
  }
  return {
    ok: true,
    sha256: sha256Hex(rawText),
    corpus: {
      schema: POC_CORPUS_SCHEMA,
      version: typeof parsed.version === "number" ? parsed.version : 1,
      categories: POC_CATEGORIES,
      fixtureCount: fixtures.length,
      fixtures,
      canaryNegatives: {
        awsSecretAccessKey,
        openaiProjectKeyRedacted,
        openaiProjectKeyResidual,
        incompletePem,
        overflowFivePages,
        overflowCompactFivePages,
        bidiControl,
      },
    },
  };
}

export function buildLiveCallMatrix(
  targets: readonly PocTargetTriple[],
  layout: SnapCompactLayout,
  corpus: PocCorpus,
): LiveCallMatrix {
  if (targets.length !== 3) throw new RangeError(`expected exactly 3 vision targets, got ${targets.length}`);
  if (!isLayout(layout)) throw new RangeError(`invalid layout: ${String(layout)}`);
  const byCat = new Map<PocCategory, PocFixture[]>();
  for (const cat of POC_CATEGORIES) byCat.set(cat, []);
  for (const fixture of corpus.fixtures) byCat.get(fixture.category)?.push(fixture);

  const ocrFixtures = POC_CATEGORIES.map((cat) => {
    const first = byCat.get(cat)?.[0];
    if (!first) throw new RangeError(`missing OCR fixture for category ${cat}`);
    return first;
  });
  const mixed = byCat.get("mixed") ?? [];
  if (mixed.length < 8) throw new RangeError(`expected at least 8 mixed fixtures, got ${mixed.length}`);
  const tokenDeltaFixtures = [mixed[1], mixed[2], mixed[3]].filter((f): f is PocFixture => f !== undefined);
  const cacheFixture = mixed[4];
  const e2eFixtures = [mixed[5], mixed[6]].filter((f): f is PocFixture => f !== undefined);
  const controlFixture = mixed[7];
  if (tokenDeltaFixtures.length !== 3 || !cacheFixture || e2eFixtures.length !== 2 || !controlFixture) {
    throw new RangeError("corpus does not supply disjoint mixed fixtures for all arms");
  }

  const calls: PlannedLiveCall[] = [];
  const targetTupleKeys: string[] = [];
  const seenCallIds = new Set<string>();
  let seq = 0;

  const pushCall = (spec: Omit<PlannedLiveCall, "seq" | "callId">): void => {
    seq += 1;
    const callId = `c${String(seq).padStart(2, "0")}-${spec.arm}-${spec.variant}-${spec.fixtureId}`;
    if (seenCallIds.has(callId)) throw new RangeError(`duplicate callId: ${callId}`);
    seenCallIds.add(callId);
    calls.push(Object.freeze({ seq, callId, ...spec }));
  };

  for (const target of targets) {
    if (target.provider.includes("*") || target.modelId.includes("*") || target.transport.includes("*")) {
      throw new RangeError("wildcard target forbidden in matrix");
    }
    const tupleKey = formatProfileTupleKey({ ...target, layout });
    targetTupleKeys.push(tupleKey);

    for (const fixture of ocrFixtures) {
      pushCall({
        target, tupleKey, layout, arm: "ocr-image-only", variant: "ocr",
        fixtureId: fixture.id, category: fixture.category,
        includeImages: true, includeTextAnchor: false, expectZeroImages: false,
      });
    }
    for (const fixture of tokenDeltaFixtures) {
      pushCall({
        target, tupleKey, layout, arm: "token-delta", variant: "text-ec",
        fixtureId: fixture.id, category: fixture.category,
        includeImages: false, includeTextAnchor: false, expectZeroImages: true,
      });
      pushCall({
        target, tupleKey, layout, arm: "token-delta", variant: "snapcompact",
        fixtureId: fixture.id, category: fixture.category,
        includeImages: true, includeTextAnchor: true, expectZeroImages: false,
      });
    }
    const textSession = `poc:peer:cache-text:${tupleKey}`;
    const snapSession = `poc:peer:cache-snap:${tupleKey}`;
    for (const [variant, includeImages, sessionKey, suffixVariant] of [
      ["text-ec-cold", false, textSession, "cold"],
      ["text-ec-warm", false, textSession, "warm"],
      ["snapcompact-cold", true, snapSession, "cold"],
      ["snapcompact-warm", true, snapSession, "warm"],
    ] as const) {
      pushCall({
        target, tupleKey, layout, arm: "cache-stability", variant,
        fixtureId: cacheFixture.id, category: cacheFixture.category,
        includeImages, includeTextAnchor: includeImages, expectZeroImages: !includeImages,
        cacheSessionKey: sessionKey, suffixVariant,
      });
    }
    for (const fixture of e2eFixtures) {
      pushCall({
        target, tupleKey, layout, arm: "e2e-fidelity", variant: "e2e",
        fixtureId: fixture.id, category: fixture.category,
        includeImages: true, includeTextAnchor: true, expectZeroImages: false,
      });
    }
  }

  const negativeControlTupleKey = formatProfileTupleKey({ ...NEGATIVE_CONTROL_TARGET, layout });
  pushCall({
    target: NEGATIVE_CONTROL_TARGET,
    tupleKey: negativeControlTupleKey,
    layout,
    arm: "negative-control",
    variant: "text-only-control",
    fixtureId: controlFixture.id,
    category: controlFixture.category,
    includeImages: false,
    includeTextAnchor: false,
    expectZeroImages: true,
  });

  const armCounts: Record<LiveCallArm, number> = {
    "ocr-image-only": 0,
    "token-delta": 0,
    "cache-stability": 0,
    "e2e-fidelity": 0,
    "negative-control": 0,
  };
  for (const call of calls) armCounts[call.arm] += 1;
  return Object.freeze({
    layout,
    plannedLiveCalls: calls.length,
    targetTupleKeys: Object.freeze(targetTupleKeys),
    negativeControlTupleKey,
    armCounts: Object.freeze(armCounts),
    calls: Object.freeze(calls),
  });
}

function normalizeForCer(text: string): readonly string[] {
  return Array.from(text.normalize("NFC").replace(/\r\n?/g, "\n").trim());
}

function wrapTextForLayout(text: string, layout: SnapCompactLayout): {
  readonly lines: readonly string[];
  readonly continuations: readonly number[];
  readonly wrappedText: string;
} {
  const normalized = text.normalize("NFC").replace(/\r\n?|\u2028|\u2029/g, "\n").replace(/\t/g, "    ");
  const columns = LAYOUT_COLUMNS[layout];
  const softMin = Math.floor(columns * 0.75);
  const digests = new Set<number>();
  for (const match of normalized.matchAll(HEX_64_SPAN_RE)) digests.add(match.index);
  const lines = [""];
  const continuations: number[] = [];
  let soft: { readonly units: number; readonly cells: number } | undefined;
  let used = 0;
  const segmenter = new Intl.Segmenter("und", { granularity: "grapheme" });
  for (const { segment, index } of segmenter.segment(normalized)) {
    const digest = digests.has(index);
    const cells = WIDE_CHAR_RE.test(segment) ? 2 : 1;
    const needed = digest ? 64 : cells;
    if (segment === "\n" || used + needed > columns) {
      if (segment !== "\n") continuations.push(lines.length);
      if (soft && !digest && segment !== "\n") {
        const row = lines.length - 1;
        const prev = lines[row] ?? "";
        lines.push(prev.slice(soft.units));
        lines[row] = prev.slice(0, soft.units);
        used -= soft.cells;
      } else {
        lines.push("");
        used = 0;
      }
      soft = undefined;
      if (segment === "\n") continue;
    }
    const row = lines.length - 1;
    lines[row] = `${lines[row] ?? ""}${segment}`;
    used += cells;
    if (used >= softMin && " /\\,;=()".includes(segment)) {
      soft = { units: (lines[row] ?? "").length, cells: used };
    }
  }
  return { lines, continuations, wrappedText: lines.join("\n") };
}

function unwrapGutterMarkers(
  hypothesis: string,
  reference?: string,
): { readonly joined: string; readonly visual: string } | undefined {
  const normHyp = hypothesis.normalize("NFC").replace(/\r\n?/g, "\n").trim();
  if (!normHyp) return undefined;
  const hypLines = normHyp.split("\n").filter((line) => line.length > 0);
  if (hypLines.length === 0 || !hypLines.every((line) => GUTTER_LINE_RE.test(line))) return undefined;
  if (reference !== undefined) {
    const refLines = reference.normalize("NFC").replace(/\r\n?/g, "\n").trim().split("\n").filter((l) => l.length > 0);
    if (refLines.length > 0 && refLines.every((line) => GUTTER_LINE_RE.test(line))) return undefined;
  }
  const visualLines: string[] = [];
  const joinedLines: string[] = [];
  for (const line of hypLines) {
    const isContinuation = line.startsWith("+");
    const stripped = line.replace(GUTTER_LINE_RE, "");
    visualLines.push(stripped);
    if (isContinuation && joinedLines.length > 0) {
      joinedLines[joinedLines.length - 1] = `${joinedLines[joinedLines.length - 1] ?? ""}${stripped}`;
    } else {
      joinedLines.push(stripped);
    }
  }
  return { joined: joinedLines.join("\n"), visual: visualLines.join("\n") };
}

function computeRawCharErrorRate(reference: string, hypothesis: string): number {
  const ref = normalizeForCer(reference);
  const hyp = normalizeForCer(hypothesis);
  if (ref.length === 0) return hyp.length === 0 ? 0 : 1;
  if (hyp.length === 0) return 1;
  const cols = hyp.length + 1;
  let prev = new Uint32Array(cols);
  let curr = new Uint32Array(cols);
  for (let j = 0; j < cols; j += 1) prev[j] = j;
  for (let i = 1; i <= ref.length; i += 1) {
    curr[0] = i;
    const rc = ref[i - 1];
    for (let j = 1; j <= hyp.length; j += 1) {
      const cost = rc === hyp[j - 1] ? 0 : 1;
      const del = (prev[j] ?? 0) + 1;
      const ins = (curr[j - 1] ?? 0) + 1;
      const sub = (prev[j - 1] ?? 0) + cost;
      curr[j] = del < ins ? (del < sub ? del : sub) : (ins < sub ? ins : sub);
    }
    const swap = prev;
    prev = curr;
    curr = swap;
  }
  return (prev[hyp.length] ?? 0) / ref.length;
}

export function computeCharErrorRate(
  reference: string,
  hypothesis: string,
  options?: { readonly layout?: SnapCompactLayout },
): number {
  let best = computeRawCharErrorRate(reference, hypothesis);
  if (!options?.layout) return best;
  const wrappedRef = wrapTextForLayout(reference, options.layout).wrappedText;
  const refCandidates = wrappedRef !== reference ? [reference, wrappedRef] : [reference];
  const gutter = unwrapGutterMarkers(hypothesis, reference);
  const hypCandidates = gutter ? [hypothesis, gutter.joined, gutter.visual] : [hypothesis];
  for (const refCand of refCandidates) {
    for (const hypCand of hypCandidates) {
      if (refCand === reference && hypCand === hypothesis) continue;
      const cer = computeRawCharErrorRate(refCand, hypCand);
      if (cer < best) best = cer;
    }
  }
  return best;
}

function isFiniteInRange(value: number, min: number, max: number): boolean {
  return Number.isFinite(value) && value >= min && value <= max;
}

export function evaluateTupleGate(metrics: TupleGateMetrics): TupleGateEvaluation {
  const failedGates: string[] = [];
  const missingMetrics: string[] = [];

  const check = (name: string, value: number | null, predicate: (v: number) => boolean): void => {
    if (value === null) {
      missingMetrics.push(name);
      return;
    }
    if (!Number.isFinite(value) || !predicate(value)) failedGates.push(name);
  };

  check("korean-cer", metrics.koreanCer, (v) => isFiniteInRange(v, 0, 0.005));
  check("korean-negation-recall", metrics.koreanNegationRecall, (v) => v === 1.0);
  check("path-sha-recall", metrics.pathShaRecall, (v) => v === 1.0);
  check("code-json-recall", metrics.codeJsonRecall, (v) => isFiniteInRange(v, 0.99, 1.0));
  check("e2e-fidelity-recall", metrics.e2eRecall, (v) => v === 1.0);
  check("median-token-savings", metrics.medianTokenSavingsRatio, (v) => isFiniteInRange(v, 0.2, 1.0));
  check("token-expansion", metrics.expansionCount, (v) => Number.isSafeInteger(v) && v === 0);
  check("cache-hit-drop", metrics.cacheHitDropPp, (v) => isFiniteInRange(v, -100, 5.0));
  check("render-p95-page-ms", metrics.renderP95PageMs, (v) => isFiniteInRange(v, 0, 250));
  check("render-p95-job-ms", metrics.renderP95JobMs, (v) => isFiniteInRange(v, 0, 1000));

  if (metrics.negativeControlImagesSent === null) {
    missingMetrics.push("negative-control");
  } else if (metrics.negativeControlImagesSent !== undefined) {
    if (!Number.isSafeInteger(metrics.negativeControlImagesSent) || metrics.negativeControlImagesSent !== 0) {
      failedGates.push("negative-control-image-leak");
    }
  }
  for (const arm of metrics.incompleteArms ?? []) missingMetrics.push(arm);

  const verdict: TupleGateVerdict =
    failedGates.length > 0 ? "FAIL" : missingMetrics.length > 0 ? "INCONCLUSIVE" : "PASS";
  return Object.freeze({
    verdict,
    failedGates: Object.freeze(failedGates),
    missingMetrics: Object.freeze(missingMetrics),
  });
}

async function runWithConcurrency<T>(
  items: readonly T[],
  concurrency: number,
  worker: (item: T, index: number) => Promise<void>,
): Promise<void> {
  const limit = Math.max(1, Math.min(2, concurrency));
  let cursor = 0;
  const lanes = Array.from({ length: Math.min(limit, items.length) }, async () => {
    while (cursor < items.length) {
      const idx = cursor;
      cursor += 1;
      const item = items[idx];
      if (item !== undefined) await worker(item, idx);
    }
  });
  await Promise.all(lanes);
}

export async function verifyCanaryNegatives(canaries: PocCanaryNegatives): Promise<CanaryVerificationReport> {
  const checks: CanaryCheckItem[] = [];
  const checkRedactionReject = (canary: PocCanaryFailure): void => {
    const res = redactForSnapshot(canary.text);
    const passed = !res.ok && res.reason === canary.expectedFailure;
    checks.push({ id: canary.id, kind: canary.kind, passed, outcomeCode: res.ok ? "unexpected-ok" : res.reason });
  };
  checkRedactionReject(canaries.awsSecretAccessKey);
  checkRedactionReject(canaries.openaiProjectKeyResidual);
  checkRedactionReject(canaries.incompletePem);

  const skRed = redactForSnapshot(canaries.openaiProjectKeyRedacted.text);
  const skPassed =
    skRed.ok && skRed.redactedCount >= 1 && !skRed.text.includes(canaries.openaiProjectKeyRedacted.forbiddenSubstring);
  checks.push({
    id: canaries.openaiProjectKeyRedacted.id,
    kind: canaries.openaiProjectKeyRedacted.kind,
    passed: skPassed,
    outcomeCode: skRed.ok ? (skPassed ? "redacted-pre-raster" : "secret-survived") : skRed.reason,
  });

  for (const ovf of [canaries.overflowFivePages, canaries.overflowCompactFivePages]) {
    const layout = ovf.layout ?? "snap-v1";
    const res = await renderSnapCompactPages({ span: 999, text: ovf.text, layout, maxPages: 4 });
    const passed = !res.ok && res.code === ovf.expectedFailure;
    checks.push({ id: ovf.id, kind: ovf.kind, passed, outcomeCode: res.ok ? "unexpected-ok" : res.code });
  }

  const bidiRender = await renderSnapCompactPages({
    span: 998, text: canaries.bidiControl.text, layout: "snap-v1", maxPages: 4,
  });
  const bidiPart = partitionForSnapCompact({
    mode: "hybrid",
    layout: "snap-v1",
    canonicalSummary: `## 3. Progress\n${canaries.bidiControl.text}`,
  });
  const bidiPassed = !bidiRender.ok && bidiRender.code === "bidi-control" && !bidiPart.ok && bidiPart.reason === "bidi-control";
  checks.push({
    id: canaries.bidiControl.id,
    kind: canaries.bidiControl.kind,
    passed: bidiPassed,
    outcomeCode: !bidiRender.ok ? bidiRender.code : "unexpected-ok",
  });

  const errorCount = checks.filter((c) => !c.passed).length;
  return Object.freeze({ allPassed: errorCount === 0, errorCount, checks: Object.freeze(checks) });
}

interface FixtureRenderStats {
  readonly fixture: PocFixture;
  readonly pageCount: number;
  readonly deterministic: boolean;
  readonly glyphError: boolean;
  readonly pageCountMismatch: boolean;
  readonly invalidPngs: number;
  readonly maxPageBytes: number;
  readonly maxTotalBytes: number;
  readonly jobLatenciesMs: readonly number[];
  readonly pageLatenciesMs: readonly number[];
}

async function benchmarkSingleLayout(options: {
  readonly corpus: PocCorpus;
  readonly targets: readonly PocTargetTriple[];
  readonly layout: SnapCompactLayout;
  readonly repeats: number;
  readonly concurrency: number;
}): Promise<LayoutOfflineSummary> {
  const { corpus, targets, layout, repeats, concurrency } = options;
  const probe = await probeSnapCompactRenderer({ layout });
  if (!probe.ok) throw new Error(`renderer probe failed for ${layout}: ${probe.code}`);

  const results: FixtureRenderStats[] = new Array(corpus.fixtures.length);
  await runWithConcurrency(corpus.fixtures, concurrency, async (fixture, idx) => {
    const hashSets = new Set<string>();
    const jobLatenciesMs: number[] = [];
    const pageLatenciesMs: number[] = [];
    let glyphError = false;
    let invalidPngs = 0;
    let maxPageBytes = 0;
    let maxTotalBytes = 0;
    let pageCount = 0;

    for (let run = 0; run < repeats; run += 1) {
      const start = performance.now();
      const rendered = await renderSnapCompactPages({ span: idx + 1, text: fixture.text, layout, maxPages: 4 });
      const elapsed = performance.now() - start;
      if (!rendered.ok) {
        glyphError = true;
        continue;
      }
      pageCount = rendered.pages.length;
      jobLatenciesMs.push(elapsed);
      const perPage = elapsed / Math.max(1, pageCount);
      for (let p = 0; p < pageCount; p += 1) pageLatenciesMs.push(perPage);
      let totalBytes = 0;
      const runHashes: string[] = [];
      for (const page of rendered.pages) {
        if (!validateGrayscalePng(page)) invalidPngs += 1;
        if (page.byteLength > maxPageBytes) maxPageBytes = page.byteLength;
        totalBytes += page.byteLength;
        runHashes.push(sha256Hex(page));
      }
      if (totalBytes > maxTotalBytes) maxTotalBytes = totalBytes;
      hashSets.add(runHashes.join(":"));
    }

    results[idx] = {
      fixture,
      pageCount,
      deterministic: !glyphError && hashSets.size === 1 && jobLatenciesMs.length === repeats,
      glyphError,
      pageCountMismatch: layout === "snap-v1" && pageCount !== fixture.expectedPages,
      invalidPngs,
      maxPageBytes,
      maxTotalBytes,
      jobLatenciesMs,
      pageLatenciesMs,
    };
  });

  const allJobMs = results.flatMap((r) => r.jobLatenciesMs);
  const allPageMs = results.flatMap((r) => r.pageLatenciesMs);
  const deterministicFixtures = results.filter((r) => r.deterministic).length;
  const gateAByTuple: Record<string, GateAOfflineSummary> = {};

  const tokenDeltaFixtureIds = new Set(
    corpus.fixtures.filter((f) => f.category === "mixed").slice(1, 4).map((f) => f.id),
  );

  for (const target of targets) {
    const tupleKey = formatProfileTupleKey({ ...target, layout });
    const profile = VISION_PROFILES[tupleKey];
    const tokensPerPage = profile?.tokensPerPage ?? 1024;
    let eligibleCount = 0;
    let rejectedCount = 0;
    let negativeReductionPasses = 0;
    let tokenDeltaEligibleCount = 0;
    const tokenDeltaRejectedIds: string[] = [];
    const ratios: number[] = [];
    let minSaved = Number.POSITIVE_INFINITY;
    let maxSaved = Number.NEGATIVE_INFINITY;

    for (const stat of results) {
      const isTokenDelta = tokenDeltaFixtureIds.has(stat.fixture.id);
      const part = partitionForSnapCompact({
        mode: "hybrid",
        layout,
        canonicalSummary: stat.fixture.canonicalSummary,
      });
      if (!part.ok || stat.pageCount < 1) {
        rejectedCount += 1;
        if (isTokenDelta) tokenDeltaRejectedIds.push(stat.fixture.id);
        continue;
      }
      const gate = evaluateSnapCompactGateA({
        displacedTextTokens: part.displacedTextTokens,
        pageCount: stat.pageCount,
        tokensPerPage,
        wrapperEstimatedTokens: part.wrapperEstimatedTokens,
      });
      if (gate.eligible) {
        eligibleCount += 1;
        if (isTokenDelta) tokenDeltaEligibleCount += 1;
        if (gate.savedTokens <= 0) negativeReductionPasses += 1;
      } else {
        rejectedCount += 1;
        if (isTokenDelta) tokenDeltaRejectedIds.push(stat.fixture.id);
      }
      if ("savedTokens" in gate) {
        ratios.push(gate.savedTokens / Math.max(1, part.displacedTextTokens));
        if (gate.savedTokens < minSaved) minSaved = gate.savedTokens;
        if (gate.savedTokens > maxSaved) maxSaved = gate.savedTokens;
      }
    }

    gateAByTuple[tupleKey] = {
      tupleKey,
      tokensPerPage,
      fixturesEvaluated: results.length,
      eligibleCount,
      rejectedCount,
      negativeReductionPasses,
      medianEstimatedSavingsRatio: median(ratios),
      minSavedTokens: Number.isFinite(minSaved) ? minSaved : 0,
      maxSavedTokens: Number.isFinite(maxSaved) ? maxSaved : 0,
      tokenDeltaFixturesEvaluated: tokenDeltaFixtureIds.size,
      tokenDeltaEligibleCount,
      tokenDeltaRejectedIds: Object.freeze(tokenDeltaRejectedIds),
    };
  }

  return Object.freeze({
    layout,
    rendererFingerprint: probe.rendererFingerprint,
    pythonVersion: probe.pythonVersion,
    pillowVersion: probe.pillowVersion,
    fixturesRendered: results.length,
    repeatsPerFixture: repeats,
    totalRenders: results.length * repeats,
    deterministicFixtures,
    determinismRatio: results.length > 0 ? round4(deterministicFixtures / results.length) : 0,
    glyphErrors: results.filter((r) => r.glyphError).length,
    pageCountMismatches: results.filter((r) => r.pageCountMismatch).length,
    invalidPngCount: results.reduce((sum, r) => sum + r.invalidPngs, 0),
    maxPageBytes: results.reduce((m, r) => Math.max(m, r.maxPageBytes), 0),
    maxTotalBytes: results.reduce((m, r) => Math.max(m, r.maxTotalBytes), 0),
    pageLatencyP50Ms: percentile(allPageMs, 0.5),
    pageLatencyP95Ms: percentile(allPageMs, 0.95),
    jobLatencyP50Ms: percentile(allJobMs, 0.5),
    jobLatencyP95Ms: percentile(allJobMs, 0.95),
    gateAByTuple: Object.freeze(gateAByTuple),
  });
}

export async function runOfflineBenchmark(options: OfflineBenchmarkOptions): Promise<OfflineBenchmarkReport> {
  const layouts = options.layouts ?? LAYOUTS;
  const repeats = options.repeats ?? 3;
  const concurrency = Math.max(1, Math.min(2, options.concurrency ?? 2));
  const summaryByLayout: Partial<Record<SnapCompactLayout, LayoutOfflineSummary>> = {};
  for (const layout of layouts) {
    summaryByLayout[layout] = await benchmarkSingleLayout({
      corpus: options.corpus,
      targets: options.targets,
      layout,
      repeats,
      concurrency,
    });
  }
  const canaries = await verifyCanaryNegatives(options.corpus.canaryNegatives);
  return Object.freeze({ layouts: Object.freeze(summaryByLayout), canaries });
}

function findWrappedLiteralVariant(
  item: string,
  referenceText: string,
  layout: SnapCompactLayout,
): string | undefined {
  const normRef = referenceText.normalize("NFC").replace(/\r\n?|\u2028|\u2029/g, "\n").replace(/\t/g, "    ");
  const normItem = item.normalize("NFC").replace(/\r\n?|\u2028|\u2029/g, "\n").replace(/\t/g, "    ");
  const wrappedRef = wrapTextForLayout(normRef, layout).wrappedText;
  if (wrappedRef.includes(normItem)) return undefined;
  const srcLines = normRef.split("\n");
  for (const srcLine of srcLines) {
    const pos = srcLine.indexOf(normItem);
    if (pos < 0) continue;
    const wrappedLine = wrapTextForLayout(srcLine, layout).wrappedText;
    let srcCursor = 0;
    let startOut = -1;
    let endOut = -1;
    for (let i = 0; i < wrappedLine.length; i += 1) {
      if (wrappedLine[i] === "\n") continue;
      if (srcCursor === pos) startOut = i;
      srcCursor += 1;
      if (srcCursor === pos + normItem.length) {
        endOut = i + 1;
        break;
      }
    }
    if (startOut >= 0 && endOut > startOut) return wrappedLine.slice(startOut, endOut);
  }
  return undefined;
}

function exactRecall(
  expected: readonly string[],
  output: string,
  options?: { readonly layout?: SnapCompactLayout; readonly referenceText?: string },
): number {
  if (expected.length === 0) return 1;
  const normOut = output.normalize("NFC").replace(/\r\n?/g, "\n");
  const gutter = unwrapGutterMarkers(normOut, options?.referenceText);
  const haystacks = gutter
    ? [normOut, gutter.joined.normalize("NFC"), gutter.visual.normalize("NFC")]
    : [normOut];
  let hits = 0;
  for (const item of expected) {
    const normItem = item.normalize("NFC");
    let matched = haystacks.some((h) => h.includes(normItem));
    if (!matched && options?.layout && options.referenceText) {
      const wrappedVariant = findWrappedLiteralVariant(normItem, options.referenceText, options.layout);
      if (wrappedVariant !== undefined) {
        matched = haystacks.some((h) => h.includes(wrappedVariant));
      }
    }
    if (matched) hits += 1;
  }
  return round4(hits / expected.length);
}

/**
 * Resolves a runtime model's canonical SnapCompact profile transport.
 * Mirrors src/snapcompact/project.ts#defaultTransport:
 * - dori-google (.dori/direct/provider.js registers api: "dori-agy") -> "dori-acp"
 * - dori-codex (.dori/codex-direct/provider.js registers api: "dori-codex-app-server") -> "dori-codex-rpc"
 * - google-generative-ai (api: "google-generative-ai") -> "google-shared"
 */
export function resolveModelTransport(
  model: ModelTransportLike,
  providerOverride?: string,
): string | undefined {
  if (typeof model.transport === "string" && model.transport.length > 0) return model.transport;
  const provider = providerOverride ?? model.provider;
  const api = typeof model.api === "string" && model.api.length > 0 ? model.api : undefined;
  if (provider === "dori-google" && api === "dori-agy") return "dori-acp";
  if (provider === "dori-codex" && api === "dori-codex-app-server") return "dori-codex-rpc";
  if (provider === "google-generative-ai" && api === "google-generative-ai") return "google-shared";
  return api;
}

export function validateTargetTransport(
  model: ModelTransportLike,
  target: PocTargetTriple,
): TransportValidationResult {
  if (model.provider !== undefined && model.provider !== target.provider) {
    return {
      ok: false,
      reason: "transport-mismatch",
      expectedTransport: target.transport,
      resolvedTransport: undefined,
    };
  }
  if (model.id !== undefined && model.id !== target.modelId) {
    return {
      ok: false,
      reason: "transport-mismatch",
      expectedTransport: target.transport,
      resolvedTransport: undefined,
    };
  }
  const resolvedTransport = resolveModelTransport(model, target.provider);
  if (resolvedTransport !== target.transport) {
    return {
      ok: false,
      reason: "transport-mismatch",
      expectedTransport: target.transport,
      resolvedTransport,
    };
  }
  return { ok: true, resolvedTransport };
}

export function scoreLiveCallResponse(
  call: PlannedLiveCall,
  fixture: PocFixture,
  outputText: string,
): LiveCallScores {
  const recallOpts = { layout: call.layout, referenceText: fixture.text } as const;
  if (call.arm === "ocr-image-only") {
    const cer = call.category === "korean-negation"
      ? round4(computeCharErrorRate(fixture.text, outputText, { layout: call.layout }))
      : undefined;
    const koreanNegationRecall =
      call.category === "korean-negation" || call.category === "mixed"
        ? exactRecall(fixture.groundTruth.koreanNegations, outputText, recallOpts)
        : undefined;
    const pathShaRecall =
      call.category === "windows-unc-paths" || call.category === "sha256-digests" || call.category === "mixed"
        ? exactRecall([...fixture.groundTruth.windowsPaths, ...fixture.groundTruth.sha256Digests], outputText, recallOpts)
        : undefined;
    const codeJsonRecall =
      call.category === "typescript-code" || call.category === "escaped-json" || call.category === "mixed"
        ? exactRecall([...fixture.groundTruth.codeSnippets, ...fixture.groundTruth.criticalLiterals], outputText, recallOpts)
        : undefined;
    return {
      ...(cer !== undefined ? { cer } : {}),
      ...(koreanNegationRecall !== undefined ? { koreanNegationRecall } : {}),
      ...(pathShaRecall !== undefined ? { pathShaRecall } : {}),
      ...(codeJsonRecall !== undefined ? { codeJsonRecall } : {}),
    };
  }
  if (call.arm === "e2e-fidelity") {
    const expectedE2e = [
      ...new Set([
        ...fixture.groundTruth.criticalLiterals,
        ...fixture.groundTruth.koreanNegations,
        ...fixture.groundTruth.windowsPaths,
        ...fixture.groundTruth.sha256Digests,
      ]),
    ];
    return {
      e2eRecall: exactRecall(expectedE2e, outputText),
    };
  }
  return {};
}

function extractAssistantText(message: AssistantMessage): string {
  return message.content
    .filter((block): block is TextContent => block.type === "text")
    .map((block) => block.text)
    .join("\n")
    .trim();
}

function isRateLimitError(message: string): boolean {
  return /\b429\b|rate[- ]?limit|too many requests|quota/i.test(message);
}

async function attachIsolatedDirectProvider(
  registry: ModelRegistry,
  providerName: string,
  tempAgentDir: string,
): Promise<readonly (() => Promise<void> | void)[]> {
  if (providerName !== "dori-google" && providerName !== "dori-codex") return [];
  const doriHome = process.env.DORI_GOOGLE_PROFILE ?? DEFAULT_DORI_HOME;
  const subDir = providerName === "dori-google" ? "direct" : "codex-direct";
  const configPath = path.join(doriHome, ".dori", subDir, "config.mjs");
  const providerPath = path.join(doriHome, ".dori", subDir, "provider.js");
  if (!fs.existsSync(configPath) || !fs.existsSync(providerPath)) return [];
  const shutdowns: Array<() => Promise<void> | void> = [];
  try {
    const cfgMod: unknown = await import(pathToFileURL(configPath).href);
    const provMod: unknown = await import(pathToFileURL(providerPath).href);
    if (!isPlainRecord(cfgMod) || typeof cfgMod.loadConfig !== "function") return [];
    if (!isPlainRecord(provMod) || typeof provMod.default !== "function") return [];
    const baseCfg: unknown = providerName === "dori-google"
      ? cfgMod.loadConfig(doriHome, false)
      : cfgMod.loadConfig(doriHome);
    if (!isPlainRecord(baseCfg)) return [];
    const isolatedCfg = providerName === "dori-codex"
      ? {
        ...baseCfg,
        stateDir: tempAgentDir,
        tracePath: path.join(
          tempAgentDir,
          typeof baseCfg.traceFile === "string" && baseCfg.traceFile.length > 0
            ? baseCfg.traceFile
            : "codex-direct-events.jsonl",
        ),
      }
      : { ...baseCfg, stateDir: tempAgentDir };
    const shimPi = {
      on: (event: string, fn: () => Promise<void> | void): void => {
        if (event === "session_shutdown") shutdowns.push(fn);
      },
      registerTool: (): void => undefined,
      registerProvider: (name: string, config: Parameters<ModelRegistry["registerProvider"]>[1]): void => {
        if (typeof name === "string") registry.registerProvider(name, config);
      },
    };
    await provMod.default(shimPi, isolatedCfg);
  } catch (err) {
    if (err instanceof Error) return shutdowns;
    throw err;
  }
  return shutdowns;
}

export interface PreparedLiveRequest {
  readonly context: Context;
  readonly imagesSent: number;
  readonly pageCount: number;
  readonly anchorTokens: number;
}

export async function prepareLiveRequest(
  call: PlannedLiveCall,
  fixture: PocFixture,
  model: Model<Api> | undefined,
): Promise<PreparedLiveRequest | { readonly error: string }> {
  const part = partitionForSnapCompact({
    mode: "hybrid",
    layout: call.layout,
    canonicalSummary: fixture.canonicalSummary,
  });
  if (!part.ok) return { error: `partition:${part.reason}` };

  const suffix = call.suffixVariant === "warm"
    ? "Verification turn B: reply with the single line OK_WARM."
    : "Verification turn A: reply with the single line OK_COLD.";

  if (call.arm === "negative-control") {
    const profileCheck = resolveVisionProfile({
      ...call.target,
      layout: call.layout,
      modelInput: model?.input,
      allowStatefulDirectProviders: false,
    });
    if (profileCheck.eligible || (Array.isArray(model?.input) && model.input.includes("image"))) {
      return { error: "negative-control-unexpected-vision" };
    }
    return {
      imagesSent: 0,
      pageCount: 0,
      anchorTokens: 0,
      context: {
        systemPrompt: "You are a concise verification assistant. Reply with one short line.",
        messages: [{ role: "user", content: [{ type: "text", text: `${part.canonicalSummary}\nReply OK_TEXT_ONLY.` }], timestamp: Date.now() }],
      },
    };
  }

  const images: ImageContent[] = [];
  if (call.includeImages) {
    const rendered = await renderSnapCompactPages({
      // Cache-stability cold/warm pairs must render the exact same archival span header bytes.
      span: call.arm === "cache-stability" ? 1 : call.seq,
      text: call.arm === "ocr-image-only" ? fixture.text : part.renderBody,
      layout: call.layout,
      maxPages: 4,
    });
    if (!rendered.ok) return { error: `render:${rendered.code}` };
    for (const page of rendered.pages) {
      images.push({ type: "image", mimeType: "image/png", data: page.toString("base64") });
    }
  }

  let blocks: (TextContent | ImageContent)[];
  switch (call.arm) {
    case "ocr-image-only":
      blocks = [
        {
          type: "text",
          text: "Transcribe all body text from the attached archival PNG page(s) verbatim. Output only the body lines with no commentary (omit the page header, footer, and left >/+ gutter markers).",
        },
        ...images,
      ];
      break;
    case "token-delta":
      blocks = [
        {
          type: "text",
          text: call.variant === "text-ec"
            ? `${part.canonicalSummary}\nAcknowledge receipt with one word: OK.`
            : `${part.textAnchor}\nAcknowledge receipt with one word: OK.`,
        },
        ...images,
      ];
      break;
    case "cache-stability": {
      const stablePrefix: (TextContent | ImageContent)[] = call.variant.startsWith("text-ec")
        ? [{ type: "text", text: part.canonicalSummary }]
        : [{ type: "text", text: part.textAnchor }, ...images];
      blocks = [...stablePrefix, { type: "text", text: suffix }];
      break;
    }
    case "e2e-fidelity":
      blocks = [
        {
          type: "text",
          text: `${part.textAnchor}\nList every preserved Windows/UNC path, 64-hex SHA-256 digest, Korean constraint, and exported TypeScript identifier verbatim.`,
        },
        ...images,
      ];
      break;
    default: {
      call.arm satisfies never;
      return { error: "unknown-arm" };
    }
  }

  return {
    imagesSent: images.length,
    pageCount: images.length,
    anchorTokens: Math.ceil(part.textAnchor.length / 4),
    context: {
      systemPrompt: "Follow instructions precisely and keep output concise.",
      messages: [{ role: "user", content: blocks, timestamp: Date.now() }],
    },
  };
}

export interface TupleDeltaUsageRecord {
  textTokens?: number;
  snapTokens?: number;
  pageCount?: number;
  anchorTokens?: number;
}

export interface TupleCacheUsageRecord {
  textWarm?: number;
  snapWarm?: number;
}

const EXPECTED_TUPLE_OCR_FIXTURES = POC_CATEGORIES.length;
const EXPECTED_TUPLE_TOKEN_DELTA_PAIRS = 3 as const;
const EXPECTED_CACHE_STABILITY_VARIANTS = [
  "text-ec-cold",
  "text-ec-warm",
  "snapcompact-cold",
  "snapcompact-warm",
] as const;
const EXPECTED_TUPLE_E2E_FIXTURES = 2 as const;

export function summarizeLiveOutcomes(options: {
  readonly targets: readonly PocTargetTriple[];
  readonly layout: SnapCompactLayout;
  readonly outcomes: readonly LiveCallOutcome[];
  readonly deltaUsage: ReadonlyMap<string, TupleDeltaUsageRecord>;
  readonly cacheUsage: ReadonlyMap<string, TupleCacheUsageRecord>;
  readonly offlineLayout: Pick<LayoutOfflineSummary, "pageLatencyP95Ms" | "jobLatencyP95Ms">;
  readonly negativeControlImagesSent: number;
  readonly negativeControlEvaluated: boolean;
}): Readonly<Record<string, LiveTupleSummary>> {
  const {
    targets, layout, outcomes, deltaUsage, cacheUsage,
    offlineLayout, negativeControlImagesSent, negativeControlEvaluated,
  } = options;
  const tuples: Record<string, LiveTupleSummary> = {};
  for (const target of targets) {
    const tupleKey = formatProfileTupleKey({ ...target, layout });
    const rows = outcomes.filter((o) => o.tupleKey === tupleKey);
    const okRows = rows.filter((o) => o.status === "ok");
    const incompleteArms = rows.filter((o) => o.status !== "ok").map((o) => `${o.arm}:${o.reason ?? o.status}`);
    const koreanCerVals = okRows.map((o) => o.cer).filter((v): v is number => v !== undefined);
    const koreanNegVals = okRows.map((o) => o.koreanNegationRecall).filter((v): v is number => v !== undefined);
    const pathShaVals = okRows.map((o) => o.pathShaRecall).filter((v): v is number => v !== undefined);
    const codeJsonVals = okRows.map((o) => o.codeJsonRecall).filter((v): v is number => v !== undefined);
    const e2eVals = okRows.map((o) => o.e2eRecall).filter((v): v is number => v !== undefined);

    const savingsRatios: number[] = [];
    const perPageObserved: number[] = [];
    const deltaValidFixtures = new Set<string>();
    const tupleDeltaPrefix = `${tupleKey}::`;
    let expansionCount = 0;
    for (const [k, rec] of deltaUsage.entries()) {
      if (!k.startsWith(tupleDeltaPrefix) || rec.textTokens === undefined || rec.snapTokens === undefined || rec.textTokens <= 0) {
        continue;
      }
      deltaValidFixtures.add(k.slice(tupleDeltaPrefix.length));
      savingsRatios.push((rec.textTokens - rec.snapTokens) / rec.textTokens);
      if (rec.snapTokens > rec.textTokens) expansionCount += 1;
      if (rec.pageCount && rec.pageCount > 0) {
        perPageObserved.push(Math.max(0, Math.round((rec.snapTokens - (rec.anchorTokens ?? 0)) / rec.pageCount)));
      }
    }

    const ocrOkFixtures = new Set(
      okRows.filter((o) => o.arm === "ocr-image-only").map((o) => o.fixtureId),
    );
    if (ocrOkFixtures.size < EXPECTED_TUPLE_OCR_FIXTURES) {
      incompleteArms.push(`ocr-image-only:incomplete(${ocrOkFixtures.size}/${EXPECTED_TUPLE_OCR_FIXTURES})`);
    }
    const tokenDeltaOkRows = okRows.filter((o) => o.arm === "token-delta");
    const tokenDeltaTextFixtures = new Set(
      tokenDeltaOkRows.filter((o) => o.variant === "text-ec").map((o) => o.fixtureId),
    );
    const tokenDeltaSnapFixtures = new Set(
      tokenDeltaOkRows.filter((o) => o.variant === "snapcompact").map((o) => o.fixtureId),
    );
    const completedTokenDeltaPairs = [...tokenDeltaTextFixtures].filter(
      (id) => tokenDeltaSnapFixtures.has(id) && deltaValidFixtures.has(id),
    ).length;
    if (completedTokenDeltaPairs < EXPECTED_TUPLE_TOKEN_DELTA_PAIRS) {
      incompleteArms.push(`token-delta:incomplete(${completedTokenDeltaPairs}/${EXPECTED_TUPLE_TOKEN_DELTA_PAIRS})`);
    }
    const cacheOkVariants = new Set(
      okRows.filter((o) => o.arm === "cache-stability").map((o) => o.variant),
    );
    const completedCacheVariants = EXPECTED_CACHE_STABILITY_VARIANTS.filter((variant) =>
      cacheOkVariants.has(variant),
    ).length;
    if (completedCacheVariants < EXPECTED_CACHE_STABILITY_VARIANTS.length) {
      incompleteArms.push(
        `cache-stability:incomplete(${completedCacheVariants}/${EXPECTED_CACHE_STABILITY_VARIANTS.length})`,
      );
    }
    const e2eOkFixtures = new Set(
      okRows
        .filter((o) => o.arm === "e2e-fidelity" && o.e2eRecall !== undefined)
        .map((o) => o.fixtureId),
    );
    if (e2eOkFixtures.size < EXPECTED_TUPLE_E2E_FIXTURES) {
      incompleteArms.push(`e2e-fidelity:incomplete(${e2eOkFixtures.size}/${EXPECTED_TUPLE_E2E_FIXTURES})`);
    }

    const cacheRec = cacheUsage.get(tupleKey);
    const cacheHitDropPp = cacheRec?.textWarm !== undefined && cacheRec?.snapWarm !== undefined
      ? round4((cacheRec.textWarm - cacheRec.snapWarm) * 100)
      : null;

    const isNegProvider = target.provider === NEGATIVE_CONTROL_TARGET.provider;
    const metrics: TupleGateMetrics = {
      koreanCer: koreanCerVals.length > 0 ? round4(Math.max(...koreanCerVals)) : null,
      koreanNegationRecall: koreanNegVals.length > 0 ? round4(Math.min(...koreanNegVals)) : null,
      pathShaRecall: pathShaVals.length > 0 ? round4(Math.min(...pathShaVals)) : null,
      codeJsonRecall: codeJsonVals.length > 0 ? round4(Math.min(...codeJsonVals)) : null,
      e2eRecall: e2eVals.length > 0 ? round4(Math.min(...e2eVals)) : null,
      medianTokenSavingsRatio: savingsRatios.length > 0 ? median(savingsRatios) : null,
      expansionCount: savingsRatios.length > 0 ? expansionCount : null,
      cacheHitDropPp,
      renderP95PageMs: offlineLayout.pageLatencyP95Ms,
      renderP95JobMs: offlineLayout.jobLatencyP95Ms,
      incompleteArms: [...new Set([
        ...incompleteArms,
        ...(isNegProvider && !negativeControlEvaluated ? ["negative-control:not-executed"] : []),
      ])],
      negativeControlImagesSent: negativeControlImagesSent > 0
        ? negativeControlImagesSent
        : isNegProvider && !negativeControlEvaluated
          ? null
          : 0,
    };

    tuples[tupleKey] = {
      tupleKey,
      provider: target.provider,
      modelId: target.modelId,
      transport: target.transport,
      layout,
      callsExecuted: rows.filter((r) => r.status !== "skipped" && r.status !== "unavailable").length,
      callsSucceeded: okRows.length,
      observedTokensPerPage: perPageObserved.length > 0 ? Math.round(median(perPageObserved)) : null,
      metrics,
      gate: evaluateTupleGate(metrics),
    };
  }
  return tuples;
}

export async function executeLiveMatrix(options: {
  readonly args: ParsedPocArgs;
  readonly corpus: PocCorpus;
  readonly matrix: LiveCallMatrix;
  readonly offlineLayout: Pick<LayoutOfflineSummary, "pageLatencyP95Ms" | "jobLatencyP95Ms">;
}): Promise<{
  readonly liveCallsExecuted: number;
  readonly negativeControlImagesSent: number;
  readonly calls: readonly LiveCallOutcome[];
  readonly tuples: Readonly<Record<string, LiveTupleSummary>>;
}> {
  const { args, corpus, matrix, offlineLayout } = options;
  const fixtureById = new Map(corpus.fixtures.map((f) => [f.id, f]));
  const tempAgentDir = fs.mkdtempSync(path.join(os.tmpdir(), "piomo-snapcompact-poc-"));
  const shutdownHandlers: Array<() => Promise<void> | void> = [];
  const outcomes: LiveCallOutcome[] = [];
  const blockedTargets = new Set<string>();
  const deltaUsage = new Map<string, TupleDeltaUsageRecord>();
  const cacheUsage = new Map<string, TupleCacheUsageRecord>();
  let liveCallsExecuted = 0;
  let negativeControlImagesSent = 0;
  let negativeControlEvaluated = false;

  try {
    const agentDir = process.env.SENPI_AGENT_DIR ?? DEFAULT_AGENT_DIR;
    for (const fileName of REGISTRY_FILES) {
      const src = path.join(agentDir, fileName);
      if (fs.existsSync(src)) fs.copyFileSync(src, path.join(tempAgentDir, fileName));
    }
    const authStorage = AuthStorage.create(path.join(tempAgentDir, "auth.json"));
    const registry = ModelRegistry.create(authStorage, path.join(tempAgentDir, "models.json"));
    await registry.refresh();
    const attachedDirectProviders = new Set<string>();
    for (const target of args.targets) {
      if (!registry.find(target.provider, target.modelId) && !attachedDirectProviders.has(target.provider)) {
        attachedDirectProviders.add(target.provider);
        shutdownHandlers.push(...(await attachIsolatedDirectProvider(registry, target.provider, tempAgentDir)));
      }
    }

    const pushFailed = (
      call: PlannedLiveCall,
      spec: { readonly status: "unavailable" | "rate-limited" | "error" | "skipped"; readonly reason: string; readonly imagesSent?: number; readonly pageCount?: number; readonly durationMs?: number },
    ): void => {
      outcomes.push({
        callId: call.callId, seq: call.seq, tupleKey: call.tupleKey, arm: call.arm, variant: call.variant,
        fixtureId: call.fixtureId, status: spec.status, reason: spec.reason,
        imagesSent: spec.imagesSent ?? 0, pageCount: spec.pageCount ?? 0, durationMs: spec.durationMs ?? 0,
        inputTokens: 0, outputTokens: 0, cacheReadTokens: 0, cacheWriteTokens: 0, totalTokens: 0,
      });
    };

    for (const [index, call] of matrix.calls.entries()) {
      if (index >= args.maxCalls) {
        pushFailed(call, { status: "skipped", reason: "max-calls-budget-exceeded" });
        continue;
      }
      const fixture = fixtureById.get(call.fixtureId);
      if (!fixture) {
        pushFailed(call, { status: "error", reason: "missing-fixture" });
        continue;
      }
      if (blockedTargets.has(call.tupleKey)) {
        pushFailed(call, { status: "skipped", reason: "target-rate-limited-or-unavailable" });
        continue;
      }
      const model = registry.find(call.target.provider, call.target.modelId);
      if (!model) {
        blockedTargets.add(call.tupleKey);
        pushFailed(call, { status: "unavailable", reason: "model-not-found" });
        continue;
      }
      const transportCheck = validateTargetTransport(model, call.target);
      if (!transportCheck.ok) {
        blockedTargets.add(call.tupleKey);
        pushFailed(call, { status: "unavailable", reason: transportCheck.reason });
        continue;
      }
      if (call.includeImages && (!Array.isArray(model.input) || !model.input.includes("image"))) {
        blockedTargets.add(call.tupleKey);
        pushFailed(call, { status: "unavailable", reason: "model-no-image-input" });
        continue;
      }
      const auth = await registry.getApiKeyAndHeaders(model);
      if (!auth.ok) {
        blockedTargets.add(call.tupleKey);
        pushFailed(call, { status: "unavailable", reason: "auth-unavailable" });
        continue;
      }
      const prepared = await prepareLiveRequest(call, fixture, model);
      if ("error" in prepared) {
        pushFailed(call, { status: "error", reason: prepared.error });
        continue;
      }
      if (call.arm === "negative-control") {
        negativeControlEvaluated = true;
        negativeControlImagesSent += prepared.imagesSent;
      }

      const controller = new AbortController();
      const timer = setTimeout(() => controller.abort(new Error("live-call-timeout")), LIVE_CALL_TIMEOUT_MS);
      const started = performance.now();
      liveCallsExecuted += 1;
      try {
        const res = await registry.complete(model, prepared.context, {
          ...(auth.apiKey !== undefined ? { apiKey: auth.apiKey } : {}),
          ...(auth.headers !== undefined ? { headers: auth.headers } : {}),
          ...(auth.extraBody !== undefined ? { extraBody: auth.extraBody } : {}),
          maxTokens: call.arm === "ocr-image-only" ? 4096 : 512,
          maxRetries: 0,
          cacheRetention: "short",
          sessionId: call.cacheSessionKey ?? `poc:peer:${call.callId}`,
          signal: controller.signal,
        });
        const durationMs = round4(performance.now() - started);
        if (res.stopReason === "error" || res.stopReason === "aborted") {
          const errMsg = res.errorMessage ?? res.stopReason;
          const rateLimited = isRateLimitError(errMsg);
          if (rateLimited) blockedTargets.add(call.tupleKey);
          pushFailed(call, {
            status: rateLimited ? "rate-limited" : "error",
            reason: rateLimited ? "rate-limited" : `stop:${res.stopReason}`,
            imagesSent: prepared.imagesSent, pageCount: prepared.pageCount, durationMs,
          });
          continue;
        }
        const text = extractAssistantText(res);
        const inputTok = res.usage.input ?? 0;
        const cacheRead = res.usage.cacheRead ?? 0;
        const cacheWrite = res.usage.cacheWrite ?? 0;
        const promptTok = inputTok + cacheRead + cacheWrite;
        const key = `${call.tupleKey}::${call.fixtureId}`;
        if (call.arm === "token-delta") {
          const rec = deltaUsage.get(key) ?? {};
          if (call.variant === "text-ec") rec.textTokens = promptTok;
          else {
            rec.snapTokens = promptTok;
            rec.pageCount = prepared.pageCount;
            rec.anchorTokens = prepared.anchorTokens;
          }
          deltaUsage.set(key, rec);
        } else if (call.arm === "cache-stability") {
          const rec = cacheUsage.get(call.tupleKey) ?? {};
          const share = promptTok > 0 ? cacheRead / promptTok : 0;
          if (call.variant === "text-ec-warm") rec.textWarm = share;
          if (call.variant === "snapcompact-warm") rec.snapWarm = share;
          cacheUsage.set(call.tupleKey, rec);
        }

        const scores = scoreLiveCallResponse(call, fixture, text);

        outcomes.push({
          callId: call.callId, seq: call.seq, tupleKey: call.tupleKey, arm: call.arm, variant: call.variant,
          fixtureId: call.fixtureId, status: "ok",
          imagesSent: prepared.imagesSent, pageCount: prepared.pageCount, durationMs,
          inputTokens: inputTok, outputTokens: res.usage.output ?? 0,
          cacheReadTokens: cacheRead, cacheWriteTokens: cacheWrite,
          totalTokens: res.usage.totalTokens ?? promptTok,
          responseSha256: sha256Hex(text),
          ...scores,
        });
      } catch (err) {
        const durationMs = round4(performance.now() - started);
        if (err instanceof Error) {
          const rateLimited = isRateLimitError(err.message);
          if (rateLimited) blockedTargets.add(call.tupleKey);
          pushFailed(call, {
            status: rateLimited ? "rate-limited" : "error",
            reason: rateLimited ? "rate-limited" : "provider-exception",
            imagesSent: prepared.imagesSent, pageCount: prepared.pageCount, durationMs,
          });
        } else {
          throw err;
        }
      } finally {
        clearTimeout(timer);
      }
    }
  } finally {
    for (const fn of shutdownHandlers) {
      try { await fn(); } catch (err) { if (!(err instanceof Error)) throw err; }
    }
    fs.rmSync(tempAgentDir, { recursive: true, force: true });
  }

  const tuples = summarizeLiveOutcomes({
    targets: args.targets,
    layout: args.layout,
    outcomes,
    deltaUsage,
    cacheUsage,
    offlineLayout,
    negativeControlImagesSent,
    negativeControlEvaluated,
  });

  return {
    liveCallsExecuted,
    negativeControlImagesSent,
    calls: outcomes,
    tuples,
  };
}

export async function runCli(argv: readonly string[]): Promise<number> {
  const parsed = parsePocArgs(argv);
  if (!parsed.ok) {
    console.error(`SnapCompact PoC argument error: ${parsed.error}`);
    return 1;
  }
  const { args } = parsed;
  const loaded = loadAndValidateCorpus(args.corpusPath);
  if (!loaded.ok) {
    console.error(`SnapCompact PoC corpus error: ${loaded.error}`);
    return 1;
  }
  const { corpus, sha256: corpusSha256 } = loaded;
  const matrix = buildLiveCallMatrix(args.targets, args.layout, corpus);

  const offline = await runOfflineBenchmark({
    corpus,
    targets: args.targets,
    layouts: args.dryRun ? LAYOUTS : [args.layout],
    repeats: 3,
    concurrency: 2,
  });
  const primaryOffline = offline.layouts[args.layout];
  if (!primaryOffline) {
    console.error(`SnapCompact PoC error: missing offline summary for ${args.layout}`);
    return 1;
  }

  let report: Record<string, unknown>;
  if (args.dryRun) {
    const tuples: Record<string, LiveTupleSummary> = {};
    for (const target of args.targets) {
      const tupleKey = formatProfileTupleKey({ ...target, layout: args.layout });
      const metrics: TupleGateMetrics = {
        koreanCer: null,
        koreanNegationRecall: null,
        pathShaRecall: null,
        codeJsonRecall: null,
        e2eRecall: null,
        medianTokenSavingsRatio: null,
        expansionCount: null,
        cacheHitDropPp: null,
        renderP95PageMs: primaryOffline.pageLatencyP95Ms,
        renderP95JobMs: primaryOffline.jobLatencyP95Ms,
        incompleteArms: ["dry-run-no-live-calls"],
        negativeControlImagesSent: 0,
      };
      tuples[tupleKey] = {
        tupleKey,
        provider: target.provider,
        modelId: target.modelId,
        transport: target.transport,
        layout: args.layout,
        callsExecuted: 0,
        callsSucceeded: 0,
        observedTokensPerPage: null,
        metrics,
        gate: evaluateTupleGate(metrics),
      };
    }
    report = {
      schema: POC_REPORT_SCHEMA,
      mode: "dry-run",
      generatedAt: new Date().toISOString(),
      layout: args.layout,
      maxCalls: args.maxCalls,
      corpus: {
        schema: corpus.schema,
        sha256: corpusSha256,
        fixtureCount: corpus.fixtureCount,
        categories: corpus.categories,
      },
      plannedLiveCalls: matrix.plannedLiveCalls,
      liveCallsExecuted: 0,
      matrixSummary: {
        targetTupleKeys: matrix.targetTupleKeys,
        negativeControlTupleKey: matrix.negativeControlTupleKey,
        armCounts: matrix.armCounts,
        uniqueCallIds: new Set(matrix.calls.map((c) => c.callId)).size,
        sharedPurposeCalls: 0,
      },
      offline,
      tuples,
    };
  } else {
    const liveResult = await executeLiveMatrix({ args, corpus, matrix, offlineLayout: primaryOffline });
    report = {
      schema: POC_REPORT_SCHEMA,
      mode: "live",
      generatedAt: new Date().toISOString(),
      layout: args.layout,
      maxCalls: args.maxCalls,
      corpus: {
        schema: corpus.schema,
        sha256: corpusSha256,
        fixtureCount: corpus.fixtureCount,
        categories: corpus.categories,
      },
      plannedLiveCalls: matrix.plannedLiveCalls,
      liveCallsExecuted: liveResult.liveCallsExecuted,
      negativeControlImagesSent: liveResult.negativeControlImagesSent,
      matrixSummary: {
        targetTupleKeys: matrix.targetTupleKeys,
        negativeControlTupleKey: matrix.negativeControlTupleKey,
        armCounts: matrix.armCounts,
        uniqueCallIds: new Set(matrix.calls.map((c) => c.callId)).size,
        sharedPurposeCalls: 0,
      },
      offline,
      tuples: liveResult.tuples,
      calls: liveResult.calls,
    };
  }

  const serialized = `${JSON.stringify(report, null, 2)}\n`;
  if (args.reportPath) {
    fs.mkdirSync(path.dirname(path.resolve(args.reportPath)), { recursive: true });
    fs.writeFileSync(args.reportPath, serialized, "utf8");
  }
  process.stdout.write(serialized);

  const offlineOk =
    Object.values(offline.layouts).every(
      (s) =>
        s !== undefined &&
        s.determinismRatio === 1 &&
        s.glyphErrors === 0 &&
        s.pageCountMismatches === 0 &&
        s.invalidPngCount === 0 &&
        Object.values(s.gateAByTuple).every((g) => g.negativeReductionPasses === 0),
    ) && offline.canaries.allPassed;
  return offlineOk ? 0 : 1;
}

if (import.meta.main) {
  runCli(process.argv.slice(2))
    .then((code) => {
      process.exitCode = code;
    })
    .catch((err: unknown) => { // no-excuse-ok: catch
      console.error(err instanceof Error ? err.message : String(err));
      process.exitCode = 1;
    });
}
