import { parseSnapCompactConfig } from "./snapcompact/config";
import type { SnapCompactConfig } from "./snapcompact/config";

export interface V2FeatureConfig {
  fastModel?: { provider: string; modelId: string };
  snapcompact?: SnapCompactConfig;
  enforcePositiveReduction: boolean;
  observation: {
    mode: "off" | "summary" | "hybrid"; minChars: number; recentTurns: number;
    recentMinTokens: number; stageAMaskRatio: number; batchMinSavingsTokens: number;
  };
  convergence: { enabled: boolean; maxLlmCalls: number; allowLevel3Fallback: boolean };
  manifestVersion: 2 | 3;
  trajectory: "off" | "shadow" | "patch";
  archive: {
    enabled: boolean; maxBlobBytes: number; maxSessionBytes: number; maxBlobs: number; retentionDays: number;
  };
  cacheScheduling: {
    deferBoundaryWhileWarm: boolean; warmBoundaryMaxDeferMs: number; inBandSummary: boolean;
  };
}

export type FastModelConfig = NonNullable<V2FeatureConfig["fastModel"]>;
export type ObservationConfig = V2FeatureConfig["observation"];
export type ConvergenceConfig = V2FeatureConfig["convergence"];
export type ArchiveConfig = V2FeatureConfig["archive"];
export type CacheSchedulingConfig = V2FeatureConfig["cacheScheduling"];
export type ManifestVersion = V2FeatureConfig["manifestVersion"];
export type TrajectoryMode = V2FeatureConfig["trajectory"];

export interface V2ConfigParseResult {
  config: V2FeatureConfig;
  v2Issues: string[];
  configIssue?: string;
}

const DEFAULT_OBSERVATION: ObservationConfig = Object.freeze({
  mode: "off", minChars: 2_400, recentTurns: 2, recentMinTokens: 8_192,
  stageAMaskRatio: 0.55, batchMinSavingsTokens: 4_096,
});
const DEFAULT_CONVERGENCE: ConvergenceConfig = Object.freeze({
  enabled: false, maxLlmCalls: 6, allowLevel3Fallback: true,
});
const DEFAULT_ARCHIVE: ArchiveConfig = Object.freeze({
  enabled: false, maxBlobBytes: 2 * 1024 * 1024, maxSessionBytes: 32 * 1024 * 1024,
  maxBlobs: 500, retentionDays: 14,
});
const DEFAULT_CACHE_SCHEDULING: CacheSchedulingConfig = Object.freeze({
  deferBoundaryWhileWarm: false, warmBoundaryMaxDeferMs: 360_000, inBandSummary: false,
});
export const DEFAULT_V2_CONFIG: V2FeatureConfig = Object.freeze<V2FeatureConfig>({
  fastModel: undefined, enforcePositiveReduction: false,
  observation: DEFAULT_OBSERVATION, convergence: DEFAULT_CONVERGENCE,
  manifestVersion: 2, trajectory: "off",
  archive: DEFAULT_ARCHIVE, cacheScheduling: DEFAULT_CACHE_SCHEDULING,
});
export const V2_RECOMMENDED_CONFIG: V2FeatureConfig = Object.freeze<V2FeatureConfig>({
  fastModel: undefined, enforcePositiveReduction: true,
  observation: Object.freeze<ObservationConfig>({ ...DEFAULT_OBSERVATION, mode: "summary" }),
  convergence: Object.freeze<ConvergenceConfig>({ ...DEFAULT_CONVERGENCE, enabled: true }),
  manifestVersion: 3, trajectory: "patch",
  archive: Object.freeze<ArchiveConfig>({ ...DEFAULT_ARCHIVE, enabled: true }),
  cacheScheduling: Object.freeze<CacheSchedulingConfig>({ ...DEFAULT_CACHE_SCHEDULING, deferBoundaryWhileWarm: true }),
});
const OBSERVATION_KEYS = ["mode", "minChars", "recentTurns", "recentMinTokens", "stageAMaskRatio", "batchMinSavingsTokens"] as const;
const CONVERGENCE_KEYS = ["enabled", "maxLlmCalls", "allowLevel3Fallback"] as const;
const ARCHIVE_KEYS = ["enabled", "maxBlobBytes", "maxSessionBytes", "maxBlobs", "retentionDays"] as const;
const CACHE_SCHEDULING_KEYS = ["deferBoundaryWhileWarm", "warmBoundaryMaxDeferMs", "inBandSummary"] as const;
const FAST_MODEL_KEYS = ["provider", "modelId"] as const;
const V2_KEYS = ["fastModel", "snapcompact", "enforcePositiveReduction", "observation", "convergence", "manifestVersion", "trajectory", "archive", "cacheScheduling"] as const;

type Guard<T> = (value: unknown) => value is T;
function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}
function isBoolean(value: unknown): value is boolean { return typeof value === "boolean"; }
function isNonEmptyString(value: unknown): value is string { return typeof value === "string" && value.trim().length > 0; }
function isIntegerIn(min: number, max: number = Number.MAX_SAFE_INTEGER): Guard<number> {
  return (value): value is number => typeof value === "number" && Number.isInteger(value) && value >= min && value <= max;
}
function isRatio(value: unknown): value is number {
  return typeof value === "number" && Number.isFinite(value) && value > 0 && value <= 1;
}
function isObservationMode(value: unknown): value is ObservationConfig["mode"] {
  return value === "off" || value === "summary" || value === "hybrid";
}
function isTrajectoryMode(value: unknown): value is TrajectoryMode {
  return value === "off" || value === "shadow" || value === "patch";
}
function isManifestVersion(value: unknown): value is ManifestVersion {
  return value === 2 || value === 3;
}

interface ParseScope {
  path: string;
  source: Record<string, unknown>;
  issues: string[];
}
interface FieldSpec<T> {
  key: string;
  fallback: T;
  guard: Guard<T>;
  expected: string;
}

function scopeFor(raw: unknown, path: string, issues: string[]): ParseScope | undefined {
  if (raw === undefined) return undefined;
  if (!isRecord(raw)) { issues.push(`${path}: expected an object`); return undefined; }
  return { path, source: raw, issues };
}

function readField<T>(scope: ParseScope, spec: FieldSpec<T>): T {
  const value = scope.source[spec.key];
  if (value === undefined) return spec.fallback;
  if (spec.guard(value)) return value;
  scope.issues.push(`${scope.path}.${spec.key}: expected ${spec.expected}`);
  return spec.fallback;
}
function checkKeys(scope: ParseScope, allowed: readonly string[]): void {
  for (const key of Object.keys(scope.source)) {
    if (!allowed.includes(key)) scope.issues.push(`${scope.path}.${key}: unknown key`);
  }
}
function parseFastModel(raw: unknown, issues: string[]): FastModelConfig | undefined {
  const scope = scopeFor(raw, "v2.fastModel", issues);
  if (scope === undefined) return undefined;
  const before = issues.length;
  checkKeys(scope, FAST_MODEL_KEYS);
  const provider = isNonEmptyString(scope.source.provider) ? scope.source.provider : undefined;
  if (provider === undefined) issues.push("v2.fastModel.provider: expected a non-empty string");
  const modelId = isNonEmptyString(scope.source.modelId) ? scope.source.modelId : undefined;
  if (modelId === undefined) issues.push("v2.fastModel.modelId: expected a non-empty string");
  if (issues.length > before || provider === undefined || modelId === undefined) return undefined;
  return { provider, modelId };
}

function parseObservation(raw: unknown, issues: string[]): ObservationConfig {
  const defaults = { ...DEFAULT_OBSERVATION };
  const scope = scopeFor(raw, "v2.observation", issues);
  if (scope === undefined) return defaults;
  const before = issues.length;
  checkKeys(scope, OBSERVATION_KEYS);
  const mode = readField(scope, { key: "mode", fallback: defaults.mode, guard: isObservationMode, expected: "off, summary, or hybrid" });
  const minChars = readField(scope, { key: "minChars", fallback: defaults.minChars, guard: isIntegerIn(0), expected: "a non-negative integer" });
  const recentTurns = readField(scope, { key: "recentTurns", fallback: defaults.recentTurns, guard: isIntegerIn(0), expected: "a non-negative integer" });
  const recentMinTokens = readField(scope, { key: "recentMinTokens", fallback: defaults.recentMinTokens, guard: isIntegerIn(0), expected: "a non-negative integer" });
  const stageAMaskRatio = readField(scope, { key: "stageAMaskRatio", fallback: defaults.stageAMaskRatio, guard: isRatio, expected: "a number in (0, 1]" });
  const batchMinSavingsTokens = readField(scope, { key: "batchMinSavingsTokens", fallback: defaults.batchMinSavingsTokens, guard: isIntegerIn(0), expected: "a non-negative integer" });
  if (issues.length > before) return defaults;
  return { mode, minChars, recentTurns, recentMinTokens, stageAMaskRatio, batchMinSavingsTokens };
}
function parseConvergence(raw: unknown, issues: string[]): ConvergenceConfig {
  const defaults = { ...DEFAULT_CONVERGENCE };
  const scope = scopeFor(raw, "v2.convergence", issues);
  if (scope === undefined) return defaults;
  const before = issues.length;
  checkKeys(scope, CONVERGENCE_KEYS);
  const enabled = readField(scope, { key: "enabled", fallback: defaults.enabled, guard: isBoolean, expected: "boolean" });
  const maxLlmCalls = readField(scope, { key: "maxLlmCalls", fallback: defaults.maxLlmCalls, guard: isIntegerIn(1, 6), expected: "an integer in [1, 6]" });
  const allowLevel3Fallback = readField(scope, { key: "allowLevel3Fallback", fallback: defaults.allowLevel3Fallback, guard: isBoolean, expected: "boolean" });
  if (issues.length > before) return defaults;
  return { enabled, maxLlmCalls, allowLevel3Fallback };
}
function parseArchive(raw: unknown, issues: string[]): ArchiveConfig {
  const defaults = { ...DEFAULT_ARCHIVE };
  const scope = scopeFor(raw, "v2.archive", issues);
  if (scope === undefined) return defaults;
  const before = issues.length;
  checkKeys(scope, ARCHIVE_KEYS);
  const enabled = readField(scope, { key: "enabled", fallback: defaults.enabled, guard: isBoolean, expected: "boolean" });
  const maxBlobBytes = readField(scope, { key: "maxBlobBytes", fallback: defaults.maxBlobBytes, guard: isIntegerIn(1), expected: "a positive integer" });
  const maxSessionBytes = readField(scope, { key: "maxSessionBytes", fallback: defaults.maxSessionBytes, guard: isIntegerIn(1), expected: "a positive integer" });
  const maxBlobs = readField(scope, { key: "maxBlobs", fallback: defaults.maxBlobs, guard: isIntegerIn(1), expected: "a positive integer" });
  const retentionDays = readField(scope, { key: "retentionDays", fallback: defaults.retentionDays, guard: isIntegerIn(1), expected: "a positive integer" });
  if (issues.length > before) return defaults;
  return { enabled, maxBlobBytes, maxSessionBytes, maxBlobs, retentionDays };
}

function parseCacheScheduling(raw: unknown, issues: string[]): CacheSchedulingConfig {
  const defaults = { ...DEFAULT_CACHE_SCHEDULING };
  const scope = scopeFor(raw, "v2.cacheScheduling", issues);
  if (scope === undefined) return defaults;
  const before = issues.length;
  checkKeys(scope, CACHE_SCHEDULING_KEYS);
  const deferBoundaryWhileWarm = readField(scope, { key: "deferBoundaryWhileWarm", fallback: defaults.deferBoundaryWhileWarm, guard: isBoolean, expected: "boolean" });
  const warmBoundaryMaxDeferMs = readField(scope, { key: "warmBoundaryMaxDeferMs", fallback: defaults.warmBoundaryMaxDeferMs, guard: isIntegerIn(0), expected: "a non-negative integer" });
  const inBandSummary = readField(scope, { key: "inBandSummary", fallback: defaults.inBandSummary, guard: isBoolean, expected: "boolean" });
  if (issues.length > before) return defaults;
  return { deferBoundaryWhileWarm, warmBoundaryMaxDeferMs, inBandSummary };
}

function parseSnapCompact(raw: unknown, issues: string[]): SnapCompactConfig | undefined {
  if (raw === undefined) return undefined;
  const parsed = parseSnapCompactConfig(raw);
  if (parsed.ok) return parsed.config;
  issues.push(...parsed.issues);
  return undefined;
}

function cloneDefaults(): V2FeatureConfig {
  return {
    fastModel: undefined, enforcePositiveReduction: false,
    observation: { ...DEFAULT_OBSERVATION }, convergence: { ...DEFAULT_CONVERGENCE },
    manifestVersion: 2, trajectory: "off",
    archive: { ...DEFAULT_ARCHIVE }, cacheScheduling: { ...DEFAULT_CACHE_SCHEDULING },
  };
}

export function parseV2FeatureConfig(raw: unknown): V2ConfigParseResult {
  const v2 = isRecord(raw) ? raw.v2 : undefined;
  if (v2 === undefined) return { config: cloneDefaults(), v2Issues: [] };
  const v2Issues: string[] = [];
  if (!isRecord(v2)) {
    v2Issues.push("v2: expected an object");
    return { config: cloneDefaults(), v2Issues, configIssue: v2Issues.join("; ") };
  }
  const scope: ParseScope = { path: "v2", source: v2, issues: v2Issues };
  checkKeys(scope, V2_KEYS);
  const config: V2FeatureConfig = {
    fastModel: parseFastModel(v2.fastModel, v2Issues),
    enforcePositiveReduction: readField(scope, { key: "enforcePositiveReduction", fallback: false, guard: isBoolean, expected: "boolean" }),
    observation: parseObservation(v2.observation, v2Issues),
    convergence: parseConvergence(v2.convergence, v2Issues),
    manifestVersion: readField(scope, { key: "manifestVersion", fallback: 2, guard: isManifestVersion, expected: "2 or 3" }),
    trajectory: readField(scope, { key: "trajectory", fallback: "off", guard: isTrajectoryMode, expected: "off, shadow, or patch" }),
    archive: parseArchive(v2.archive, v2Issues),
    cacheScheduling: parseCacheScheduling(v2.cacheScheduling, v2Issues),
  };
  const snapcompact = Object.hasOwn(v2, "snapcompact") ? parseSnapCompact(v2.snapcompact, v2Issues) : undefined;
  if (snapcompact !== undefined) config.snapcompact = snapcompact;
  return v2Issues.length > 0
    ? { config, v2Issues, configIssue: v2Issues.join("; ") }
    : { config, v2Issues };
}
