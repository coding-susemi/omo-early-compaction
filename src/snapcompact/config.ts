export type SnapCompactMode = "text" | "snapcompact" | "hybrid";
export type SnapCompactFontPreset = "snap-v1" | "snap-v1-compact";

export interface SnapCompactConfig {
  readonly mode: SnapCompactMode;
  readonly maxPages: number;
  readonly maxPageBytes: number;
  readonly maxTotalBytes: number;
  readonly minSavingsTokens: number;
  readonly minSavingsRatioBps: number;
  readonly fontPreset: SnapCompactFontPreset;
  readonly pythonPath?: string;
  readonly allowStatefulDirectProviders: boolean;
  readonly enabledProfiles: readonly string[];
}

export type SnapCompactParseResult =
  | { readonly ok: true; readonly config: Readonly<SnapCompactConfig> }
  | { readonly ok: false; readonly issues: readonly string[] };

const EMPTY_PROFILES: readonly string[] = Object.freeze([]);

export const DEFAULT_SNAPCOMPACT_CONFIG: Readonly<SnapCompactConfig> = Object.freeze({
  mode: "text",
  maxPages: 4,
  maxPageBytes: 1_048_576,
  maxTotalBytes: 4_194_304,
  minSavingsTokens: 128,
  minSavingsRatioBps: 1000,
  fontPreset: "snap-v1",
  allowStatefulDirectProviders: false,
  enabledProfiles: EMPTY_PROFILES,
});

const ALLOWED_KEYS: ReadonlySet<string> = new Set([
  "mode",
  "maxPages",
  "maxPageBytes",
  "maxTotalBytes",
  "minSavingsTokens",
  "minSavingsRatioBps",
  "fontPreset",
  "pythonPath",
  "allowStatefulDirectProviders",
  "enabledProfiles",
]);

interface ParseScope {
  readonly source: Record<string, unknown>;
  readonly issues: string[];
}

function isPlainRecord(value: unknown): value is Record<string, unknown> {
  if (typeof value !== "object" || value === null || Array.isArray(value)) return false;
  const proto = Object.getPrototypeOf(value);
  return proto === Object.prototype || proto === null;
}

function readOwn(source: Record<string, unknown>, key: string): unknown {
  return Object.hasOwn(source, key) ? source[key] : undefined;
}

const CONTROL_CHARS = /[\u0000-\u001f\u007f-\u009f]/;

function isSnapCompactMode(value: unknown): value is SnapCompactMode {
  return value === "text" || value === "snapcompact" || value === "hybrid";
}

function isFontPreset(value: unknown): value is SnapCompactFontPreset {
  return value === "snap-v1" || value === "snap-v1-compact";
}

interface IntegerSpec {
  readonly key: string;
  readonly min: number;
  readonly max: number;
  readonly fallback: number;
}

function readInteger(scope: ParseScope, spec: IntegerSpec): number {
  const value = readOwn(scope.source, spec.key);
  if (value === undefined) return spec.fallback;
  if (typeof value !== "number" || !Number.isInteger(value) || value < spec.min || value > spec.max) {
    scope.issues.push(`v2.snapcompact.${spec.key}: expected an integer in [${spec.min}, ${spec.max}]`);
    return spec.fallback;
  }
  return value;
}

function readMode(scope: ParseScope, fallback: SnapCompactMode): SnapCompactMode {
  const value = readOwn(scope.source, "mode");
  if (value === undefined) return fallback;
  if (isSnapCompactMode(value)) return value;
  scope.issues.push("v2.snapcompact.mode: expected text, snapcompact, or hybrid");
  return fallback;
}

function readFontPreset(scope: ParseScope, fallback: SnapCompactFontPreset): SnapCompactFontPreset {
  const value = readOwn(scope.source, "fontPreset");
  if (value === undefined) return fallback;
  if (isFontPreset(value)) return value;
  scope.issues.push("v2.snapcompact.fontPreset: expected snap-v1 or snap-v1-compact");
  return fallback;
}

function readBoolean(scope: ParseScope, key: string, fallback: boolean): boolean {
  const value = readOwn(scope.source, key);
  if (value === undefined) return fallback;
  if (typeof value === "boolean") return value;
  scope.issues.push(`v2.snapcompact.${key}: expected boolean`);
  return fallback;
}

function readPythonPath(scope: ParseScope): string | undefined {
  const value = readOwn(scope.source, "pythonPath");
  if (value === undefined) return undefined;
  if (typeof value === "string" && value.trim().length > 0 && !CONTROL_CHARS.test(value)) return value;
  scope.issues.push("v2.snapcompact.pythonPath: expected a non-empty string");
  return undefined;
}

function readEnabledProfiles(scope: ParseScope): readonly string[] {
  const value = readOwn(scope.source, "enabledProfiles");
  if (value === undefined) return EMPTY_PROFILES;
  if (!Array.isArray(value)) {
    scope.issues.push("v2.snapcompact.enabledProfiles: expected an array of exact profile strings");
    return EMPTY_PROFILES;
  }
  const out: string[] = [];
  let sawInvalidEntry = false;
  let sawWildcard = false;
  for (const item of value) {
    if (typeof item !== "string" || item.trim().length === 0 || CONTROL_CHARS.test(item)) {
      if (!sawInvalidEntry) {
        scope.issues.push("v2.snapcompact.enabledProfiles: expected non-empty string entries");
        sawInvalidEntry = true;
      }
    } else if (item.includes("*")) {
      if (!sawWildcard) {
        scope.issues.push("v2.snapcompact.enabledProfiles: wildcard entries are not allowed");
        sawWildcard = true;
      }
    } else {
      out.push(item);
    }
  }
  return sawInvalidEntry || sawWildcard ? EMPTY_PROFILES : Object.freeze(out);
}

function checkUnknownKeys(scope: ParseScope): void {
  for (const key of Reflect.ownKeys(scope.source)) {
    if (typeof key !== "string" || !ALLOWED_KEYS.has(key)) {
      scope.issues.push("v2.snapcompact: unknown key");
      return;
    }
  }
}

export function parseSnapCompactConfig(raw: unknown): SnapCompactParseResult {
  if (!isPlainRecord(raw)) {
    return { ok: false, issues: Object.freeze(["v2.snapcompact: expected an object"]) };
  }
  const issues: string[] = [];
  const scope: ParseScope = { source: raw, issues };
  checkUnknownKeys(scope);

  const mode = readMode(scope, DEFAULT_SNAPCOMPACT_CONFIG.mode);
  const maxPages = readInteger(scope, { key: "maxPages", min: 1, max: 4, fallback: DEFAULT_SNAPCOMPACT_CONFIG.maxPages });
  const beforeByteBounds = issues.length;
  const maxPageBytes = readInteger(scope, {
    key: "maxPageBytes", min: 65_536, max: 1_048_576, fallback: DEFAULT_SNAPCOMPACT_CONFIG.maxPageBytes,
  });
  const maxTotalBytes = readInteger(scope, {
    key: "maxTotalBytes", min: 65_536, max: 4_194_304, fallback: DEFAULT_SNAPCOMPACT_CONFIG.maxTotalBytes,
  });
  if (issues.length === beforeByteBounds && maxTotalBytes < maxPageBytes) {
    issues.push("v2.snapcompact.maxTotalBytes: expected >= maxPageBytes");
  }
  const minSavingsTokens = readInteger(scope, {
    key: "minSavingsTokens", min: 1, max: 100_000, fallback: DEFAULT_SNAPCOMPACT_CONFIG.minSavingsTokens,
  });
  const minSavingsRatioBps = readInteger(scope, {
    key: "minSavingsRatioBps", min: 1, max: 9_999, fallback: DEFAULT_SNAPCOMPACT_CONFIG.minSavingsRatioBps,
  });
  const fontPreset = readFontPreset(scope, DEFAULT_SNAPCOMPACT_CONFIG.fontPreset);
  const pythonPath = readPythonPath(scope);
  const allowStatefulDirectProviders = readBoolean(scope, "allowStatefulDirectProviders", DEFAULT_SNAPCOMPACT_CONFIG.allowStatefulDirectProviders);
  const enabledProfiles = readEnabledProfiles(scope);

  if (issues.length > 0) return { ok: false, issues: Object.freeze(issues) };
  const config: SnapCompactConfig = {
    mode,
    maxPages,
    maxPageBytes,
    maxTotalBytes,
    minSavingsTokens,
    minSavingsRatioBps,
    fontPreset,
    allowStatefulDirectProviders,
    enabledProfiles,
    ...(pythonPath !== undefined ? { pythonPath } : {}),
  };
  return { ok: true, config: Object.freeze(config) };
}
