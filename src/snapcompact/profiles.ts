/** Request-only estimates. Never credit these savings to durable EC accounting. */
export type VisionProfileStatus = "uncalibrated" | "qualified" | "disabled";

export interface VisionProfileTuple {
  readonly provider: string;
  readonly modelId: string;
  readonly transport: string;
  readonly layout: "snap-v1" | "snap-v1-compact";
}

export interface VisionProfile extends VisionProfileTuple {
  readonly status: VisionProfileStatus;
  readonly visionSupported: boolean;
  readonly stateless: boolean;
  readonly statefulDirect: boolean;
  readonly maxDim: number;
  readonly maxPageBytes: number;
  readonly maxTotalRawBytes: number;
  readonly maxRequestMediaRawBytes?: number;
  readonly maxRequestMediaBase64Bytes?: number;
  readonly maxRpcFrameBytes?: number;
  readonly tokensPerPage: number;
}

export function formatProfileTupleKey(tuple: VisionProfileTuple): string {
  return `${tuple.provider}/${tuple.modelId}@${tuple.transport}#${tuple.layout}`;
}

const MiB = 1_048_576;
const defaults = {
  status: "uncalibrated", visionSupported: true, stateless: true, statefulDirect: false,
  maxDim: 2048, maxPageBytes: MiB, maxTotalRawBytes: 4 * MiB, tokensPerPage: 1024,
} as const;
const direct = {
  stateless: false, statefulDirect: true, maxRequestMediaRawBytes: 18 * MiB, maxRequestMediaBase64Bytes: 27 * MiB,
} as const;
const textOnly = { status: "disabled", visionSupported: false } as const;
const deepseek = { provider: "opencode-go", transport: "openai-completions", maxDim: 2000 } as const;
const chat = { provider: "chatgpt-subscription", transport: "openai-codex-responses" } as const;
const gemini = { ...direct, provider: "dori-google", transport: "dori-acp", tokensPerPage: 1120 } as const;
const routes = [
  { ...deepseek, modelId: "deepseek-v4.1-flash", maxRequestMediaBase64Bytes: 18 * MiB },
  { ...deepseek, modelId: "deepseek-v4.1-flash-fast" },
  { ...deepseek, modelId: "deepseek-v4-pro", ...textOnly },
  { provider: "opencode", modelId: "deepseek-v4-flash-free", transport: "openai-completions", ...textOnly },
  { ...chat, modelId: "gpt-6.3-astra" },
  { ...chat, modelId: "gpt-6.2-sol" },
  { ...chat, modelId: "gpt-6.2-astra" },
  { ...gemini, modelId: "gemini-4-neon" },
  { ...gemini, modelId: "gemini-helium" },
  { ...direct, provider: "dori-codex", modelId: "gpt-6.3-astra", transport: "dori-codex-rpc", maxRpcFrameBytes: 38 * MiB },
  { provider: "google-generative-ai", modelId: "gemini-2.5-pro", transport: "google-shared", tokensPerPage: 1120 },
] as const;

// Stage 0, 2026-12-30: qa/out/snapcompact-poc/report.json. Only GPT returned
// a measured cost (FAIL). Flash and Neon were inconclusive; retain their defaults.
const calibration: Readonly<Record<string, Pick<VisionProfile, "status" | "tokensPerPage">>> = {
  "chatgpt-subscription/gpt-6.3-astra@openai-codex-responses#snap-v1": { status: "disabled", tokensPerPage: 2840 },
};
const layouts = ["snap-v1", "snap-v1-compact"] as const;
type Registry = Readonly<Record<string, VisionProfile>>;
export const VISION_PROFILES: Registry = Object.freeze(Object.fromEntries(
  routes.flatMap((route) => layouts.map((layout) => {
    const base = { ...defaults, ...route, layout };
    const key = formatProfileTupleKey(base);
    const profile: VisionProfile = Object.freeze({ ...base, ...calibration[key] });
    return [key, profile] as const;
  })),
));

type Rejection<Reason extends string> = { readonly eligible: false; readonly reason: Reason };
export type ProfileResolutionResult =
  | { readonly eligible: true; readonly profile: VisionProfile }
  | Rejection<"model-no-image-input" | "profile-uncalibrated" | "profile-disabled"
    | "stateful-direct-disallowed" | "profile-not-enabled" | "profile">;

interface ProfileRequest extends VisionProfileTuple {
  readonly modelInput?: unknown;
  readonly allowStatefulDirectProviders: boolean;
  readonly enabledProfiles?: readonly string[];
  readonly registryOverride?: Registry;
}

export function resolveVisionProfile(input: ProfileRequest): ProfileResolutionResult {
  if (!Array.isArray(input.modelInput) || !input.modelInput.includes("image")) {
    return { eligible: false, reason: "model-no-image-input" };
  }
  const key = formatProfileTupleKey(input);
  const uncalibrated = { eligible: false, reason: "profile-uncalibrated" } as const;
  const base = VISION_PROFILES[key];
  if (key.includes("*") || !base) return uncalibrated;
  const profile = input.registryOverride?.[key] ?? base;
  if (profile.provider !== input.provider || profile.modelId !== input.modelId ||
      profile.transport !== input.transport || profile.layout !== input.layout) return uncalibrated;
  if (!base.visionSupported || base.status === "disabled" || !profile.visionSupported) {
    return { eligible: false, reason: "profile-disabled" };
  }
  switch (profile.status) {
    case "disabled": return { eligible: false, reason: "profile-disabled" };
    case "uncalibrated": return uncalibrated;
    case "qualified": break;
    default: profile.status satisfies never; return uncalibrated;
  }
  if ((base.statefulDirect || profile.statefulDirect) && input.allowStatefulDirectProviders !== true) {
    return { eligible: false, reason: "stateful-direct-disallowed" };
  }
  const { enabledProfiles = [] } = input;
  if (!Array.isArray(enabledProfiles) || enabledProfiles.some((entry) => typeof entry !== "string" || entry.includes("*")) ||
      (enabledProfiles.length > 0 && !enabledProfiles.includes(key))) {
    return { eligible: false, reason: "profile-not-enabled" };
  }
  if (!isValidVisionMaxDim(profile.maxDim)) return { eligible: false, reason: "profile" };
  return { eligible: true, profile };
}

const TOKEN_LIMIT = 10_000_000;
const MIN_VISION_MAX_DIM = 1536;
const MAX_VISION_MAX_DIM = 65_536;

export function assertSafeDomainInt(value: unknown, max = TOKEN_LIMIT, min = 0):
  | { readonly ok: true; readonly value: number }
  | { readonly ok: false; readonly reason: "invalid-numeric" } {
  return typeof value === "number" && Number.isSafeInteger(value) && value >= min && value <= max
    ? { ok: true, value }
    : { ok: false, reason: "invalid-numeric" };
}

export function isValidVisionMaxDim(value: unknown): value is number {
  return assertSafeDomainInt(value, MAX_VISION_MAX_DIM, MIN_VISION_MAX_DIM).ok;
}

export interface GateAInput {
  readonly displacedTextTokens: number;
  readonly pageCount: number;
  readonly tokensPerPage: number;
  readonly wrapperEstimatedTokens: number;
  readonly minSavingsTokens?: number;
  readonly minSavingsRatioBps?: number;
}

type GateAEstimate = {
  readonly estimatedImageTokens: number;
  readonly wrapperTokens: number;
  readonly costTokens: number;
  readonly savedTokens: number;
  readonly minDisplacedTextTokens: number;
};
export type GateAResult = Rejection<"invalid-numeric"> |
  (GateAEstimate & ({ readonly eligible: true } | Rejection<"insufficient-savings">));

const invalidNumeric = Object.freeze({ eligible: false, reason: "invalid-numeric" } as const);
const maxBigInt = (a: bigint, b: bigint): bigint => a > b ? a : b;

export function evaluateSnapCompactGateA(input: GateAInput): GateAResult {
  const { displacedTextTokens, pageCount, tokensPerPage, wrapperEstimatedTokens,
    minSavingsTokens = 128, minSavingsRatioBps = 1000 } = input;
  if (!assertSafeDomainInt(displacedTextTokens, TOKEN_LIMIT, 1).ok || !assertSafeDomainInt(pageCount, 4, 1).ok ||
      !assertSafeDomainInt(tokensPerPage, TOKEN_LIMIT, 1).ok || !assertSafeDomainInt(wrapperEstimatedTokens).ok ||
      !assertSafeDomainInt(minSavingsTokens, 100_000, 1).ok || !assertSafeDomainInt(minSavingsRatioBps, 9999, 1).ok) {
    return invalidNumeric;
  }
  const pages = BigInt(pageCount);
  const displaced = BigInt(displacedTextTokens);
  const images = pages * BigInt(tokensPerPage);
  const wrapper = maxBigInt(BigInt(wrapperEstimatedTokens), 48n + 16n * pages);
  const cost = images + wrapper;
  const saved = displaced - cost;
  const denominator = 10_000n - BigInt(minSavingsRatioBps);
  const ratioFloor = (10_000n * cost + denominator - 1n) / denominator;
  const minimum = maxBigInt(cost + BigInt(minSavingsTokens), ratioFloor);
  // Even at 9999 bps the largest threshold is 50,000,000 * 10,000, exactly representable.
  const estimate = {
    estimatedImageTokens: Number(images), wrapperTokens: Number(wrapper), costTokens: Number(cost),
    savedTokens: Number(saved), minDisplacedTextTokens: Number(minimum),
  };
  return displaced >= minimum && saved > 0n
    ? { eligible: true, ...estimate }
    : { eligible: false, reason: "insufficient-savings", ...estimate };
}

export interface MediaBudgetInput {
  readonly profile: VisionProfile;
  readonly snapshotPageRawBytes: readonly number[];
  readonly existingUserImageRawBytes: number;
  readonly existingUserImageBase64Bytes: number;
  readonly existingNonMediaRpcBytes: number;
}

export type MediaBudgetResult =
  | Rejection<"invalid-numeric" | "page-limit" | "snapshot-raw-limit" | "request-raw-limit"
    | "request-base64-limit" | "rpc-frame-limit">
  | {
    readonly eligible: true;
    readonly snapshotRawBytes: number;
    readonly snapshotBase64Bytes: number;
    readonly totalRawBytes: number;
    readonly totalBase64Bytes: number;
    readonly totalRpcFrameBytes: number;
  };

// Byte budgets exceed the token domain. Leave space for three exact frame summands.
const BYTE_LIMIT = Math.floor(Number.MAX_SAFE_INTEGER / 3);

export function checkRequestMediaBudget(input: MediaBudgetInput): MediaBudgetResult {
  const { profile, snapshotPageRawBytes, existingUserImageRawBytes,
    existingUserImageBase64Bytes, existingNonMediaRpcBytes } = input;
  const { maxPageBytes, maxTotalRawBytes, maxRequestMediaRawBytes, maxRequestMediaBase64Bytes, maxRpcFrameBytes } = profile;
  const required = [maxPageBytes, maxTotalRawBytes, existingUserImageRawBytes, existingUserImageBase64Bytes, existingNonMediaRpcBytes];
  const limits = [maxRequestMediaRawBytes, maxRequestMediaBase64Bytes, maxRpcFrameBytes];
  if (!Array.isArray(snapshotPageRawBytes) || !assertSafeDomainInt(snapshotPageRawBytes.length, 4, 1).ok ||
      required.some((n) => !assertSafeDomainInt(n, BYTE_LIMIT).ok) ||
      limits.some((n) => n !== undefined && !assertSafeDomainInt(n, BYTE_LIMIT).ok)) {
    return invalidNumeric;
  }
  let snapshotRawBytes = 0;
  let snapshotBase64Bytes = 0;
  for (const raw of snapshotPageRawBytes) {
    if (!assertSafeDomainInt(raw, BYTE_LIMIT, 1).ok) return invalidNumeric;
    if (raw > Math.min(maxPageBytes, MiB)) return { eligible: false, reason: "page-limit" };
    snapshotRawBytes += raw;
    snapshotBase64Bytes += 4 * Math.ceil(raw / 3);
  }
  if (snapshotRawBytes > Math.min(maxTotalRawBytes, 4 * MiB)) return { eligible: false, reason: "snapshot-raw-limit" };
  const totalRawBytes = existingUserImageRawBytes + snapshotRawBytes;
  const totalBase64Bytes = existingUserImageBase64Bytes + snapshotBase64Bytes;
  const totalRpcFrameBytes = existingNonMediaRpcBytes + totalBase64Bytes;
  if (maxRequestMediaRawBytes !== undefined && totalRawBytes > maxRequestMediaRawBytes) {
    return { eligible: false, reason: "request-raw-limit" };
  }
  if (maxRequestMediaBase64Bytes !== undefined && totalBase64Bytes > maxRequestMediaBase64Bytes) {
    return { eligible: false, reason: "request-base64-limit" };
  }
  if (maxRpcFrameBytes !== undefined && totalRpcFrameBytes > maxRpcFrameBytes) {
    return { eligible: false, reason: "rpc-frame-limit" };
  }
  return { eligible: true, snapshotRawBytes, snapshotBase64Bytes, totalRawBytes, totalBase64Bytes, totalRpcFrameBytes };
}
