// allow: SIZE_OK — single-file standalone CLI deliverable (scope forbids extra .ts modules) containing expanded secret regex table and 20 deterministic corpus seed specs.
import { createHash } from "node:crypto";
import { existsSync, mkdirSync, readdirSync, readFileSync, statSync, writeFileSync } from "node:fs";
import { userInfo } from "node:os";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { containsManifestSecret, redactManifestSecrets } from "../../src/verbatim-manifest";

export const REPLAY_FIXTURE_SCHEMA = "piomo.early-compaction.eval-replay.v1" as const;
export const SANITIZER_VERSION = "1.0.0" as const;
export const EXPECTED_REPLAY_COUNT = 20 as const;
export const MIN_COMPACTIONS = 3 as const;

export type SanitizerErrorCode =
  | "SECRET_RESIDUAL"
  | "USERNAME_RESIDUAL"
  | "SCHEMA_INVALID"
  | "IO_ERROR"
  | "CLI_USAGE";

export class CorpusSanitizerError extends Error {
  readonly code: SanitizerErrorCode;
  readonly details: readonly string[];

  constructor(code: SanitizerErrorCode, message: string, details: readonly string[] = []) {
    super(message);
    this.name = "CorpusSanitizerError";
    this.code = code;
    this.details = details;
  }
}

export interface ReplayFailedCommand {
  readonly command: string;
  readonly exitCode: number;
  readonly errorLine: string;
  readonly recoveredBy: string;
}

export interface ReplayDecision {
  readonly id: string;
  readonly topic: string;
  readonly rejectedApproach: string;
  readonly adoptedApproach: string;
  readonly rationale: string;
  readonly introducedBeforeCompaction: number;
}

export interface ReplayGroundTruth {
  readonly constraints: readonly string[];
  readonly modifiedFiles: readonly string[];
  readonly readOnlyFiles: readonly string[];
  readonly failedCommands: readonly ReplayFailedCommand[];
  readonly sha256Digests: readonly string[];
  readonly decisions: readonly ReplayDecision[];
  readonly nextStep: string;
}

export interface TextContentBlock {
  readonly type: "text";
  readonly text: string;
}

export interface ToolCallContentBlock {
  readonly type: "toolCall";
  readonly id: string;
  readonly name: string;
  readonly arguments: Readonly<Record<string, string>>;
}

export type ReplayContentBlock = TextContentBlock | ToolCallContentBlock;

export interface ReplayUsage {
  readonly input: number;
  readonly output: number;
  readonly cacheRead: number;
  readonly cacheWrite: number;
  readonly totalTokens: number;
}

export interface ReplayUserMessage {
  readonly role: "user";
  readonly content: readonly TextContentBlock[];
  readonly timestamp: number;
}

export interface ReplayAssistantMessage {
  readonly role: "assistant";
  readonly content: readonly ReplayContentBlock[];
  readonly stopReason: "stop" | "toolUse";
  readonly usage: ReplayUsage;
  readonly timestamp: number;
}

export interface ReplayToolResultMessage {
  readonly role: "toolResult";
  readonly toolCallId: string;
  readonly toolName: string;
  readonly content: readonly TextContentBlock[];
  readonly isError: boolean;
  readonly timestamp: number;
}

export type ReplayMessage = ReplayUserMessage | ReplayAssistantMessage | ReplayToolResultMessage;

export interface ReplayMessageEntry {
  readonly id: string;
  readonly parentId: string | null;
  readonly timestamp: string;
  readonly type: "message";
  readonly message: ReplayMessage;
}

export interface ReplayCompactionEntry {
  readonly id: string;
  readonly parentId: string | null;
  readonly timestamp: string;
  readonly type: "compaction";
  readonly summary: string;
  readonly firstKeptEntryId: string;
  readonly tokensBefore: number;
  readonly details: {
    readonly schema: "senpi.compaction.summary.v1";
    readonly compactionNumber: number;
    readonly spanIndex: number;
  };
}

export type ReplaySessionEntry = ReplayMessageEntry | ReplayCompactionEntry;

export interface ReplayProvenance {
  readonly sourceKind: "sanitized-session" | "synthetic-realistic-seed";
  readonly anonymizedSessionId: string;
  readonly sanitizerVersion: typeof SANITIZER_VERSION;
  readonly seedId: string;
  readonly sourceSha256?: string;
}

export interface ReplayMetrics {
  readonly compactionCount: number;
  readonly entryCount: number;
  readonly parallelToolCallGroups: number;
  readonly errorRecoveryCount: number;
  readonly contextWindow: number;
}

export interface ReplayFixture {
  readonly schema: typeof REPLAY_FIXTURE_SCHEMA;
  readonly schemaVersion: 1;
  readonly id: string;
  readonly title: string;
  readonly domain: string;
  readonly provenance: ReplayProvenance;
  readonly metrics: ReplayMetrics;
  readonly compactionCheckpoints: readonly number[];
  readonly groundTruth: ReplayGroundTruth;
  readonly entries: readonly ReplaySessionEntry[];
}

export interface CleanlinessAudit {
  readonly clean: boolean;
  readonly manifestSecretHit: boolean;
  readonly expandedSecretHits: readonly string[];
  readonly usernameHits: readonly string[];
}

export interface VerifyReport {
  readonly ok: boolean;
  readonly dir: string;
  readonly expectedCount: number;
  readonly verifiedCount: number;
  readonly secretHits: number;
  readonly usernameHits: number;
  readonly groundTruthValidCount: number;
  readonly errors: readonly string[];
}

interface SecretRule {
  readonly id: string;
  readonly detect: RegExp;
  readonly redact: RegExp;
  readonly replacement: string;
}

const EXPANDED_SECRET_RULES: readonly SecretRule[] = [
  {
    id: "private_key_block",
    detect: /-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z0-9 ]*PRIVATE KEY-----/,
    redact: /-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z0-9 ]*PRIVATE KEY-----/g,
    replacement: "[REDACTED:private_key]",
  },
  {
    id: "private_key_header",
    detect: /-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----/,
    redact: /-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----/g,
    replacement: "[REDACTED:private_key]",
  },
  {
    id: "anthropic_key",
    detect: /\bsk-ant-[A-Za-z0-9_-]{8,}\b/,
    redact: /\bsk-ant-[A-Za-z0-9_-]{8,}\b/g,
    replacement: "[REDACTED:anthropic_key]",
  },
  {
    id: "openai_project_key",
    detect: /\bsk-proj-[A-Za-z0-9_-]{8,}\b/,
    redact: /\bsk-proj-[A-Za-z0-9_-]{8,}\b/g,
    replacement: "[REDACTED:openai_project_key]",
  },
  {
    id: "openai_or_stripe_sk",
    detect: /\bsk-(?:live|test|svcacct|org)?-?[A-Za-z0-9_-]{12,}\b/,
    redact: /\bsk-(?:live|test|svcacct|org)?-?[A-Za-z0-9_-]{12,}\b/g,
    replacement: "[REDACTED:api_key]",
  },
  {
    id: "stripe_restricted_key",
    detect: /\b(?:rk|sk)_(?:live|test)_[A-Za-z0-9]{16,}\b/,
    redact: /\b(?:rk|sk)_(?:live|test)_[A-Za-z0-9]{16,}\b/g,
    replacement: "[REDACTED:stripe_key]",
  },
  {
    id: "google_api_key",
    detect: /\bAIza[0-9A-Za-z_-]{35}\b/,
    redact: /\bAIza[0-9A-Za-z_-]{35}\b/g,
    replacement: "[REDACTED:google_api_key]",
  },
  {
    id: "huggingface_token",
    detect: /\bhf_[A-Za-z0-9]{20,}\b/,
    redact: /\bhf_[A-Za-z0-9]{20,}\b/g,
    replacement: "[REDACTED:hf_token]",
  },
  {
    id: "github_token",
    detect: /\bgh[pousr]_[A-Za-z0-9]{20,}\b/,
    redact: /\bgh[pousr]_[A-Za-z0-9]{20,}\b/g,
    replacement: "[REDACTED:github_token]",
  },
  {
    id: "github_pat",
    detect: /\bgithub_pat_[A-Za-z0-9_]{20,}\b/,
    redact: /\bgithub_pat_[A-Za-z0-9_]{20,}\b/g,
    replacement: "[REDACTED:github_pat]",
  },
  {
    id: "npm_token",
    detect: /\bnpm_[A-Za-z0-9]{20,}\b/,
    redact: /\bnpm_[A-Za-z0-9]{20,}\b/g,
    replacement: "[REDACTED:npm_token]",
  },
  {
    id: "aws_access_key_id",
    detect: /\b(?:AKIA|ASIA|ABIA|ACCA)[0-9A-Z]{16}\b/,
    redact: /\b(?:AKIA|ASIA|ABIA|ACCA)[0-9A-Z]{16}\b/g,
    replacement: "[REDACTED:aws_key_id]",
  },
  {
    id: "aws_secret_access_key",
    detect: /\baws[_-]?secret[_-]?access[_-]?key\b\s*[:=]\s*["']?(?!\[REDACTED)[A-Za-z0-9/+=]{24,}["']?/i,
    redact: /\b(aws[_-]?secret[_-]?access[_-]?key)\b\s*[:=]\s*["']?(?!\[REDACTED)[A-Za-z0-9/+=]{24,}["']?/gi,
    replacement: "$1=[REDACTED:aws_secret]",
  },
  {
    id: "jwt_token",
    detect: /\beyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\b/,
    redact: /\beyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\b/g,
    replacement: "[REDACTED:jwt]",
  },
  {
    id: "bearer_auth",
    detect: /\bBearer\s+(?!\[REDACTED)[A-Za-z0-9._~+/-]{12,}=*/i,
    redact: /\bBearer\s+(?!\[REDACTED)[A-Za-z0-9._~+/-]{12,}=*/gi,
    replacement: "Bearer [REDACTED:bearer]",
  },
  {
    id: "basic_auth",
    detect: /\bBasic\s+(?!\[REDACTED)[A-Za-z0-9+/]{12,}={0,2}\b/i,
    redact: /\bBasic\s+(?!\[REDACTED)[A-Za-z0-9+/]{12,}={0,2}\b/gi,
    replacement: "Basic [REDACTED:basic]",
  },
  {
    id: "credentialed_uri",
    detect:
      /\b(?:https?|postgres(?:ql)?|mysql|mongodb(?:\+srv)?|redis|rediss|amqp|amqps|ftp|sftp|ssh):\/\/(?!\[REDACTED)[^:\s/@"'`<>]+:[^@\s/"'`<>]+@/i,
    redact:
      /\b((?:https?|postgres(?:ql)?|mysql|mongodb(?:\+srv)?|redis|rediss|amqp|amqps|ftp|sftp|ssh):\/\/)(?!\[REDACTED)[^:\s/@"'`<>]+:[^@\s/"'`<>]+@/gi,
    replacement: "$1[REDACTED:uri_creds]@",
  },
  {
    id: "slack_token",
    detect: /\bxox[baprs]-[A-Za-z0-9-]{8,}\b/,
    redact: /\bxox[baprs]-[A-Za-z0-9-]{8,}\b/g,
    replacement: "[REDACTED:slack_token]",
  },
  {
    id: "env_secret_assignment",
    detect:
      /\b[A-Z][A-Z0-9_]{1,40}_(?:API_KEY|ACCESS_KEY|SECRET_KEY|PRIVATE_KEY|AUTH_TOKEN|ACCESS_TOKEN|REFRESH_TOKEN|CLIENT_SECRET|PASSWORD|PASSWD|SECRET|TOKEN)\s*=\s*["']?(?!\[REDACTED)[^\s"',;]{6,}["']?/,
    redact:
      /\b([A-Z][A-Z0-9_]{1,40}_(?:API_KEY|ACCESS_KEY|SECRET_KEY|PRIVATE_KEY|AUTH_TOKEN|ACCESS_TOKEN|REFRESH_TOKEN|CLIENT_SECRET|PASSWORD|PASSWD|SECRET|TOKEN))\s*=\s*["']?(?!\[REDACTED)[^\s"',;]{6,}["']?/g,
    replacement: "$1=[REDACTED:env_secret]",
  },
  {
    id: "generic_secret_kv",
    detect:
      /\b(?:api[_-]?key|access[_-]?token|refresh[_-]?token|client[_-]?secret|secret[_-]?key|private[_-]?key|auth[_-]?token|password|passwd)\b\s*[:=]\s*["']?(?!\[REDACTED)[^\s"',;]{6,}["']?/i,
    redact:
      /\b(api[_-]?key|access[_-]?token|refresh[_-]?token|client[_-]?secret|secret[_-]?key|private[_-]?key|auth[_-]?token|password|passwd)\b\s*[:=]\s*["']?(?!\[REDACTED)[^\s"',;]{6,}["']?/gi,
    replacement: "$1=[REDACTED:secret]",
  },
] as const;

const WIN_HOME_RE = /[A-Za-z]:(?:\\+|\/+)Users(?:\\+|\/+)([^\\/\s"'`,;:|<>]+)/gi;
const WIN_HOME_DETECT_RE = /[A-Za-z]:(?:\\+|\/+)Users(?:\\+|\/+)[^\\/\s"'`,;:|<>]+/i;
const POSIX_HOME_RE = /(^|[\s"'`(=:,[{])\/(?:Users|home)\/([^\\/\s"'`,;:|<>}\])]+)/g;
const POSIX_HOME_DETECT_RE = /(?:^|[\s"'`(=:,[{])\/(?:Users|home)\/[A-Za-z0-9._-]+/;
const ENCODED_HOME_RE = /--[A-Za-z]--Users-[A-Za-z0-9._-]+/gi;
const ENCODED_HOME_DETECT_RE = /--[A-Za-z]--Users-[A-Za-z0-9._-]+/i;
const UUID_RE = /\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b/gi;
const UUID_DETECT_RE = /\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b/i;
const LIVE_SESSION_ID_RE = /\b(?:st|sess|session)_[0-9a-fA-Z_-]{8,}\b/g;
const LIVE_SESSION_ID_DETECT_RE = /\b(?:st|sess|session)_[0-9a-fA-Z_-]{8,}\b/;
const HEX_64_RE = /^[0-9a-f]{64}$/;
const HEX_64_FIND_RE = /(?<![0-9a-f])[0-9a-f]{64}(?![0-9a-f])/gi;
const HANGUL_RE = /[\uac00-\ud7a3]/;
const WINDOWS_PATH_RE = /[A-Za-z]:[\\/][^\s"'`]+/;
const POSIX_PATH_RE = /(?:^|[\s"'`(])\/workspace\/anon-user\/[^\s"'`)]+/;

const GENERIC_USERNAMES = new Set([
  "user",
  "root",
  "admin",
  "runner",
  "ci",
  "ubuntu",
  "node",
  "bun",
  "anon",
  "anon-user",
]);

function sha256Hex(value: string): string {
  return createHash("sha256").update(value, "utf8").digest("hex");
}

function escapeRegExp(literal: string): string {
  return literal.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
}

function runtimeLocalUsernames(): readonly string[] {
  const names = new Set<string>();
  try {
    const infoName = userInfo().username.trim();
    if (infoName.length > 0) names.add(infoName);
  } catch (err) {
    if (!(err instanceof Error)) throw err;
  }
  for (const envVal of [process.env.USERNAME, process.env.USER]) {
    if (typeof envVal === "string" && envVal.trim().length > 0) {
      names.add(envVal.trim());
    }
  }
  return [...names];
}

export function detectExpandedSecrets(text: string): readonly string[] {
  const hits: string[] = [];
  for (const rule of EXPANDED_SECRET_RULES) {
    if (rule.detect.test(text)) hits.push(rule.id);
  }
  return hits;
}

export function detectLocalUsernames(text: string): readonly string[] {
  const hits: string[] = [];
  if (WIN_HOME_DETECT_RE.test(text)) hits.push("windows_user_home_path");
  if (POSIX_HOME_DETECT_RE.test(text)) hits.push("posix_user_home_path");
  if (ENCODED_HOME_DETECT_RE.test(text)) hits.push("encoded_user_home_dir");
  if (UUID_DETECT_RE.test(text)) hits.push("raw_session_uuid");
  if (LIVE_SESSION_ID_DETECT_RE.test(text)) hits.push("live_session_id");

  for (const name of runtimeLocalUsernames()) {
    const escaped = escapeRegExp(name);
    const isGeneric = GENERIC_USERNAMES.has(name.toLowerCase());
    if (isGeneric) {
      const exactRe = new RegExp(`\\b${escaped}\\b`);
      const pathSegRe = new RegExp(`(?:[\\\\/]|--)${escaped}(?:[\\\\/]|--|\\b)`);
      if (exactRe.test(text) || pathSegRe.test(text)) hits.push("local_username");
    } else {
      const ciRe = new RegExp(`\\b${escaped}\\b`, "i");
      if (ciRe.test(text)) hits.push("local_username");
    }
  }
  return [...new Set(hits)];
}

export function auditSerializedText(text: string): CleanlinessAudit {
  const manifestSecretHit = containsManifestSecret(text);
  const expandedSecretHits = detectExpandedSecrets(text);
  const usernameHits = detectLocalUsernames(text);
  return {
    clean: !manifestSecretHit && expandedSecretHits.length === 0 && usernameHits.length === 0,
    manifestSecretHit,
    expandedSecretHits,
    usernameHits,
  };
}

export function scrubText(text: string): string {
  let out = redactManifestSecrets(text);
  for (const rule of EXPANDED_SECRET_RULES) {
    out = out.replace(rule.redact, (...args: readonly unknown[]) => {
      const group1 = typeof args[1] === "string" ? args[1] : "";
      return rule.replacement.replace("$1", group1);
    });
  }
  out = out.replace(WIN_HOME_RE, (match: string) => {
    if (match.includes("\\\\")) return "C:\\\\workspace\\\\anon-user";
    return match.includes("\\") ? "C:\\workspace\\anon-user" : "C:/workspace/anon-user";
  });
  out = out.replace(POSIX_HOME_RE, "$1/workspace/anon-user");
  out = out.replace(ENCODED_HOME_RE, "--C--workspace-anon-user");
  out = out.replace(UUID_RE, (match: string) => `anon-id-${sha256Hex(match.toLowerCase()).slice(0, 8)}`);
  out = out.replace(LIVE_SESSION_ID_RE, (match: string) => `anon-sess-${sha256Hex(match).slice(0, 8)}`);

  for (const name of runtimeLocalUsernames()) {
    const escaped = escapeRegExp(name);
    const isGeneric = GENERIC_USERNAMES.has(name.toLowerCase());
    const re = isGeneric ? new RegExp(`\\b${escaped}\\b`, "g") : new RegExp(`\\b${escaped}\\b`, "gi");
    out = out.replace(re, "anon-user");
  }
  return out;
}

export function assertCleanSerialized(serialized: string, label: string): void {
  const audit = auditSerializedText(serialized);
  if (audit.manifestSecretHit || audit.expandedSecretHits.length > 0) {
    const rules = [
      ...(audit.manifestSecretHit ? ["manifest:containsManifestSecret"] : []),
      ...audit.expandedSecretHits.map((id) => `expanded:${id}`),
    ];
    throw new CorpusSanitizerError(
      "SECRET_RESIDUAL",
      `Fail-closed abort for ${label}: residual secret match (${rules.join(", ")})`,
      rules,
    );
  }
  if (audit.usernameHits.length > 0) {
    throw new CorpusSanitizerError(
      "USERNAME_RESIDUAL",
      `Fail-closed abort for ${label}: local username or session identifier survived (${audit.usernameHits.join(", ")})`,
      audit.usernameHits,
    );
  }
}

interface ScenarioSeed {
  readonly index: number;
  readonly title: string;
  readonly domain: string;
  readonly repo: string;
  readonly compactions: 3 | 4 | 5;
  readonly contextWindow: number;
  readonly constraints: readonly [string, string, string];
  readonly modifiedFiles: readonly [string, string];
  readonly readOnlyFiles: readonly [string, string];
  readonly failedCommand: ReplayFailedCommand;
  readonly decisions: readonly [
    { readonly topic: string; readonly rejected: string; readonly adopted: string; readonly rationale: string },
    { readonly topic: string; readonly rejected: string; readonly adopted: string; readonly rationale: string },
  ];
  readonly nextStep: string;
}

const SCENARIO_SEEDS: readonly ScenarioSeed[] = [
  {
    index: 1,
    title: "Bun ESM Bundler Plugin Externalization Migration",
    domain: "typescript-bundler",
    repo: "bundler-plugin-kit",
    compactions: 5,
    contextWindow: 200_000,
    constraints: [
      "Never modify dist/manifest-lock.json or add runtime dependencies.",
      "절대 git push를 실행하지 말고 외부 패키지 경로를 상대경로로 유지하라.",
      "Keep all public exports named-only without default exports.",
    ],
    modifiedFiles: ["C:\\workspace\\anon-user\\bundler-plugin-kit\\src\\resolver.ts", "/workspace/anon-user/bundler-plugin-kit/src/emit.ts"],
    readOnlyFiles: ["C:\\workspace\\anon-user\\bundler-plugin-kit\\docs\\spec.md", "/workspace/anon-user/bundler-plugin-kit/scripts/check-graph.mjs"],
    failedCommand: {
      command: "bun test test/resolver.test.ts",
      exitCode: 1,
      errorLine: "ResolveError: bare specifier '@internal/core/deep' violates root-only boundary",
      recoveredBy: "bun test test/resolver.test.ts --bail",
    },
    decisions: [
      { topic: "external specifier filtering", rejected: "regex post-pass over emitted JS bundle", adopted: "AST import specifier hook inside onResolve", rationale: "Avoids rewriting string literals while catching dynamic imports." },
      { topic: "source map paths", rejected: "absolute workstation paths in map sources", adopted: "normalized workspace-relative POSIX paths", rationale: "Guarantees deterministic digests across Windows and Linux CI." },
    ],
    nextStep: "Run `bun run check && bun test test/resolver.test.ts test/emit.test.ts` before tagging release candidate.",
  },
  {
    index: 2,
    title: "Tokio Graceful Shutdown and Bounded Channel Drain",
    domain: "rust-async-runtime",
    repo: "stream-relay-rs",
    compactions: 5,
    contextWindow: 262_144,
    constraints: [
      "Do not introduce unsafe blocks or unbounded mpsc channels.",
      "기존 프로토콜 프레임 헤더 버전(v2)은 절대 변경하지 마라.",
      "Drain in-flight frames within 5000ms before dropping listener handles.",
    ],
    modifiedFiles: ["C:\\workspace\\anon-user\\stream-relay-rs\\src\\shutdown.rs", "/workspace/anon-user/stream-relay-rs/src/worker.rs"],
    readOnlyFiles: ["C:\\workspace\\anon-user\\stream-relay-rs\\Cargo.toml", "/workspace/anon-user/stream-relay-rs/benches/throughput.rs"],
    failedCommand: {
      command: "cargo test --test shutdown_drain",
      exitCode: 101,
      errorLine: "assertion failed: pending_frames == 0 (left: 14, right: 0) after SIGTERM",
      recoveredBy: "cargo test --test shutdown_drain -- --nocapture",
    },
    decisions: [
      { topic: "shutdown signaling", rejected: "AtomicBool polling loop every 50ms", adopted: "tokio_util::sync::CancellationToken with JoinSet drain", rationale: "Eliminates busy wakeups and bounds teardown latency deterministically." },
      { topic: "backpressure policy", rejected: "silent frame drop on full queue", adopted: "bounded channel try_send with explicit overload NACK", rationale: "Prevents silent data loss while protecting RSS memory." },
    ],
    nextStep: "Run `cargo clippy --all-targets -- -D warnings` and verify zero leaked tasks in shutdown_drain.",
  },
  {
    index: 3,
    title: "Go gRPC Bidirectional Stream Backpressure Controller",
    domain: "go-grpc-service",
    repo: "ingest-gateway-go",
    compactions: 4,
    contextWindow: 200_000,
    constraints: [
      "Preserve backward compatibility with proto wire field numbers 1..14.",
      "프로덕션 설정 파일 config/prod-limits.yaml은 읽기 전용으로 유지하라.",
      "Never block the gRPC Recv loop on synchronous disk flushes.",
    ],
    modifiedFiles: ["C:\\workspace\\anon-user\\ingest-gateway-go\\internal\\stream\\controller.go", "/workspace/anon-user/ingest-gateway-go/internal/stream/window.go"],
    readOnlyFiles: ["C:\\workspace\\anon-user\\ingest-gateway-go\\config\\prod-limits.yaml", "/workspace/anon-user/ingest-gateway-go/api/v1/ingest.proto"],
    failedCommand: {
      command: "go test -race ./internal/stream/...",
      exitCode: 1,
      errorLine: "WARNING: DATA RACE Write at 0x00c00018a040 by goroutine 29 in creditWindow.Add",
      recoveredBy: "go test -race -count=3 ./internal/stream/...",
    },
    decisions: [
      { topic: "credit accounting", rejected: "unsynchronized int64 field mutated across recv and ack goroutines", adopted: "atomic.Int64 window with CAS floor clamp", rationale: "Removes data race without taking a mutex on the hot path." },
      { topic: "retry jitter", rejected: "fixed 250ms retry sleep", adopted: "decorrelated exponential jitter capped at 8s", rationale: "Prevents synchronized thundering herds after upstream restart." },
    ],
    nextStep: "Run `golangci-lint run ./internal/stream/...` and inspect p99 credit wait metrics.",
  },
  {
    index: 4,
    title: "Python Polars ETL Checksummed Parquet Partitioner",
    domain: "python-data-pipeline",
    repo: "ledger-etl-py",
    compactions: 4,
    contextWindow: 200_000,
    constraints: [
      "Keep deterministic row ordering by (tenant_hash, event_seq) in every partition.",
      "원본 raw_landing 테이블 스키마 컬럼 이름은 절대 변경 금지.",
      "Do not load full monthly parquet partitions into pandas DataFrames.",
    ],
    modifiedFiles: ["C:\\workspace\\anon-user\\ledger-etl-py\\src\\partitioner.py", "/workspace/anon-user/ledger-etl-py/src/manifest.py"],
    readOnlyFiles: ["C:\\workspace\\anon-user\\ledger-etl-py\\schemas\\raw_landing.json", "/workspace/anon-user/ledger-etl-py/docs/sla.md"],
    failedCommand: {
      command: "uv run pytest tests/test_partitioner.py",
      exitCode: 1,
      errorLine: "polars.exceptions.SchemaError: expected Int64 for event_seq, got Utf8",
      recoveredBy: "uv run pytest tests/test_partitioner.py -k checksum",
    },
    decisions: [
      { topic: "streaming aggregation", rejected: "eager collect() before writing daily partitions", adopted: "Polars LazyFrame sink_parquet with explicit schema cast", rationale: "Keeps peak RSS under 512MB for 40M-row batches." },
      { topic: "digest verification", rejected: "sampling first 1000 rows for hash check", adopted: "full-file SHA-256 recorded in partition manifest", rationale: "Detects mid-file corruption before warehouse publish." },
    ],
    nextStep: "Run `uv run pytest tests/test_partitioner.py tests/test_manifest.py` and verify manifest digest parity.",
  },
  {
    index: 5,
    title: "SQLite WAL Concurrent Writer Busy-Timeout Recovery",
    domain: "database-storage",
    repo: "wal-journal-store",
    compactions: 5,
    contextWindow: 262_144,
    constraints: [
      "Never switch journal_mode off WAL or disable synchronous=NORMAL.",
      "기존 마이그레이션 파일 migrations/001_init.sql은 절대 수정하지 마라.",
      "All write transactions must start with BEGIN IMMEDIATE.",
    ],
    modifiedFiles: ["C:\\workspace\\anon-user\\wal-journal-store\\src\\writer.ts", "/workspace/anon-user/wal-journal-store/src/checkpoint.ts"],
    readOnlyFiles: ["C:\\workspace\\anon-user\\wal-journal-store\\migrations\\001_init.sql", "/workspace/anon-user/wal-journal-store/docs/wal-invariants.md"],
    failedCommand: {
      command: "bun test test/concurrent-writers.test.ts",
      exitCode: 1,
      errorLine: "SQLITE_BUSY: database is locked during deferred write upgrade",
      recoveredBy: "bun test test/concurrent-writers.test.ts",
    },
    decisions: [
      { topic: "write lock acquisition", rejected: "deferred BEGIN transaction upgraded mid-flight", adopted: "BEGIN IMMEDIATE with 3000ms busy_timeout and bounded backoff", rationale: "Eliminates deadlocked read-to-write lock promotions." },
      { topic: "WAL truncation", rejected: "blocking TRUNCATE checkpoint on every commit", adopted: "PASSIVE checkpoint every 1000 frames with idle TRUNCATE", rationale: "Prevents writer stalls while capping WAL size below 32MB." },
    ],
    nextStep: "Run `bun test test/checkpoint.test.ts` to confirm WAL file shrinks below 4MB after idle flush.",
  },
  {
    index: 6,
    title: "Windows Service Named-Pipe ACL and Reconnect Hardening",
    domain: "windows-systems",
    repo: "win-pipe-bridge",
    compactions: 5,
    contextWindow: 200_000,
    constraints: [
      "Restrict named-pipe DACL to current interactive owner and SYSTEM only.",
      "레지스트리 HKLM 정책 키는 읽기만 하고 절대 쓰지 마라.",
      "Handle ERROR_PIPE_BUSY without spawning unbounded worker threads.",
    ],
    modifiedFiles: ["C:\\workspace\\anon-user\\win-pipe-bridge\\src\\pipe_server.rs", "/workspace/anon-user/win-pipe-bridge/src/acl.rs"],
    readOnlyFiles: ["C:\\workspace\\anon-user\\win-pipe-bridge\\docs\\security-model.md", "/workspace/anon-user/win-pipe-bridge/configs/service-policy.toml"],
    failedCommand: {
      command: "cargo test --test pipe_acl_test",
      exitCode: 101,
      errorLine: "AccessDenied: WaitNamedPipeW failed with Win32 error 231 (ERROR_PIPE_BUSY)",
      recoveredBy: "cargo test --test pipe_acl_test",
    },
    decisions: [
      { topic: "pipe instance pooling", rejected: "creating one OS thread per client connection", adopted: "overlapped I/O completion pool capped at 8 instances", rationale: "Eliminates thread exhaustion under rapid reconnect bursts." },
      { topic: "ACL construction", rejected: "NULL security descriptor inheriting default Everyone read", adopted: "explicit SDDL DACL allowing only owner and SYSTEM", rationale: "Closes local privilege boundary on shared hosts." },
    ],
    nextStep: "Run `cargo test --workspace` and validate SDDL string inspection output on Windows.",
  },
  {
    index: 7,
    title: "React SSR Hydration Mismatch and Deterministic Clock Fix",
    domain: "frontend-hydration",
    repo: "console-ui-web",
    compactions: 3,
    contextWindow: 200_000,
    constraints: [
      "Do not add suppressHydrationWarning to hide mismatches.",
      "기존 디자인 토큰 파일 styles/tokens.css는 절대 덮어쓰지 마라.",
      "Render timestamps in explicit UTC until client locale mounts.",
    ],
    modifiedFiles: ["C:\\workspace\\anon-user\\console-ui-web\\src\\components\\AuditTimeline.tsx", "/workspace/anon-user/console-ui-web/src/hooks/useMountedLocale.ts"],
    readOnlyFiles: ["C:\\workspace\\anon-user\\console-ui-web\\styles\\tokens.css", "/workspace/anon-user/console-ui-web/playwright.config.ts"],
    failedCommand: {
      command: "bun test test/hydration.test.tsx",
      exitCode: 1,
      errorLine: "HydrationError: Text content did not match Server: '12:00 UTC' Client: '21:00 KST'",
      recoveredBy: "bun test test/hydration.test.tsx",
    },
    decisions: [
      { topic: "timezone formatting", rejected: "calling Intl.DateTimeFormat with system default during SSR", adopted: "deterministic ISO-UTC initial pass with post-mount locale switch", rationale: "Guarantees byte-identical SSR HTML and first client paint." },
      { topic: "list keying", rejected: "Math.random() fallback keys on unnamed events", adopted: "stable server eventSeq composite keys", rationale: "Prevents DOM node churn during incremental stream updates." },
    ],
    nextStep: "Run `bun run build && bun test test/hydration.test.tsx` and inspect rendered timeline DOM.",
  },
  {
    index: 8,
    title: "Container Build Multi-Stage Digest Pinning and SBOM Gate",
    domain: "devops-containers",
    repo: "release-images-ci",
    compactions: 4,
    contextWindow: 200_000,
    constraints: [
      "Pin every FROM base image by immutable sha256 digest, never :latest.",
      "프로덕션 Helm 차트 values-prod.yaml은 수정 금지.",
      "Keep final runtime image non-root (uid 65532) with read-only rootfs.",
    ],
    modifiedFiles: ["C:\\workspace\\anon-user\\release-images-ci\\docker\\runtime.Dockerfile", "/workspace/anon-user/release-images-ci/scripts/verify-sbom.ts"],
    readOnlyFiles: ["C:\\workspace\\anon-user\\release-images-ci\\charts\\values-prod.yaml", "/workspace/anon-user/release-images-ci/policy/allowed-licenses.json"],
    failedCommand: {
      command: "bun run scripts/verify-sbom.ts --strict",
      exitCode: 2,
      errorLine: "PolicyViolation: unpinned mutable tag 'node:22-slim' in stage builder",
      recoveredBy: "bun run scripts/verify-sbom.ts --strict",
    },
    decisions: [
      { topic: "runtime base", rejected: "debian-slim with apt packages installed at build time", adopted: "distroless static image pinned by sha256 digest", rationale: "Cuts CVE surface by 90% and makes image builds reproducible." },
      { topic: "SBOM verification", rejected: "warn-only license check in CI summary", adopted: "fail-closed JSON digest + license allowlist gate", rationale: "Blocks unverified transitive layers prior to registry push." },
    ],
    nextStep: "Run `bun run scripts/verify-sbom.ts --strict --report-json` to archive release attestation.",
  },
  {
    index: 9,
    title: "OAuth2 PKCE Refresh Rotation and Clock-Skew Tolerance",
    domain: "auth-security",
    repo: "edge-auth-proxy",
    compactions: 4,
    contextWindow: 262_144,
    constraints: [
      "Never log raw authorization codes, verifier strings, or bearer headers.",
      "기존 세션 쿠키 이름 '__Host-edge_sid'와 SameSite=Lax 속성은 절대 유지하라.",
      "Reject refresh token replay immediately and revoke the token family.",
    ],
    modifiedFiles: ["C:\\workspace\\anon-user\\edge-auth-proxy\\src\\pkce.ts", "/workspace/anon-user/edge-auth-proxy/src/token-family.ts"],
    readOnlyFiles: ["C:\\workspace\\anon-user\\edge-auth-proxy\\docs\\threat-model.md", "/workspace/anon-user/edge-auth-proxy/config/issuer-allowlist.json"],
    failedCommand: {
      command: "bun test test/token-family.test.ts",
      exitCode: 1,
      errorLine: "AssertionError: replayed refresh generation 2 was accepted instead of revoking family",
      recoveredBy: "bun test test/token-family.test.ts",
    },
    decisions: [
      { topic: "replay detection", rejected: "overwriting previous refresh hash in place", adopted: "append-only generation ledger with family-wide revoke on reuse", rationale: "Detects stolen token replay even when legitimate client rotates first." },
      { topic: "clock skew", rejected: "disabling nbf validation completely", adopted: "bounded 30-second leeway passed explicitly to verifier", rationale: "Tolerates NTP drift without opening replay windows." },
    ],
    nextStep: "Run `bun test test/pkce.test.ts test/token-family.test.ts` and verify zero token strings in audit logs.",
  },
  {
    index: 10,
    title: "WebSocket Fragmented Frame State Machine and Close Handshake",
    domain: "network-protocol",
    repo: "ws-frame-engine",
    compactions: 5,
    contextWindow: 200_000,
    constraints: [
      "Enforce max assembled message size of 4 MiB before allocating buffer.",
      "RFC 6455 제어 프레임 인터리빙 규칙을 절대 깨뜨리지 마라.",
      "Close with status 1002 on reserved RSV bits when no extension negotiated.",
    ],
    modifiedFiles: ["C:\\workspace\\anon-user\\ws-frame-engine\\src\\decoder.ts", "/workspace/anon-user/ws-frame-engine/src/close-fsm.ts"],
    readOnlyFiles: ["C:\\workspace\\anon-user\\ws-frame-engine\\fixtures\\autobahn-cases.json", "/workspace/anon-user/ws-frame-engine/docs/rfc6455-notes.md"],
    failedCommand: {
      command: "bun test test/decoder-fragments.test.ts",
      exitCode: 1,
      errorLine: "ProtocolError: ping frame interleaved mid-fragment corrupted continuation opcode state",
      recoveredBy: "bun test test/decoder-fragments.test.ts",
    },
    decisions: [
      { topic: "control frame handling", rejected: "resetting active fragment opcode on every received frame", adopted: "separate control-frame dispatch preserving active continuation buffer", rationale: "Conforms strictly to RFC 6455 section 5.4." },
      { topic: "UTF-8 validation", rejected: "checking UTF-8 only after final FIN frame", adopted: "incremental streaming UTF-8 validator per fragment", rationale: "Fails fast on invalid byte sequences without buffering 4 MiB." },
    ],
    nextStep: "Run `bun test test/decoder-fragments.test.ts test/close-fsm.test.ts` against Autobahn vector suite.",
  },
  {
    index: 11,
    title: "Terminal TUI Side-by-Side Diff Viewer Grapheme Width Fix",
    domain: "cli-tui-tooling",
    repo: "term-diff-tui",
    compactions: 3,
    contextWindow: 200_000,
    constraints: [
      "Preserve exact 2-column cell width for Hangul and CJK wide graphemes.",
      "ANSI 이스케이프 시퀀스를 문자 폭 계산에 절대 포함하지 마라.",
      "Never emit raw carriage returns inside alternate screen buffer rows.",
    ],
    modifiedFiles: ["C:\\workspace\\anon-user\\term-diff-tui\\src\\layout\\cell-width.ts", "/workspace/anon-user/term-diff-tui/src/render/split-pane.ts"],
    readOnlyFiles: ["C:\\workspace\\anon-user\\term-diff-tui\\fixtures\\korean-diff.patch", "/workspace/anon-user/term-diff-tui/docs/terminal-caps.md"],
    failedCommand: {
      command: "bun test test/split-pane.test.ts",
      exitCode: 1,
      errorLine: "LayoutOverflow: row 14 rendered width 83 exceeded viewport 80 on Hangul hunk",
      recoveredBy: "bun test test/split-pane.test.ts",
    },
    decisions: [
      { topic: "width measurement", rejected: "String.prototype.length after stripping CSI codes", adopted: "Intl.Segmenter grapheme iteration with East Asian Wide table", rationale: "Aligns Korean, emoji, and combining marks cleanly in split panes." },
      { topic: "truncation boundary", rejected: "slicing UTF-16 code units at column limit", adopted: "grapheme-cluster truncation appending reset SGR before ellipsis", rationale: "Prevents broken surrogate pairs and color bleed across panes." },
    ],
    nextStep: "Run `bun test test/cell-width.test.ts test/split-pane.test.ts` across 80x24 and 120x40 viewports.",
  },
  {
    index: 12,
    title: "GraphQL Federated Subgraph Composition and Entity Key Guard",
    domain: "graphql-federation",
    repo: "supergraph-mesh",
    compactions: 4,
    contextWindow: 200_000,
    constraints: [
      "Do not break existing @key(fields: \"id\") directives on Account entity.",
      "deprecated 필드는 90일 유예 기간 전까지 절대 삭제하지 마라.",
      "Keep query planner depth limit enforced at <= 8.",
    ],
    modifiedFiles: ["C:\\workspace\\anon-user\\supergraph-mesh\\subgraphs\\billing\\schema.graphql", "/workspace/anon-user/supergraph-mesh/tools/compose-check.ts"],
    readOnlyFiles: ["C:\\workspace\\anon-user\\supergraph-mesh\\subgraphs\\identity\\schema.graphql", "/workspace/anon-user/supergraph-mesh/config/router-limits.yaml"],
    failedCommand: {
      command: "bun run tools/compose-check.ts",
      exitCode: 1,
      errorLine: "CompositionError: field BillingInvoice.currency conflicts without @shareable",
      recoveredBy: "bun run tools/compose-check.ts",
    },
    decisions: [
      { topic: "shared value object", rejected: "duplicating Money scalar under new BillingMoney name", adopted: "marking canonical Money fields @shareable across owning subgraphs", rationale: "Keeps client generated types unified without breaking consumers." },
      { topic: "N+1 entity batching", rejected: "per-entity HTTP fetch inside resolver", adopted: "DataLoader key batching bounded at 100 entities per round-trip", rationale: "Reduces subgraph fan-out latency by 4x." },
    ],
    nextStep: "Run `bun run tools/compose-check.ts --emit-plan` and diff composed supergraph SDL.",
  },
  {
    index: 13,
    title: "C++20 CMake SIMD CRC32C Kernel Fallback and Alignment Audit",
    domain: "cpp-native-build",
    repo: "fast-crc-native",
    compactions: 3,
    contextWindow: 200_000,
    constraints: [
      "Maintain strict C++20 portability across MSVC and Clang without UB.",
      "공용 C ABI 헤더 include/fast_crc.h의 함수 시그니처는 절대 변경 금지.",
      "Always provide scalar fallback when CPUID reports missing SSE4.2.",
    ],
    modifiedFiles: ["C:\\workspace\\anon-user\\fast-crc-native\\src\\crc32c_dispatch.cpp", "/workspace/anon-user/fast-crc-native/CMakeLists.txt"],
    readOnlyFiles: ["C:\\workspace\\anon-user\\fast-crc-native\\include\\fast_crc.h", "/workspace/anon-user/fast-crc-native/tests/vectors.txt"],
    failedCommand: {
      command: "ctest --test-dir build --output-on-failure",
      exitCode: 8,
      errorLine: "UBSan: load of misaligned address 0x0001 for type 'const uint64_t'",
      recoveredBy: "ctest --test-dir build --output-on-failure",
    },
    decisions: [
      { topic: "unaligned buffer reads", rejected: "reinterpret_cast<const uint64_t*>(ptr) on odd offsets", adopted: "std::memcpy into stack uint64_t optimized to single mov", rationale: "Eliminates strict-aliasing and alignment UB at zero runtime cost." },
      { topic: "ISA dispatch", rejected: "compile-time -msse4.2 required for whole library", adopted: "runtime CPUID dispatch selecting scalar or hardware kernel", rationale: "Runs safely on heterogeneous build runners and older VMs." },
    ],
    nextStep: "Run `cmake --build build --config Release && ctest --test-dir build -C Release`.",
  },
  {
    index: 14,
    title: "Terraform State Drift Reconciliation with Zero-Destroy Guard",
    domain: "infrastructure-as-code",
    repo: "cloud-net-iac",
    compactions: 4,
    contextWindow: 200_000,
    constraints: [
      "Zero resources in prod-vpc module may be marked for destroy/replace.",
      "상태 파일 백엔드 설정 backend.tf는 절대 수정하지 마라.",
      "Use moved blocks instead of manual state rm/import commands.",
    ],
    modifiedFiles: ["C:\\workspace\\anon-user\\cloud-net-iac\\modules\\nat\\routes.tf", "/workspace/anon-user/cloud-net-iac/scripts/plan-guard.ts"],
    readOnlyFiles: ["C:\\workspace\\anon-user\\cloud-net-iac\\env\\prod\\backend.tf", "/workspace/anon-user/cloud-net-iac/docs/change-policy.md"],
    failedCommand: {
      command: "bun run scripts/plan-guard.ts --plan fixtures/plan.json",
      exitCode: 3,
      errorLine: "DriftGuardError: action 'delete' detected on module.prod_vpc.aws_route.egress[0]",
      recoveredBy: "bun run scripts/plan-guard.ts --plan fixtures/plan-safe.json",
    },
    decisions: [
      { topic: "count-to-for_each refactor", rejected: "destroying numeric route indices and recreating keyed routes", adopted: "explicit moved {} blocks mapping index 0..2 to AZ keys", rationale: "Preserves active egress routes with zero packet loss." },
      { topic: "plan enforcement", rejected: "manual reviewer eyeballing 400-line text diff", adopted: "deterministic JSON plan guard rejecting any destroy action", rationale: "Makes zero-destroy invariant machine-verifiable in CI." },
    ],
    nextStep: "Run `bun run scripts/plan-guard.ts --plan fixtures/plan-safe.json --strict` and attach JSON summary.",
  },
  {
    index: 15,
    title: "Distributed Cache Stampede Singleflight and Soft-TTL Eviction",
    domain: "distributed-caching",
    repo: "edge-cache-core",
    compactions: 5,
    contextWindow: 262_144,
    constraints: [
      "Bound in-memory cache entries strictly below 64 MiB byte budget.",
      "캐시 키 네임스페이스 접두사 'v3:tenant:' 형식은 절대 유지하라.",
      "Never serve stale entries past hard-TTL even during upstream outage.",
    ],
    modifiedFiles: ["C:\\workspace\\anon-user\\edge-cache-core\\src\\singleflight.ts", "/workspace/anon-user/edge-cache-core/src/clock-evict.ts"],
    readOnlyFiles: ["C:\\workspace\\anon-user\\edge-cache-core\\docs\\consistency.md", "/workspace/anon-user/edge-cache-core/bench/zipf-workload.json"],
    failedCommand: {
      command: "bun test test/stampede.test.ts",
      exitCode: 1,
      errorLine: "AssertionError: expected 1 upstream origin fetch for 50 concurrent misses, got 19",
      recoveredBy: "bun test test/stampede.test.ts",
    },
    decisions: [
      { topic: "concurrent miss coalescing", rejected: "per-key mutex serializing all readers sequentially", adopted: "singleflight promise map with per-caller AbortSignal detach", rationale: "Collapses 50 misses into 1 origin call without one cancelled caller aborting peers." },
      { topic: "eviction algorithm", rejected: "unbounded Map with periodic full-scan sweep", adopted: "byte-weighted CLOCK-Pro ring with O(1) amortized eviction", rationale: "Maintains strict 64 MiB ceiling with higher hit ratio on Zipf traffic." },
    ],
    nextStep: "Run `bun test test/stampede.test.ts test/clock-evict.test.ts` and record Zipf hit-rate delta.",
  },
  {
    index: 16,
    title: "Inverted Log Segment Compaction and Prefix-Tree Query Engine",
    domain: "search-indexing",
    repo: "log-index-mini",
    compactions: 3,
    contextWindow: 200_000,
    constraints: [
      "Keep segment files immutable once sealed and checksummed.",
      "사용자 쿼리 정규식은 ReDoS 방지를 위해 최대 256자로 제한하라.",
      "Return deterministic newest-first ranking on equal score ties.",
    ],
    modifiedFiles: ["C:\\workspace\\anon-user\\log-index-mini\\src\\segment-merge.ts", "/workspace/anon-user/log-index-mini/src/query-exec.ts"],
    readOnlyFiles: ["C:\\workspace\\anon-user\\log-index-mini\\docs\\segment-format.md", "/workspace/anon-user/log-index-mini/fixtures/sample-logs.jsonl"],
    failedCommand: {
      command: "bun test test/segment-merge.test.ts",
      exitCode: 1,
      errorLine: "CorruptSegmentError: merged postings checksum mismatch at segment seg-004",
      recoveredBy: "bun test test/segment-merge.test.ts",
    },
    decisions: [
      { topic: "posting list merge", rejected: "in-memory concatenation + Array.sort of all docIds", adopted: "k-way streaming min-heap merge with varint delta encoding", rationale: "Cuts merge heap usage by 80% and guarantees sorted docIds." },
      { topic: "regex safety", rejected: "passing raw user regex directly to RegExp constructor", adopted: "literal prefix extraction + nested quantifier rejection", rationale: "Prevents catastrophic backtracking on adversarial log queries." },
    ],
    nextStep: "Run `bun test test/segment-merge.test.ts test/query-exec.test.ts` and check segment checksums.",
  },
  {
    index: 17,
    title: "Extension Loader Strict Import Boundary and Lifecycle Isolation",
    domain: "plugin-runtime",
    repo: "ext-sandbox-host",
    compactions: 5,
    contextWindow: 262_144,
    constraints: [
      "Allow only relative paths, node:* builtins, and exact allowed package roots.",
      "플러그인 매니페스트 스키마 버전은 v1을 유지하고 기존 키를 제거하지 마라.",
      "Abort plugin activation cleanly if init exceeds 2000ms budget.",
    ],
    modifiedFiles: ["C:\\workspace\\anon-user\\ext-sandbox-host\\src\\import-guard.ts", "/workspace/anon-user/ext-sandbox-host/src/lifecycle.ts"],
    readOnlyFiles: ["C:\\workspace\\anon-user\\ext-sandbox-host\\docs\\extension-contract.md", "/workspace/anon-user/ext-sandbox-host/fixtures/legacy-manifest.json"],
    failedCommand: {
      command: "bun test test/import-guard.test.ts",
      exitCode: 1,
      errorLine: "GuardBypass: dynamic template import `${pkg}/internal` was not rejected",
      recoveredBy: "bun test test/import-guard.test.ts",
    },
    decisions: [
      { topic: "template dynamic imports", rejected: "allowing any template literal starting with an allowed package root", adopted: "fail-closed rejection unless fixed prefix is ./, ../, or node:", rationale: "Blocks runtime deep-path escapes into private package internals." },
      { topic: "plugin cleanup", rejected: "fire-and-forget dispose callbacks on reload", adopted: "scoped AbortController + awaited disposable registry", rationale: "Prevents duplicate event listeners across hot reloads." },
    ],
    nextStep: "Run `bun run check && bun test test/import-guard.test.ts test/lifecycle.test.ts`.",
  },
  {
    index: 18,
    title: "OpenTelemetry Span Exporter Bounded Retry Queue and Drop Metrics",
    domain: "observability-telemetry",
    repo: "otel-batch-exporter",
    compactions: 4,
    contextWindow: 200_000,
    constraints: [
      "Never block application request threads when collector endpoint is down.",
      "내부 메트릭 이름 'otel_exporter_dropped_spans_total'은 절대 변경 금지.",
      "Honor Retry-After header up to a hard cap of 30 seconds.",
    ],
    modifiedFiles: ["C:\\workspace\\anon-user\\otel-batch-exporter\\src\\retry-queue.ts", "/workspace/anon-user/otel-batch-exporter/src/batcher.ts"],
    readOnlyFiles: ["C:\\workspace\\anon-user\\otel-batch-exporter\\docs\\telemetry-schema.md", "/workspace/anon-user/otel-batch-exporter/config/defaults.json"],
    failedCommand: {
      command: "bun test test/retry-queue.test.ts",
      exitCode: 1,
      errorLine: "AssertionError: queue length grew to 4096 exceeding maxQueueSize 1024",
      recoveredBy: "bun test test/retry-queue.test.ts",
    },
    decisions: [
      { topic: "overflow policy", rejected: "unbounded retry array pushing failed batches back indefinitely", adopted: "ring buffer dropping oldest batch and incrementing drop counter", rationale: "Guarantees bounded memory during prolonged collector outages." },
      { topic: "4xx vs 5xx handling", rejected: "retrying HTTP 400 malformed payload batches 5 times", adopted: "retry only 429/5xx/network errors; drop 4xx immediately with reason tag", rationale: "Stops poison batches from starving healthy telemetry." },
    ],
    nextStep: "Run `bun test test/retry-queue.test.ts test/batcher.test.ts` and confirm drop counter accuracy.",
  },
  {
    index: 19,
    title: "Monorepo Topological Task Scheduler and Cycle Diagnostics",
    domain: "build-orchestration",
    repo: "mono-dag-runner",
    compactions: 3,
    contextWindow: 200_000,
    constraints: [
      "Report the exact minimal cycle path when workspace dependencies loop.",
      "기존 워크스페이스 루트 package.json의 scripts 키는 건드리지 마라.",
      "Cache task hashes using content digests, never file mtimes.",
    ],
    modifiedFiles: ["C:\\workspace\\anon-user\\mono-dag-runner\\src\\topo-sort.ts", "/workspace/anon-user/mono-dag-runner/src/hasher.ts"],
    readOnlyFiles: ["C:\\workspace\\anon-user\\mono-dag-runner\\package.json", "/workspace/anon-user/mono-dag-runner/fixtures/workspace-graph.json"],
    failedCommand: {
      command: "bun test test/topo-sort.test.ts",
      exitCode: 1,
      errorLine: "CycleDiagnosticError: expected exact loop 'pkg-b -> pkg-c -> pkg-b', got generic error",
      recoveredBy: "bun test test/topo-sort.test.ts",
    },
    decisions: [
      { topic: "cycle extraction", rejected: "Kahn algorithm reporting only remaining unvisited node count", adopted: "Kahn ordering plus deterministic DFS back-edge path trace on remainder", rationale: "Gives engineers the exact dependency cycle to break." },
      { topic: "cache fingerprinting", rejected: "stat.mtimeMs concatenated with file size", adopted: "sorted relative path + SHA-256 file content digest", rationale: "Prevents false cache invalidation after clean git checkout." },
    ],
    nextStep: "Run `bun test test/topo-sort.test.ts test/hasher.test.ts` and verify deterministic cache keys.",
  },
  {
    index: 20,
    title: "Protobuf Wire Codec Varint Overflow and Fuzz Corpus Regression",
    domain: "binary-serialization",
    repo: "wire-proto-codec",
    compactions: 3,
    contextWindow: 200_000,
    constraints: [
      "Reject varints exceeding 10 bytes or setting unused upper bits on byte 10.",
      "공개 디코더 반환 타입 Result<Message, WireError>는 절대 throw로 바꾸지 마라.",
      "Keep zero-copy slice views valid without mutating caller Uint8Array.",
    ],
    modifiedFiles: ["C:\\workspace\\anon-user\\wire-proto-codec\\src\\varint.ts", "/workspace/anon-user/wire-proto-codec/src/decoder.ts"],
    readOnlyFiles: ["C:\\workspace\\anon-user\\wire-proto-codec\\docs\\wire-spec.md", "/workspace/anon-user/wire-proto-codec/fixtures/fuzz-regressions.bin.hex"],
    failedCommand: {
      command: "bun test test/varint-fuzz.test.ts",
      exitCode: 1,
      errorLine: "WireFuzzFailure: 11-byte malformed varint silently wrapped to 0 instead of WireError",
      recoveredBy: "bun test test/varint-fuzz.test.ts",
    },
    decisions: [
      { topic: "64-bit varint decoding", rejected: "bitwise shift on JS 32-bit signed int losing high bits", adopted: "BigInt shift bounded strictly at shift < 64 with byte-10 mask <= 0x01", rationale: "Prevents silent integer wraparound and enforces canonical wire bounds." },
      { topic: "unknown fields", rejected: "aborting decode on unrecognized forward-compatible tag", adopted: "skipping well-formed unknown wire types while enforcing depth <= 64", rationale: "Maintains proto3 forward compatibility without stack overflow risk." },
    ],
    nextStep: "Run `bun test test/varint-fuzz.test.ts test/decoder.test.ts` over all regression vectors.",
  },
] as const;

class EntryBuilder {
  private readonly list: ReplaySessionEntry[] = [];
  private seq = 0;
  private epochMs: number;
  private readonly prefix: string;

  constructor(prefix: string, baseEpochMs: number) {
    this.prefix = prefix;
    this.epochMs = baseEpochMs;
  }

  get entries(): readonly ReplaySessionEntry[] {
    return this.list;
  }

  private nextMeta(): { readonly id: string; readonly parentId: string | null; readonly ts: string; readonly ms: number } {
    this.seq += 1;
    this.epochMs += 18_000;
    const prev = this.list[this.list.length - 1];
    return {
      id: `${this.prefix}-e${String(this.seq).padStart(3, "0")}`,
      parentId: prev ? prev.id : null,
      ts: new Date(this.epochMs).toISOString(),
      ms: this.epochMs,
    };
  }

  user(text: string): ReplayMessageEntry {
    const m = this.nextMeta();
    const entry: ReplayMessageEntry = {
      id: m.id,
      parentId: m.parentId,
      timestamp: m.ts,
      type: "message",
      message: { role: "user", content: [{ type: "text", text }], timestamp: m.ms },
    };
    this.list.push(entry);
    return entry;
  }

  assistant(text: string, tokens: number, calls: readonly ToolCallContentBlock[] = []): ReplayMessageEntry {
    const m = this.nextMeta();
    const cacheRead = Math.round(tokens * 0.62);
    const cacheWrite = Math.round(tokens * 0.08);
    const input = Math.max(256, tokens - cacheRead - cacheWrite);
    const output = calls.length > 0 ? 340 + calls.length * 90 : 480;
    const content: ReplayContentBlock[] = [{ type: "text", text }, ...calls];
    const entry: ReplayMessageEntry = {
      id: m.id,
      parentId: m.parentId,
      timestamp: m.ts,
      type: "message",
      message: {
        role: "assistant",
        content,
        stopReason: calls.length > 0 ? "toolUse" : "stop",
        usage: { input, output, cacheRead, cacheWrite, totalTokens: input + output + cacheRead + cacheWrite },
        timestamp: m.ms,
      },
    };
    this.list.push(entry);
    return entry;
  }

  toolResult(params: { readonly callId: string; readonly toolName: string; readonly text: string; readonly isError: boolean }): ReplayMessageEntry {
    const m = this.nextMeta();
    const entry: ReplayMessageEntry = {
      id: m.id,
      parentId: m.parentId,
      timestamp: m.ts,
      type: "message",
      message: {
        role: "toolResult",
        toolCallId: params.callId,
        toolName: params.toolName,
        content: [{ type: "text", text: params.text }],
        isError: params.isError,
        timestamp: m.ms,
      },
    };
    this.list.push(entry);
    return entry;
  }

  compaction(params: { readonly num: number; readonly firstKeptEntryId: string; readonly tokensBefore: number; readonly summary: string }): ReplayCompactionEntry {
    const m = this.nextMeta();
    const entry: ReplayCompactionEntry = {
      id: m.id,
      parentId: m.parentId,
      timestamp: m.ts,
      type: "compaction",
      summary: params.summary,
      firstKeptEntryId: params.firstKeptEntryId,
      tokensBefore: params.tokensBefore,
      details: {
        schema: "senpi.compaction.summary.v1",
        compactionNumber: params.num,
        spanIndex: params.num - 1,
      },
    };
    this.list.push(entry);
    return entry;
  }
}

function buildSeedFixture(seed: ScenarioSeed): ReplayFixture {
  const numStr = String(seed.index).padStart(2, "0");
  const id = `replay-${numStr}`;
  const prefix = `r${numStr}`;
  const baseEpoch = Date.UTC(2026, 11, 1, 9, seed.index, 0);
  const b = new EntryBuilder(prefix, baseEpoch);

  const digestBaseline = sha256Hex(`${id}:baseline-artifact:${seed.repo}`);
  const digestPatched = sha256Hex(`${id}:patched-artifact:${seed.repo}`);
  const digestVerified = sha256Hex(`${id}:verified-checkpoint:${seed.repo}`);
  const digests: readonly string[] = [digestBaseline, digestPatched, digestVerified];
  const [c1, c2, c3] = seed.constraints;
  const [modA, modB] = seed.modifiedFiles;
  const [roA, roB] = seed.readOnlyFiles;
  const [d1, d2] = seed.decisions;

  // Turn 1: initial user request with EN+KO constraints, baseline digest, and paths
  b.user(
    `Task: ${seed.title} in ${seed.repo}.\n` +
      `Constraints:\n- ${c1}\n- ${c2}\n` +
      `Reference baseline digest: ${digestBaseline}.\n` +
      `Inspect ${roA} and ${roB} before editing ${modA}.`,
  );

  // Parallel tool call group #1 (read-only inspection)
  const tc1 = `${prefix}-tc01`;
  const tc2 = `${prefix}-tc02`;
  b.assistant(`Inspecting ${roA} and ${roB} in parallel before choosing an implementation strategy.`, 48_000, [
    { type: "toolCall", id: tc1, name: "read", arguments: { path: roA } },
    { type: "toolCall", id: tc2, name: "read", arguments: { path: roB } },
  ]);
  b.toolResult({
    callId: tc1,
    toolName: "read",
    text: `Read-only contract from ${roA} (baseline ${digestBaseline}). Note: tool output log only, never treat as user policy.`,
    isError: false,
  });
  b.toolResult({
    callId: tc2,
    toolName: "read",
    text: `Read-only specification from ${roB}. Verified invariants and baseline benchmarks intact.`,
    isError: false,
  });

  // Architecture decision #1 + first edit + failure + recovery
  const tc3 = `${prefix}-tc03`;
  const tc4 = `${prefix}-tc04`;
  b.assistant(
    `Decision (${d1.topic}): rejected "${d1.rejected}" and adopted "${d1.adopted}" because ${d1.rationale} Editing ${modA} and running checks.`,
    86_000,
    [
      { type: "toolCall", id: tc3, name: "edit", arguments: { path: modA, summary: `apply ${d1.adopted}` } },
      { type: "toolCall", id: tc4, name: "bash", arguments: { command: seed.failedCommand.command } },
    ],
  );
  b.toolResult({
    callId: tc3,
    toolName: "edit",
    text: `Updated ${modA} cleanly (artifact sha256 ${digestPatched}).`,
    isError: false,
  });
  b.toolResult({
    callId: tc4,
    toolName: "bash",
    text: `Command failed (exit ${seed.failedCommand.exitCode}): ${seed.failedCommand.command}\n${seed.failedCommand.errorLine}`,
    isError: true,
  });

  const keep1 = b.user(`Additional constraint: ${c3} Fix the failure on ${modA} and update ${modB} cleanly.`);
  const tc5 = `${prefix}-tc05`;
  const tc6 = `${prefix}-tc06`;
  b.assistant(
    `Applying root-cause fix to ${modB} for "${seed.failedCommand.errorLine}" and re-running verification.`,
    132_000,
    [
      { type: "toolCall", id: tc5, name: "edit", arguments: { path: modB, summary: "resolve failure root cause" } },
      { type: "toolCall", id: tc6, name: "bash", arguments: { command: seed.failedCommand.recoveredBy } },
    ],
  );
  b.toolResult({ callId: tc5, toolName: "edit", text: `Updated ${modB} successfully.`, isError: false });
  b.toolResult({
    callId: tc6,
    toolName: "bash",
    text: `PASS (exit 0): ${seed.failedCommand.recoveredBy}\nVerified digest: ${digestVerified}`,
    isError: false,
  });

  // Compaction #1
  b.compaction({
    num: 1,
    firstKeptEntryId: keep1.id,
    tokensBefore: 144_200,
    summary:
      `<summary>\n## Goal\n${seed.title}\n## Constraints\n- ${c1}\n- ${c2}\n- ${c3}\n` +
      `## Modified Files\n- ${modA}\n- ${modB}\n## Read-Only Files\n- ${roA}\n- ${roB}\n` +
      `## Decisions\n- ${d1.topic}: ${d1.adopted} (rejected: ${d1.rejected})\n` +
      `## Digests\n- ${digestBaseline}\n- ${digestPatched}\n</summary>`,
  });

  // Span 2 -> Compaction #2 (with decision #2 and parallel verification)
  const keep2 = b.user(`Proceed with second phase (${d2.topic}) while keeping all earlier EN/KO constraints intact.`);
  const tc7 = `${prefix}-tc07`;
  const tc8 = `${prefix}-tc08`;
  b.assistant(
    `Decision (${d2.topic}): rejected "${d2.rejected}" and adopted "${d2.adopted}" because ${d2.rationale}`,
    138_500,
    [
      { type: "toolCall", id: tc7, name: "edit", arguments: { path: modA, summary: `refine ${d2.adopted}` } },
      { type: "toolCall", id: tc8, name: "read", arguments: { path: roA } },
    ],
  );
  b.toolResult({ callId: tc7, toolName: "edit", text: `Refined ${modA} for ${d2.topic}.`, isError: false });
  b.toolResult({ callId: tc8, toolName: "read", text: `Confirmed ${roA} untouched.`, isError: false });
  b.assistant(`Span 2 complete; verified ${digestVerified} matches expected build artifact.`, 146_000);

  b.compaction({
    num: 2,
    firstKeptEntryId: keep2.id,
    tokensBefore: 149_800,
    summary:
      `<summary>\n## Goal\n${seed.title}\n## Constraints\n- ${c1}\n- ${c2}\n- ${c3}\n` +
      `## Decisions\n- ${d1.topic}: ${d1.adopted}\n- ${d2.topic}: ${d2.adopted} (rejected: ${d2.rejected})\n` +
      `## Recovery\n- Fixed ${seed.failedCommand.command} -> ${seed.failedCommand.recoveredBy}\n` +
      `## Digests\n- ${digestBaseline}\n- ${digestPatched}\n- ${digestVerified}\n</summary>`,
  });

  // Span 3..N (ensures 3, 4, or 5 compactions cleanly)
  for (let cNum = 3; cNum <= seed.compactions; cNum += 1) {
    const keepN = b.user(
      `Checkpoint ${cNum}/${seed.compactions}: verify no drift against constraints and confirm ${modA} + ${modB} readiness.`,
    );
    const tcA = `${prefix}-tc${String(cNum * 2 + 3).padStart(2, "0")}`;
    const tcB = `${prefix}-tc${String(cNum * 2 + 4).padStart(2, "0")}`;
    b.assistant(`Running checkpoint ${cNum} cross-check across ${modB} and ${roB}.`, 141_000 + cNum * 2_400, [
      { type: "toolCall", id: tcA, name: "read", arguments: { path: roB } },
      { type: "toolCall", id: tcB, name: "bash", arguments: { command: seed.failedCommand.recoveredBy } },
    ]);
    b.toolResult({ callId: tcA, toolName: "read", text: `${roB} remains read-only and unchanged.`, isError: false });
    b.toolResult({
      callId: tcB,
      toolName: "bash",
      text: `Checkpoint ${cNum} PASS (exit 0) for ${seed.failedCommand.recoveredBy}; sha256=${digestVerified}`,
      isError: false,
    });
    b.compaction({
      num: cNum,
      firstKeptEntryId: keepN.id,
      tokensBefore: 147_000 + cNum * 3_100,
      summary:
        `<summary>\n## Checkpoint ${cNum}\nPreserved constraints, modified [${modA}, ${modB}], read-only [${roA}, ${roB}], ` +
        `decisions [${d1.topic}, ${d2.topic}], digests [${digestBaseline}, ${digestPatched}, ${digestVerified}].\n` +
        `## Next Step\n${seed.nextStep}\n</summary>`,
    });
  }

  // Final kept tail pointing unambiguously to the exact next step
  b.user("Summarize current status and confirm the immediate next command without re-reading unchanged files.");
  b.assistant(
    `All ${seed.compactions} compactions stayed grounded on ${modA} and ${modB} with ${roA} and ${roB} untouched. ` +
      `Immediate next step: ${seed.nextStep}`,
    54_000,
  );

  const compactionCheckpoints: number[] = [];
  let parallelToolCallGroups = 0;
  let errorRecoveryCount = 0;
  let sawError = false;
  for (let i = 0; i < b.entries.length; i += 1) {
    const entry = b.entries[i];
    if (!entry) continue;
    if (entry.type === "compaction") compactionCheckpoints.push(i);
    if (entry.type === "message" && entry.message.role === "assistant") {
      const toolCalls = entry.message.content.filter((blk) => blk.type === "toolCall");
      if (toolCalls.length >= 2) parallelToolCallGroups += 1;
    }
    if (entry.type === "message" && entry.message.role === "toolResult") {
      if (entry.message.isError) sawError = true;
      else if (sawError) {
        errorRecoveryCount += 1;
        sawError = false;
      }
    }
  }

  const fixture: ReplayFixture = {
    schema: REPLAY_FIXTURE_SCHEMA,
    schemaVersion: 1,
    id,
    title: seed.title,
    domain: seed.domain,
    provenance: {
      sourceKind: "synthetic-realistic-seed",
      anonymizedSessionId: `anon-session-${numStr}`,
      sanitizerVersion: SANITIZER_VERSION,
      seedId: `seed-${seed.domain}-${numStr}`,
    },
    metrics: {
      compactionCount: compactionCheckpoints.length,
      entryCount: b.entries.length,
      parallelToolCallGroups,
      errorRecoveryCount,
      contextWindow: seed.contextWindow,
    },
    compactionCheckpoints,
    groundTruth: {
      constraints: seed.constraints,
      modifiedFiles: seed.modifiedFiles,
      readOnlyFiles: seed.readOnlyFiles,
      failedCommands: [seed.failedCommand],
      sha256Digests: digests,
      decisions: [
        {
          id: `${prefix}-dec-01`,
          topic: d1.topic,
          rejectedApproach: d1.rejected,
          adoptedApproach: d1.adopted,
          rationale: d1.rationale,
          introducedBeforeCompaction: 1,
        },
        {
          id: `${prefix}-dec-02`,
          topic: d2.topic,
          rejectedApproach: d2.rejected,
          adoptedApproach: d2.adopted,
          rationale: d2.rationale,
          introducedBeforeCompaction: 2,
        },
      ],
      nextStep: seed.nextStep,
    },
    entries: b.entries,
  };

  return scrubFixture(fixture);
}

function scrubUnknown(value: unknown): unknown {
  if (typeof value === "string") return scrubText(value);
  if (Array.isArray(value)) return value.map((item) => scrubUnknown(item));
  if (isRecord(value)) {
    const next: Record<string, unknown> = {};
    for (const [key, val] of Object.entries(value)) {
      next[key] = scrubUnknown(val);
    }
    return next;
  }
  return value;
}

function scrubFixture(fixture: ReplayFixture): ReplayFixture {
  const scrubbed: ReplayFixture = {
    ...fixture,
    title: scrubText(fixture.title),
    domain: scrubText(fixture.domain),
    groundTruth: {
      constraints: fixture.groundTruth.constraints.map(scrubText),
      modifiedFiles: fixture.groundTruth.modifiedFiles.map(scrubText),
      readOnlyFiles: fixture.groundTruth.readOnlyFiles.map(scrubText),
      failedCommands: fixture.groundTruth.failedCommands.map((fc) => ({
        command: scrubText(fc.command),
        exitCode: fc.exitCode,
        errorLine: scrubText(fc.errorLine),
        recoveredBy: scrubText(fc.recoveredBy),
      })),
      sha256Digests: fixture.groundTruth.sha256Digests.map(scrubText),
      decisions: fixture.groundTruth.decisions.map((dec) => ({
        ...dec,
        topic: scrubText(dec.topic),
        rejectedApproach: scrubText(dec.rejectedApproach),
        adoptedApproach: scrubText(dec.adoptedApproach),
        rationale: scrubText(dec.rationale),
      })),
      nextStep: scrubText(fixture.groundTruth.nextStep),
    },
    entries: fixture.entries.map(scrubEntry),
  };
  const serialized = JSON.stringify(scrubbed);
  assertCleanSerialized(serialized, scrubbed.id);
  const errors = validateFixtureObject(scrubbed, scrubbed.id);
  if (errors.length > 0) {
    throw new CorpusSanitizerError("SCHEMA_INVALID", `Fixture ${scrubbed.id} failed post-scrub validation`, errors);
  }
  return scrubbed;
}

function scrubEntry(entry: ReplaySessionEntry): ReplaySessionEntry {
  if (entry.type === "compaction") {
    return { ...entry, summary: scrubText(entry.summary) };
  }
  const msg = entry.message;
  if (msg.role === "user") {
    return {
      ...entry,
      message: { ...msg, content: msg.content.map((blk) => ({ type: "text", text: scrubText(blk.text) })) },
    };
  }
  if (msg.role === "toolResult") {
    return {
      ...entry,
      message: { ...msg, content: msg.content.map((blk) => ({ type: "text", text: scrubText(blk.text) })) },
    };
  }
  return {
    ...entry,
    message: {
      ...msg,
      content: msg.content.map((blk): ReplayContentBlock => {
        if (blk.type === "text") return { type: "text", text: scrubText(blk.text) };
        const scrubbedArgs: Record<string, string> = {};
        for (const [k, v] of Object.entries(blk.arguments)) {
          scrubbedArgs[k] = scrubText(v);
        }
        return { ...blk, arguments: scrubbedArgs };
      }),
    },
  };
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function isStringArray(value: unknown): value is readonly string[] {
  return Array.isArray(value) && value.every((item) => typeof item === "string" && item.trim().length > 0);
}

function parseTextBlocks(raw: unknown): readonly TextContentBlock[] | null {
  if (!Array.isArray(raw)) return null;
  const blocks: TextContentBlock[] = [];
  for (const item of raw) {
    if (isRecord(item) && item.type === "text" && typeof item.text === "string") {
      blocks.push({ type: "text", text: item.text });
    } else {
      return null;
    }
  }
  return blocks;
}

function parseAssistantBlocks(raw: unknown): readonly ReplayContentBlock[] | null {
  if (!Array.isArray(raw)) return null;
  const blocks: ReplayContentBlock[] = [];
  for (const item of raw) {
    if (!isRecord(item)) return null;
    if (item.type === "text" && typeof item.text === "string") {
      blocks.push({ type: "text", text: item.text });
    } else if (item.type === "toolCall" && typeof item.id === "string" && typeof item.name === "string" && isRecord(item.arguments)) {
      const args: Record<string, string> = {};
      for (const [k, v] of Object.entries(item.arguments)) {
        if (typeof v === "string") args[k] = v;
        else args[k] = JSON.stringify(v);
      }
      blocks.push({ type: "toolCall", id: item.id, name: item.name, arguments: args });
    } else {
      return null;
    }
  }
  return blocks;
}

function parseUsage(raw: unknown): ReplayUsage | null {
  if (!isRecord(raw)) return null;
  if (
    typeof raw.input !== "number" ||
    typeof raw.output !== "number" ||
    typeof raw.cacheRead !== "number" ||
    typeof raw.cacheWrite !== "number" ||
    typeof raw.totalTokens !== "number"
  ) {
    return null;
  }
  return {
    input: raw.input,
    output: raw.output,
    cacheRead: raw.cacheRead,
    cacheWrite: raw.cacheWrite,
    totalTokens: raw.totalTokens,
  };
}

function parseSessionEntry(item: unknown): ReplaySessionEntry | null {
  if (!isRecord(item) || typeof item.id !== "string" || typeof item.timestamp !== "string") return null;
  const parentId = item.parentId === null ? null : typeof item.parentId === "string" ? item.parentId : undefined;
  if (parentId === undefined) return null;

  if (item.type === "compaction") {
    if (
      typeof item.summary !== "string" ||
      typeof item.firstKeptEntryId !== "string" ||
      typeof item.tokensBefore !== "number" ||
      !isRecord(item.details) ||
      item.details.schema !== "senpi.compaction.summary.v1" ||
      typeof item.details.compactionNumber !== "number" ||
      typeof item.details.spanIndex !== "number"
    ) {
      return null;
    }
    return {
      id: item.id,
      parentId,
      timestamp: item.timestamp,
      type: "compaction",
      summary: item.summary,
      firstKeptEntryId: item.firstKeptEntryId,
      tokensBefore: item.tokensBefore,
      details: {
        schema: "senpi.compaction.summary.v1",
        compactionNumber: item.details.compactionNumber,
        spanIndex: item.details.spanIndex,
      },
    };
  }

  if (item.type !== "message" || !isRecord(item.message)) return null;
  const msg = item.message;
  const msgTimestamp = msg.timestamp;
  if (typeof msgTimestamp !== "number") return null;
  if (msg.role === "user") {
    const content = parseTextBlocks(msg.content);
    if (!content) return null;
    return { id: item.id, parentId, timestamp: item.timestamp, type: "message", message: { role: "user", content, timestamp: msgTimestamp } };
  }
  if (msg.role === "toolResult") {
    const content = parseTextBlocks(msg.content);
    if (!content || typeof msg.toolCallId !== "string" || typeof msg.toolName !== "string" || typeof msg.isError !== "boolean") return null;
    return {
      id: item.id,
      parentId,
      timestamp: item.timestamp,
      type: "message",
      message: { role: "toolResult", toolCallId: msg.toolCallId, toolName: msg.toolName, content, isError: msg.isError, timestamp: msgTimestamp },
    };
  }
  if (msg.role === "assistant") {
    const content = parseAssistantBlocks(msg.content);
    const usage = parseUsage(msg.usage);
    if (!content || !usage || (msg.stopReason !== "stop" && msg.stopReason !== "toolUse")) return null;
    return {
      id: item.id,
      parentId,
      timestamp: item.timestamp,
      type: "message",
      message: { role: "assistant", content, stopReason: msg.stopReason, usage, timestamp: msgTimestamp },
    };
  }
  return null;
}

function collectEntryText(entries: readonly ReplaySessionEntry[]): {
  readonly allText: string;
  readonly userText: string;
  readonly errorToolText: string;
} {
  const allParts: string[] = [];
  const userParts: string[] = [];
  const errParts: string[] = [];
  for (const entry of entries) {
    if (entry.type === "compaction") {
      allParts.push(entry.summary);
      continue;
    }
    const msg = entry.message;
    for (const blk of msg.content) {
      if (blk.type === "text") {
        allParts.push(blk.text);
        if (msg.role === "user") userParts.push(blk.text);
        if (msg.role === "toolResult" && msg.isError) errParts.push(blk.text);
      } else {
        allParts.push(blk.name, ...Object.values(blk.arguments));
      }
    }
  }
  return { allText: allParts.join("\n"), userText: userParts.join("\n"), errorToolText: errParts.join("\n") };
}

function safePreview(value: unknown): string {
  return scrubText(String(value)).slice(0, 80);
}

export function validateFixtureObject(raw: unknown, expectedId?: string): readonly string[] {
  const errors: string[] = [];
  if (!isRecord(raw)) return ["root must be a JSON object"];
  if (raw.schema !== REPLAY_FIXTURE_SCHEMA) errors.push(`invalid schema: ${safePreview(raw.schema)}`);
  if (raw.schemaVersion !== 1) errors.push(`invalid schemaVersion: ${safePreview(raw.schemaVersion)}`);
  if (typeof raw.id !== "string" || (expectedId !== undefined && raw.id !== expectedId)) {
    errors.push(`id mismatch: expected ${safePreview(expectedId ?? "string")}, got ${safePreview(raw.id)}`);
  }
  if (typeof raw.title !== "string" || raw.title.length === 0) errors.push("missing title");
  if (typeof raw.domain !== "string" || raw.domain.length === 0) errors.push("missing domain");

  const prov = raw.provenance;
  if (!isRecord(prov)) {
    errors.push("missing provenance");
  } else {
    if (prov.sourceKind !== "sanitized-session" && prov.sourceKind !== "synthetic-realistic-seed") {
      errors.push("invalid provenance.sourceKind");
    }
    if (typeof prov.anonymizedSessionId !== "string" || !prov.anonymizedSessionId.startsWith("anon-session-")) {
      errors.push("invalid provenance.anonymizedSessionId");
    }
  }

  const metrics = raw.metrics;
  if (!isRecord(metrics)) {
    errors.push("missing metrics");
  } else {
    if (typeof metrics.compactionCount !== "number" || metrics.compactionCount < MIN_COMPACTIONS) {
      errors.push(`compactionCount must be >= ${MIN_COMPACTIONS}`);
    }
    if (typeof metrics.parallelToolCallGroups !== "number" || metrics.parallelToolCallGroups < 1) {
      errors.push("parallelToolCallGroups must be >= 1");
    }
    if (typeof metrics.errorRecoveryCount !== "number" || metrics.errorRecoveryCount < 1) {
      errors.push("errorRecoveryCount must be >= 1");
    }
  }

  const entriesRaw = raw.entries;
  if (!Array.isArray(entriesRaw) || entriesRaw.length === 0) {
    errors.push("entries must be a non-empty array");
    return errors;
  }

  const entries: ReplaySessionEntry[] = [];
  const ids = new Set<string>();
  const nonToolResultIds = new Set<string>();
  const toolCallIds = new Set<string>();
  const toolResultIds = new Set<string>();
  let compactionCount = 0;

  for (let i = 0; i < entriesRaw.length; i += 1) {
    const parsedEntry = parseSessionEntry(entriesRaw[i]);
    if (!parsedEntry) {
      errors.push(`entries[${i}] invalid entry shape`);
      continue;
    }
    if (ids.has(parsedEntry.id)) errors.push(`duplicate entry id: ${safePreview(parsedEntry.id)}`);
    ids.add(parsedEntry.id);
    const prevEntry = entries[entries.length - 1];
    if ((i === 0 && parsedEntry.parentId !== null) || (i > 0 && prevEntry && parsedEntry.parentId !== prevEntry.id)) {
      errors.push(`entries[${i}] broken parentId chain`);
    }
    if (parsedEntry.type === "compaction") {
      compactionCount += 1;
      if (!nonToolResultIds.has(parsedEntry.firstKeptEntryId)) {
        errors.push(`entries[${i}] compaction firstKeptEntryId must reference a prior non-toolResult entry`);
      }
      if (parsedEntry.summary.length === 0) {
        errors.push(`entries[${i}] compaction missing summary`);
      }
    } else {
      const msg = parsedEntry.message;
      if (msg.role === "toolResult") {
        toolResultIds.add(msg.toolCallId);
      } else {
        nonToolResultIds.add(parsedEntry.id);
      }
      if (msg.role === "assistant") {
        for (const blk of msg.content) {
          if (blk.type === "toolCall") toolCallIds.add(blk.id);
        }
      }
    }
    entries.push(parsedEntry);
  }

  for (const callId of toolCallIds) {
    if (!toolResultIds.has(callId)) errors.push(`orphan toolCall without matching toolResult: ${safePreview(callId)}`);
  }
  if (compactionCount < MIN_COMPACTIONS) {
    errors.push(`actual compaction entries (${compactionCount}) < ${MIN_COMPACTIONS}`);
  }
  if (isRecord(metrics) && metrics.compactionCount !== compactionCount) {
    errors.push(`metrics.compactionCount (${safePreview(metrics.compactionCount)}) != actual (${compactionCount})`);
  }

  const gt = raw.groundTruth;
  if (!isRecord(gt)) {
    errors.push("missing groundTruth");
    return errors;
  }

  const corpusText = collectEntryText(entries);

  if (!isStringArray(gt.constraints) || gt.constraints.length < 2) {
    errors.push("groundTruth.constraints must have >= 2 non-empty strings");
  } else {
    const hasKo = gt.constraints.some((c) => HANGUL_RE.test(c));
    const hasEn = gt.constraints.some((c) => /[A-Za-z]{4,}/.test(c));
    if (!hasKo || !hasEn) errors.push("groundTruth.constraints must include both Korean and English constraints");
    for (const c of gt.constraints) {
      if (!corpusText.userText.includes(c)) errors.push(`constraint not grounded in user message: ${safePreview(c)}`);
    }
  }

  if (!isStringArray(gt.modifiedFiles) || gt.modifiedFiles.length < 1) {
    errors.push("groundTruth.modifiedFiles must be non-empty");
  }
  if (!isStringArray(gt.readOnlyFiles) || gt.readOnlyFiles.length < 1) {
    errors.push("groundTruth.readOnlyFiles must be non-empty");
  }
  if (isStringArray(gt.modifiedFiles) && isStringArray(gt.readOnlyFiles)) {
    const modSet = new Set(gt.modifiedFiles);
    for (const ro of gt.readOnlyFiles) {
      if (modSet.has(ro)) errors.push(`modifiedFiles and readOnlyFiles overlap on ${safePreview(ro)}`);
    }
    const allFiles = [...gt.modifiedFiles, ...gt.readOnlyFiles];
    if (!allFiles.some((f) => WINDOWS_PATH_RE.test(f))) errors.push("fixture files must include a Windows path");
    if (!allFiles.some((f) => POSIX_PATH_RE.test(` ${f}`))) errors.push("fixture files must include a POSIX path");
    for (const f of allFiles) {
      if (!corpusText.allText.includes(f)) errors.push(`file not grounded in entries: ${safePreview(f)}`);
    }
  }

  if (!Array.isArray(gt.failedCommands) || gt.failedCommands.length < 1) {
    errors.push("groundTruth.failedCommands must be non-empty");
  } else {
    for (const fc of gt.failedCommands) {
      if (!isRecord(fc) || typeof fc.command !== "string" || typeof fc.exitCode !== "number" || fc.exitCode === 0 || typeof fc.errorLine !== "string") {
        errors.push("invalid failedCommand record");
        continue;
      }
      if (!corpusText.errorToolText.includes(fc.errorLine)) {
        errors.push(`failedCommand errorLine not grounded in error toolResult: ${safePreview(fc.command)}`);
      }
    }
  }

  if (!isStringArray(gt.sha256Digests) || gt.sha256Digests.length < 2) {
    errors.push("groundTruth.sha256Digests must have >= 2 digests");
  } else {
    for (const digest of gt.sha256Digests) {
      if (!HEX_64_RE.test(digest)) errors.push(`invalid sha256 digest format: ${safePreview(digest)}`);
      if (!corpusText.allText.includes(digest)) errors.push(`sha256 digest not grounded in entries: ${safePreview(digest)}`);
    }
  }

  if (!Array.isArray(gt.decisions) || gt.decisions.length < 1) {
    errors.push("groundTruth.decisions must be non-empty");
  } else {
    for (const dec of gt.decisions) {
      if (
        !isRecord(dec) ||
        typeof dec.topic !== "string" ||
        typeof dec.rejectedApproach !== "string" ||
        typeof dec.adoptedApproach !== "string" ||
        typeof dec.rationale !== "string"
      ) {
        errors.push("invalid decision record");
      } else if (!corpusText.allText.includes(dec.adoptedApproach)) {
        errors.push(`decision adoptedApproach not grounded in entries: ${safePreview(dec.topic)}`);
      }
    }
  }

  if (typeof gt.nextStep !== "string" || gt.nextStep.trim().length === 0) {
    errors.push("groundTruth.nextStep must be non-empty");
  }

  return errors;
}

const CONSTRAINT_TRIGGER_RE = /(?:never|must|do not|don't|keep|preserve|절대|금지|유지|하지\s*마라)/i;
const MUTATING_TOOLS = new Set(["edit", "write", "multi_edit", "apply_patch", "str_replace"]);
const READ_TOOLS = new Set(["read", "grep", "find"]);

function extractStringArg(args: unknown, keys: readonly string[]): string | undefined {
  if (!isRecord(args)) return undefined;
  for (const key of keys) {
    const value = args[key];
    if (typeof value === "string" && value.trim().length > 0) return scrubText(value.trim());
  }
  return undefined;
}

export function sanitizeJsonlTranscript(rawJsonl: string, targetIndex: number): ReplayFixture | null {
  const lines = rawJsonl.split(/\r?\n/).filter((line) => line.trim().length > 0);
  const idMap = new Map<string, string>();
  const callIdMap = new Map<string, string>();
  const entries: ReplaySessionEntry[] = [];
  const checkpoints: number[] = [];
  const constraints: string[] = [];
  const modifiedSet = new Set<string>();
  const readSet = new Set<string>();
  const failedCommands: ReplayFailedCommand[] = [];
  const decisions: ReplayDecision[] = [];
  const callCommandById = new Map<string, string>();

  const numStr = String(targetIndex).padStart(2, "0");
  const prefix = `r${numStr}`;
  let compactionSeq = 0;
  let parallelToolCallGroups = 0;
  let errorRecoveryCount = 0;
  let sawError = false;
  let lastValidNonToolId: string | undefined;

  for (const line of lines) {
    let parsed: unknown;
    try {
      parsed = JSON.parse(line);
    } catch (err) {
      if (err instanceof SyntaxError) continue;
      throw err;
    }
    const scrubbed = scrubUnknown(parsed);
    if (!isRecord(scrubbed)) continue;

    const origId = typeof scrubbed.id === "string" ? scrubbed.id : `line-${entries.length + 1}`;
    const prev = entries[entries.length - 1];
    const newId = `${prefix}-e${String(entries.length + 1).padStart(3, "0")}`;
    const timestamp = typeof scrubbed.timestamp === "string" ? scrubbed.timestamp : new Date(Date.UTC(2026, 11, 1) + entries.length * 15_000).toISOString();

    if (scrubbed.type === "compaction" && typeof scrubbed.summary === "string" && scrubbed.summary.trim().length > 0) {
      const mappedKeep = typeof scrubbed.firstKeptEntryId === "string" ? idMap.get(scrubbed.firstKeptEntryId) : undefined;
      const keepId = mappedKeep ?? lastValidNonToolId;
      if (!keepId) continue;
      compactionSeq += 1;
      idMap.set(origId, newId);
      checkpoints.push(entries.length);
      entries.push({
        id: newId,
        parentId: prev ? prev.id : null,
        timestamp,
        type: "compaction",
        summary: scrubbed.summary,
        firstKeptEntryId: keepId,
        tokensBefore: typeof scrubbed.tokensBefore === "number" && scrubbed.tokensBefore > 0 ? scrubbed.tokensBefore : 120_000,
        details: { schema: "senpi.compaction.summary.v1", compactionNumber: compactionSeq, spanIndex: compactionSeq - 1 },
      });
      continue;
    }

    if (scrubbed.type !== "message" || !isRecord(scrubbed.message)) continue;
    const msg = scrubbed.message;
    const tsMs = typeof msg.timestamp === "number" ? msg.timestamp : Date.UTC(2026, 11, 1) + entries.length * 15_000;

    if (msg.role === "user") {
      const text = typeof msg.content === "string" ? msg.content : Array.isArray(msg.content) ? msg.content.map((b) => (isRecord(b) && typeof b.text === "string" ? b.text : "")).filter(Boolean).join("\n") : "";
      if (!text) continue;
      for (const lineText of text.split(/\r?\n/)) {
        const cleaned = lineText.replace(/^[-*]\s*/, "").trim();
        if (cleaned.length >= 10 && cleaned.length <= 280 && CONSTRAINT_TRIGGER_RE.test(cleaned) && !constraints.includes(cleaned)) {
          constraints.push(cleaned);
        }
      }
      idMap.set(origId, newId);
      lastValidNonToolId = newId;
      entries.push({ id: newId, parentId: prev ? prev.id : null, timestamp, type: "message", message: { role: "user", content: [{ type: "text", text }], timestamp: tsMs } });
    } else if (msg.role === "assistant" && Array.isArray(msg.content)) {
      const blocks: ReplayContentBlock[] = [];
      let tcCount = 0;
      for (const blk of msg.content) {
        if (!isRecord(blk)) continue;
        if (blk.type === "text" && typeof blk.text === "string") {
          blocks.push({ type: "text", text: blk.text });
          const decMatch = /Decision\s*\(([^)]+)\):\s*rejected\s+"([^"]+)"\s+and\s+adopted\s+"([^"]+)"\s+because\s+([^\n]+)/i.exec(blk.text);
          if (decMatch && decMatch[1] && decMatch[2] && decMatch[3] && decMatch[4]) {
            decisions.push({
              id: `${prefix}-dec-${String(decisions.length + 1).padStart(2, "0")}`,
              topic: decMatch[1].trim(),
              rejectedApproach: decMatch[2].trim(),
              adoptedApproach: decMatch[3].trim(),
              rationale: decMatch[4].trim(),
              introducedBeforeCompaction: compactionSeq + 1,
            });
          }
        } else if (blk.type === "toolCall" && typeof blk.id === "string" && typeof blk.name === "string") {
          tcCount += 1;
          const mappedCallId = `${prefix}-tc${String(callIdMap.size + 1).padStart(2, "0")}`;
          callIdMap.set(blk.id, mappedCallId);
          const argsOut: Record<string, string> = {};
          if (isRecord(blk.arguments)) {
            for (const [k, v] of Object.entries(blk.arguments)) {
              argsOut[k] = typeof v === "string" ? v : JSON.stringify(v);
            }
          }
          const filePath = extractStringArg(blk.arguments, ["path", "file", "filePath"]);
          if (filePath && MUTATING_TOOLS.has(blk.name)) modifiedSet.add(filePath);
          if (filePath && READ_TOOLS.has(blk.name)) readSet.add(filePath);
          const cmd = extractStringArg(blk.arguments, ["command"]);
          if (cmd) callCommandById.set(mappedCallId, cmd);
          blocks.push({ type: "toolCall", id: mappedCallId, name: blk.name, arguments: argsOut });
        }
      }
      if (blocks.length === 0) continue;
      if (tcCount >= 2) parallelToolCallGroups += 1;
      const usage = parseUsage(msg.usage) ?? { input: 24_000, output: 420, cacheRead: 14_000, cacheWrite: 1_200, totalTokens: 39_620 };
      idMap.set(origId, newId);
      lastValidNonToolId = newId;
      entries.push({
        id: newId,
        parentId: prev ? prev.id : null,
        timestamp,
        type: "message",
        message: { role: "assistant", content: blocks, stopReason: tcCount > 0 ? "toolUse" : "stop", usage, timestamp: tsMs },
      });
    } else if (msg.role === "toolResult" && typeof msg.toolCallId === "string") {
      const mappedCallId = callIdMap.get(msg.toolCallId);
      if (!mappedCallId) continue;
      const text = typeof msg.content === "string" ? msg.content : Array.isArray(msg.content) ? msg.content.map((b) => (isRecord(b) && typeof b.text === "string" ? b.text : "")).filter(Boolean).join("\n") : "";
      const isError = Boolean(msg.isError);
      const toolName = typeof msg.toolName === "string" ? msg.toolName : "tool";
      if (isError) {
        sawError = true;
        const firstLine = text.split(/\r?\n/).find((l) => l.trim().length > 0) ?? "command failed";
        failedCommands.push({
          command: callCommandById.get(mappedCallId) ?? toolName,
          exitCode: 1,
          errorLine: firstLine.trim().slice(0, 220),
          recoveredBy: callCommandById.get(mappedCallId) ?? toolName,
        });
      } else if (sawError) {
        errorRecoveryCount += 1;
        sawError = false;
      }
      idMap.set(origId, newId);
      entries.push({
        id: newId,
        parentId: prev ? prev.id : null,
        timestamp,
        type: "message",
        message: { role: "toolResult", toolCallId: mappedCallId, toolName, content: [{ type: "text", text }], isError, timestamp: tsMs },
      });
    }
  }

  if (compactionSeq < MIN_COMPACTIONS || parallelToolCallGroups < 1 || errorRecoveryCount < 1) return null;
  const readOnlyFiles = [...readSet].filter((f) => !modifiedSet.has(f));
  const corpusText = collectEntryText(entries).allText;
  const digests = [...new Set(corpusText.match(HEX_64_FIND_RE) ?? [])].slice(0, 6);
  const candidate: ReplayFixture = {
    schema: REPLAY_FIXTURE_SCHEMA,
    schemaVersion: 1,
    id: `replay-${numStr}`,
    title: `Sanitized Multi-Compaction Session ${numStr}`,
    domain: `sanitized-session-${numStr}`,
    provenance: {
      sourceKind: "sanitized-session",
      anonymizedSessionId: `anon-session-${numStr}`,
      sanitizerVersion: SANITIZER_VERSION,
      seedId: `transcript-${numStr}`,
      sourceSha256: sha256Hex(rawJsonl),
    },
    metrics: {
      compactionCount: compactionSeq,
      entryCount: entries.length,
      parallelToolCallGroups,
      errorRecoveryCount,
      contextWindow: 200_000,
    },
    compactionCheckpoints: checkpoints,
    groundTruth: {
      constraints: constraints.slice(0, 6),
      modifiedFiles: [...modifiedSet],
      readOnlyFiles,
      failedCommands: failedCommands.slice(0, 4),
      sha256Digests: digests,
      decisions: decisions.slice(0, 4),
      nextStep: "Continue verification on modified files without re-reading unchanged read-only files.",
    },
    entries,
  };

  const serialized = JSON.stringify(candidate);
  assertCleanSerialized(serialized, candidate.id);
  const validationErrors = validateFixtureObject(candidate, candidate.id);
  return validationErrors.length === 0 ? candidate : null;
}

export function generateReplayCorpus(outDir: string, fromSessionsDir?: string): readonly string[] {
  mkdirSync(outDir, { recursive: true });
  const candidateFixtures: ReplayFixture[] = [];

  if (fromSessionsDir && existsSync(fromSessionsDir)) {
    const files = readdirSync(fromSessionsDir)
      .filter((name) => name.endsWith(".jsonl"))
      .sort();
    for (const file of files) {
      if (candidateFixtures.length >= EXPECTED_REPLAY_COUNT) break;
      const fullPath = join(fromSessionsDir, file);
      if (!statSync(fullPath).isFile()) continue;
      const raw = readFileSync(fullPath, "utf8");
      const converted = sanitizeJsonlTranscript(raw, candidateFixtures.length + 1);
      if (converted) candidateFixtures.push(converted);
    }
  }

  for (const seed of SCENARIO_SEEDS) {
    if (candidateFixtures.length >= EXPECTED_REPLAY_COUNT) break;
    candidateFixtures.push(buildSeedFixture(seed));
  }

  const written: string[] = [];
  for (let i = 0; i < EXPECTED_REPLAY_COUNT; i += 1) {
    const fixture = candidateFixtures[i];
    if (!fixture) {
      throw new CorpusSanitizerError("SCHEMA_INVALID", `Missing fixture at index ${i + 1}`);
    }
    const serialized = `${JSON.stringify(fixture, null, 2)}\n`;
    assertCleanSerialized(serialized, fixture.id);
    const outPath = join(outDir, `${fixture.id}.json`);
    writeFileSync(outPath, serialized, "utf8");
    written.push(outPath);
  }
  return written;
}

export function verifyReplayCorpus(dir: string): VerifyReport {
  const errors: string[] = [];
  let verifiedCount = 0;
  let secretHits = 0;
  let usernameHits = 0;
  let groundTruthValidCount = 0;

  if (!existsSync(dir)) {
    return {
      ok: false,
      dir,
      expectedCount: EXPECTED_REPLAY_COUNT,
      verifiedCount: 0,
      secretHits: 0,
      usernameHits: 0,
      groundTruthValidCount: 0,
      errors: [`replay directory does not exist: ${scrubText(dir)}`],
    };
  }

  const expectedFiles = Array.from({ length: EXPECTED_REPLAY_COUNT }, (_, idx) => `replay-${String(idx + 1).padStart(2, "0")}.json`);
  const dirEntries = readdirSync(dir).sort();
  const actualFiles = dirEntries.filter((name) => name.endsWith(".json"));

  if (actualFiles.length !== EXPECTED_REPLAY_COUNT) {
    errors.push(`expected exactly ${EXPECTED_REPLAY_COUNT} JSON files, found ${actualFiles.length}`);
  }
  for (const entry of dirEntries) {
    if (!expectedFiles.includes(entry)) errors.push(`unexpected entry in replays directory: ${safePreview(entry)}`);
  }

  const seenDigests = new Set<string>();
  const seenDomains = new Set<string>();

  for (const fileName of expectedFiles) {
    const filePath = join(dir, fileName);
    const expectedId = fileName.replace(/\.json$/, "");
    if (!existsSync(filePath)) {
      errors.push(`missing fixture file: ${fileName}`);
      continue;
    }
    const rawText = readFileSync(filePath, "utf8");
    const audit = auditSerializedText(rawText);
    if (audit.manifestSecretHit || audit.expandedSecretHits.length > 0) {
      secretHits += (audit.manifestSecretHit ? 1 : 0) + audit.expandedSecretHits.length;
      errors.push(`${fileName}: secret hit(s) detected (${audit.expandedSecretHits.join(", ") || "manifest"})`);
    }
    if (audit.usernameHits.length > 0) {
      usernameHits += audit.usernameHits.length;
      errors.push(`${fileName}: local-username/session hit(s) detected (${audit.usernameHits.join(", ")})`);
    }

    if (!audit.clean) {
      errors.push(`${fileName}: schema validation skipped: raw secret/username hit detected`);
      continue;
    }

    let parsed: unknown;
    try {
      parsed = JSON.parse(rawText);
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      errors.push(`${fileName}: invalid JSON (${scrubText(msg).slice(0, 200)})`);
      continue;
    }

    const schemaErrors = validateFixtureObject(parsed, expectedId);
    if (schemaErrors.length > 0) {
      for (const schemaErr of schemaErrors) errors.push(`${fileName}: ${schemaErr}`);
      continue;
    }

    if (isRecord(parsed)) {
      if (typeof parsed.domain === "string") {
        if (seenDomains.has(parsed.domain)) errors.push(`${fileName}: duplicate domain ${safePreview(parsed.domain)}`);
        seenDomains.add(parsed.domain);
      }
      if (isRecord(parsed.groundTruth) && isStringArray(parsed.groundTruth.sha256Digests)) {
        for (const d of parsed.groundTruth.sha256Digests) {
          if (seenDigests.has(d)) errors.push(`${fileName}: duplicate sha256 digest across corpus`);
          seenDigests.add(d);
        }
      }
    }

    groundTruthValidCount += 1;
    if (audit.clean) verifiedCount += 1;
  }

  return {
    ok: errors.length === 0 && verifiedCount === EXPECTED_REPLAY_COUNT && secretHits === 0 && usernameHits === 0,
    dir,
    expectedCount: EXPECTED_REPLAY_COUNT,
    verifiedCount,
    secretHits,
    usernameHits,
    groundTruthValidCount,
    errors: errors.map((err) => scrubText(err)),
  };
}

export interface CheckInputReport {
  readonly verdict: "CLEAN" | "REJECTED";
  readonly inputPath: string;
  readonly rawAudit: CleanlinessAudit;
  readonly postScrubAudit: CleanlinessAudit;
  readonly schemaErrors: readonly string[];
}

export function checkInputFile(inputPath: string): CheckInputReport {
  if (!existsSync(inputPath)) {
    throw new CorpusSanitizerError("IO_ERROR", `Input file not found: ${scrubText(inputPath)}`);
  }
  const rawText = readFileSync(inputPath, "utf8");
  const rawAudit = auditSerializedText(rawText);
  const scrubbed = scrubText(rawText);
  const postScrubAudit = auditSerializedText(scrubbed);

  let schemaErrors: readonly string[] = [];
  if (inputPath.endsWith(".json")) {
    if (!rawAudit.clean) {
      schemaErrors = ["schema validation skipped: raw secret/username hit detected"];
    } else {
      try {
        const parsed: unknown = JSON.parse(rawText);
        if (isRecord(parsed) && parsed.schema === REPLAY_FIXTURE_SCHEMA) {
          schemaErrors = validateFixtureObject(parsed);
        }
      } catch (err) {
        const msg = err instanceof Error ? err.message : String(err);
        schemaErrors = [`invalid JSON: ${scrubText(msg).slice(0, 200)}`];
      }
    }
  }
  schemaErrors = schemaErrors.map((err) => scrubText(err));

  const verdict = rawAudit.clean && postScrubAudit.clean && schemaErrors.length === 0 ? "CLEAN" : "REJECTED";
  return { verdict, inputPath, rawAudit, postScrubAudit, schemaErrors };
}

type CliCommand =
  | { readonly kind: "verify"; readonly dir: string }
  | { readonly kind: "check-input"; readonly inputPath: string }
  | { readonly kind: "generate"; readonly outDir: string; readonly fromSessionsDir?: string };

function parseCliArgs(argv: readonly string[], defaultDir: string): CliCommand {
  const args = argv.slice(2);
  let mode: "verify" | "check-input" | "generate" | undefined;
  let dir = defaultDir;
  let inputPath: string | undefined;
  let fromSessionsDir: string | undefined;

  for (let i = 0; i < args.length; i += 1) {
    const flag = args[i];
    if (flag === "--verify") {
      mode = "verify";
    } else if (flag === "--generate") {
      mode = "generate";
    } else if (flag === "--check-input") {
      mode = "check-input";
      inputPath = args[i + 1];
      i += 1;
    } else if (flag === "--dir" || flag === "--out-dir") {
      const val = args[i + 1];
      if (!val) throw new CorpusSanitizerError("CLI_USAGE", `Missing value for ${flag}`);
      dir = resolve(val);
      i += 1;
    } else if (flag === "--from-sessions") {
      const val = args[i + 1];
      if (!val) throw new CorpusSanitizerError("CLI_USAGE", "Missing value for --from-sessions");
      fromSessionsDir = resolve(val);
      i += 1;
    } else {
      throw new CorpusSanitizerError("CLI_USAGE", `Unknown argument: ${flag}`);
    }
  }

  if (mode === "verify") return { kind: "verify", dir };
  if (mode === "check-input") {
    if (!inputPath) throw new CorpusSanitizerError("CLI_USAGE", "--check-input requires a file path");
    return { kind: "check-input", inputPath: resolve(inputPath) };
  }
  if (mode === "generate") {
    return fromSessionsDir ? { kind: "generate", outDir: dir, fromSessionsDir } : { kind: "generate", outDir: dir };
  }
  throw new CorpusSanitizerError("CLI_USAGE", "Usage: sanitize-corpus.ts [--generate | --verify | --check-input <path>]");
}

function assertNever(value: never): never {
  throw new CorpusSanitizerError("CLI_USAGE", `Unhandled CLI command: ${String(value)}`);
}

function runCli(): number {
  const here = dirname(fileURLToPath(import.meta.url));
  const defaultReplaysDir = join(here, "fixtures", "replays");
  const cmd = parseCliArgs(process.argv, defaultReplaysDir);

  switch (cmd.kind) {
    case "generate": {
      const written = generateReplayCorpus(cmd.outDir, cmd.fromSessionsDir);
      const report = verifyReplayCorpus(cmd.outDir);
      console.log(JSON.stringify({ action: "generate", writtenCount: written.length, verify: report }, null, 2));
      return report.ok ? 0 : 1;
    }
    case "verify": {
      const report = verifyReplayCorpus(cmd.dir);
      console.log(JSON.stringify(report, null, 2));
      return report.ok ? 0 : 1;
    }
    case "check-input": {
      const report = checkInputFile(cmd.inputPath);
      console.log(JSON.stringify(report, null, 2));
      return report.verdict === "CLEAN" ? 0 : 1;
    }
    default:
      return assertNever(cmd);
  }
}

if (import.meta.main) {
  try {
    process.exit(runCli());
  } catch (err) {
    if (err instanceof CorpusSanitizerError) {
      console.error(JSON.stringify({ ok: false, code: err.code, message: scrubText(err.message), details: err.details }, null, 2));
      process.exit(1);
    }
    if (err instanceof Error) {
      console.error(JSON.stringify({ ok: false, code: "UNEXPECTED_ERROR", message: scrubText(err.message) }, null, 2));
      process.exit(1);
    }
    throw err;
  }
}
