/**
 * VerbatimManifest v3: deterministic 3-tier artifact extraction, priority-tiered
 * 16K / <=1.05x budgeting, single-block formatting, and SHA-256 integrity sealing.
 */
import { createHash, timingSafeEqual } from "node:crypto";
import { containsSecret, redactSecrets } from "./offload-store";
import { MANIFEST_HEADING } from "./verbatim-manifest";

export const MANIFEST_V3_SCHEMA = "senpi.compaction.verbatim-manifest.v3" as const;
export const MANIFEST_V3_SCHEMA_VERSION = 3 as const;
export const DEFAULT_MANIFEST_V3_MAX_CHARS = 16_000;
const HEX_64_RE = /^[0-9a-f]{64}$/;
const ANSI_RE = /\x1b\[[0-9;]*[A-Za-z]/g;
const MUTATING_TOOLS = new Set(["edit", "write", "multi_edit", "apply_patch", "str_replace"]);
const READ_TOOLS = new Set(["read", "glob", "grep", "ls", "view"]);
const CONSTRAINT_RE = /\b(?:must not|never|do not|don't|cannot|forbidden|required|always keep|keep all|preserve)\b|(?:금지|절대|하지\s*마|반드시|유지하|보존하)/i;
const WIN_PATH_RE = /[A-Za-z]:\\(?:[^\\/:*?"<>|\r\n\s]+\\)*[^\\/:*?"<>|\r\n\s,;"')]+/g;
const POSIX_PATH_RE = /(?:^|[\s"'`(])((?:\.{0,2}\/)?[A-Za-z0-9_.-]+(?:\/[A-Za-z0-9_.-]+)+)/g;
const SHA256_RE = /\b[0-9a-f]{64}\b/g;
const PINNED_ID_RE = /\b(?:(?:obs|cliff)_\d{4,8}_[0-9a-f]{12}|st_[0-9a-f]{8}|ec-[a-z0-9-]+|#[1-9]\d{0,5})\b/g;
const ENV_NAME_RE = /\b(?:PIOMO|SENPI|OMO|PI)_[A-Z0-9_]{2,}\b/g;
const URL_RE = /https?:\/\/[^\s"'<>)\]]+/gi;
const KOREAN_SENTENCE_RE = /[^\n.!?]*[가-힣][^\n.!?]*(?:[.!?]|$)/g;

export interface FailedCommandEntry { readonly command: string; readonly exitCode?: number; readonly errorLine: string; }
export interface VerifiedCheckEntry { readonly command: string; readonly result: string; }
export interface ManifestV3MessageLike {
  readonly role?: string;
  readonly toolName?: string;
  readonly name?: string;
  readonly content?: unknown;
  readonly command?: string;
  readonly output?: string;
  readonly isError?: boolean;
  readonly exitCode?: number;
}

export interface VerbatimManifestV3 {
  readonly schema: typeof MANIFEST_V3_SCHEMA;
  readonly constraints: readonly string[];
  readonly modifiedFiles: readonly string[];
  readonly failedCommands: readonly FailedCommandEntry[];
  readonly sha256Digests: readonly string[];
  readonly pinnedIdentifiers: readonly string[];
  readonly verifiedChecks: readonly VerifiedCheckEntry[];
  readonly readOnlyFiles: readonly string[];
  readonly windowsPaths: readonly string[];
  readonly koreanSentences: readonly string[];
}

export interface ManifestV3SealEntry {
  readonly id: string;
  readonly section: keyof Omit<VerbatimManifestV3, "schema">;
  readonly value: string;
  readonly offset: number;
  readonly length: number;
  readonly sha256: string;
}

export interface SealedVerbatimManifestV3 extends VerbatimManifestV3 {
  readonly schemaVersion: typeof MANIFEST_V3_SCHEMA_VERSION;
  readonly sessionId: string;
  readonly spanIndex: number;
  readonly notesDigest: string;
  readonly entries: readonly ManifestV3SealEntry[];
  readonly manifestSha256: string;
  readonly manifestDigest: string;
}

const sha256 = (s: string): string => createHash("sha256").update(s, "utf8").digest("hex");
const hexEq = (a: string, b: string): boolean => HEX_64_RE.test(a) && HEX_64_RE.test(b) && timingSafeEqual(Buffer.from(a, "hex"), Buffer.from(b, "hex"));
const stripAnsi = (s: string): string => s.replace(ANSI_RE, "");
const scrubUrl = (u: string): string => { const q = u.indexOf("?"); return q < 0 ? u : u.slice(0, q); };
const normPath = (p: string): string => p.replace(/\\/g, "/").replace(/\/+/g, "/").replace(/[.,;:)\]]+$/, "");
const unique = (items: readonly string[]): string[] => [...new Set(items.filter(Boolean))];

function textOf(msg: ManifestV3MessageLike): string {
  if (msg.role === "bashExecution") return [msg.command ?? "", msg.output ?? ""].filter(Boolean).join("\n");
  if (typeof msg.content === "string") return msg.content;
  if (!Array.isArray(msg.content)) return "";
  return msg.content.map((b) => (typeof b === "string" ? b : b && typeof b === "object" && "text" in b && typeof (b as { text?: unknown }).text === "string" ? (b as { text: string }).text : "")).join("\n");
}

function collectArgPaths(args: unknown, out: string[]): void {
  if (!args || typeof args !== "object") return;
  for (const [k, v] of Object.entries(args as Record<string, unknown>)) {
    if (typeof v === "string" && /(?:path|file)/i.test(k) && v.trim()) out.push(v.trim());
  }
}

export function extractVerbatimManifestV3(messages: readonly ManifestV3MessageLike[]): VerbatimManifestV3 {
  const constraints: string[] = [];
  const modified = new Set<string>();
  const readOnly = new Set<string>();
  const failedCmds: FailedCommandEntry[] = [];
  const verifiedChecks: VerifiedCheckEntry[] = [];
  const sha256s: string[] = [];
  const pinned: string[] = [];
  const winPaths: string[] = [];
  const koSentences: string[] = [];

  for (const msg of messages) {
    const raw = redactSecrets(stripAnsi(textOf(msg)));
    if (msg.role === "user") {
      for (const line of raw.split(/\r?\n/)) {
        const trimmed = line.trim();
        if (trimmed && CONSTRAINT_RE.test(trimmed)) constraints.push(trimmed.slice(0, 320));
      }
    }
    if (Array.isArray(msg.content)) {
      for (const b of msg.content) {
        if (!b || typeof b !== "object" || (b as { type?: unknown }).type !== "toolCall") continue;
        const toolName = String((b as { name?: unknown }).name ?? "").toLowerCase();
        const paths: string[] = [];
        collectArgPaths((b as { arguments?: unknown }).arguments, paths);
        for (const p of paths) {
          const clean = redactSecrets(p);
          if (MUTATING_TOOLS.has(toolName)) modified.add(normPath(clean));
          else if (READ_TOOLS.has(toolName)) readOnly.add(normPath(clean));
        }
      }
    }
    for (const m of raw.matchAll(/^\+\+\+\s+b\/(.+)$/gm)) modified.add(normPath(m[1]));
    for (const m of raw.matchAll(SHA256_RE)) sha256s.push(m[0]);
    for (const m of raw.matchAll(PINNED_ID_RE)) pinned.push(m[0]);
    for (const m of raw.matchAll(ENV_NAME_RE)) {
      if (!/(?:KEY|TOKEN|SECRET|PASSWORD)/i.test(m[0])) pinned.push(m[0]);
    }
    for (const m of raw.matchAll(URL_RE)) pinned.push(scrubUrl(m[0]));
    for (const m of raw.matchAll(WIN_PATH_RE)) {
      const cleaned = m[0].replace(/[.]+$/, "");
      if (cleaned.length > 3) winPaths.push(cleaned);
    }
    for (const m of raw.matchAll(POSIX_PATH_RE)) {
      const p = m[1];
      if (!p.startsWith("//") && p.includes(".") && !/^https?:/i.test(p)) readOnly.add(normPath(p));
    }
    for (const m of raw.matchAll(KOREAN_SENTENCE_RE)) {
      const s = m[0].trim();
      if (s.length >= 6 && s.length <= 240) koSentences.push(s);
    }
    if (msg.role === "bashExecution" || msg.role === "toolResult") {
      const cmd = redactSecrets(stripAnsi(msg.command ?? msg.toolName ?? "")).trim();
      const firstErr = raw.split(/\r?\n/).find((l) => /(?:error|fail|exception)/i.test(l)) ?? raw.split(/\r?\n/)[0] ?? "";
      const isFail = msg.isError === true || (typeof msg.exitCode === "number" && msg.exitCode !== 0);
      if (cmd && isFail) {
        failedCmds.push({
          command: cmd.slice(0, 120),
          ...(typeof msg.exitCode === "number" ? { exitCode: msg.exitCode } : {}),
          errorLine: firstErr.trim().slice(0, 240),
        });
      } else if (cmd && msg.exitCode === 0 && /(?:test|check|build|lint)/i.test(cmd)) {
        verifiedChecks.push({ command: cmd.slice(0, 120), result: "pass" });
      }
    }
  }

  // Reserve last 2 slots for newest user steering while keeping oldest constraints.
  const uConstraints = unique(constraints);
  const cappedConstraints = uConstraints.length > 24 ? [...uConstraints.slice(0, 22), ...uConstraints.slice(-2)] : uConstraints;
  const modList = unique([...modified]);
  const modSet = new Set(modList);
  const readList = unique([...readOnly]).filter((p) => !modSet.has(p));
  const passedSet = new Set(verifiedChecks.map((v) => v.command));
  const failedList = failedCmds.filter((f) => !passedSet.has(f.command)).slice(-12).reverse();
  const constraintSet = new Set(cappedConstraints);

  return {
    schema: MANIFEST_V3_SCHEMA,
    constraints: cappedConstraints,
    modifiedFiles: modList,
    failedCommands: failedList,
    sha256Digests: unique(sha256s),
    pinnedIdentifiers: unique(pinned),
    verifiedChecks: verifiedChecks.slice(-10).reverse(),
    readOnlyFiles: readList,
    windowsPaths: unique(winPaths),
    koreanSentences: unique(koSentences).filter((s) => !constraintSet.has(s)),
  };
}

export function mergeVerbatimManifestsV3(prev: VerbatimManifestV3 | undefined, next: VerbatimManifestV3): VerbatimManifestV3 {
  if (!prev) return next;
  const modList = unique([...prev.modifiedFiles, ...next.modifiedFiles]);
  const modSet = new Set(modList);
  const verified = [...prev.verifiedChecks, ...next.verifiedChecks].slice(-10);
  const verifiedSet = new Set(verified.map((v) => v.command));
  const failed = [...prev.failedCommands, ...next.failedCommands].filter((f) => !verifiedSet.has(f.command)).slice(-12);
  const constraints = unique([...prev.constraints, ...next.constraints]);
  const constraintSet = new Set(constraints);
  return {
    schema: MANIFEST_V3_SCHEMA,
    constraints: constraints.length > 24 ? [...constraints.slice(0, 22), ...constraints.slice(-2)] : constraints,
    modifiedFiles: modList,
    failedCommands: failed,
    sha256Digests: unique([...prev.sha256Digests, ...next.sha256Digests]),
    pinnedIdentifiers: unique([...prev.pinnedIdentifiers, ...next.pinnedIdentifiers]),
    verifiedChecks: verified,
    readOnlyFiles: unique([...prev.readOnlyFiles, ...next.readOnlyFiles]).filter((p) => !modSet.has(p)),
    windowsPaths: unique([...prev.windowsPaths, ...next.windowsPaths]),
    koreanSentences: unique([...prev.koreanSentences, ...next.koreanSentences]).filter((s) => !constraintSet.has(s)),
  };
}

export function computeManifestV3MaxChars(input: {
  readonly contextWindow: number;
  readonly baseTokens: number;
  readonly keptTokens: number;
  readonly tokensBefore: number;
  readonly overrideMaxChars?: number;
}): number {
  const estPost = Math.max(0, input.baseTokens + input.keptTokens);
  const windowCapChars = Math.max(0, Math.floor(0.25 * input.contextWindow) - input.baseTokens) * 4;
  const costCeilingChars = Math.min(DEFAULT_MANIFEST_V3_MAX_CHARS, Math.floor(estPost * 0.045) * 4);
  return Math.max(0, Math.min(input.overrideMaxChars ?? DEFAULT_MANIFEST_V3_MAX_CHARS, DEFAULT_MANIFEST_V3_MAX_CHARS, windowCapChars, costCeilingChars));
}

function packLines(title: string, items: readonly string[], budget: number): string[] {
  if (items.length === 0 || budget <= title.length + 2) return [];
  const out = [title];
  let used = title.length + 1;
  for (const item of items) {
    const line = `- ${item}`;
    if (used + line.length + 1 > budget) break;
    out.push(line);
    used += line.length + 1;
  }
  return out.length > 1 ? out : [];
}

export function boundVerbatimManifestV3(manifest: VerbatimManifestV3, maxChars = DEFAULT_MANIFEST_V3_MAX_CHARS): { text: string; truncated: boolean; manifest: VerbatimManifestV3 } {
  const header = `## ${MANIFEST_HEADING}`;
  const notice = "\n[manifest truncated]";
  const usable = Math.max(0, maxChars - header.length - 2);
  if (usable <= 0) return { text: header.slice(0, maxChars), truncated: true, manifest };

  const t1Items = [
    ...manifest.constraints.map((c) => `[C] ${c}`),
    ...manifest.modifiedFiles.map((f) => `[M] ${f}`),
    ...manifest.failedCommands.map((f) => `[FAIL] ${f.command}${f.exitCode !== undefined ? ` (exit ${f.exitCode})` : ""}: ${f.errorLine}`),
  ];
  const t2Items = [
    ...manifest.sha256Digests.map((h) => `[SHA] ${h}`),
    ...manifest.pinnedIdentifiers.map((id) => `[ID] ${id}`),
    ...manifest.verifiedChecks.map((v) => `[OK] ${v.command}: ${v.result}`),
  ];
  const t3Items = [
    ...manifest.readOnlyFiles.map((f) => `[R] ${f}`),
    ...manifest.windowsPaths.map((w) => `[WIN] ${w}`),
    ...manifest.koreanSentences.map((k) => `[KO] ${k}`),
  ];

  // Pass 1 soft caps (50/35/15) + Pass 2 slack redistribution T1 -> T2 -> T3.
  const t1Cap = Math.floor(usable * 0.50);
  const t2Cap = Math.floor(usable * 0.35);
  const t3Cap = usable - t1Cap - t2Cap;
  const fullLen = (lines: string[]) => lines.join("\n").length;
  const s1 = packLines("### Tier 1", t1Items, t1Cap);
  const s2 = packLines("### Tier 2", t2Items, t2Cap);
  const s3 = packLines("### Tier 3", t3Items, t3Cap);
  const slack = Math.max(0, usable - fullLen(s1) - fullLen(s2) - fullLen(s3) - notice.length);
  const t1Final = packLines("### Tier 1", t1Items, t1Cap + slack);
  const rem2 = Math.max(0, usable - fullLen(t1Final) - notice.length);
  const t2Final = packLines("### Tier 2", t2Items, Math.min(rem2, t2Cap + slack));
  const rem3 = Math.max(0, rem2 - fullLen(t2Final));
  const t3Final = packLines("### Tier 3", t3Items, rem3);

  const body = [...t1Final, ...t2Final, ...t3Final].join("\n");
  const totalLines = t1Items.length + t2Items.length + t3Items.length;
  const keptLines = [t1Final, t2Final, t3Final].reduce((n, arr) => n + Math.max(0, arr.length - 1), 0);
  const truncated = keptLines < totalLines;
  const rendered = body ? `${header}\n${body}${truncated ? notice : ""}` : "";
  return { text: rendered.slice(0, maxChars), truncated, manifest };
}

export function sealVerbatimManifestV3(manifest: VerbatimManifestV3, opts: { sessionId: string; spanIndex: number; notesText: string }): SealedVerbatimManifestV3 {
  const entries: ManifestV3SealEntry[] = [];
  let offset = 0;
  let seq = 0;
  const add = (section: ManifestV3SealEntry["section"], rawVal: string) => {
    const value = redactSecrets(rawVal);
    if (containsSecret(value)) throw new Error(`residual secret detected in manifest section ${section}`);
    entries.push({ id: `v3-${++seq}`, section, value, offset, length: value.length, sha256: sha256(value) });
    offset += value.length + 1;
  };
  for (const v of manifest.constraints) add("constraints", v);
  for (const v of manifest.modifiedFiles) add("modifiedFiles", v);
  for (const v of manifest.failedCommands) add("failedCommands", JSON.stringify(v));
  for (const v of manifest.sha256Digests) add("sha256Digests", v);
  for (const v of manifest.pinnedIdentifiers) add("pinnedIdentifiers", v);
  for (const v of manifest.verifiedChecks) add("verifiedChecks", JSON.stringify(v));
  for (const v of manifest.readOnlyFiles) add("readOnlyFiles", v);
  for (const v of manifest.windowsPaths) add("windowsPaths", v);
  for (const v of manifest.koreanSentences) add("koreanSentences", v);

  const notesDigest = sha256(opts.notesText);
  const manifestSha256 = sha256(JSON.stringify(entries));
  const manifestDigest = sha256(`${MANIFEST_V3_SCHEMA}|${opts.sessionId}|${opts.spanIndex}|${notesDigest}|${manifestSha256}`);
  return { ...manifest, schemaVersion: MANIFEST_V3_SCHEMA_VERSION, sessionId: opts.sessionId, spanIndex: opts.spanIndex, notesDigest, entries, manifestSha256, manifestDigest };
}

export function verifyVerbatimManifestV3(sealed: unknown): { ok: true; manifest: SealedVerbatimManifestV3 } | { ok: false; reasons: string[] } {
  if (!sealed || typeof sealed !== "object") return { ok: false, reasons: ["not-an-object"] };
  const s = sealed as SealedVerbatimManifestV3;
  const reasons: string[] = [];
  if (s.schema !== MANIFEST_V3_SCHEMA || s.schemaVersion !== MANIFEST_V3_SCHEMA_VERSION) reasons.push("schema-mismatch");
  if (!Array.isArray(s.entries)) return { ok: false, reasons: [...reasons, "missing-entries"] };
  let prevEnd = -1;
  for (const e of s.entries) {
    if (e.offset < prevEnd) reasons.push(`non-monotonic-offset:${e.id}`);
    if (e.length !== e.value.length || !hexEq(e.sha256, sha256(e.value))) reasons.push(`entry-hash-mismatch:${e.id}`);
    if (containsSecret(e.value)) reasons.push(`residual-secret:${e.id}`);
    prevEnd = e.offset + e.length;
  }
  const expectedSha = sha256(JSON.stringify(s.entries));
  if (!hexEq(s.manifestSha256, expectedSha)) reasons.push("manifest-sha-mismatch");
  const expectedDigest = sha256(`${MANIFEST_V3_SCHEMA}|${s.sessionId}|${s.spanIndex}|${s.notesDigest}|${expectedSha}`);
  if (!hexEq(s.manifestDigest, expectedDigest)) reasons.push("manifest-digest-mismatch");
  return reasons.length === 0 ? { ok: true, manifest: s } : { ok: false, reasons };
}
