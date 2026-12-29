/**
 * Fail-closed redacted content-addressed offload store with a 6-layer read boundary.
 * Stores blobs under `<agentDir>/early-compaction/offload/<sessionHash>/blobs/<handle>.txt`.
 */
import { createHash, randomUUID, timingSafeEqual } from "node:crypto";
import {
  appendFileSync,
  existsSync,
  linkSync,
  lstatSync,
  mkdirSync,
  readdirSync,
  readFileSync,
  realpathSync,
  rmSync,
  unlinkSync,
  writeFileSync,
} from "node:fs";
import { join, resolve, sep } from "node:path";
import { hashSessionId } from "./metrics";
import { containsManifestSecret, redactManifestSecrets } from "./verbatim-manifest";

export const OFFLOAD_DIR_NAME = "offload";
export const OFFLOAD_HANDLE_RE = /^(?:obs|cliff)_\d{4,8}_[0-9a-f]{12}$/;
export const DEFAULT_MAX_BLOB_BYTES = 2 * 1024 * 1024;
export const DEFAULT_MAX_SESSION_BYTES = 32 * 1024 * 1024;
export const DEFAULT_MAX_BLOBS = 500;
export const DEFAULT_RETENTION_DAYS = 14;
const HEX_64_RE = /^[0-9a-f]{64}$/;

export function redactSecrets(text: string): string {
  return redactManifestSecrets(text);
}

export function containsSecret(text: string): boolean {
  return containsManifestSecret(text);
}

export type OffloadPrefix = "obs" | "cliff";
export type OffloadWriteFailure = "redaction-residual-secret" | "quota-exceeded";
export type OffloadReadFailure =
  | "invalid-handle"
  | "unknown-handle"
  | "path-escape"
  | "symlink-or-nonfile"
  | "integrity-mismatch"
  | "missing-file";

export interface OffloadIndexEntry {
  readonly handle: string;
  readonly prefix: OffloadPrefix;
  readonly sha256: string;
  readonly bytes: number;
  readonly lines: number;
  readonly truncated: boolean;
  readonly originalBytes: number;
  readonly createdAtMs: number;
  readonly tool?: string;
  readonly isError?: boolean;
}

export type OffloadWriteResult =
  | { readonly ok: true; readonly handle: string; readonly sha256: string; readonly bytes: number; readonly lines: number; readonly truncated: boolean; readonly deduplicated: boolean }
  | { readonly ok: false; readonly reason: OffloadWriteFailure };

export type OffloadReadResult =
  | { readonly ok: true; readonly entry: OffloadIndexEntry; readonly text: string }
  | { readonly ok: false; readonly reason: OffloadReadFailure };

export interface OffloadStoreOptions {
  readonly agentDir: string;
  readonly sessionId: string;
  readonly maxBlobBytes?: number;
  readonly maxSessionBytes?: number;
  readonly maxBlobs?: number;
  readonly retentionDays?: number;
  readonly now?: () => number;
  readonly detector?: (text: string) => boolean;
}

function sha256Hex(text: string): string {
  return createHash("sha256").update(text, "utf8").digest("hex");
}

function safeHexEq(a: string, b: string): boolean {
  if (!HEX_64_RE.test(a) || !HEX_64_RE.test(b)) return false;
  return timingSafeEqual(Buffer.from(a, "hex"), Buffer.from(b, "hex"));
}

function truncateUtf8(text: string, maxBytes: number): { text: string; truncated: boolean; originalBytes: number } {
  const originalBytes = Buffer.byteLength(text, "utf8");
  if (originalBytes <= maxBytes) return { text, truncated: false, originalBytes };
  const notice = `\n[OFFLOAD TRUNCATED AT 2 MiB; original=${originalBytes} bytes]`;
  const target = Math.max(0, maxBytes - Buffer.byteLength(notice, "utf8"));
  const sliced = Buffer.from(text, "utf8").subarray(0, target).toString("utf8").replace(/\uFFFD$/, "");
  return { text: sliced + notice, truncated: true, originalBytes };
}

function writeAtomic(dir: string, fileName: string, content: string): void {
  mkdirSync(dir, { recursive: true, mode: 0o700 });
  const target = join(dir, fileName);
  const tmp = join(dir, `${randomUUID()}.tmp`);
  writeFileSync(tmp, content, { flag: "wx", mode: 0o600 });
  try {
    linkSync(tmp, target);
  } catch (err) {
    if (!(err instanceof Error && "code" in err && err.code === "EEXIST")) throw err;
  } finally {
    try { unlinkSync(tmp); } catch { /* noop */ }
  }
}

export class OffloadStore {
  readonly sessionHash: string;
  readonly rootDir: string;
  readonly sessionDir: string;
  readonly blobsDir: string;
  readonly indexPath: string;
  readonly metaPath: string;
  readonly #maxBlobBytes: number;
  readonly #maxSessionBytes: number;
  readonly #maxBlobs: number;
  readonly #retentionDays: number;
  readonly #now: () => number;
  readonly #detector: (text: string) => boolean;
  #byHandle = new Map<string, OffloadIndexEntry>();
  #bySha = new Map<string, OffloadIndexEntry>();
  #totalBytes = 0;

  constructor(options: OffloadStoreOptions) {
    this.sessionHash = hashSessionId(options.sessionId);
    this.rootDir = join(resolve(options.agentDir), "early-compaction", OFFLOAD_DIR_NAME);
    this.sessionDir = join(this.rootDir, this.sessionHash);
    this.blobsDir = join(this.sessionDir, "blobs");
    this.indexPath = join(this.sessionDir, "index.jsonl");
    this.metaPath = join(this.sessionDir, "meta.json");
    this.#maxBlobBytes = options.maxBlobBytes ?? DEFAULT_MAX_BLOB_BYTES;
    this.#maxSessionBytes = options.maxSessionBytes ?? DEFAULT_MAX_SESSION_BYTES;
    this.#maxBlobs = options.maxBlobs ?? DEFAULT_MAX_BLOBS;
    this.#retentionDays = options.retentionDays ?? DEFAULT_RETENTION_DAYS;
    this.#now = options.now ?? Date.now;
    this.#detector = options.detector ?? containsSecret;
    this.#loadIndex();
  }

  #loadIndex(): void {
    if (!existsSync(this.indexPath)) return;
    const raw = readFileSync(this.indexPath, "utf8");
    for (const line of raw.split(/\r?\n/)) {
      if (!line.trim()) continue;
      let parsed: OffloadIndexEntry;
      try { parsed = JSON.parse(line) as OffloadIndexEntry; } catch { continue; }
      if (!OFFLOAD_HANDLE_RE.test(parsed.handle) || !HEX_64_RE.test(parsed.sha256)) continue;
      if (!this.#byHandle.has(parsed.handle)) {
        this.#byHandle.set(parsed.handle, parsed);
        this.#bySha.set(parsed.sha256, parsed);
        this.#totalBytes += parsed.bytes;
      }
    }
  }

  write(prefix: OffloadPrefix, rawText: string, meta: { tool?: string; isError?: boolean } = {}): OffloadWriteResult {
    const bounded = truncateUtf8(rawText, this.#maxBlobBytes);
    const redacted = redactSecrets(bounded.text);
    if (this.#detector(redacted)) return { ok: false, reason: "redaction-residual-secret" };

    const sha256 = sha256Hex(redacted);
    const existing = this.#bySha.get(sha256);
    if (existing) {
      return {
        ok: true, handle: existing.handle, sha256: existing.sha256,
        bytes: existing.bytes, lines: existing.lines, truncated: existing.truncated, deduplicated: true,
      };
    }

    const bytes = Buffer.byteLength(redacted, "utf8");
    if (this.#totalBytes + bytes > this.#maxSessionBytes || this.#byHandle.size >= this.#maxBlobs) {
      return { ok: false, reason: "quota-exceeded" };
    }

    const seq = String(this.#byHandle.size + 1).padStart(4, "0");
    const handle = `${prefix}_${seq}_${sha256.slice(0, 12)}`;
    const lines = redacted === "" ? 0 : redacted.split("\n").length;
    const entry: OffloadIndexEntry = {
      handle, prefix, sha256, bytes, lines, truncated: bounded.truncated,
      originalBytes: bounded.originalBytes, createdAtMs: this.#now(),
      ...(meta.tool ? { tool: meta.tool } : {}),
      ...(meta.isError !== undefined ? { isError: meta.isError } : {}),
    };

    writeAtomic(this.blobsDir, `${handle}.txt`, redacted);
    appendFileSync(this.indexPath, `${JSON.stringify(entry)}\n`, { mode: 0o600 });
    this.#byHandle.set(handle, entry);
    this.#bySha.set(sha256, entry);
    this.#totalBytes += bytes;
    writeFileSync(
      this.metaPath,
      JSON.stringify({ sessionHash: this.sessionHash, updatedAtMs: this.#now(), count: this.#byHandle.size, totalBytes: this.#totalBytes }),
      { mode: 0o600 },
    );
    return { ok: true, handle, sha256, bytes, lines, truncated: bounded.truncated, deduplicated: false };
  }

  read(handle: string): OffloadReadResult {
    // Layers 1-3: runtime sessionHash + strict HANDLE_RE + current-session index allowlist.
    if (!OFFLOAD_HANDLE_RE.test(handle)) return { ok: false, reason: "invalid-handle" };
    const entry = this.#byHandle.get(handle);
    if (!entry) return { ok: false, reason: "unknown-handle" };
    if (!existsSync(this.blobsDir)) return { ok: false, reason: "missing-file" };

    // Layer 4: canonical realpath containment check.
    const realBlobs = realpathSync(this.blobsDir);
    const candidate = join(this.blobsDir, `${handle}.txt`);
    let stat: ReturnType<typeof lstatSync>;
    try { stat = lstatSync(candidate); } catch { return { ok: false, reason: "missing-file" }; }

    // Layer 5: non-symlink regular file check.
    if (stat.isSymbolicLink() || !stat.isFile()) return { ok: false, reason: "symlink-or-nonfile" };
    const realCandidate = realpathSync(candidate);
    if (!realCandidate.startsWith(`${realBlobs}${sep}`)) return { ok: false, reason: "path-escape" };

    // Layer 6: SHA-256 content integrity check + defense-in-depth redaction.
    const raw = readFileSync(realCandidate, "utf8");
    if (!safeHexEq(entry.sha256, sha256Hex(raw))) return { ok: false, reason: "integrity-mismatch" };
    return { ok: true, entry, text: redactSecrets(raw) };
  }

  gc(): string[] {
    if (!existsSync(this.rootDir)) return [];
    const cutoff = this.#now() - this.#retentionDays * 86_400_000;
    const removed: string[] = [];
    for (const name of readdirSync(this.rootDir)) {
      if (name === this.sessionHash || !/^[0-9a-f]{16}$/.test(name)) continue;
      const dir = join(this.rootDir, name);
      let updatedAtMs = 0;
      try {
        const metaFile = join(dir, "meta.json");
        if (existsSync(metaFile)) {
          const meta = JSON.parse(readFileSync(metaFile, "utf8")) as { updatedAtMs?: number };
          updatedAtMs = typeof meta.updatedAtMs === "number" ? meta.updatedAtMs : 0;
        } else {
          updatedAtMs = lstatSync(dir).mtimeMs;
        }
      } catch { continue; }
      if (updatedAtMs < cutoff) {
        rmSync(dir, { recursive: true, force: true });
        removed.push(name);
      }
    }
    return removed;
  }

  entries(): readonly OffloadIndexEntry[] {
    return [...this.#byHandle.values()];
  }
}

export function createOffloadStore(options: OffloadStoreOptions): OffloadStore {
  return new OffloadStore(options);
}
