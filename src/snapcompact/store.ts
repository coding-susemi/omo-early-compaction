// allow: SIZE_OK — Todo 3 confines the snapshot trust boundary (preflight, binary validation and persistence) to this single module.
import { createHash, randomUUID, timingSafeEqual } from "node:crypto";
import {
  closeSync, fstatSync, fsyncSync, linkSync, lstatSync, mkdirSync, openSync, readSync,
  readdirSync, realpathSync, renameSync, rmSync, unlinkSync, writeFileSync,
} from "node:fs";
import { basename, dirname, join, relative, resolve } from "node:path";
import { crc32, inflateSync } from "node:zlib";
import { containsManifestSecret, redactManifestSecrets } from "../verbatim-manifest";

// Match credential suffixes, not arbitrary "key" or plural "tokens" metrics.
const CREDENTIAL = /(?:^|[_-])(?:api[_-]?key|secret|secret[_-]?(?:access[_-]?)?key|password|token|authorization|private[_-]?key|(?:access|refresh|session|auth)[_-]?token|client[_-]?secret|(?:set[_-]?)?cookie)$/i;
const PROVIDER_CREDENTIAL = /^(?:SENPI|OMO|OPENAI|ANTHROPIC|GOOGLE|GEMINI)_[A-Z0-9_]*(?:KEY|TOKEN|SECRET|PASSWORD)$/i;
function sensitiveKey(key: string) {
  return CREDENTIAL.test(key) || PROVIDER_CREDENTIAL.test(key);
}
const RESIDUAL = /-----\s*(?:BEGIN|END)[^\r\n-]*PRIVATE KEY|\b(?:sk-|gh[pousr]_|github_pat_|xox[baprs]-|AKIA|npm_)[\w-]+|\bBearer\s+[\w.+/~=-]+|\beyJ[\w-]*\.[\w-]+\.[\w-]*/i;
type Failure<R extends string> = { readonly ok: false; readonly reason: R };
type Redaction = Failure<"incomplete-private-key" | "residual-secret"> |
  { readonly ok: true; readonly text: string; readonly redactedCount: number };

export function redactForSnapshot(text: string): Redaction {
  // Check pairing before the manifest pass: it also replaces lone headers.
  let pending: string | undefined;
  const incomplete = { ok: false, reason: "incomplete-private-key" } as const;
  for (const [, op, label, suffix] of text.matchAll(/-----(BEGIN|END) ([\w -]*?PRIVATE KEY)(-*)/gi)) {
    if (suffix !== "-----") return incomplete;
    if (op.toUpperCase() === "BEGIN" && !pending) pending = label;
    else if (op.toUpperCase() === "END" && pending === label) pending = undefined;
    else return incomplete;
  }
  if (pending) return incomplete;
  const decode = (s: string) => s.replace(/\\u([\da-f]{4})/gi, (_, hex: string) => String.fromCharCode(parseInt(hex, 16)));
  const json = text.replace(/(["'])((?:[\w-]|\\u[\da-fA-F]{4})+)\1\s*:\s*(?:"(?:[^"\\]|\\.)*"|'(?:[^'\\]|\\.)*'|(?:[-.\d+eE]+|true|false|null)(?=\s*[,}\]]|$))/g,
    (pair: string, quote: string, key: string) => sensitiveKey(decode(key)) ? `${quote}${key}${quote}:"[REDACTED:secret]"` : pair);
  // Unparseable, nested or escaped JSON and quoted shell assignments can hide a suffix
  // from the manifest's whitespace-delimited matcher. Reject them before it consumes a prefix.
  const normalized = decode(json).replace(/\\+(["'])/g, "$1");
  for (const [, key] of normalized.matchAll(/["']([\w-]+)["']\s*:(?!\s*"\[REDACTED:secret\]")/g)) {
    if (sensitiveKey(key)) return { ok: false, reason: "residual-secret" };
  }
  for (const [, key] of normalized.matchAll(/\b([\w-]+)\s*[:=]\s*["']/g)) {
    if (sensitiveKey(key)) return { ok: false, reason: "residual-secret" };
  }
  const redacted = redactManifestSecrets(json.replace(/-----BEGIN ([\w -]*?PRIVATE KEY)-----[\s\S]*?-----END \1-----/gi, "[REDACTED:private_key]"));
  if (containsManifestSecret(redacted) || RESIDUAL.test(redacted)) return { ok: false, reason: "residual-secret" };
  for (const [, key] of redacted.matchAll(/\b([\w-]+)\s*[:=]\s*(?!(?:(?:Bearer|Basic)\s+)?\[REDACTED:\w+\])\S/gi)) {
    if (sensitiveKey(key)) return { ok: false, reason: "residual-secret" };
  }
  const markers = (s: string) => s.match(/\[REDACTED:\w+\]/g)?.length ?? 0;
  return { ok: true, text: redacted, redactedCount: Math.max(0, markers(redacted) - markers(text)) };
}

const PAGE_BYTES = 1_048_576;
const SESSION_BYTES = 32 * PAGE_BYTES;
const PAGE_COUNT = 500;
const DAY = 86_400_000;
const LOCK_STALE_MS = 300_000;
const SIGNATURE = Buffer.from("89504e470d0a1a0a", "hex");
// Width, height, depth, grayscale, default compression/filter, no interlace.
const HEADER = Buffer.from("00000600000006000800000000", "hex");
const SCANLINES = 1536 * 1537;

export function validateGrayscalePng(bytes: Uint8Array): boolean {
  if (bytes.byteLength > PAGE_BYTES) return false;
  const png = Buffer.from(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  if (!png.subarray(0, 8).equals(SIGNATURE)) return false;
  const data: Buffer[] = [];
  for (let pos = 8; pos + 12 <= png.length;) {
    const end = pos + 8 + png.readUInt32BE(pos);
    if (end + 4 > png.length || crc32(png.subarray(pos + 4, end)) !== png.readUInt32BE(end)) return false;
    const type = png.toString("latin1", pos + 4, pos + 8);
    const payload = png.subarray(pos + 8, end);
    if (pos === 8) {
      if (type !== "IHDR" || !payload.equals(HEADER)) return false;
    } else if (type === "IDAT") data.push(payload);
    else {
      if (type !== "IEND" || payload.length || end + 4 !== png.length || !data.length) return false;
      const compressed = Buffer.concat(data);
      try {
        // Node's declarations omit the info:true overload; require complete stream consumption.
        const result: unknown = inflateSync(compressed, { maxOutputLength: SCANLINES, info: true });
        if (!result || typeof result !== "object" || !("buffer" in result) || !Buffer.isBuffer(result.buffer)
          || result.buffer.length !== SCANLINES || !("engine" in result) || !result.engine
          || typeof result.engine !== "object" || !("bytesWritten" in result.engine)
          || result.engine.bytesWritten !== compressed.length) return false;
        for (let row = 0; row < SCANLINES; row += 1537) if (result.buffer[row] > 4) return false;
        return true;
      } catch (err) {
        if (err instanceof Error) return false;
        throw err;
      }
    }
    pos = end + 4;
  }
  return false;
}

export interface SnapshotPageRef {
  readonly pageId: string;
  readonly sha256: string;
  readonly byteLength: number;
}
export interface SnapshotDescriptor {
  readonly sessionHash: string;
  readonly pages: readonly SnapshotPageRef[];
}
export interface SnapshotStoreOptions {
  readonly agentDir: string;
  readonly sessionId: string;
  readonly now?: () => number;
}
type SnapshotPage = Readonly<{ pageId: string; sha256: string; bytes: Uint8Array }>;
type StoreFailure = Failure<"quota-exceeded" | "invalid-png" | "invalid-index" | "invalid-page" |
  "session-mismatch" | "locked" | "unsafe-path" | "integrity-mismatch" | "storage-error">;
class StoreError extends Error {
  constructor(readonly reason: StoreFailure["reason"]) { super(reason); }
}
function isExisting(err: unknown) {
  return err instanceof Error && "code" in err && err.code === "EEXIST";
}
function validRef(value: unknown): value is SnapshotPageRef {
  return !!value && typeof value === "object" && "pageId" in value && typeof value.pageId === "string"
    && value.pageId.length === 69 && /^snap_([0-9a-f]{64})$/.test(value.pageId)
    && "sha256" in value && value.sha256 === value.pageId.slice(5)
    && "byteLength" in value && typeof value.byteLength === "number" && Number.isInteger(value.byteLength)
    && value.byteLength > 0 && value.byteLength <= PAGE_BYTES;
}

function directory(path: string, create = false) {
  if (create && !lstatSync(path, { throwIfNoEntry: false })) {
    try { mkdirSync(path, { mode: 0o700 }); }
    catch (err) { if (!isExisting(err)) throw err; }
  }
  const stat = lstatSync(path);
  if (stat.isSymbolicLink() || !stat.isDirectory() || relative(path, realpathSync(path)) !== "") {
    throw new StoreError("unsafe-path");
  }
  return stat;
}

// Bound the actual read, not only the earlier path stat. Never follow a replacement link.
function readBounded(path: string, limit: number) {
  const stat = lstatSync(path, { bigint: true });
  if (!stat.isFile() || stat.isSymbolicLink() || stat.nlink !== 1n || stat.size < 1 || stat.size > limit
    || relative(dirname(path), realpathSync(path)) !== basename(path)) throw new StoreError("unsafe-path");
  const fd = openSync(path, "r");
  try {
    const file = fstatSync(fd, { bigint: true });
    if (!file.isFile() || file.nlink !== 1n || stat.dev !== file.dev || stat.ino !== file.ino
      || file.size !== stat.size) throw new StoreError("unsafe-path");
    const bytes = Buffer.alloc(Number(file.size));
    const n = readSync(fd, bytes, 0, bytes.length, 0);
    const after = fstatSync(fd, { bigint: true });
    if (n !== bytes.length || after.size !== stat.size || after.nlink !== 1n) throw new StoreError("integrity-mismatch");
    return bytes;
  } finally { closeSync(fd); }
}

// Mutable metadata is replaced; immutable content is published only if absent.
function publish(path: string, data: string | Uint8Array, verifyExisting?: () => void) {
  const tmp = join(dirname(path), `${randomUUID()}.tmp`);
  const fd = openSync(tmp, "wx", 0o600);
  let moved = false;
  try {
    try { writeFileSync(fd, data); fsyncSync(fd); }
    finally { closeSync(fd); }
    if (verifyExisting) {
      try { linkSync(tmp, path); }
      catch (err) {
        if (!isExisting(err)) throw err;
        verifyExisting();
        return true;
      }
    } else {
      renameSync(tmp, path);
      moved = true;
    }
    return false;
  } finally { if (!moved) unlinkSync(tmp); }
}

// One stale recovery attempt. The exclusive second link serializes competing reclaimers.
function acquire(path: string, now?: number) {
  const claim = () => closeSync(openSync(path, "wx", 0o600));
  try { return claim(); }
  catch (err) { if (!isExisting(err)) throw err; }
  const lock = lstatSync(path, { bigint: true });
  const mtimeMs = Number(lock.mtimeMs);
  if (now === undefined || !Number.isSafeInteger(now) || now < 0 || !lock.isFile() || lock.nlink !== 1n ||
    !Number.isFinite(mtimeMs) || !Number.isFinite(now - mtimeMs) || !(now - mtimeMs >= LOCK_STALE_MS)) {
    throw new StoreError("locked");
  }
  const stale = path + ".stale";
  linkSync(path, stale);
  try {
    if (lstatSync(stale, { bigint: true }).ino !== lock.ino) throw new StoreError("locked");
    unlinkSync(path);
    claim();
  } finally { unlinkSync(stale); }
}

export class SnapshotStore {
  readonly sessionHash: string;
  readonly rootDir: string;
  readonly sessionDir: string;
  readonly pagesDir: string;
  readonly indexPath: string;
  readonly metaPath: string;
  readonly lockPath: string;
  readonly #now: () => number;
  constructor({ agentDir, sessionId, now = Date.now }: SnapshotStoreOptions) {
    const agent = resolve(agentDir);
    this.sessionHash = createHash("sha256").update(`${agent}\0${sessionId}`).digest("hex").slice(0, 16);
    this.rootDir = join(agent, "early-compaction", "snapshots");
    this.sessionDir = join(this.rootDir, this.sessionHash);
    this.pagesDir = join(this.sessionDir, "pages");
    this.indexPath = join(this.sessionDir, "index.jsonl");
    this.metaPath = join(this.sessionDir, "meta.json");
    this.lockPath = join(this.sessionDir, ".lock");
    this.#now = now;
  }

  #root(create = false) {
    const parent = dirname(this.rootDir);
    if (create) mkdirSync(dirname(parent), { recursive: true, mode: 0o700 });
    directory(dirname(parent));
    directory(parent, create);
    directory(this.rootDir, create);
  }

  #index() {
    const pages = new Map<string, SnapshotPageRef>();
    let totalBytes = 0;
    const rows = readBounded(this.indexPath, 262_144).toString("utf8").trimEnd().split(/\r?\n/);
    if (rows.length > PAGE_COUNT) throw new StoreError("invalid-index");
    for (const row of rows) {
      const ref: unknown = JSON.parse(row);
      if (!validRef(ref) || !("sessionHash" in ref) || ref.sessionHash !== this.sessionHash ||
        Object.keys(ref).length !== 4 || pages.has(ref.pageId)) throw new StoreError("invalid-index");
      pages.set(ref.pageId, ref);
      totalBytes += ref.byteLength;
    }
    if (totalBytes > SESSION_BYTES) throw new StoreError("invalid-index");
    return { pages, totalBytes };
  }

  #page(ref: SnapshotPageRef): SnapshotPage {
    const bytes = readBounded(join(this.pagesDir, `${ref.sha256}.png`), PAGE_BYTES);
    if (bytes.length !== ref.byteLength ||
      !timingSafeEqual(createHash("sha256").update(bytes).digest(), Buffer.from(ref.sha256, "hex"))) {
      throw new StoreError("integrity-mismatch");
    }
    if (!validateGrayscalePng(bytes)) throw new StoreError("invalid-png");
    return { pageId: ref.pageId, sha256: ref.sha256, bytes };
  }

  writePage(input: Uint8Array): StoreFailure | { readonly ok: true; readonly page: SnapshotPageRef; readonly deduplicated: boolean } {
    if (input.byteLength > PAGE_BYTES) return { ok: false, reason: "quota-exceeded" };
    const bytes = Buffer.from(input);
    if (!validateGrayscalePng(bytes)) return { ok: false, reason: "invalid-png" };
    const sha256 = createHash("sha256").update(bytes).digest("hex");
    const page = { pageId: `snap_${sha256}`, sha256, byteLength: bytes.length };
    try {
      const now = this.#now();
      if (!Number.isSafeInteger(now) || now < 0) return { ok: false, reason: "storage-error" };
      this.#root(true);
      directory(this.sessionDir, true);
      acquire(this.lockPath, now);
      try {
        directory(this.pagesDir, true);
        const { pages, totalBytes } = lstatSync(this.indexPath, { throwIfNoEntry: false })
          ? this.#index() : { pages: new Map<string, SnapshotPageRef>(), totalBytes: 0 };
        const existing = pages.get(page.pageId);
        if (existing && existing.byteLength !== bytes.length) throw new StoreError("invalid-index");
        const total = totalBytes + (existing ? 0 : bytes.length);
        if (total > SESSION_BYTES || (!existing && pages.size >= PAGE_COUNT)) throw new StoreError("quota-exceeded");
        const deduplicated = publish(join(this.pagesDir, `${sha256}.png`), bytes, () => this.#page(page));
        pages.set(page.pageId, page);
        const sessionHash = this.sessionHash;
        const rows = Array.from(pages.values(), ref => JSON.stringify({ sessionHash, ...ref }));
        publish(this.indexPath, rows.join("\n") + "\n");
        publish(this.metaPath, JSON.stringify({ sessionHash, updatedAtMs: now, count: pages.size, totalBytes: total }));
        return { ok: true, page, deduplicated };
      } finally { unlinkSync(this.lockPath); }
    } catch (err) { return { ok: false, reason: err instanceof StoreError ? err.reason : "storage-error" }; }
  }

  readPageSet(descriptor: SnapshotDescriptor): StoreFailure | { readonly ok: true; readonly pages: SnapshotPage[] } {
    try {
      if (descriptor.sessionHash !== this.sessionHash) throw new StoreError("session-mismatch");
      const refs = descriptor.pages;
      if (!Array.isArray(refs) || refs.length < 1 || refs.length > 4) throw new StoreError("invalid-page");
      for (const ref of refs) if (!validRef(ref)) throw new StoreError("invalid-page");
      this.#root();
      directory(this.sessionDir);
      const index = this.#index();
      const allowed = refs.map(ref => {
        const entry = index.pages.get(ref.pageId);
        if (!entry || entry.sha256 !== ref.sha256 || entry.byteLength !== ref.byteLength) throw new StoreError("invalid-index");
        return entry;
      });
      directory(this.pagesDir);
      return { ok: true, pages: allowed.map(ref => this.#page(ref)) };
    } catch (err) { return { ok: false, reason: err instanceof StoreError ? err.reason : "storage-error" }; }
  }

  gcSiblingSessions({ nowMs = this.#now(), force = false }: { readonly nowMs?: number; readonly force?: boolean } = {}): string[] {
    const removed: string[] = [];
    if (!Number.isSafeInteger(nowMs) || nowMs < 0) return removed;
    const guard = join(this.rootDir, ".gc.lock"), stamp = join(this.rootDir, ".gc-time");
    try {
      this.#root();
      acquire(guard, nowMs);
      try {
        if (!force && lstatSync(stamp, { throwIfNoEntry: false })) {
          const last = Number(readBounded(stamp, 32).toString());
          if (!Number.isSafeInteger(last) || nowMs - last < DAY) return removed;
        }
        publish(stamp, String(nowMs));
        for (const name of readdirSync(this.rootDir)) {
          if (name === this.sessionHash || !/^[0-9a-f]{16}$/.test(name)) continue;
          const dir = join(this.rootDir, name);
          const lock = join(dir, ".lock");
          try {
            if (directory(dir).mtimeMs >= nowMs - 14 * DAY) continue;
            acquire(lock); // Never reclaim a sibling's lock, however old.
            const retired = join(this.rootDir, `${randomUUID()}.gc`);
            try { renameSync(dir, retired); }
            catch (err) { unlinkSync(lock); throw err; }
            rmSync(retired, { recursive: true });
            removed.push(name);
          } catch (err) {
            if (!(err instanceof Error)) throw err;
            // A locked, linked or inaccessible sibling is never a deletion candidate.
          }
        }
      } finally { unlinkSync(guard); }
    } catch (err) {
      if (!(err instanceof Error)) throw err;
      // Cleanup is opportunistic, including before the first snapshot exists.
    }
    return removed;
  }
}
