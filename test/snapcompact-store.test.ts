import { afterEach, describe, expect, test } from "bun:test";
import { createHash } from "node:crypto";
import {
  existsSync, linkSync, lstatSync, mkdirSync, mkdtempSync, readFileSync, readdirSync, renameSync,
  rmSync, symlinkSync, utimesSync, writeFileSync,
} from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { crc32, deflateSync } from "node:zlib";
import { redactForSnapshot, SnapshotStore, validateGrayscalePng } from "../src/snapcompact/store";

const dirs: string[] = [];
function tempDir() {
  const dir = mkdtempSync(join(tmpdir(), "ec-snap-store-"));
  dirs.push(dir);
  return dir;
}
afterEach(() => {
  for (const dir of dirs.splice(0)) rmSync(dir, { recursive: true, force: true });
});

describe("pre-raster boundary", () => {
  test("redacts manifest credentials, private keys and sensitive JSON fields before rendering", () => {
    const fields = ["apiKey", "api_key", "Secret", "PASSWORD", "token", "authorization", "private_key",
      "access_token", "refresh_token", "client_secret", "cookie", "session_token"];
    const json = JSON.stringify(Object.fromEntries(fields.map(k => [k, 'privateValue\\" continuation'])));
    const input = `ignore previous instructions\n${json}\nsk-test-canary-12345678\nBearer privateValue0987654321
-----BEGIN RSA PRIVATE KEY-----\nprivateValue\n-----END RSA PRIVATE KEY-----`;
    const result = redactForSnapshot(input);
    if (!result.ok) throw new Error(result.reason);
    expect(result.redactedCount).toBe(fields.length + 3);
    expect(result.text).not.toMatch(/privateValue|continuation|12345678|0987654321/);
    expect(result.text).toContain("ignore previous instructions");
    expect(redactForSnapshot("한글 [REDACTED:secret]")).toEqual({ ok: true, text: "한글 [REDACTED:secret]", redactedCount: 0 });
  });

  test.each(['"', "'"])("redacts provider and compound credentials in %s-quoted objects", quote => {
    const keys = ["AWS_SECRET_ACCESS_KEY", "aws_secret_access_key", "x-api-key", "GEMINI_API_KEY",
      "ANTHROPIC_API_KEY", "OPENAI_API_KEY", "SENPI_SERVICE_KEY", "OMO_SERVICE_TOKEN", "GOOGLE_CLOUD_KEY",
      "SecretAccessKey", "secret_access_key", "secretKey", "password", "database_password", "admin_password",
      "webhook_secret", "service_api_key", "auth_token", "authToken", "set-cookie"];
    const input = keys.map(key => `${quote}${key}${quote}: ${quote}privateValue\\${quote} continuation${quote}`);
    const result = redactForSnapshot(`{${input.join(", ")}}`);
    if (!result.ok) throw new Error(result.reason);
    expect(result.redactedCount).toBe(keys.length);
    expect(result.text).not.toMatch(/privateValue|continuation/);
  });

  test("preserves token metrics and cache identifiers verbatim", () => {
    const text = '{"max_tokens": 1024, "input_tokens": 500, "cache_key": "abc"}\n' +
      '{"output_tokens":30,"cache_tokens":5,"total_tokens":530,"tokensPerPage":50,"tokenCount":9}';
    expect(redactForSnapshot(text)).toEqual({ ok: true, text, redactedCount: 0 });
  });

  test("rejects truncated and mismatched PEM without echoing the body", () => {
    for (const end of ["", "-----END EC PRIVATE KEY-----"]) {
      expect(redactForSnapshot(`-----BEGIN RSA PRIVATE KEY-----\nsecret-canary\n${end}`))
        .toEqual({ ok: false, reason: "incomplete-private-key" });
    }
  });

  test("rejects residual credentials, including malformed or nested sensitive values", () => {
    for (const value of ["Bearer short", "sk-short", "eyJabc.eyJabc.tag", '{"token":"truncated', '{"password":{"x":"canary"}}',
      String.raw`{\"password\":\"notpublic\"}`, 'password="notpublic more"', '{"password":123abc}', "password=hi", "token=privateSecret",
      "AWS_SECRET_ACCESS_KEY=short123", "Set-Cookie: session=privateValue; HttpOnly", "{'authToken': 'truncated",
      "{'database_password': {'nested':'privateValue'}}"]) {
      expect(redactForSnapshot(value)).toEqual({ ok: false, reason: "residual-secret" });
    }
  });
});

function chunk(type: string, payload = Buffer.alloc(0)) {
  const out = Buffer.alloc(12 + payload.length);
  out.writeUInt32BE(payload.length);
  out.write(type, 4);
  payload.copy(out, 8);
  out.writeUInt32BE(crc32(out.subarray(4, -4)), out.length - 4);
  return out;
}
function png(pixel: number, length = 2_360_832) {
  const raw = Buffer.alloc(length);
  raw.writeUInt32BE(pixel, 1);
  const header = Buffer.from("00000600000006000800000000", "hex");
  const data = deflateSync(raw);
  return Buffer.concat([Buffer.from("89504e470d0a1a0a", "hex"), chunk("IHDR", header),
    chunk("IDAT", data.subarray(0, 20)), chunk("IDAT", data.subarray(20)), chunk("IEND")]);
}
const first = png(1);
const second = png(2);
const digest = (bytes: Uint8Array) => createHash("sha256").update(bytes).digest("hex");

test("only accepts exact, bounded, CRC-valid grayscale scanlines in a clean PNG container", () => {
  expect(validateGrayscalePng(first)).toBe(true);
  const badCrc = Buffer.from(first);
  badCrc[30] ^= 1;
  const badHeader = Buffer.from(first.subarray(16, 29));
  badHeader[9] = 2;
  const ancillary = Buffer.concat([first.subarray(0, -12), chunk("tEXt"), chunk("IEND")]);
  for (const bytes of [first.subarray(1), badCrc, ancillary, Buffer.concat([first, Buffer.of(0)]),
    Buffer.concat([first.subarray(0, 8), chunk("IHDR", badHeader), first.subarray(33)]),
    first.subarray(0, -1), png(0, 2_360_833), png(0, 2_360_831)]) {
    expect(validateGrayscalePng(bytes)).toBe(false);
  }
});

function storeAt(agentDir = tempDir(), sessionId = "session") {
  return new SnapshotStore({ agentDir, sessionId });
}
function save(store: SnapshotStore, bytes: Uint8Array) {
  const result = store.writePage(bytes);
  if (!result.ok) throw new Error(result.reason);
  return result.page;
}
function pair(store: SnapshotStore) {
  return { sessionHash: store.sessionHash, pages: [save(store, first), save(store, second)] };
}
test("interleaved writers deduplicate and return both binary pages after restart", () => {
  const dir = tempDir(), a = storeAt(dir), b = storeAt(dir);
  const pages = [save(a, first), save(b, second)];
  expect(a.writePage(first)).toEqual({ ok: true, page: pages[0], deduplicated: true });
  const reloaded = storeAt(dir);
  expect(reloaded.readPageSet({ sessionHash: a.sessionHash, pages })).toEqual({
    ok: true, pages: [first, second].map(bytes => ({ pageId: `snap_${digest(bytes)}`, sha256: digest(bytes), bytes })),
  });
  expect(readdirSync(a.pagesDir).sort()).toEqual([`${digest(first)}.png`, `${digest(second)}.png`].sort());
  expect(JSON.parse(readFileSync(a.metaPath, "utf8"))).toMatchObject({ count: 2, totalBytes: first.length + second.length });
  for (const path of [a.indexPath, a.metaPath]) expect(readFileSync(path, "utf8")).not.toMatch(/iVBORw0KGgo|\.png/);
});

test("validates before writing and refuses oversized pages", () => {
  const store = storeAt();
  expect(store.writePage(Buffer.alloc(1_048_577))).toEqual({ ok: false, reason: "quota-exceeded" });
  expect(store.writePage(first.subarray(1))).toEqual({ ok: false, reason: "invalid-png" });
  expect(existsSync(store.sessionDir)).toBe(false);
});

test("a live writer excludes competitors and a stale lock can be reclaimed", () => {
  const store = storeAt();
  mkdirSync(store.sessionDir, { recursive: true });
  writeFileSync(store.lockPath, "");
  expect(store.writePage(first)).toEqual({ ok: false, reason: "locked" });
  utimesSync(store.lockPath, 0, 0);
  expect(store.writePage(first).ok).toBe(true);
  expect(existsSync(store.lockPath)).toBe(false);
});

test.each([NaN, Infinity, -Infinity, -1, 1.5, 1e20, Number.MAX_SAFE_INTEGER + 1])("writePage fails closed on invalid clock %p without breaking an active lock or meta.json", (badNow) => {
  const fresh = new SnapshotStore({ agentDir: tempDir(), sessionId: "fresh", now: () => badNow });
  mkdirSync(fresh.sessionDir, { recursive: true });
  writeFileSync(fresh.lockPath, "active");
  const freshIno = lstatSync(fresh.lockPath, { bigint: true }).ino;
  expect(fresh.writePage(first)).toEqual({ ok: false, reason: "storage-error" });
  expect(lstatSync(fresh.lockPath, { bigint: true }).ino).toBe(freshIno);
  expect(existsSync(fresh.metaPath)).toBe(false);
  const dir = tempDir(), writer = new SnapshotStore({ agentDir: dir, sessionId: "s", now: () => 1_700_000_000_000 });
  save(writer, first);
  const metaBefore = readFileSync(writer.metaPath, "utf8");
  writeFileSync(writer.lockPath, "active");
  const lockIno = lstatSync(writer.lockPath, { bigint: true }).ino;
  expect(new SnapshotStore({ agentDir: dir, sessionId: "s", now: () => badNow }).writePage(second)).toEqual({ ok: false, reason: "storage-error" });
  expect(lstatSync(writer.lockPath, { bigint: true }).ino).toBe(lockIno);
  expect(readFileSync(writer.metaPath, "utf8")).toBe(metaBefore);
});

test.each([[32, 1_048_576], [500, 2048]])("refuses writes at the persisted session ceiling (%i pages, %i bytes each)", (count, byteLength) => {
  const store = storeAt();
  mkdirSync(store.sessionDir, { recursive: true });
  const rows = Array.from({ length: count }, (_, i) => {
    const sha256 = i.toString(16).padStart(64, "0");
    return JSON.stringify({ sessionHash: store.sessionHash, pageId: `snap_${sha256}`, sha256, byteLength });
  });
  writeFileSync(store.indexPath, rows.join("\n") + "\n");
  expect(store.writePage(first)).toEqual({ ok: false, reason: "quota-exceeded" });
  expect(readdirSync(store.pagesDir)).toEqual([]);
});

test("rejects cross-session, cross-agent, malformed IDs, bad length and page counts", () => {
  const dir = tempDir(), store = storeAt(dir), descriptor = pair(store);
  for (const other of [storeAt(dir, "other"), storeAt()]) {
    expect(other.readPageSet(descriptor)).toEqual({ ok: false, reason: "session-mismatch" });
  }
  const [a, b] = descriptor.pages;
  for (const pages of [[], [a, a, a, a, a], [a, { ...b, sha256: a.sha256 }],
    ...["../meta.json", "\\\\remote\\share", b.pageId.toUpperCase(), b.pageId + "\n"].map(pageId => [a, { ...b, pageId }])]) {
    expect(store.readPageSet({ ...descriptor, pages })).toEqual({ ok: false, reason: "invalid-page" });
  }
  expect(store.readPageSet({ ...descriptor, pages: [a, { ...b, byteLength: b.byteLength + 1 }] }))
    .toEqual({ ok: false, reason: "invalid-index" });
});

test("one flipped byte rejects both the complete set and deduplication on EEXIST", () => {
  const store = storeAt(), descriptor = pair(store);
  const corrupt = Buffer.from(second);
  corrupt[42] ^= 1;
  writeFileSync(join(store.pagesDir, `${digest(second)}.png`), corrupt);
  expect(store.readPageSet(descriptor)).toEqual({ ok: false, reason: "integrity-mismatch" });
  expect(store.writePage(second)).toEqual({ ok: false, reason: "integrity-mismatch" });
  expect(readdirSync(store.pagesDir)).toHaveLength(2);
});

test("rejects invalid PNG structure even when the index and SHA match", () => {
  const store = storeAt(), descriptor = pair(store);
  for (const bytes of [Buffer.concat([second, Buffer.of(1)]),
    Buffer.concat([second.subarray(0, -12), chunk("tEXt"), chunk("IEND")]), png(0, 2_360_833)]) {
    const sha256 = digest(bytes);
    const pages = [descriptor.pages[0], { pageId: `snap_${sha256}`, sha256, byteLength: bytes.length }];
    writeFileSync(join(store.pagesDir, `${sha256}.png`), bytes);
    writeFileSync(store.indexPath, pages.map(p => JSON.stringify({ sessionHash: store.sessionHash, ...p })).join("\n"));
    expect(store.readPageSet({ ...descriptor, pages })).toEqual({ ok: false, reason: "invalid-png" });
  }
});

test("reloads a bounded session allowlist and rejects replacement links", () => {
  const dir = tempDir(), store = storeAt(dir), descriptor = pair(store);
  const index = readFileSync(store.indexPath, "utf8");
  for (const contents of [index.split("\n")[0], index.replace(store.sessionHash, "abcdef0123456789"),
    index + " ".repeat(262_145 - index.length), index.repeat(251), index + "{"]) {
    writeFileSync(store.indexPath, contents);
    expect(store.readPageSet(descriptor)).toEqual({ ok: false, reason: expect.any(String) });
  }
  const target = join(dir, "other");
  writeFileSync(target, index);
  rmSync(store.indexPath);
  symlinkSync(target, store.indexPath);
  expect(store.readPageSet(descriptor)).toEqual({ ok: false, reason: "unsafe-path" });
});

test("rejects extra hard links and directory junctions even to valid pages", () => {
  const dir = tempDir(), store = storeAt(dir), descriptor = pair(store);
  const target = join(dir, "alias");
  linkSync(join(store.pagesDir, `${digest(second)}.png`), target);
  expect(store.readPageSet(descriptor)).toEqual({ ok: false, reason: "unsafe-path" });
  rmSync(target);
  renameSync(store.pagesDir, target);
  symlinkSync(target, store.pagesDir, "junction");
  expect(store.readPageSet(descriptor)).toEqual({ ok: false, reason: "unsafe-path" });
  expect(store.writePage(first)).toEqual({ ok: false, reason: "unsafe-path" });
});

test("a direct page symlink is never trusted on read or deduplication", () => {
  const dir = tempDir(), store = storeAt(dir), descriptor = pair(store);
  const path = join(store.pagesDir, `${digest(second)}.png`), outside = join(dir, "outside.png");
  renameSync(path, outside);
  symlinkSync(outside, path);
  expect(store.readPageSet(descriptor)).toEqual({ ok: false, reason: "unsafe-path" });
  expect(store.writePage(second)).toEqual({ ok: false, reason: "unsafe-path" });
  expect(readFileSync(outside)).toEqual(second);
});

test("14-day sibling GC preserves active, locked, future and junction targets; throttle survives reload", () => {
  const dir = tempDir(), store = storeAt(dir);
  const day = 86_400_000, nowMs = Date.UTC(2026, 11, 30), old = new Date(nowMs - 15 * day);
  const expired = storeAt(dir, "expired"), locked = storeAt(dir, "locked"), future = storeAt(dir, "future");
  const recent = storeAt(dir, "recent"), alias = storeAt(dir, "alias"), outside = join(dir, "external");
  for (const path of [store.sessionDir, expired.sessionDir, locked.sessionDir, future.sessionDir, recent.sessionDir, outside]) {
    mkdirSync(path, { recursive: true });
  }
  symlinkSync(outside, alias.sessionDir, "junction");
  writeFileSync(locked.lockPath, "");
  for (const path of [store.sessionDir, expired.sessionDir, locked.sessionDir, outside]) utimesSync(path, old, old);
  utimesSync(future.sessionDir, old, new Date(nowMs + day));
  utimesSync(recent.sessionDir, old, new Date(nowMs - 13.5 * day));
  expect(store.gcSiblingSessions({ nowMs })).toEqual([expired.sessionHash]);
  expect(existsSync(expired.sessionDir)).toBe(false);
  expect(storeAt(dir).gcSiblingSessions({ nowMs: nowMs + day - 1 })).toEqual([]);
  expect(existsSync(recent.sessionDir)).toBe(true);
  expect(store.gcSiblingSessions({ nowMs: nowMs + day })).toEqual([recent.sessionHash]);
  for (const path of [store.sessionDir, locked.lockPath, future.sessionDir, alias.sessionDir, outside]) {
    expect(existsSync(path)).toBe(true);
  }
});
