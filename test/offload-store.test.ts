import { afterEach, describe, expect, test } from "bun:test";
import { mkdtempSync, readFileSync, rmSync, symlinkSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import {
  DEFAULT_MAX_BLOB_BYTES,
  OffloadStore,
  containsSecret,
  redactSecrets,
} from "../src/offload-store";

const dirs: string[] = [];
function tempDir(): string {
  const dir = mkdtempSync(join(tmpdir(), "ec-offload-test-"));
  dirs.push(dir);
  return dir;
}

afterEach(() => {
  while (dirs.length > 0) rmSync(dirs.pop()!, { recursive: true, force: true });
});

describe("OffloadStore", () => {
  test("writes obs and cliff blobs atomically, deduplicates by sha256, and reloads across restart", () => {
    const dir = tempDir();
    const store = new OffloadStore({ agentDir: dir, sessionId: "sess-a" });
    const a1 = store.write("obs", "log output one", { tool: "bash", isError: false });
    const a2 = store.write("obs", "log output one", { tool: "bash", isError: false });
    const b = store.write("obs", "log output two", { tool: "read" });
    const c = store.write("cliff", "archived leaf", { tool: "cliff" });
    expect(a1.ok && a2.ok && b.ok && c.ok).toBe(true);
    if (!a1.ok || !a2.ok || !b.ok || !c.ok) return;
    expect(a2.deduplicated).toBe(true);
    expect(a2.handle).toBe(a1.handle);
    expect(c.handle.startsWith("cliff_")).toBe(true);

    const reloaded = new OffloadStore({ agentDir: dir, sessionId: "sess-a" });
    const readBack = reloaded.read(a1.handle);
    expect(readBack.ok).toBe(true);
    if (!readBack.ok) return;
    expect(readBack.text).toBe("log output one");
    expect(readBack.entry.sha256).toBe(a1.sha256);
  });

  test("redacts extended secrets and fails closed when residual secret survives", () => {
    const dir = tempDir();
    const jwt = "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.SflKxwRJSMeKKF2QT4fwpMeJf36POk6yJV_adQssw5c";
    const gh = `gho_${"A1b2C3d4E5".repeat(3)}`;
    const npm = `npm_${"Z9y8X7w6V5".repeat(3)}`;
    const uri = "postgres://admin:supersecret@db.local:5432/app";
    const basic = "Authorization: Basic dXNlcjpwYXNzd29yZA==";
    const aws = "AWS_SECRET_ACCESS_KEY=wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY";
    for (const sample of [jwt, gh, npm, uri, basic, aws]) {
      expect(containsSecret(sample)).toBe(true);
      expect(containsSecret(redactSecrets(sample))).toBe(false);
    }

    const failClosed = new OffloadStore({
      agentDir: dir,
      sessionId: "sess-fail",
      detector: (text) => text.includes("FORCE_RESIDUAL_CANARY"),
    });
    const res = failClosed.write("obs", "payload with FORCE_RESIDUAL_CANARY");
    expect(res).toEqual({ ok: false, reason: "redaction-residual-secret" });
    expect(failClosed.entries()).toHaveLength(0);
  });

  test("truncates >2MiB blobs, enforces session quotas, and GCs stale sibling dirs only", () => {
    const dir = tempDir();
    let nowMs = Date.parse("2026-12-20T00:00:00.000Z");
    const oldStore = new OffloadStore({ agentDir: dir, sessionId: "sess-old", now: () => nowMs });
    expect(oldStore.write("obs", "old data").ok).toBe(true);

    nowMs = Date.parse("2026-12-29T00:00:00.000Z");
    const store = new OffloadStore({
      agentDir: dir,
      sessionId: "sess-new",
      maxBlobBytes: 1_024,
      maxSessionBytes: 2_048,
      maxBlobs: 2,
      retentionDays: 5,
      now: () => nowMs,
    });
    const big = store.write("obs", "x".repeat(DEFAULT_MAX_BLOB_BYTES > 0 ? 3_000 : 3_000));
    expect(big.ok).toBe(true);
    if (!big.ok) return;
    expect(big.truncated).toBe(true);
    const readBig = store.read(big.handle);
    expect(readBig.ok && readBig.text.includes("[OFFLOAD TRUNCATED AT 2 MiB; original=3000 bytes]")).toBe(true);

    const second = store.write("obs", "second ok");
    expect(second.ok).toBe(true);
    expect(store.write("obs", "third over maxBlobs")).toEqual({ ok: false, reason: "quota-exceeded" });

    const removed = store.gc();
    expect(removed).toEqual([oldStore.sessionHash]);
    expect(store.read(big.handle).ok).toBe(true);
  });

  test("enforces 6-layer read security boundary against traversal, cross-session, symlink, and tamper", () => {
    const dir = tempDir();
    const s1 = new OffloadStore({ agentDir: dir, sessionId: "sess-1" });
    const s2 = new OffloadStore({ agentDir: dir, sessionId: "sess-2" });
    const w1 = s1.write("obs", "session 1 secret-free data");
    expect(w1.ok).toBe(true);
    if (!w1.ok) return;

    expect(s1.read("../meta.json")).toEqual({ ok: false, reason: "invalid-handle" });
    expect(s1.read("obs_0001_000000000000::DATA")).toEqual({ ok: false, reason: "invalid-handle" });
    expect(s2.read(w1.handle)).toEqual({ ok: false, reason: "unknown-handle" });

    // Tamper blob SHA-256
    const blobFile = join(s1.blobsDir, `${w1.handle}.txt`);
    const orig = readFileSync(blobFile, "utf8");
    writeFileSync(blobFile, `${orig}!`, "utf8");
    expect(s1.read(w1.handle)).toEqual({ ok: false, reason: "integrity-mismatch" });

    // Symlink replacement
    const outside = join(dir, "outside.txt");
    writeFileSync(outside, orig, "utf8");
    const w2 = s1.write("obs", "another blob");
    expect(w2.ok).toBe(true);
    if (!w2.ok) return;
    const symTarget = join(s1.blobsDir, `${w2.handle}.txt`);
    rmSync(symTarget, { force: true });
    symlinkSync(outside, symTarget);
    expect(s1.read(w2.handle)).toEqual({ ok: false, reason: "symlink-or-nonfile" });
  });
});
