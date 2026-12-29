import { afterEach, describe, expect, test } from "bun:test";
import { mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { createArchiveTools } from "../src/archive-tools";
import { OffloadStore } from "../src/offload-store";

const dirs: string[] = [];
afterEach(() => { while (dirs.length) rmSync(dirs.pop()!, { recursive: true, force: true }); });

describe("archive tools (ec_grep, ec_expand)", () => {
  test("exposes lazy read-only tools, enforces enable gate, and blocks path traversal", async () => {
    const dir = mkdtempSync(join(tmpdir(), "ec-arch-test-"));
    dirs.push(dir);
    let enabled = true;
    const [ecGrep, ecExpand] = createArchiveTools({ isEnabled: () => enabled });
    expect(ecGrep.exposure).toBe("search");
    expect(ecExpand.exposure).toBe("search");
    expect(ecGrep.annotations.readOnlyHint).toBe(true);
    expect(ecExpand.annotations.destructiveHint).toBe(false);

    const ctx = { agentDir: dir, sessionManager: { getSessionId: () => "sess-arch" } };
    const store = new OffloadStore({ agentDir: dir, sessionId: "sess-arch" });
    const written = store.write("obs", "line one\nNEEDLE target hit\nline three\nline four");
    expect(written.ok).toBe(true);
    if (!written.ok) return;

    const hit = await ecGrep.execute("tc1", { handle: written.handle, query: "needle", contextLines: 1 }, undefined, undefined, ctx);
    expect(hit.details.ok).toBe(true);
    expect(hit.content[0]!.text).toContain("NEEDLE target hit");

    const slice = await ecExpand.execute("tc2", { handle: written.handle, offset: 2, limit: 2 }, undefined, undefined, ctx);
    expect(slice.details.ok).toBe(true);
    expect(slice.content[0]!.text).toContain("2: NEEDLE target hit");

    const traversal = await ecGrep.execute("tc3", { handle: "../meta.json", query: "a" }, undefined, undefined, ctx);
    expect(traversal.details.ok).toBe(false);

    enabled = false;
    const disabled = await ecExpand.execute("tc4", { handle: written.handle }, undefined, undefined, ctx);
    expect(disabled.details).toEqual({ ok: false, reason: "archive-disabled" });
  });
});
