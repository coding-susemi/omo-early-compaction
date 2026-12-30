import { afterEach, expect, test } from "bun:test";
import { spawn } from "node:child_process";
import { createHash } from "node:crypto";
import { join } from "node:path";
import { inflateSync } from "node:zlib";
import {
  PYTHON_RENDERER, probeSnapCompactRenderer, renderSnapCompactPages, resetProbeCache,
  type RendererSpawn,
} from "../src/snapcompact/renderer";

const digest = "0123456789abcdef".repeat(4);
const line = `const 결과 = "\\\\server\\공유\\code.ts"; // ${digest}`;
const request = { span: 42, text: line, layout: "snap-v1", maxPages: 4 } as const;
const rows = (n: number) => Array.from({ length: n }, (_, i) => `${i}: ${line}`).join("\n");

afterEach(() => resetProbeCache());

function checkPage(page: Buffer) {
  expect(page.length).toBeLessThanOrEqual(1_048_576);
  expect(page.subarray(0, 8).toString("hex")).toBe("89504e470d0a1a0a");
  expect([page.readUInt32BE(16), page.readUInt32BE(20), ...page.subarray(24, 29)])
    .toEqual([1536, 1536, 8, 0, 0, 0, 0]);
  let offset = 8;
  const chunks: string[] = [];
  const data: Buffer[] = [];
  while (offset < page.length) {
    const size = page.readUInt32BE(offset);
    const tag = page.toString("latin1", offset + 4, offset + 8);
    chunks.push(tag);
    if (tag === "IDAT") data.push(page.subarray(offset + 8, offset + size + 8));
    offset += size + 12;
  }
  expect(offset).toBe(page.length);
  expect(chunks.join("")).toMatch(/^IHDR(?:IDAT)+IEND$/);
  expect(inflateSync(Buffer.concat(data))).toHaveLength(1537 * 1536);
  return createHash("sha256").update(page).digest("hex");
}

test("three fresh hidden processes per preset produce identical grayscale PNGs and layout-bound fingerprints", async () => {
  const pids = new Set<number | undefined>();
  const launch: RendererSpawn = (exe, args, opts) => {
    expect(opts).toMatchObject({ windowsHide: true, shell: false, detached: false });
    expect(Object.keys(opts.env ?? {}).sort()).toEqual(["PATH", "SystemRoot", "TEMP", "TMP", "WINDIR"]);
    expect(args).toEqual(["-I", "-B", "-X", "utf8", "-c", PYTHON_RENDERER]);
    const child = spawn(exe, args, opts);
    pids.add(child.pid);
    return child;
  };
  expect(PYTHON_RENDERER.length).toBeLessThanOrEqual(24_000);
  const fingerprints = new Set<string>();
  for (const layout of ["snap-v1", "snap-v1-compact"] as const) {
    const probe = await probeSnapCompactRenderer({ layout });
    if (!probe.ok) throw new Error(probe.code);
    expect(probe.rendererFingerprint).toMatch(/^[a-f0-9]{64}$/);
    fingerprints.add(probe.rendererFingerprint);
    const runs = new Set<string>();
    for (let i = 0; i < 3; i++) {
      const result = await renderSnapCompactPages({ ...request, layout, text: rows(60) }, { spawnImpl: launch });
      if (!result.ok) throw new Error(result.code);
      expect(result.rendererFingerprint).toBe(probe.rendererFingerprint);
      expect(result.rowCount).toBe(60);
      expect(result.pages).toHaveLength(layout === "snap-v1" ? 2 : 1);
      runs.add(result.pages.map(checkPage).join(":"));
    }
    expect(runs.size).toBe(1);
  }
  expect(pids.size).toBe(6);
  expect(fingerprints.size).toBe(2);
}, 30_000);

test("four full pages fit and the next row fails before spawning", async () => {
  const full = await renderSnapCompactPages({ ...request, text: rows(192) });
  if (!full.ok) throw new Error(full.code);
  expect(full.pages).toHaveLength(4);
  expect(full.rowCount).toBe(192);
  const overflow = await renderSnapCompactPages({ ...request, text: rows(193) }, { pythonPath: "py.exe" });
  expect(overflow).toMatchObject({ ok: false, code: "overflow-max-pages" });
});

test("digest spanning the right edge stays whole, Hangul takes two cells and CRLF is one break", async () => {
  const text = "한".repeat(30) + " " + digest + "x".repeat(57) + "\r\n" + "가".repeat(61);
  const result = await renderSnapCompactPages({ ...request, text });
  expect(result).toMatchObject({ ok: true, rowCount: 5 });
});

test("explicit soft breaks apply at grapheme boundaries", async () => {
  const result = await renderSnapCompactPages({ ...request, text: "가나다", breaks: [1, 2] });
  expect(result).toMatchObject({ ok: true, rowCount: 3 });
});

test.each(["snap-v1", "snap-v1-compact"] as const)("%s wraps at the last clean cell and before a crossing digest", async layout => {
  const prefix = "한".repeat(layout === "snap-v1" ? 45 : 54) + " x/";
  const first = prefix + "identifier".repeat(4) + "\n";
  const lead = "x".repeat(87) + "=key:";
  const input = { ...request, layout, text: first + lead + digest };
  const expected = await renderSnapCompactPages({ ...input, breaks: [prefix.length, first.length + lead.length] });
  const automatic = await renderSnapCompactPages(input);
  if (!expected.ok) throw new Error(expected.code);
  if (!automatic.ok) throw new Error(automatic.code);
  expect(automatic.rowCount).toBe(4);
  expect(automatic.pages[0].equals(expected.pages[0])).toBe(true);
});

test("invalid inputs and bidi controls never reach Python", async () => {
  const invalid = [
    { span: -1 }, { span: Number.MAX_SAFE_INTEGER + 1 }, { maxPages: 1.5 }, { maxPages: 5 },
    { maxPages: 0 }, { breaks: [7, 4] }, { breaks: [1], text: digest },
  ];
  for (const fields of invalid) {
    expect(await renderSnapCompactPages({ ...request, ...fields }, { pythonPath: "py.exe" }))
      .toMatchObject({ ok: false, code: "invalid-input" });
  }
  for (const control of "\u202a\u202b\u202c\u202d\u202e\u2066\u2067\u2068\u2069\u200e\u200f\u061c") {
    expect(await renderSnapCompactPages({ ...request, text: line + control }, { pythonPath: "py.exe" }))
      .toMatchObject({ ok: false, code: "bidi-control" });
  }
  expect(await renderSnapCompactPages({ ...request, text: "한".repeat(90_000) }))
    .toMatchObject({ ok: false, code: "payload-too-large" });
});

test.each(["\u{10ffff}", "\x0b", "\x0c"])("rejects unsupported or nonprintable glyph %j", async char => {
  const result = await renderSnapCompactPages({ ...request, text: "a" + char });
  expect(result.ok ? "rendered" : result.code).toBe("missing-glyph");
});

test("rejects relative, cwd, interpreter shims, Store aliases, and missing executables", async () => {
  for (const pythonPath of [
    "python.exe", join(process.cwd(), "python.exe"), "C:/tools/python.cmd", "C:/tools/python.bat",
    "C:/tools/python.ps1", "C:/Windows/py.exe", "C:/Microsoft/WindowsApps/python.exe",
  ]) {
    expect(await probeSnapCompactRenderer({ pythonPath })).toMatchObject({ ok: false, code: "python-untrusted-path" });
  }
  expect(await probeSnapCompactRenderer({ pythonPath: "C:/missing-task2-test/python.exe" }))
    .toMatchObject({ ok: false, code: "python-not-found" });
});

// Substitute only the wire peer; retain real Windows streams, exit/close ordering and termination.
function peer(code: string): RendererSpawn {
  return (exe, _, opts) => spawn(exe, ["-I", "-B", "-X", "utf8", "-c", `import sys\nsys.stdin.buffer.read()\n${code}`], opts);
}

test("malformed, oversized or incomplete frames fail despite exit zero", async () => {
  for (const code of [
    "print('ok')", "sys.stdout.buffer.write(bytes([0,0,0,8])+b'{}')",
    "sys.stdout.buffer.write(bytes([0,0,64,1]))", "sys.stdout.buffer.write(bytes([0,0,0,1,255]))",
    "sys.stdout.buffer.write(bytes([0,0,0,2])+b'{}'+bytes(4210687))",
  ]) {
    expect(await renderSnapCompactPages(request, { spawnImpl: peer(code) }))
      .toMatchObject({ ok: false, code: "protocol-error" });
  }
});

test("truncation or data after a valid page frame invalidates the entire response", async () => {
  const probe = await probeSnapCompactRenderer();
  if (!probe.ok) throw new Error(probe.code);
  const meta = JSON.stringify({ ...probe, v: 1, pages: [{ bytes: 57 }] });
  const header = Buffer.alloc(4);
  header.writeUInt32BE(Buffer.byteLength(meta));
  const partial = Buffer.concat([header, Buffer.from(meta), Buffer.alloc(56)]).toString("hex");
  expect(await renderSnapCompactPages(request, { spawnImpl: peer(`sys.stdout.buffer.write(bytes.fromhex('${partial}'))`) }))
    .toMatchObject({ ok: false, code: "protocol-error" });
  const trailing: RendererSpawn = (exe, args, opts) =>
    spawn(exe, [...args.slice(0, -1), PYTHON_RENDERER + "\nsys.stdout.buffer.write(b'x')"], opts);
  expect(await renderSnapCompactPages(request, { spawnImpl: trailing }))
    .toMatchObject({ ok: false, code: "protocol-error" });
});

test.each(["text", "duplicate-header", "premature-end", "truncated-chunk"])("refuses %s inside a framed PNG", async fault => {
  const probe = await probeSnapCompactRenderer();
  if (!probe.ok) throw new Error(probe.code);
  const spawnImpl = peer(`
import io, json, struct
from PIL import Image, PngImagePlugin
meta = json.loads(${JSON.stringify(JSON.stringify({ ...probe, v: 1 }))})
info = PngImagePlugin.PngInfo()
if '${fault}' == 'text': info.add_text("key", "extra")
buf = io.BytesIO()
Image.new("L", (1536, 1536)).save(buf, "PNG", pnginfo=info)
p = buf.getvalue()
extra = {"duplicate-header": p[8:33], "premature-end": p[-12:], "truncated-chunk": b"\\xff\\xff\\xff\\xffIDAT"}
p = p[:33] + extra.get('${fault}', b"") + p[33:]
meta["pages"] = [{"bytes": len(p)}]
m = json.dumps(meta).encode()
sys.stdout.buffer.write(struct.pack(">I", len(m)) + m + p)`);
  const result = await renderSnapCompactPages(request, { spawnImpl });
  expect(result.ok ? "rendered" : result.code).toBe("protocol-error");
});

test("early Python exit preserves the diagnostic despite an unread 192-row pipe", async () => {
  const text = Array(192).fill("é".repeat(120)).join("\n");
  const spawnImpl: RendererSpawn = (exe, _, opts) =>
    spawn(exe, ["-I", "-B", "-c", "import sys; sys.exit('pillow-unavailable')"], opts);
  expect(await renderSnapCompactPages({ ...request, text }, { spawnImpl }))
    .toMatchObject({ ok: false, code: "pillow-unavailable" });
});

test("stderr is bounded and never echoed", async () => {
  const result = await renderSnapCompactPages(request, { spawnImpl: peer("sys.stderr.write('SECRET'*2000)") });
  expect(result).toMatchObject({ ok: false, code: "process-error" });
  expect(JSON.stringify(result)).not.toContain("SECRET");
});

test("probe expires failures after one minute and successes after ten, independently by path", async () => {
  let time = 0;
  const now = () => time;
  const broken = { now, spawnImpl: peer("sys.exit('pillow-unavailable')") };
  const failure = { ok: false, code: "pillow-unavailable" };
  expect(await probeSnapCompactRenderer(broken)).toMatchObject(failure);
  time = 59_999;
  expect(await probeSnapCompactRenderer({ now })).toMatchObject(failure);
  time++;
  const fresh = await probeSnapCompactRenderer({ now });
  if (!fresh.ok) throw new Error(fresh.code);
  time += 599_999;
  expect(await probeSnapCompactRenderer({ ...broken, pythonPath: fresh.pythonExe })).toEqual(fresh);
  expect(await probeSnapCompactRenderer({ now, pythonPath: "C:/elsewhere/python.exe" }))
    .toMatchObject({ ok: false, code: "python-not-found" });
  time++;
  expect(await probeSnapCompactRenderer(broken)).toMatchObject(failure);
});

test("invalid timeouts neither poison nor bypass the probe cache", async () => {
  const invalid = { ok: false, code: "invalid-input" };
  expect(await probeSnapCompactRenderer({ timeoutMs: -1 })).toMatchObject(invalid);
  expect(await probeSnapCompactRenderer()).toMatchObject({ ok: true });
  expect(await probeSnapCompactRenderer({ timeoutMs: -1 })).toMatchObject(invalid);
  resetProbeCache();
  expect(await probeSnapCompactRenderer({ spawnImpl: peer("sys.exit('invalid-input')") })).toMatchObject(invalid);
  expect(await probeSnapCompactRenderer()).toMatchObject({ ok: true });
});

test("pre-abort wins before resolution", async () => {
  expect(await renderSnapCompactPages(request, { pythonPath: "py.exe", signal: AbortSignal.abort() }))
    .toMatchObject({ ok: false, code: "aborted" });
});

test("reset while a probe runs prevents a late failure poisoning the new cache", async () => {
  const stale = probeSnapCompactRenderer({ spawnImpl: peer("sys.exit('font-unavailable')") });
  resetProbeCache();
  expect(await stale).toMatchObject({ ok: false, code: "font-unavailable" });
  expect(await probeSnapCompactRenderer()).toMatchObject({ ok: true, layoutEngine: "BASIC" });
});

test.each(["timeout", "abort-at-spawn", "abort-in-flight"] as const)("%s reaps a blocked Python child before returning", async event => {
  const controller = new AbortController();
  let pid: number | undefined;
  const spawnImpl: RendererSpawn = (exe, args, opts) => {
    const child = peer("import threading\nthreading.Event().wait(5)")(exe, args, opts);
    pid = child.pid;
    if (event === "abort-at-spawn") controller.abort();
    if (event === "abort-in-flight") queueMicrotask(() => controller.abort());
    return child;
  };
  const result = await renderSnapCompactPages(request, { timeoutMs: 30, signal: controller.signal, spawnImpl });
  expect(result).toMatchObject({ ok: false, code: event === "timeout" ? "timeout" : "aborted" });
  if (!pid) throw new Error("Python not spawned");
  const childPid = pid;
  expect(() => process.kill(childPid, 0)).toThrow();
});
