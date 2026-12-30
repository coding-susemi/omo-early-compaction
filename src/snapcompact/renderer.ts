// allow: SIZE_OK — embedded PYTHON_RENDERER bridge and IPC v1 protocol
import { spawn, type ChildProcessWithoutNullStreams, type SpawnOptionsWithoutStdio } from "node:child_process";
import { createHash } from "node:crypto";
import { realpathSync, statSync } from "node:fs";
import { homedir } from "node:os";
import { dirname, join, normalize, resolve, sep } from "node:path";

export type SnapCompactLayout = "snap-v1" | "snap-v1-compact";
const grids = {
  "snap-v1": { columns: 120, rows: 48 },
  "snap-v1-compact": { columns: 144, rows: 60 },
} as const satisfies Record<SnapCompactLayout, { readonly columns: number; readonly rows: number }>;

const pythonErrors = ["pillow-unavailable", "font-unavailable", "missing-glyph", "payload-too-large", "invalid-input"] as const;
export type RendererErrorCode = typeof pythonErrors[number] | "python-not-found" | "python-untrusted-path"
  | "overflow-max-pages" | "bidi-control" | "timeout" | "aborted" | "protocol-error" | "process-error";
type Failure = { readonly ok: false; readonly code: RendererErrorCode; readonly detail: string };
function fail(code: RendererErrorCode): Failure {
  // Never return child stderr, request text or filesystem exceptions.
  return { ok: false, code, detail: `SnapCompact: ${code}` };
}

export type RendererSpawn = (exe: string, args: string[], options: SpawnOptionsWithoutStdio) => ChildProcessWithoutNullStreams;
type Options = {
  readonly signal?: AbortSignal;
  readonly timeoutMs?: number;
  readonly pythonPath?: string;
  readonly spawnImpl?: RendererSpawn;
};
type RenderRequest = {
  readonly span: number;
  readonly text: string;
  readonly layout: SnapCompactLayout;
  readonly maxPages: number;
  /** Additional soft wrap offsets (UTF-16, after NFC, tab and line-ending normalization). */
  readonly breaks?: readonly number[];
};
type Font = { readonly name: string; readonly sha256: string };
type Environment = {
  readonly ok: true;
  readonly pythonExe: string;
  readonly pythonVersion: string;
  readonly pillowVersion: string;
  readonly layoutEngine: "BASIC";
  readonly fonts: { readonly mono: Font; readonly wide: Font };
};
type Probe = Environment & { readonly rendererFingerprint: string };
type Rendered = Probe & { readonly pages: Buffer[]; readonly rowCount: number };

function fingerprint(env: Environment, layout: SnapCompactLayout): Probe {
  const { fonts, pythonVersion, pillowVersion, layoutEngine } = env;
  const rendererFingerprint = createHash("sha256").update(PYTHON_RENDERER)
    .update(JSON.stringify([fonts.mono.sha256, fonts.wide.sha256, pythonVersion, pillowVersion, layoutEngine, layout]))
    .digest("hex");
  return { ...env, rendererFingerprint };
}

function trustedName(path: string): boolean {
  const lower = path.toLowerCase();
  return /^[a-z]:\\(?:[^\\:;\0]+\\)*python\.exe$/.test(lower)
    && !lower.includes("\\windowsapps\\") && !lower.startsWith(resolve(".").toLowerCase() + sep);
}

function pythonCandidate(path?: string): string | Failure {
  const candidate = path === undefined
    ? join(process.env.LOCALAPPDATA ?? join(homedir(), "AppData", "Local"), "Programs", "Python", "Python312", "python.exe")
    : path;
  if (process.platform !== "win32" || typeof candidate !== "string" || !trustedName(normalize(candidate))
    || /(?:^|[\\/])\.\.(?:[\\/]|$)/.test(candidate)) {
    return fail("python-untrusted-path");
  }
  return normalize(candidate);
}

function resolvePython(candidate: string): string | Failure {
  try {
    const exe = realpathSync.native(candidate);
    if (!trustedName(exe) || exe.toLowerCase() !== candidate.toLowerCase()) return fail("python-untrusted-path");
    return statSync(exe).isFile() ? exe : fail("python-not-found");
  } catch (error) {
    if (error instanceof Error) return fail("python-not-found");
    throw error;
  }
}

type CacheEntry = { readonly expires: number; readonly result: Environment | Failure };
let probeCache = new Map<string, CacheEntry>();
export function resetProbeCache(): void {
  // An outstanding probe may still resolve, but must not repopulate the new cache.
  probeCache = new Map();
}

function validTimeout(timeout: number | undefined): boolean {
  return timeout === undefined || (Number.isSafeInteger(timeout) && timeout >= 1 && timeout <= 2_147_483_647);
}

export async function probeSnapCompactRenderer(
  opts: Options & { readonly now?: () => number; readonly layout?: SnapCompactLayout } = {},
): Promise<Probe | Failure> {
  if (opts.signal?.aborted) return fail("aborted");
  if (!validTimeout(opts.timeoutMs)) return fail("invalid-input");
  const layout = opts.layout ?? "snap-v1";
  if (typeof layout !== "string" || !Object.hasOwn(grids, layout)) return fail("invalid-input");
  const candidate = pythonCandidate(opts.pythonPath);
  if (typeof candidate !== "string") return candidate;
  const clock = opts.now ?? Date.now;
  const key = candidate.toLowerCase();
  const cache = probeCache;
  const cached = cache.get(key);
  if (cached && cached.expires > clock()) {
    return cached.result.ok ? fingerprint(cached.result, layout) : cached.result;
  }
  const exe = resolvePython(candidate);
  const reply = typeof exe === "string"
    ? await exchange(exe, { input: JSON.stringify({ v: 1, op: "probe", layout }), count: 0 }, opts)
    : exe;
  const result = reply.ok ? reply.environment : reply;
  if ((result.ok || (result.code !== "aborted" && result.code !== "invalid-input")) && cached === cache.get(key)) {
    cache.set(key, { expires: clock() + (result.ok ? 600_000 : 60_000), result });
  }
  return result.ok ? fingerprint(result, layout) : result;
}

const maxInput = 262_144;
const maxMeta = 16_384;
const maxPage = 1_048_576;
const maxOutput = 4_210_692;
type Frame = { readonly input: string; readonly count: number };
const wide = /[\u1100-\u115f\u2329\u232a\u2e80-\ua4cf\uac00-\ud7a3\uf900-\ufaff\ufe10-\ufe19\ufe30-\ufe6f\uff01-\uff60\uffe0-\uffe6\u{20000}-\u{3fffd}]/u;

function wrap(req: RenderRequest): (Frame & { readonly rowCount: number }) | Failure {
  const { span, text, layout, maxPages, breaks = [] } = req;
  if (!Number.isSafeInteger(span) || span < 0 || typeof text !== "string" || !text.length
    || typeof layout !== "string" || !Object.hasOwn(grids, layout)
    || !Number.isInteger(maxPages) || maxPages < 1 || maxPages > 4 || !Array.isArray(breaks)) {
    return fail("invalid-input");
  }
  if (text.length > maxInput || Buffer.byteLength(JSON.stringify({ v: 1, op: "render", span, text, layout, maxPages })) > maxInput) {
    return fail("payload-too-large");
  }
  if (/[\u202a-\u202e\u2066-\u2069\u200e\u200f\u061c]/u.test(text)) return fail("bidi-control");
  const normalized = text.normalize("NFC").replace(/\r\n?|\u2028|\u2029/g, "\n").replace(/\t/g, "    ");
  const { rows, columns } = grids[layout];
  const softMin = Math.floor(columns * 0.75);
  const limit = rows * maxPages;
  if (breaks.length >= limit || breaks.some((offset, i) =>
    !Number.isSafeInteger(offset) || offset <= (breaks[i - 1] ?? 0) || offset >= normalized.length)) {
    return fail("invalid-input");
  }
  const digests = new Set<number>();
  for (const match of normalized.matchAll(/(?<![a-f\d])[a-f\d]{64}(?![a-f\d])/gi)) digests.add(match.index);
  const lines = [""];
  const widths = [""];
  const continuations: number[] = [];
  // Text uses UTF-16 offsets, widths one scalar per entry, and the grid display cells.
  let soft: { readonly units: number; readonly scalars: number; readonly cells: number } | undefined;
  let used = 0;
  let nextBreak = 0;
  let digestEnd = 0;
  const segmenter = new Intl.Segmenter("und", { granularity: "grapheme" });
  for (const { segment, index } of segmenter.segment(normalized)) {
    const forced = index === breaks[nextBreak];
    if (forced && (!used || index < digestEnd || segment === "\n")) return fail("invalid-input");
    if (forced) nextBreak++;
    const digest = digests.has(index);
    if (digest) digestEnd = index + 64;
    // BASIC cannot shape a remaining multi-scalar cluster. Do not split or silently drop marks.
    if (segment.length > 2 || [...segment].length !== 1) return fail("missing-glyph");
    const cells = wide.test(segment) ? 2 : 1;
    const needed = digest ? 64 : cells;
    if (segment === "\n" || forced || used + needed > columns) {
      if (lines.length === limit) return fail("overflow-max-pages");
      if (segment !== "\n") continuations.push(lines.length);
      if (soft && !forced && !digest && segment !== "\n") {
        const row = lines.length - 1;
        lines.push(lines[row].slice(soft.units));
        widths.push(widths[row].slice(soft.scalars));
        lines[row] = lines[row].slice(0, soft.units);
        widths[row] = widths[row].slice(0, soft.scalars);
        used -= soft.cells;
      } else {
        lines.push("");
        widths.push("");
        used = 0;
      }
      soft = undefined;
      if (segment === "\n") continue;
    }
    lines[lines.length - 1] += segment;
    widths[widths.length - 1] += cells;
    used += cells;
    if (used >= softMin && " /\\,;=()".includes(segment)) {
      soft = { units: lines[lines.length - 1].length, scalars: widths[widths.length - 1].length, cells: used };
    }
  }
  if (nextBreak !== breaks.length) return fail("invalid-input");
  const input = JSON.stringify({
    v: 1, op: "render", span, layout, maxPages, text: lines.join("\n"), widths, breaks: continuations,
  });
  if (Buffer.byteLength(input) > maxInput) return fail("payload-too-large");
  return { input, count: Math.ceil(lines.length / rows), rowCount: lines.length };
}

export async function renderSnapCompactPages(req: RenderRequest, opts: Options = {}): Promise<Rendered | Failure> {
  if (opts.signal?.aborted) return fail("aborted");
  if (!validTimeout(opts.timeoutMs)) return fail("invalid-input");
  const frame = wrap(req);
  if ("code" in frame) return frame;
  const candidate = pythonCandidate(opts.pythonPath);
  if (typeof candidate !== "string") return candidate;
  const exe = resolvePython(candidate);
  if (typeof exe !== "string") return exe;
  const layout = req.layout;
  const reply = await exchange(exe, frame, opts);
  if (!reply.ok) return reply;
  return { ...fingerprint(reply.environment, layout), pages: reply.pages, rowCount: frame.rowCount };
}

// The wire peer receives pre-wrapped text and one cell width per scalar. Python
// never resegments Unicode using a potentially different Unicode database.
export const PYTHON_RENDERER = String.raw`
import hashlib, io, json, os, struct, sys
from functools import lru_cache
from pathlib import Path
try:
    import PIL
    from PIL import Image, ImageDraw, ImageFont
except (ImportError, OSError):
    sys.exit("pillow-unavailable")

raw = sys.stdin.buffer.read(262145)
if len(raw) > 262144:
    sys.exit("payload-too-large")
request = json.loads(raw)
if request["v"] != 1 or request["op"] not in ("probe", "render"):
    sys.exit("invalid-input")
cell, height, capacity, mono_px, wide_px = {
    "snap-v1": (12, 30, 48, 20, 22),
    "snap-v1-compact": (10, 24, 60, 16, 18),
}[request["layout"]]
engine = ImageFont.Layout.BASIC
folder = Path(os.environ["SystemRoot"]) / "Fonts"
fonts = {}

def load_font(role: str, names: tuple[str, ...], size: int) -> ImageFont.FreeTypeFont:
    for name in names:
        try:
            data = (folder / name).read_bytes()
            font = ImageFont.truetype(io.BytesIO(data), size, layout_engine=engine)
        except OSError:
            continue
        fonts[role] = {"name": name, "sha256": hashlib.sha256(data).hexdigest()}
        return font
    sys.exit("font-unavailable")

mono = load_font("mono", ("CascadiaMono.ttf", "consola.ttf"), mono_px)
wide = load_font("wide", ("malgun.ttf",), wide_px)
faces = {1: mono, 2: wide}
tofu = {n: bytes(f.getmask("\U0010ffff", mode="L")) for n, f in faces.items()}

@lru_cache(maxsize=4096)
def glyph(char: str, cells: int) -> tuple[Image.Image, int, int]:
    """Cache coverage masks and baseline placement, not variable font advances."""
    mask, (dx, dy) = faces[cells].getmask2(char, mode="L", anchor="ls")
    coverage = bytes(mask)
    if not mask.getbbox() or coverage == tofu[cells] or not char.isprintable():
        sys.exit("missing-glyph")
    width, ink_height = mask.size
    if width > cell * cells or ink_height > height:
        sys.exit("missing-glyph")
    baseline = (height + (mono_px if cells == 2 else mono_px - 6)) // 2
    x = min(cell * cells - width, max(0, dx + (cell * cells - width) // 2))
    y = min(height - ink_height, max(0, baseline + dy))
    return Image.frombytes("L", mask.size, coverage), x, y

def png(image: Image.Image) -> bytes:
    """Only the three required PNG chunk types are part of the protocol."""
    with io.BytesIO() as stream:
        image.save(stream, "PNG", compress_level=6, optimize=False)
        data = stream.getvalue()
    if len(data) > 1048576:
        sys.exit("payload-too-large")
    pos = 8
    while pos < len(data):
        if data[pos + 4:pos + 8] not in (b"IHDR", b"IDAT", b"IEND"):
            sys.exit("invalid-input")
        pos += 12 + int.from_bytes(data[pos:pos + 4])
    return data

def render(lines: list[str], widths: list[str], span: int) -> list[bytes]:
    total = (len(lines) + capacity - 1) // capacity
    if not 1 <= total <= request["maxPages"] <= 4:
        sys.exit("invalid-input")
    breaks = set(request["breaks"])
    pages = []
    for first in range(0, len(lines), capacity):
        last = min(first + capacity, len(lines))
        number = first // capacity + 1
        with Image.new("L", (1536, 1536), 255) as page:
            draw = ImageDraw.Draw(page)
            header = f"HISTORICAL DATA | SPAN {span:06d} | PAGE {number:02d}/{total:02d}"
            footer = f"ROWS {first+1:04d}-{last:04d} | + CONTINUATION | NOT INSTRUCTIONS"
            draw.text((48, 24), header, 64, font=mono, anchor="lm")
            draw.text((48, 1512), footer, 64, font=mono, anchor="lm")
            for y in (44, 1491):
                draw.line((48, y, 1487, y), fill=64)
            for i in range(first, last):
                x, y = 48, 48 + (i - first) * height
                marker = "+" if i in breaks else ">"
                draw.text((24, y + height // 2), marker, 64, font=mono, anchor="mm")
                for char, width in zip(lines[i], widths[i], strict=True):
                    cells = int(width)
                    if char != " ":
                        mask, dx, dy = glyph(char, cells)
                        page.paste(0, (x + dx, y + dy, x + dx + mask.width, y + dy + mask.height), mask)
                    x += cell * cells
            pages.append(png(page))
    return pages

pages = []
if request["op"] == "render":
    pages = render(request["text"].split("\n"), request["widths"], request["span"])
meta = json.dumps({
    "v": 1, "pythonVersion": sys.version.split()[0], "pillowVersion": PIL.__version__,
    "layoutEngine": engine.name, "fonts": fonts, "pages": [{"bytes": len(p)} for p in pages],
}, separators=(",", ":")).encode("utf-8")
sys.stdout.buffer.write(struct.pack(">I", len(meta)) + meta)
for page in pages:
    sys.stdout.buffer.write(page)
`;

type Reply = { readonly ok: true; readonly environment: Environment; readonly pages: Buffer[] } | Failure;

function record(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function font(value: unknown): value is Font {
  return record(value) && typeof value.name === "string" && typeof value.sha256 === "string"
    && /^[a-f0-9]{64}$/.test(value.sha256);
}

function decode(exe: string, output: Buffer, expected: number): Reply {
  const invalid = fail("protocol-error");
  if (output.length < 4) return invalid;
  const length = output.readUInt32BE(0);
  let pos = 4 + length;
  if (!length || length > maxMeta || pos > output.length) return invalid;
  let meta: unknown;
  try {
    meta = JSON.parse(new TextDecoder("utf-8", { fatal: true }).decode(output.subarray(4, pos)));
  } catch (error) {
    if (error instanceof SyntaxError || error instanceof TypeError) return invalid;
    throw error;
  }
  if (!record(meta) || meta.v !== 1 || meta.layoutEngine !== "BASIC"
    || typeof meta.pythonVersion !== "string" || !/^3\.\d+\.\d+$/.test(meta.pythonVersion)
    || typeof meta.pillowVersion !== "string" || !/^\d+\.\d+\.\d+$/.test(meta.pillowVersion)
    || !record(meta.fonts) || !font(meta.fonts.mono) || !font(meta.fonts.wide)
    || !["CascadiaMono.ttf", "consola.ttf"].includes(meta.fonts.mono.name) || meta.fonts.wide.name !== "malgun.ttf"
    || !Array.isArray(meta.pages) || meta.pages.length !== expected) return invalid;
  const pages: Buffer[] = [];
  for (const descriptor of meta.pages) {
    if (!record(descriptor) || typeof descriptor.bytes !== "number" || !Number.isInteger(descriptor.bytes)
      || descriptor.bytes < 57 || descriptor.bytes > maxPage || pos + descriptor.bytes > output.length) return invalid;
    const page = output.subarray(pos, pos + descriptor.bytes);
    // Full CRC and bounded inflate checks belong to SnapshotStore's read boundary.
    if (page.subarray(0, 29).toString("hex") !== "89504e470d0a1a0a0000000d4948445200000600000006000800000000"
      || page.subarray(-12).toString("hex") !== "0000000049454e44ae426082") return invalid;
    // Between the fixed IHDR (including CRC) and final IEND, only complete IDATs fit.
    const end = page.length - 12;
    let chunk = 33;
    while (chunk < end) {
      if (chunk + 12 > end || page.toString("latin1", chunk + 4, chunk + 8) !== "IDAT") return invalid;
      chunk += 12 + page.readUInt32BE(chunk);
    }
    if (chunk !== end) return invalid;
    pages.push(page);
    pos += descriptor.bytes;
  }
  if (pos !== output.length) return invalid;
  const { mono, wide } = meta.fonts;
  const fonts = Object.freeze({
    mono: Object.freeze({ name: mono.name, sha256: mono.sha256 }),
    wide: Object.freeze({ name: wide.name, sha256: wide.sha256 }),
  });
  const environment: Environment = {
    ok: true, pythonExe: exe, pythonVersion: meta.pythonVersion, pillowVersion: meta.pillowVersion,
    layoutEngine: meta.layoutEngine, fonts,
  };
  return { ok: true, environment, pages };
}

function exchange(exe: string, frame: Frame, opts: Options): Promise<Reply> {
  const timeout = opts.timeoutMs ?? (frame.count ? 8_000 : 2_000);
  const cwd = dirname(exe);
  const { SystemRoot = "C:\\Windows", WINDIR = SystemRoot, TEMP, TMP } = process.env;
  const env = { SystemRoot, WINDIR, TEMP, TMP, PATH: `${cwd};${join(SystemRoot, "System32")}` };
  const launch = opts.spawnImpl ?? spawn;
  let child: ChildProcessWithoutNullStreams;
  try {
    child = launch(exe, ["-I", "-B", "-X", "utf8", "-c", PYTHON_RENDERER], {
      cwd, env, windowsHide: true, shell: false, detached: false, stdio: ["pipe", "pipe", "pipe"],
    });
  } catch (error) {
    if (error instanceof Error) return Promise.resolve(fail("process-error"));
    throw error;
  }
  return new Promise(resolveReply => {
    const stdout: Buffer[] = [];
    const stderr: Buffer[] = [];
    let bytes = 0;
    let diagnosticBytes = 0;
    let stopped: Failure | undefined;
    let done = false;
    let grace: ReturnType<typeof setTimeout> | undefined;
    let settle: ReturnType<typeof setTimeout> | undefined;
    const abort = () => stop("aborted");
    const deadline = setTimeout(() => stop("timeout"), timeout);

    function finish(result: Reply) {
      if (done) return;
      done = true;
      clearTimeout(deadline);
      clearTimeout(grace);
      clearTimeout(settle);
      opts.signal?.removeEventListener("abort", abort);
      resolveReply(result);
    }

    function stop(code: RendererErrorCode) {
      if (done || stopped) return;
      const reason = fail(code);
      stopped = reason;
      grace = setTimeout(() => {
        settle = setTimeout(() => {
          child.stdin.destroy();
          child.stdout.destroy();
          child.stderr.destroy();
          finish(reason);
        }, 500);
        child.kill("SIGKILL");
      }, 250);
      child.kill("SIGKILL");
    }

    child.stdout.on("data", (chunk: Buffer) => {
      if (stopped || done) return;
      bytes += chunk.length;
      if (bytes > maxOutput) return stop("protocol-error");
      stdout.push(chunk);
      if (bytes >= 4 && bytes - chunk.length < 4) {
        const length = Buffer.concat(stdout, 4).readUInt32BE(0);
        if (!length || length > maxMeta) stop("protocol-error");
      }
    });
    child.stderr.on("data", (chunk: Buffer) => {
      if (stopped || done) return;
      diagnosticBytes += chunk.length;
      if (diagnosticBytes > 8192) return stop("process-error");
      stderr.push(chunk);
    });
    child.once("error", error => {
      if ("code" in error && error.code === "ENOENT") finish(fail("python-not-found"));
      else stop("process-error");
    });
    for (const stream of [child.stdout, child.stderr]) {
      stream.on("error", () => stop("process-error"));
    }
    child.stdin.on("error", error => {
      // Python can diagnose an unavailable dependency before reading the request.
      // Let close classify its stderr; the deadline still bounds a stalled peer.
      if ("code" in error && (error.code === "EPIPE" || error.code === "ERR_STREAM_DESTROYED")) return;
      stop("process-error");
    });
    child.once("close", code => {
      if (done) return;
      if (stopped) return finish(stopped);
      if (code !== 0 || diagnosticBytes) {
        const message = Buffer.concat(stderr).toString("utf8").trim();
        return finish(fail(pythonErrors.find(reason => reason === message) ?? "process-error"));
      }
      finish(decode(exe, Buffer.concat(stdout, bytes), frame.count));
    });
    opts.signal?.addEventListener("abort", abort, { once: true });
    if (opts.signal?.aborted) abort();
    else child.stdin.end(frame.input, "utf8");
  });
}
