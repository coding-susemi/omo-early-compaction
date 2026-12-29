/**
 * Lazy read-only archive retrieval tools (`ec_grep`, `ec_expand`) backed by OffloadStore.
 * Strictly read-only, ReDoS-safe (literal or bounded substring match), and 6-layer secured.
 */
import { Type } from "@earendil-works/pi-ai";
import { OffloadStore } from "./offload-store";

const MAX_MATCHES = 20;
const MAX_RETURN_CHARS = 8_000;

export interface ArchiveToolsOptions {
  readonly isEnabled: () => boolean;
}

function makeDenied(reason: string) {
  return {
    content: [{ type: "text" as const, text: `error: ${reason}` }],
    details: { ok: false, reason },
  };
}

function searchLines(text: string, query: string, contextLines: number, maxMatches: number): string {
  const lines = text.split(/\r?\n/);
  const needle = query.toLowerCase();
  const hits: string[] = [];
  let matched = 0;
  for (let i = 0; i < lines.length && matched < maxMatches; i++) {
    if (!lines[i]!.toLowerCase().includes(needle)) continue;
    matched += 1;
    const from = Math.max(0, i - contextLines);
    const to = Math.min(lines.length, i + contextLines + 1);
    hits.push(`--- match ${matched} (line ${i + 1}) ---\n` + lines.slice(from, to).map((l, k) => `${from + k + 1}: ${l}`).join("\n"));
  }
  return hits.length > 0 ? hits.join("\n").slice(0, MAX_RETURN_CHARS) : "(no matches)";
}

export function createArchiveTools(options: ArchiveToolsOptions) {
  const permissionParser = (input: Record<string, unknown>) => [
    {
      permission: "early_compaction_read",
      patterns: [typeof input.handle === "string" ? input.handle : "*"],
      always: ["*"],
    },
  ];

  const ecGrep = {
    name: "ec_grep",
    label: "Archive Grep",
    description: "Search a compacted/offloaded obs_* or cliff_* archive handle in the current session (read-only literal substring search).",
    parameters: Type.Object({
      handle: Type.String({ description: "Offload handle (obs_* or cliff_*)." }),
      query: Type.String({ description: "Literal search text (case-insensitive)." }),
      contextLines: Type.Optional(Type.Integer({ minimum: 0, maximum: 5, description: "Context lines around each match." })),
      maxMatches: Type.Optional(Type.Integer({ minimum: 1, maximum: MAX_MATCHES, description: "Maximum matches to return." })),
    }),
    exposure: "search" as const,
    searchGroup: "early-compaction",
    searchKeywords: ["archive", "offload", "compaction", "grep", "obs", "cliff"],
    searchText: "Search offloaded compaction archives (obs_* and cliff_*) safely without re-running tools.",
    allowLazyActivation: true,
    workspaceEffect: "read" as const,
    sessionBound: true,
    annotations: { readOnlyHint: true, destructiveHint: false, idempotentHint: true, openWorldHint: false },
    permissionParser,
    async execute(_toolCallId: string, params: { handle: string; query: string; contextLines?: number; maxMatches?: number }, _signal: AbortSignal | undefined, _onUpdate: unknown, ctx: { agentDir: string; sessionManager: { getSessionId(): string } }) {
      if (!options.isEnabled()) return makeDenied("archive-disabled");
      if (!params.query || params.query.length > 200) return makeDenied("invalid-query");
      const store = new OffloadStore({ agentDir: ctx.agentDir, sessionId: ctx.sessionManager.getSessionId() });
      const loaded = store.read(params.handle);
      if (!loaded.ok) return makeDenied(loaded.reason);
      const output = searchLines(loaded.text, params.query, params.contextLines ?? 1, Math.min(MAX_MATCHES, params.maxMatches ?? 10));
      return { content: [{ type: "text" as const, text: output }], details: { ok: true, handle: params.handle } };
    },
  };

  const ecExpand = {
    name: "ec_expand",
    label: "Archive Expand",
    description: "Read a bounded line slice from a compacted/offloaded obs_* or cliff_* archive handle in the current session (read-only).",
    parameters: Type.Object({
      handle: Type.String({ description: "Offload handle (obs_* or cliff_*)." }),
      offset: Type.Optional(Type.Integer({ minimum: 1, description: "1-based start line." })),
      limit: Type.Optional(Type.Integer({ minimum: 1, maximum: 200, description: "Maximum lines to return." })),
    }),
    exposure: "search" as const,
    searchGroup: "early-compaction",
    searchKeywords: ["archive", "offload", "compaction", "expand", "obs", "cliff"],
    searchText: "Expand a line slice from an offloaded compaction archive handle.",
    allowLazyActivation: true,
    workspaceEffect: "read" as const,
    sessionBound: true,
    annotations: { readOnlyHint: true, destructiveHint: false, idempotentHint: true, openWorldHint: false },
    permissionParser,
    async execute(_toolCallId: string, params: { handle: string; offset?: number; limit?: number }, _signal: AbortSignal | undefined, _onUpdate: unknown, ctx: { agentDir: string; sessionManager: { getSessionId(): string } }) {
      if (!options.isEnabled()) return makeDenied("archive-disabled");
      const store = new OffloadStore({ agentDir: ctx.agentDir, sessionId: ctx.sessionManager.getSessionId() });
      const loaded = store.read(params.handle);
      if (!loaded.ok) return makeDenied(loaded.reason);
      const lines = loaded.text.split(/\r?\n/);
      const start = Math.max(0, (params.offset ?? 1) - 1);
      const end = Math.min(lines.length, start + Math.min(200, params.limit ?? 80));
      const slice = lines.slice(start, end).map((l, i) => `${start + i + 1}: ${l}`).join("\n").slice(0, MAX_RETURN_CHARS);
      return {
        content: [{ type: "text" as const, text: slice || "(empty range)" }],
        details: { ok: true, handle: params.handle, totalLines: lines.length, startLine: start + 1, endLine: end },
      };
    },
  };

  return [ecGrep, ecExpand] as const;
}
