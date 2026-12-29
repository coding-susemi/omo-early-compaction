import { NOTES_SECTION_TITLES, summaryTokens } from "./constants";
import type { VerbatimManifestV3 } from "./manifest-v3";
import { containsSecret, redactSecrets } from "./offload-store";

export const L3_BANNER =
  "[Deterministic Level-3 compaction fallback — use ec_grep/ec_expand on listed obs_* handles for verbatim tool outputs]";
export const MIN_L3_REPLACED_TOKENS = 64;
export const FULL_STRUCTURED_MIN_REPLACED_TOKENS = 320;

const REWRITE_SECTIONS = [
  "## 1. Goal",
  "## 2. Constraints & Preferences",
  "## 3. Progress",
  "## 4. Key Decisions",
  "## 5. Next Steps",
  "## 6. Critical Context",
  "## 7. Open Questions",
] as const;

export interface DeterministicFallbackInput {
  readonly kind: "notes" | "cliff-leaf" | "rewrite" | "rewrite-first" | "rewrite-consolidate";
  readonly replacedTokens: number;
  readonly inheritedTaskIntent?: string;
  readonly manifestV3?: VerbatimManifestV3;
  readonly lastAssistantSnippet?: string;
}

export type DeterministicFallbackResult =
  | { readonly ok: true; readonly summary: string; readonly regime: "full-structured" | "compact"; readonly tokens: number }
  | { readonly ok: false; readonly reason: "no-reduction" | "redaction-residual-secret" };

function clip(text: string, maxChars: number): string {
  const clean = redactSecrets(text).replace(/\s+/g, " ").trim();
  if (clean.length <= maxChars) return clean;
  return maxChars <= 3 ? clean.slice(0, maxChars) : `${clean.slice(0, maxChars - 3)}...`;
}

function renderStructured(
  isRewrite: boolean,
  sections: readonly string[],
  budget: number,
  showBanner: boolean,
): string {
  const header = showBanner ? `${L3_BANNER}\n` : "";
  if (isRewrite) {
    const inner = sections.map((body, idx) => `${REWRITE_SECTIONS[idx]!}\n${body}`).join("\n");
    const full = `<summary>\n${header}${inner}\n</summary>`;
    if (full.length <= budget) return full;
    const minInner = REWRITE_SECTIONS.map((title) => `${title}\n- (see manifest)`).join("\n");
    return `<summary>\n${minInner}\n</summary>`.slice(0, budget);
  }
  const inner = sections.map((body, idx) => `### ${NOTES_SECTION_TITLES[idx]!}\n${body}`).join("\n");
  const full = `${header}${inner}`;
  if (full.length <= budget) return full;
  return NOTES_SECTION_TITLES.map((title) => `### ${title}\n- (see manifest)`).join("\n").slice(0, budget);
}

export function synthesizeDeterministicFallback(
  input: DeterministicFallbackInput,
): DeterministicFallbackResult {
  if (!Number.isFinite(input.replacedTokens) || input.replacedTokens < MIN_L3_REPLACED_TOKENS) {
    return { ok: false, reason: "no-reduction" };
  }

  const isRewrite = input.kind === "rewrite" || input.kind === "rewrite-first" || input.kind === "rewrite-consolidate";
  const m = input.manifestV3;
  const intent = clip(input.inheritedTaskIntent ?? "Continue active task", 200);
  const handles = (m?.pinnedIdentifiers ?? []).filter((id) => id.startsWith("obs_") || id.startsWith("cliff_")).slice(0, 6);
  const constraints = (m?.constraints ?? []).slice(0, 4).map((c) => clip(c, 120)).join("; ");
  const modified = (m?.modifiedFiles ?? []).slice(0, 6).join(", ");
  const failed = (m?.failedCommands ?? []).slice(0, 3).map((f) => clip(`${f.command}: ${f.errorLine}`, 100)).join("; ");
  const tail = clip(input.lastAssistantSnippet ?? "", 220);

  if (input.replacedTokens < FULL_STRUCTURED_MIN_REPLACED_TOKENS) {
    const maxChars = Math.min(Math.floor(input.replacedTokens * 0.5) * 4, input.replacedTokens * 4 - 16);
    const parts = [intent, handles.join(","), modified].filter(Boolean).join(" | ");
    const candidate = `[L3 fallback] ${clip(parts || "compacted", Math.max(0, maxChars - 14))}`.slice(0, maxChars);
    if (containsSecret(candidate)) return { ok: false, reason: "redaction-residual-secret" };
    const tokens = summaryTokens(candidate);
    return tokens < input.replacedTokens
      ? { ok: true, summary: candidate, regime: "compact", tokens }
      : { ok: false, reason: "no-reduction" };
  }

  let budget = Math.floor(input.replacedTokens * 0.25) * 4;
  for (let step = 0; step < 6; step++) {
    const per = Math.max(24, Math.floor((budget - 280) / (isRewrite ? 7 : 5)));
    const sections = isRewrite
      ? [
          `- ${clip(intent, per)}`,
          `- ${clip(constraints || "none", per)}`,
          `- ${clip(modified || "none", per)}`,
          `- ${clip(handles.join(", ") || "none", per)}`,
          `- ${clip(tail || "continue", per)}`,
          `- ${clip(failed || "none", per)}`,
          "- none",
        ]
      : [
          `- ${clip(intent, per)}`,
          `- ${clip(constraints || "none", per)}`,
          `- ${clip(modified || "none", per)}`,
          `- ${clip([handles.join(", "), failed].filter(Boolean).join(" | ") || "none", per)}`,
          `- ${clip(tail || "continue", per)}`,
        ];
    const summary = renderStructured(isRewrite, sections, budget, budget >= 440);
    if (containsSecret(summary)) return { ok: false, reason: "redaction-residual-secret" };
    const tokens = summaryTokens(summary);
    if (tokens < input.replacedTokens) {
      return { ok: true, summary, regime: "full-structured", tokens };
    }
    budget = Math.max(230, Math.floor(budget * 0.72));
  }

  return { ok: false, reason: "no-reduction" };
}
