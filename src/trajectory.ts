import { summaryTokens } from "./constants";
import { extractVerbatimManifestV3, type VerbatimManifestV3 } from "./manifest-v3";
import { redactSecrets } from "./offload-store";
import { MANIFEST_HEADING } from "./verbatim-manifest";

export const MAX_TRAJECTORY_PATCH_CHARS = 1_600;
const PATCH_RE = /\n*\[Trajectory Patch — delta entries [^\]]+\][\s\S]*?\[\/Trajectory Patch\]\n*/g;
const PIVOT_RE = /\b(?:cancel|abort|stop that|instead do|switch to|change direction|ignore previous|drop that)\b|(?:취소|중단|대신|방향\s*전환|바꿔서|새로\s*시작)/i;

export interface TrajectoryEntryLike {
  readonly id: string;
  readonly type: string;
  readonly message?: {
    readonly role?: string;
    readonly content?: unknown;
    readonly toolName?: string;
    readonly command?: string;
    readonly output?: string;
    readonly isError?: boolean;
    readonly exitCode?: number;
  };
}

export interface ValidateTrajectoryInput {
  readonly branch: readonly TrajectoryEntryLike[];
  readonly branchTailId: string;
  readonly summary: string;
  readonly manifestV3?: VerbatimManifestV3;
  readonly replacedTokens: number;
  readonly appendedTokens: number;
  readonly staleAllowance: number;
  readonly mode: "off" | "shadow" | "patch";
}

export type ValidateTrajectoryResult =
  | { readonly action: "keep"; readonly deltaEntries: number }
  | { readonly action: "discard"; readonly reason: "stale"; readonly deltaEntries: number }
  | { readonly action: "shadow"; readonly patch: string; readonly deltaEntries: number; readonly discrepancies: number }
  | { readonly action: "patch"; readonly patchedSummary: string; readonly patchedBaseSummary: string; readonly patch: string; readonly deltaEntries: number; readonly tokenDelta: number };

export function stripTrajectoryPatch(summary: string): string {
  return summary.replace(PATCH_RE, "\n").trim();
}

function splitBeforeManifest(summary: string): { base: string; manifestTail: string } {
  const idx = summary.indexOf(`## ${MANIFEST_HEADING}`);
  const plainIdx = idx >= 0 ? idx : summary.indexOf(MANIFEST_HEADING);
  if (plainIdx < 0) return { base: summary, manifestTail: "" };
  return { base: summary.slice(0, plainIdx).trimEnd(), manifestTail: summary.slice(plainIdx) };
}

function userTextOf(entry: TrajectoryEntryLike): string {
  const msg = entry.message;
  if (!msg || msg.role !== "user") return "";
  if (typeof msg.content === "string") return redactSecrets(msg.content);
  if (!Array.isArray(msg.content)) return "";
  return redactSecrets(
    msg.content
      .map((b) => (b && typeof b === "object" && "text" in b && typeof (b as { text?: unknown }).text === "string" ? (b as { text: string }).text : ""))
      .join(" "),
  );
}

export function validateTrajectoryDelta(input: ValidateTrajectoryInput): ValidateTrajectoryResult {
  if (input.mode === "off") return { action: "keep", deltaEntries: 0 };
  const tailIdx = input.branch.findIndex((e) => e.id === input.branchTailId);
  if (tailIdx < 0 || tailIdx >= input.branch.length - 1) return { action: "keep", deltaEntries: 0 };

  const delta = input.branch.slice(tailIdx + 1);
  const currentTailId = delta[delta.length - 1]!.id;
  const userMessages = delta.map((e) => userTextOf(e).trim()).filter(Boolean);
  const deltaTurnCount = delta.filter((e) => e.type === "message" && e.message?.role === "user").length;
  const explicitPivot = userMessages.some((t) => PIVOT_RE.test(t));

  if (explicitPivot && deltaTurnCount >= 3 && input.appendedTokens > 0.5 * input.staleAllowance) {
    return { action: "discard", reason: "stale", deltaEntries: delta.length };
  }

  const deltaManifest = extractVerbatimManifestV3(
    delta.map((e) => e.message).filter((m): m is NonNullable<typeof m> => Boolean(m)),
  );
  const summaryLower = input.summary.toLowerCase();
  const unseenSteering = userMessages.filter((t) => !summaryLower.includes(t.slice(0, 32).toLowerCase())).map((t) => t.slice(0, 240));
  const unseenConstraints = deltaManifest.constraints.filter((c) => !summaryLower.includes(c.slice(0, 32).toLowerCase()));
  const priorMods = new Set(input.manifestV3?.modifiedFiles ?? []);
  const newlyModifiedFiles = deltaManifest.modifiedFiles.filter((f) => !priorMods.has(f));
  const resolvedChecks = deltaManifest.verifiedChecks.map((v) => `${v.command}: ${v.result}`);
  const newFailures = deltaManifest.failedCommands.map((f) => `${f.command}: ${f.errorLine}`);

  const lines: string[] = [];
  if (unseenSteering.length > 0) lines.push(`- steering: ${unseenSteering.slice(-2).join(" | ")}`);
  if (unseenConstraints.length > 0) lines.push(`- constraints: ${unseenConstraints.slice(-3).join(" | ")}`);
  if (newlyModifiedFiles.length > 0) lines.push(`- modified: ${newlyModifiedFiles.slice(-6).join(", ")}`);
  if (resolvedChecks.length > 0) lines.push(`- verified: ${resolvedChecks.slice(-4).join("; ")}`);
  if (newFailures.length > 0) lines.push(`- failures: ${newFailures.slice(-3).join("; ")}`);
  if (lines.length === 0) return { action: "keep", deltaEntries: delta.length };

  const header = `[Trajectory Patch — delta entries ${input.branchTailId}..${currentTailId}]`;
  const footer = "[/Trajectory Patch]";
  const baseTokens = summaryTokens(input.summary);
  const maxByReduction = Math.max(0, (input.replacedTokens - baseTokens - 1) * 4);
  const charCap = Math.min(MAX_TRAJECTORY_PATCH_CHARS, maxByReduction);
  const overhead = header.length + footer.length + 2;
  if (charCap <= overhead + 12) return { action: "keep", deltaEntries: delta.length };

  const body = lines.join("\n").slice(0, charCap - overhead);
  const patch = `${header}\n${body}\n${footer}`;

  if (input.mode === "shadow") {
    return { action: "shadow", patch, deltaEntries: delta.length, discrepancies: lines.length };
  }

  const { base, manifestTail } = splitBeforeManifest(input.summary);
  const patchedBaseSummary = `${base}\n\n${patch}`;
  const patchedSummary = manifestTail ? `${patchedBaseSummary}\n\n${manifestTail}` : patchedBaseSummary;
  const patchedTokens = summaryTokens(patchedSummary);
  if (patchedTokens >= input.replacedTokens) return { action: "keep", deltaEntries: delta.length };

  return {
    action: "patch",
    patchedSummary,
    patchedBaseSummary,
    patch,
    deltaEntries: delta.length,
    tokenDelta: patchedTokens - baseTokens,
  };
}
