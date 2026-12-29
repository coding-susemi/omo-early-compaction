import { mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

const entryUrl = new URL(import.meta.resolve("@code-yeongyu/senpi"));
const entrySource = readFileSync(entryUrl, "utf8");
const importedChunks = [...entrySource.matchAll(/from"(\.\/chunks\/[^"]+\.js)"/g)].map(
  (match) => match[1]!,
);
let chunk: string | undefined;
for (const candidate of importedChunks) {
  const candidateText = readFileSync(new URL(candidate, entryUrl), "utf8");
  if (
    candidateText.includes("MERGED_COMPACTION_PROMPT_SYSTEM") &&
    candidateText.includes("prepareCompaction")
  ) {
    chunk = candidate;
    break;
  }
}
if (!chunk) {
  throw new Error("Installed Senpi does not import a compaction chunk");
}

const chunkUrl = new URL(chunk, entryUrl);
export const installedCompactionChunk = readFileSync(chunkUrl);

// Keep the installed function bodies intact. Absolute imports retain the
// original dependencies (including the session projection's entry-ID binding).
async function loadReference() {
  await import("@code-yeongyu/senpi"); // run the public entrypoint's runtime shim
  const source = installedCompactionChunk.toString("utf8").replace(
    /(\bfrom\s*|\bimport\(\s*|\bimport\s*)(["'])(\.{1,2}\/[^"']+\.js)\2/g,
    (_, prefix: string, _quote: string, specifier: string) =>
      `${prefix}${JSON.stringify(new URL(specifier, chunkUrl).href)}`,
  );
  const dir = mkdtempSync(join(tmpdir(), "senpi-compaction-reference-"));
  const moduleUrl = pathToFileURL(join(dir, "compaction.mjs"));
  try {
    writeFileSync(fileURLToPath(moduleUrl), `${source}
export {
  createWarmAnchorSnapshot, isWarmSummaryAnchorValid,
  baseThresholdRatioForWindow, computeEffectiveThreshold, computeEffectiveKeepRecentTokens,
  prepareCompaction, getSessionContextEntryId,
  MERGED_COMPACTION_PROMPT_SYSTEM, MERGED_COMPACTION_PROMPT_USER,
  MERGED_COMPACTION_PROMPT_UPDATE, MERGED_COMPACTION_PROMPT_BRANCH,
  MERGED_COMPACTION_PROMPT_TURN_PREFIX, buildPrompt, runExtensionCompaction,
  extractTaskIntent, resolveInheritedTaskIntent, sanitizeTaskIntent, capUtf8Bytes,
};`);
    return await import(moduleUrl.href);
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
}

export const installedCompaction = await loadReference();
