import { afterEach, describe, expect, test } from "bun:test";
import { mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import {
  appendAndAgeCliffLeaf,
  createCliffLeafNode,
  renderCliffGraphSummary,
  seedCliffGraph,
} from "../src/cliff-graph";
import { OffloadStore } from "../src/offload-store";

const dirs: string[] = [];
afterEach(() => { while (dirs.length) rmSync(dirs.pop()!, { recursive: true, force: true }); });

describe("CliffCompaction graph", () => {
  test("seeds verbatim without re-summarizing, archives oldest leaves, and keeps newest active", () => {
    const dir = mkdtempSync(join(tmpdir(), "ec-cliff-test-"));
    dirs.push(dir);
    const store = new OffloadStore({ agentDir: dir, sessionId: "sess-cliff" });

    let graph = seedCliffGraph({
      contextWindow: 10_000,
      pinnedTaskIntent: "ship v2",
      previousCompaction: { summary: "Seed summary " + "s".repeat(3_000) },
    });
    expect(graph.nodes).toHaveLength(1);
    const leaf2 = createCliffLeafNode({
      spanIndex: 1,
      firstSpanEntryId: "e1",
      lastSpanEntryId: "e2",
      createdAt: "2026-12-29T00:00:00.000Z",
      summary: "Leaf two " + "t".repeat(4_000),
      sourceTokens: 10_000,
    });
    graph = appendAndAgeCliffLeaf(graph, leaf2, store);
    expect(graph.nodes[0]?.state).toBe("archived");
    expect(graph.nodes[0]?.archiveHandle?.startsWith("cliff_")).toBe(true);
    expect(graph.nodes[1]?.state).toBe("active");

    const loaded = store.read(graph.nodes[0]!.archiveHandle!);
    expect(loaded.ok).toBe(true);
    if (loaded.ok) expect(loaded.text).toBe(graph.nodes[0]!.summary);

    const rendered = renderCliffGraphSummary(graph);
    expect(rendered).toContain("ship v2");
    expect(rendered).toContain(graph.nodes[0]!.archiveHandle!);
  });
});
