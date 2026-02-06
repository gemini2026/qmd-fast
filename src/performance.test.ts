/**
 * performance.test.ts - Performance invariants and microbenchmarks
 *
 * These tests are designed to be stable across machines:
 * - Always-on assertions focus on *data transfer* (bytes of strings returned to JS)
 *   rather than wall-clock timings.
 * - Optional timing assertions can be enabled with PERF_ASSERT=1.
 */

import { describe, test, expect, beforeAll, afterAll } from "bun:test";
import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";

import {
  createStore,
  hashContent,
  extractSnippet,
  searchFTS,
  searchVec,
  type Store,
} from "./store.js";
import type { ILLMSession } from "./llm-fast.js";

function nowMs(): number {
  return typeof performance !== "undefined" ? performance.now() : Date.now();
}

function sumTextBytes(items: Array<{ body?: string; snippet?: string }>, key: "body" | "snippet"): number {
  let total = 0;
  for (const it of items) {
    const s = it[key];
    if (typeof s === "string") total += s.length;
  }
  return total;
}

function hasOwn(obj: object, prop: string): boolean {
  return Object.prototype.hasOwnProperty.call(obj, prop);
}

describe("Performance Invariants", () => {
  let testRoot: string;
  let dbPath: string;
  let store: Store;

  const keyword = "perfkeyword";
  const filler = "lorem ipsum dolor sit amet consectetur adipiscing elit ";

  async function createIsolatedStore(prefix: string): Promise<{ store: Store; dir: string }> {
    if (!testRoot) {
      throw new Error("testRoot not initialized");
    }
    const dir = await mkdtemp(join(testRoot, `${prefix}-`));
    const isolatedDbPath = join(dir, "test.sqlite");
    const s = createStore(isolatedDbPath);
    return { store: s, dir };
  }

  beforeAll(async () => {
    testRoot = await mkdtemp(join(tmpdir(), "qmd-perf-"));
    dbPath = join(testRoot, "perf.sqlite");

    store = createStore(dbPath);

    // Seed a handful of large documents that all match `keyword`.
    const docCount = 8;
    store.db.exec("BEGIN");
    try {
      for (let i = 0; i < docCount; i++) {
        const body = [
          `# Perf Doc ${i}`,
          "",
          filler.repeat(2000),
          "",
          keyword,
          "",
          filler.repeat(2000),
          "",
        ].join("\n");

        const hash = await hashContent(body);
        const now = new Date().toISOString();
        const path = `doc-${i}.md`;

        store.db
          .prepare("INSERT OR IGNORE INTO content (hash, doc, created_at) VALUES (?, ?, ?)")
          .run(hash, body, now);
        store.db
          .prepare(
            "INSERT INTO documents (collection, path, title, hash, created_at, modified_at, active) VALUES (?, ?, ?, ?, ?, ?, 1)"
          )
          .run("perf", path, `Perf Doc ${i}`, hash, now, now);
      }
      store.db.exec("COMMIT");
    } catch (err) {
      store.db.exec("ROLLBACK");
      throw err;
    }
  });

  afterAll(async () => {
    try {
      store?.close();
    } catch {}

    if (testRoot) {
      await rm(testRoot, { recursive: true, force: true }).catch(() => {});
    }
  });

  test("FTS snippet mode drastically reduces bytes returned to JS", () => {
    const limit = 5;

    const withBodies = searchFTS(store.db, keyword, limit, undefined, {
      includeBody: true,
      includeSnippet: false,
      includeContext: false,
    });
    const withSnippets = searchFTS(store.db, keyword, limit, undefined, {
      includeBody: false,
      includeSnippet: true,
      includeContext: false,
      snippetMaxTokens: 64,
    });

    // Also verify the Store wrapper passes snippet options through (used by MCP).
    const withSnippetsViaStore = store.searchFTS(keyword, limit, undefined, {
      includeBody: false,
      includeSnippet: true,
      includeContext: false,
      snippetMaxTokens: 64,
    });

    expect(withBodies.length).toBe(limit);
    expect(withSnippets.length).toBe(limit);
    expect(withSnippetsViaStore.length).toBe(limit);

    const bodyBytes = sumTextBytes(withBodies, "body");
    const snippetBytes = sumTextBytes(withSnippets, "snippet");

    // Bodies are very large; snippets should stay small.
    expect(bodyBytes).toBeGreaterThan(800_000);
    expect(snippetBytes).toBeGreaterThan(0);
    expect(snippetBytes).toBeLessThan(bodyBytes / 20);

    for (const r of withSnippets) {
      expect(hasOwn(r, "body")).toBe(false);
      expect(r.bodyLength).toBe(0);
      expect(typeof r.snippet).toBe("string");
      expect((r.snippet || "").length).toBeGreaterThan(0);
      expect((r.snippet || "").toLowerCase()).toContain(keyword);
    }

    for (const r of withSnippetsViaStore) {
      expect(hasOwn(r, "body")).toBe(false);
      expect(typeof r.snippet).toBe("string");
      expect((r.snippet || "").toLowerCase()).toContain(keyword);
    }
  });

  test("FTS snippet mode does not depend on the content table at query time", () => {
    // Guardrail: if we accidentally re-introduce JOIN content in search queries,
    // this will fail after we rename the content table.
    // Use an isolated DB so schema mutation can't affect other tests.
    return (async () => {
      const isolated = await createIsolatedStore("fts-no-content");
      try {
        const body = `# Doc\n\n${filler.repeat(200)}\n\n${keyword}\n`;
        const hash = await hashContent(body);
        const now = new Date().toISOString();
        isolated.store.db
          .prepare("INSERT OR IGNORE INTO content (hash, doc, created_at) VALUES (?, ?, ?)")
          .run(hash, body, now);
        isolated.store.db
          .prepare(
            "INSERT INTO documents (collection, path, title, hash, created_at, modified_at, active) VALUES (?, ?, ?, ?, ?, ?, 1)"
          )
          .run("perf", "one.md", "One", hash, now, now);

        isolated.store.db.exec("ALTER TABLE content RENAME TO content_hidden");
        const res = searchFTS(isolated.store.db, keyword, 1, undefined, {
          includeBody: false,
          includeSnippet: true,
          includeContext: false,
        });
        expect(res.length).toBe(1);
        expect(res[0]?.snippet || "").toContain(keyword);
      } finally {
        try {
          isolated.store.close();
        } catch {}
        await rm(isolated.dir, { recursive: true, force: true }).catch(() => {});
      }
    })();
  });

  test("Vector snippet mode returns a bounded window near chunkPos without full body", async () => {
    const isolated = await createIsolatedStore("vec-snippet");
    try {
      isolated.store.ensureVecTable(8);

      const unique = "VEC_UNIQUE_TOKEN";
      const before = "alpha beta gamma delta ".repeat(2000);
      const after = "epsilon zeta eta theta ".repeat(2000);
      const body = `# Vector Doc\n\n${before}${unique}${after}`;
      const pos = body.indexOf(unique);
      expect(pos).toBeGreaterThan(0);

      const hash = await hashContent(body);
      const now = new Date().toISOString();

      isolated.store.db
        .prepare("INSERT OR IGNORE INTO content (hash, doc, created_at) VALUES (?, ?, ?)")
        .run(hash, body, now);
      isolated.store.db
        .prepare(
          "INSERT INTO documents (collection, path, title, hash, created_at, modified_at, active) VALUES (?, ?, ?, ?, ?, ?, 1)"
        )
        .run("perf", "vector.md", "Vector Doc", hash, now, now);

      // Insert a single embedding chunk at the position of the unique token.
      const emb = new Float32Array([1, 0, 0, 0, 0, 0, 0, 0]);
      isolated.store.insertEmbedding(hash, 0, pos, emb, "stub", now);

      const session = (() => {
        const ac = new AbortController();
        const embedding = Array.from(emb);
        const stub: ILLMSession = {
          embed: async () => ({ embedding, model: "stub" }),
          embedBatch: async (texts) => texts.map(() => ({ embedding, model: "stub" })),
          expandQuery: async () => [],
          rerank: async () => ({ results: [], model: "stub" }),
          isValid: true,
          signal: ac.signal,
        };
        return stub;
      })();

      const results = await searchVec(isolated.store.db, "anything", "stub", 5, undefined, session, {
        includeBody: false,
        includeSnippet: true,
        includeContext: false,
        snippetMaxChars: 240,
        snippetCharsBefore: 60,
      });

      expect(results.length).toBeGreaterThan(0);
      const r = results[0]!;
      expect(hasOwn(r, "body")).toBe(false);
      expect(r.bodyLength).toBe(0);
      expect(typeof r.snippet).toBe("string");
      expect((r.snippet || "").length).toBeLessThanOrEqual(240);
      expect(r.snippet || "").toContain(unique);
      expect(typeof r.chunkPos).toBe("number");

      // Guardrail: ensure snippet mode doesn't require content table at query time.
      isolated.store.db.exec("ALTER TABLE content RENAME TO content_hidden");
      const res2 = await searchVec(isolated.store.db, "anything", "stub", 1, undefined, session, {
        includeBody: false,
        includeSnippet: true,
        includeContext: false,
      });
      expect(Array.isArray(res2)).toBe(true);
    } finally {
      try {
        isolated.store.close();
      } catch {}
      await rm(isolated.dir, { recursive: true, force: true }).catch(() => {});
    }
  });

  test("(Optional) End-to-end snippet path is not slower (FTS)", () => {
    const iters = 25;
    const limit = 5;

    // Warmup
    searchFTS(store.db, keyword, limit, undefined, { includeBody: false, includeSnippet: true, includeContext: false });
    searchFTS(store.db, keyword, limit, undefined, { includeBody: true, includeSnippet: false, includeContext: false });

    const t0 = nowMs();
    for (let i = 0; i < iters; i++) {
      const rows = searchFTS(store.db, keyword, limit, undefined, { includeBody: true, includeSnippet: false, includeContext: false });
      // Simulate what CLI/MCP did pre-optimization: compute snippets in JS from full bodies.
      for (const r of rows) {
        extractSnippet(r.body || "", keyword, 300, r.chunkPos);
      }
    }
    const tBody = nowMs() - t0;

    const t1 = nowMs();
    for (let i = 0; i < iters; i++) {
      const rows = searchFTS(store.db, keyword, limit, undefined, { includeBody: false, includeSnippet: true, includeContext: false });
      // Simulate new path: snippet is precomputed by SQLite; just touch it.
      for (const r of rows) {
        void (r.snippet || "").length;
      }
    }
    const tSnippet = nowMs() - t1;

    // Always print the numbers for developer visibility.
    // eslint-disable-next-line no-console
    console.log(`[perf] FTS body+extractSnippet: ${tBody.toFixed(1)}ms / ${iters} iters`);
    // eslint-disable-next-line no-console
    console.log(`[perf] FTS sqlite snippet(): ${tSnippet.toFixed(1)}ms / ${iters} iters`);

    if (process.env.PERF_ASSERT === "1") {
      // Timing is noisy and depends heavily on SQLite/OS caches.
      // Keep this as a very loose regression check.
      expect(tSnippet).toBeLessThanOrEqual(tBody * 5);
    }
  });
});
