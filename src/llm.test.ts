/**
 * llm.test.ts - Unit tests for the fast LLM layer (llm-fast.ts)
 *
 * These tests are intentionally offline-friendly:
 * - They avoid calling embed/rerank/tokenize, which may download models.
 * - They validate deterministic, pure logic (query expansion + formatting) and
 *   session wiring.
 */

import { describe, test, expect, afterAll } from "bun:test";
import {
  expandQueryFast,
  formatQueryForEmbedding,
  formatDocForEmbedding,
  getDefaultLlamaCpp,
  withLLMSession,
  disposeDefaultLlamaCpp,
} from "./llm-fast.js";

afterAll(async () => {
  await disposeDefaultLlamaCpp();
});

describe("llm-fast formatting", () => {
  test("formatQueryForEmbedding adds BGE-style prefix", () => {
    const out = formatQueryForEmbedding("hello world");
    expect(out).toContain("Represent this sentence for searching relevant passages:");
    expect(out).toContain("hello world");
  });

  test("formatDocForEmbedding returns raw text", () => {
    expect(formatDocForEmbedding("Some content", "Title")).toBe("Some content");
  });
});

describe("llm-fast query expansion", () => {
  test("expandQueryFast returns lexical+vector queryables", () => {
    const qs = expandQueryFast("auth bug", { includeLexical: true });
    expect(qs.length).toBeGreaterThanOrEqual(2);
    expect(qs[0]?.type).toBe("lex");
    expect(qs[0]?.text).toBe("auth bug");
    expect(qs.some(q => q.type === "vec")).toBe(true);
  });

  test("expandQueryFast includes synonym expansions for known terms", () => {
    const qs = expandQueryFast("auth config", { includeLexical: false });
    // includeLexical:false => first should be vec original
    expect(qs[0]?.type).toBe("vec");
    expect(qs[0]?.text).toBe("auth config");

    const texts = qs.map(q => q.text.toLowerCase());
    // From CODE_SYNONYMS in llm-fast.ts: auth -> authentication/login, config -> configuration/settings
    expect(texts.some(t => t.includes("authentication"))).toBe(true);
    expect(texts.some(t => t.includes("configuration"))).toBe(true);
  });
});

describe("llm-fast session wiring", () => {
  test("getDefaultLlamaCpp returns a stable singleton", () => {
    const a = getDefaultLlamaCpp();
    const b = getDefaultLlamaCpp();
    expect(a).toBe(b);
  });

  test("withLLMSession provides a valid session", async () => {
    await withLLMSession(async (session) => {
      expect(session.isValid).toBe(true);
      const qs = await session.expandQuery("api test");
      expect(Array.isArray(qs)).toBe(true);
      expect(qs.length).toBeGreaterThanOrEqual(1);
    });
  });
});
