/**
 * Shared LLM stub for unit tests.
 *
 * Tests should be offline-friendly and should not trigger model downloads.
 * This stub implements the subset of the LLM interface used by store/mcp tests.
 */

export const STUB_EMBED_DIMS = 768;

export function makeUnitEmbedding(dim: number, hotIndex: number = 0): number[] {
  const v = new Array(dim).fill(0);
  v[Math.max(0, Math.min(dim - 1, hotIndex))] = 1;
  return v;
}

export const STUB_EMBEDDING = makeUnitEmbedding(STUB_EMBED_DIMS, 0);

export async function stubTokenizeWithOffsets(
  text: string
): Promise<{ ids: number[]; offsets: Array<[number, number] | null> }> {
  const ids: number[] = [];
  const offsets: Array<[number, number]> = [];
  const re = /\S+/g;
  let m: RegExpExecArray | null;
  while ((m = re.exec(text)) !== null) {
    ids.push(ids.length + 1);
    offsets.push([m.index, m.index + m[0].length]);
  }
  return { ids, offsets };
}

export const STUB_LLM = {
  embed: async (_text: string, options?: any) => ({
    embedding: STUB_EMBEDDING,
    model: options?.model || "stub",
  }),
  embedBatch: async (texts: string[]) => texts.map(() => ({ embedding: STUB_EMBEDDING, model: "stub" })),
  expandQuery: async (query: string) => ([
    { type: "lex", text: query },
    { type: "vec", text: query },
  ]),
  rerank: async (query: string, documents: any[]) => {
    const q = query.toLowerCase();
    const results = documents
      .map((doc: any, index: number) => {
        const text = String(doc?.text || "").toLowerCase();
        const score = text.includes(q) ? 0.9 : 0.1;
        return { file: doc.file, score, index };
      })
      .sort((a, b) => b.score - a.score);
    return { results, model: "stub" };
  },
  tokenizeWithOffsets: stubTokenizeWithOffsets,
  tokenize: async (text: string) => (await stubTokenizeWithOffsets(text)).ids,
  detokenize: async (tokens: readonly number[]) => Array.from(tokens).join(" "),
  countTokens: async (text: string) => (await stubTokenizeWithOffsets(text)).ids.length,
  dispose: async () => {},
};
