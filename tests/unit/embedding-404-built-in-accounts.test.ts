import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";

// #22691 stopped recording embeddings 404s so that a compatible node with no /embeddings
// stays available for chat. That exception must cover compatible nodes only. With two
// accounts of a built-in provider and access to the model on the second one, an unrecorded
// 404 leaves the first account eligible and every request goes back to it.

const TEST_DATA_DIR = fs.mkdtempSync(path.join(os.tmpdir(), "omniroute-embed-404-built-in-"));
process.env.DATA_DIR = TEST_DATA_DIR;
process.env.API_KEY_SECRET = process.env.API_KEY_SECRET || "embed-404-built-in-test-secret";

const core = await import("../../src/lib/db/core.ts");
const modelsDb = await import("../../src/lib/db/models.ts");
const providersDb = await import("../../src/lib/db/providers.ts");
const nodesDb = await import("../../src/lib/db/providers/nodes.ts");
const fallback = await import("../../open-sse/services/accountFallback.ts");
const { handleEmbedding } = await import("../../open-sse/handlers/embeddings.ts");
const { createEmbeddingResponse } = await import("../../src/lib/embeddings/service.ts");

const MODEL = "text-embedding-3-large";
const NO_ACCESS = {
  error: {
    message: `The model \`${MODEL}\` does not exist or you do not have access to it.`,
    type: "invalid_request_error",
    code: "model_not_found",
  },
};
const EMBED_OK = {
  object: "list",
  data: [{ object: "embedding", index: 0, embedding: [0.1, 0.2] }],
  model: MODEL,
  usage: { prompt_tokens: 1, total_tokens: 1 },
};

type Upstream = (authorization: string | null, url: string) => Response;

function resetStorage() {
  core.resetDbInstance();
  fs.rmSync(TEST_DATA_DIR, { recursive: true, force: true, maxRetries: 5, retryDelay: 100 });
  fs.mkdirSync(TEST_DATA_DIR, { recursive: true });
}

async function seedConnection(provider: string, name: string, extra: object = {}) {
  const conn = await providersDb.createProviderConnection({
    provider,
    authType: "apikey",
    apiKey: `${name}-key`,
    name,
    isActive: true,
    testStatus: "active",
    ...extra,
  });
  return String(conn.id);
}

async function settle() {
  for (let i = 0; i < 5; i++) await new Promise((r) => setImmediate(r));
}

async function withUpstream<T>(upstream: Upstream, run: () => Promise<T>): Promise<T> {
  const originalFetch = globalThis.fetch;
  globalThis.fetch = (async (input: RequestInfo | URL, init?: RequestInit) =>
    upstream(
      new Headers(init?.headers).get("authorization"),
      input instanceof Request ? input.url : String(input)
    )) as typeof globalThis.fetch;
  try {
    const result = await run();
    await settle();
    return result;
  } finally {
    globalThis.fetch = originalFetch;
  }
}

test.after(() => {
  core.resetDbInstance();
  fs.rmSync(TEST_DATA_DIR, { recursive: true, force: true, maxRetries: 5, retryDelay: 100 });
});

test("a built-in provider's 404 moves the next request to the account that has the model", async () => {
  resetStorage();
  const firstId = await seedConnection("openai", "first", { priority: 1 });
  const secondId = await seedConnection("openai", "second", { priority: 2 });

  const used: (string | null)[] = [];
  const upstream: Upstream = (authorization) => {
    used.push(authorization);
    return authorization === "Bearer second-key"
      ? Response.json(EMBED_OK)
      : Response.json(NO_ACCESS, { status: 404 });
  };
  const statuses: number[] = [];
  for (let i = 0; i < 3; i++) {
    const res = await withUpstream(upstream, () =>
      createEmbeddingResponse({ model: `openai/${MODEL}`, input: "hello" })
    );
    statuses.push(res.status);
  }

  assert.deepEqual(used, ["Bearer first-key", "Bearer second-key", "Bearer second-key"]);
  assert.deepEqual(statuses, [404, 200, 200]);
  const first = await providersDb.getProviderConnectionById(firstId);
  const second = await providersDb.getProviderConnectionById(secondId);
  assert.ok(first?.rateLimitedUntil, "the account without access is cooling down");
  assert.equal(second?.rateLimitedUntil ?? null, null, "the account with access is untouched");
});

test("the embeddings handler records a built-in provider's 404 on its own", async () => {
  resetStorage();
  // The provider-scoped route calls the handler directly, without the embeddings service.
  const connectionId = await seedConnection("openai", "direct");

  const result = await withUpstream(
    () => Response.json(NO_ACCESS, { status: 404 }),
    () =>
      handleEmbedding({
        body: { model: `openai/${MODEL}`, input: "hello" },
        credentials: { apiKey: "direct-key" },
        connectionId,
      })
  );

  assert.equal(result.status, 404);
  const conn = await providersDb.getProviderConnectionById(connectionId);
  assert.ok(conn?.rateLimitedUntil, "the 404 must be recorded on the connection");
});

test("a node whose id has no compatible prefix keeps the 404 exception", async () => {
  resetStorage();
  // Imported nodes keep the id they came with, so the id alone does not identify a node.
  const nodeId = "imported-chat-node";
  await nodesDb.createProviderNode({
    id: nodeId,
    type: "openai-compatible",
    name: "imported",
    prefix: "imported",
    apiType: "chat",
    baseUrl: "http://127.0.0.1:18995/v1",
  });
  const connectionId = await seedConnection(nodeId, "imported");

  const res = await withUpstream(
    () => Response.json({ error: { message: "404 page not found" } }, { status: 404 }),
    () => createEmbeddingResponse({ model: "imported/mock-small", input: "hello" })
  );

  assert.equal(res.status, 404);
  const conn = await providersDb.getProviderConnectionById(connectionId);
  assert.equal(conn?.rateLimitedUntil ?? null, null, "chat on this node must stay available");
  assert.equal(conn?.testStatus, "active");
  assert.equal(fallback.isModelLocked(nodeId, connectionId, "mock-small"), false);
});

test("a synced-endpoint failure is recorded on the provider that served it", async () => {
  resetStorage();
  const model = "local-embed";
  const nodeId = "openai-compatible-chat-same-prefix";
  // "lm-studio" is a built-in provider id, but it is not a reserved node prefix.
  await nodesDb.createProviderNode({
    id: nodeId,
    type: "openai-compatible",
    name: "same prefix",
    prefix: "lm-studio",
    apiType: "chat",
    baseUrl: "http://127.0.0.1:18994/v1",
  });
  const connectionId = await seedConnection("lm-studio", "studio", {
    providerSpecificData: { baseUrl: "http://127.0.0.1:18993/v1" },
  });
  await modelsDb.replaceSyncedAvailableModelsForConnection("lm-studio", connectionId, [
    { id: model, name: model, source: "imported", supportedEndpoints: ["embeddings"] },
  ]);

  const urls: string[] = [];
  const res = await withUpstream(
    (_authorization, url) => {
      urls.push(url);
      return Response.json({ error: { message: "Too many requests" } }, { status: 429 });
    },
    () => createEmbeddingResponse({ model: `lm-studio/${model}`, input: "hello" })
  );

  assert.equal(res.status, 429);
  assert.deepEqual(urls, ["http://127.0.0.1:18993/v1/embeddings"], "served by LM Studio");
  assert.ok(
    fallback.getModelLockoutInfo("lm-studio", connectionId, model),
    "the failure belongs to the provider that served the request"
  );
  assert.equal(
    fallback.getModelLockoutInfo(nodeId, connectionId, model),
    null,
    "the node with the same prefix was not involved"
  );
});
