// Run with node --test tests/pi-budget.test.mjs and the Pi 1.8 SDK on the module path.
import assert from "node:assert/strict";
import { test } from "node:test";
import register from "../python/src/muse_inference/pi.mjs";

const usage = n => ({ input: n - 1, output: 1, cacheRead: 0, cacheWrite: 0, totalTokens: n,
  cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 } });

async function request({ input, explicit, window = 16384, edits = [], reads = [], hook }) {
  let provider;
  const config = { baseUrl: "http://127.0.0.1:1/v1", id: "local", contextWindow: window,
    maxTokens: window / 4, input: ["text", "image"], reasoningEfforts: ["medium"] };
  process.env.MUSE_INFERENCE_PI_MODEL = JSON.stringify(config);
  try { register({ registerProvider: (_, p) => { provider = p; } }); }
  finally { delete process.env.MUSE_INFERENCE_PI_MODEL; }
  const model = { ...provider.models[0], baseUrl: provider.baseUrl, api: provider.api, provider: "muse-inference" };
  const messages = [...edits, { role: "user", content: "Hi", timestamp: 1 },
    { role: "assistant", provider: model.provider, model: model.id, api: model.api, timestamp: 2,
      content: reads.length ? reads.map((_, i) => ({ type: "toolCall", id: `crop-${i}`, name: "read", arguments: { path: `${i}.png` } })) : [{ type: "text", text: "Hello" }],
      stopReason: reads.length ? "toolUse" : "stop", usage: usage(input) },
    ...reads.map((data, i) => ({ role: "toolResult", toolCallId: `crop-${i}`, toolName: "read", timestamp: 3 + i,
      isError: false, content: [{ type: "text", text: "Read image file [image/png]" }, { type: "image", mimeType: "image/png", data }] }))];
  let sent;
  const stream = provider.streamSimple(model, { messages }, {
    apiKey: "test", reasoning: "medium", maxTokens: explicit, maxRetries: 0, onPayload: hook,
    fetch: async (_url, init) => {
      sent = JSON.parse(init.body);
      const chunk = { id: "local", object: "chat.completion.chunk", model: model.id,
        choices: [{ index: 0, delta: { role: "assistant", content: "ok" }, finish_reason: "stop" }] };
      return new Response(`data: ${JSON.stringify(chunk)}\n\ndata: [DONE]\n\n`, { headers: { "content-type": "text/event-stream" } });
    },
  });
  const message = await stream.result();
  return { sent, message };
}

for (const [name, args, expected] of [
  ["short turn keeps model ceiling", { input: 200 }, 4096],
  ["near former floor", { input: 13744 }, 1616],
  ["explicit one is binding", { input: 13744, explicit: 1 }, 1],
  ["explicit small cap is binding", { input: 13748, explicit: 17 }, 17],
  ["bound recovery by estimated headroom", { input: 15200 }, 160],
  ["larger deployment retains the standard policy", { window: 65536, input: 62000 }, 1],
  ["stale usage before a later inserted prefix is not used", { input: 16200, edits: [{ role: "user", timestamp: 3, content: "Updated." }] }, 4096],
]) {
  test(name, async () => {
    const { sent, message } = await request(args);
    assert.equal(message.stopReason, "stop", message.errorMessage);
    assert.equal(sent.max_tokens, expected);
    assert.equal(sent.reasoning_effort, "medium");
  });
}

test("two image reads retain both images and leave room for the follow-up", async () => {
  const reads = [ // One red pixel and one blue pixel.
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGP4z8AAAAMBAQDJ/pLvAAAAAElFTkSuQmCC",
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGNgYPgPAAEDAQAIicLsAAAAAElFTkSuQmCC",
  ];
  const { sent, message } = await request({ input: 10984, reads });
  assert.equal(message.stopReason, "stop", message.errorMessage);
  assert.equal(sent.max_tokens, 1962); // 16,384 − 10,984 − two reads × 1,207 − 1,024.
  const parts = sent.messages.flatMap(m => Array.isArray(m.content) ? m.content : []);
  assert.deepEqual(parts.filter(p => p.type === "image_url").map(p => p.image_url.url),
    reads.map(data => `data:image/png;base64,${data}`));
});

test("real exhaustion gives actionable error without sending a request", async () => {
  const { sent, message } = await request({ input: 16100 });
  assert.equal(sent, undefined);
  assert.equal(message.stopReason, "error");
  assert.match(message.errorMessage, /\/compact/);
});

test("the caller's payload hook still has final say", async () => {
  const { sent, message } = await request({ input: 13744, hook: p => {
    assert.equal(p.max_tokens, 1616);
    return { ...p, max_tokens: 3 };
  } });
  assert.equal(message.stopReason, "stop", message.errorMessage);
  assert.equal(sent.max_tokens, 3);
});
