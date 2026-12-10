import { streamSimpleOpenAICompletions } from "@earendil-works/pi-ai/compat";
import { calculateContextTokens, estimateTokens } from "@earendil-works/pi-coding-agent";

// The upstream routing margin is sized for remote providers. On a small local
// window, let the server use the estimated remaining space, up to the caller's limit.
function localStream(model, context, options = {}) {
  const limit = Math.min(model.maxTokens, options.maxTokens ?? model.maxTokens);
  return streamSimpleOpenAICompletions(model, context, {
    ...options,
    async onPayload(payload, wireModel) {
      if (model.contextWindow <= 32768 && payload.max_tokens < limit) {
        let used = 0;
        let latest = -Infinity;
        for (const msg of context.messages) {
          // A usage anchor predating an inserted summary no longer describes this prefix.
          const measured = msg.role === "assistant" && msg.timestamp >= latest &&
            msg.stopReason !== "aborted" && msg.stopReason !== "error" && msg.usage &&
            calculateContextTokens(msg.usage);
          used = measured || used + estimateTokens(msg);
          latest = Math.max(latest, msg.timestamp);
        }
        // Leave one sixteenth of a small window for estimator error, including
        // differences between the client's image heuristic and native expansion.
        const room = model.contextWindow - used - Math.min(1024, Math.ceil(model.contextWindow / 16));
        if (room < Math.min(64, limit)) {
          throw new Error("Not enough estimated context for a useful reply. Use /compact or start a shorter session.");
        }
        payload = { ...payload, max_tokens: Math.min(limit, room) };
      }
      return (await options.onPayload?.(payload, wireModel)) ?? payload;
    },
  });
}

// Activate only for muse-inference launches and their child Pi processes.
export default function (pi) {
  const configuration = process.env.MUSE_INFERENCE_PI_MODEL;
  if (!configuration) return;
  const { baseUrl, id, contextWindow, maxTokens, reasoningEfforts, input } = JSON.parse(configuration);
  const reasoning = reasoningEfforts.length > 0;
  pi.registerProvider("muse-inference", {
    baseUrl,
    api: "openai-completions",
    streamSimple: localStream,
    apiKey: "muse-inference",
    models: [{
      id,
      name: id,
      reasoning,
      thinkingLevelMap: Object.fromEntries(
        ["off", "minimal", "low", "medium", "high", "xhigh", "max"]
          .map(level => [level, reasoningEfforts.includes(level) ? level : null]),
      ),
      input,
      cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
      contextWindow,
      maxTokens,
      compat: {
        supportsStore: false,
        // Glimmer's chat template accepts the system role.
        supportsDeveloperRole: false,
        supportsReasoningEffort: reasoning,
        supportsLongCacheRetention: false,
        maxTokensField: "max_tokens",
        sendSessionAffinityHeaders: true,
        sessionAffinityFormat: "openai",
      },
    }],
  });
}
