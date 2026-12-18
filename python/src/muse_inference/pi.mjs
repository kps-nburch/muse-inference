import { streamSimpleOpenAICompletions } from "@earendil-works/pi-ai/compat";
import { calculateContextTokens, estimateTokens } from "@earendil-works/pi-coding-agent";
import { createHash, randomUUID } from "node:crypto";
import { constants } from "node:fs";
import { open } from "node:fs/promises";
import { homedir } from "node:os";
import { basename, isAbsolute, resolve } from "node:path";

const mediaBytes = 20 * 1024 * 1024;
const videoMarker = /^\[Muse video ([a-f0-9-]{36})\][^\n]*\n/;
const videoEntry = "muse-video-attachment";

async function readVideo(path, remaining = mediaBytes) {
  const handle = await open(path, constants.O_RDONLY | constants.O_NONBLOCK);
  try {
    const info = await handle.stat();
    const { size } = info;
    if (!info.isFile() || size < 12) {
      throw new Error("Expected a local MP4 file.");
    }
    if (size > remaining) {
      throw new Error("The 20 MiB video upload limit applies across attachments.");
    }
    const data = Buffer.alloc(size);
    let received = 0;
    while (received < size) {
      const { bytesRead } = await handle.read(data, received, size - received, received);
      if (bytesRead === 0) break;
      received += bytesRead;
    }
    if (received !== size || data.toString("latin1", 4, 8) !== "ftyp") {
      throw new Error("Expected MP4 video data.");
    }
    return data;
  } finally {
    await handle.close();
  }
}

function digest(bytes) {
  return createHash("sha256").update(bytes).digest("hex");
}

function registerVideoCommand(pi) {
  const videos = new Map();
  pi.on("session_start", (_event, ctx) => {
    videos.clear();
    for (const entry of ctx.sessionManager.getEntries()) {
      if (entry.type !== "custom" || entry.customType !== videoEntry) continue;
      const { key, path, sha256 } = entry.data ?? {};
      if (typeof key === "string" && /^[a-f0-9-]{36}$/.test(key) &&
          typeof path === "string" && isAbsolute(path) &&
          typeof sha256 === "string" && /^[a-f0-9]{64}$/.test(sha256)) {
        videos.set(key, { path, sha256 });
      }
    }
  });
  pi.registerCommand("video", {
    description: "Ask about a local MP4 with /video <path> -- <question>",
    async handler(args, ctx) {
      const separator = args.indexOf(" -- ");
      if (ctx.model?.provider !== "muse-inference" || separator < 1 ||
          !args.slice(separator + 4).trim()) {
        ctx.ui.notify("Select the Muse model and use /video <path> -- <question>.", "error");
        return;
      }
      try {
        const filename = args.slice(0, separator).trim();
        const path = filename.startsWith("~/") ? resolve(homedir(), filename.slice(2))
          : resolve(ctx.cwd, filename);
        const key = randomUUID();
        const video = { path, sha256: digest(await readVideo(path)) };
        videos.set(key, video);
        pi.appendEntry(videoEntry, { key, ...video });
        const display = basename(path).replace(/[\r\n]/g, " ");
        pi.sendUserMessage(`[Muse video ${key}] ${display}\n${args.slice(separator + 4).trim()}`);
      } catch (error) {
        ctx.ui.notify(String(error.message ?? error), "error");
      }
    },
  });
  return async payload => {
    let remaining = mediaBytes;
    const messages = [];
    for (const message of payload.messages) {
      const parts = typeof message.content === "string"
        ? [{ type: "text", text: message.content }]
        : message.content;
      if (message.role !== "user" || !Array.isArray(parts)) {
        messages.push(message);
        continue;
      }
      const content = [];
      let hasVideo = false;
      for (const part of parts) {
        const marker = part.type === "text" && videoMarker.exec(part.text);
        if (!marker) {
          content.push(part);
          continue;
        }
        const video = videos.get(marker[1]);
        if (!video) {
          throw new Error("The local video is unavailable in this session. Start a new session and attach it with /video.");
        }
        const data = await readVideo(video.path, remaining);
        if (digest(data) !== video.sha256) {
          throw new Error("The attached MP4 changed on disk. Start a new session and attach it again.");
        }
        hasVideo = true;
        remaining -= data.length;
        content.push({ type: "video_url", video_url: { url: `data:video/mp4;base64,${data.toString("base64")}` } },
                     { type: "text", text: part.text.slice(marker[0].length) });
      }
      messages.push(hasVideo ? { ...message, content } : message);
    }
    return { ...payload, messages };
  };
}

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
  const localHost = ["127.0.0.1", "localhost", "[::1]"].includes(new URL(baseUrl).hostname);
  const attachVideo = localHost && input.includes("image") && pi.registerCommand
    ? registerVideoCommand(pi) : null;
  pi.registerProvider("muse-inference", {
    baseUrl,
    api: "openai-completions",
    streamSimple: attachVideo ? (model, context, options) => localStream(model, context, {
      ...options,
      async onPayload(payload, wireModel) {
        const attached = await attachVideo(payload);
        return (await options?.onPayload?.(attached, wireModel)) ?? attached;
      },
    }) : localStream,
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
