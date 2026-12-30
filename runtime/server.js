import http from "node:http";
import { readFile } from "node:fs/promises";
import path from "node:path";
import { fileURLToPath } from "node:url";
import ort from "onnxruntime-node";

const HERE = path.dirname(fileURLToPath(import.meta.url));
const MODEL_PATH = process.env.AXIOM_MODEL_PATH || path.join(HERE, "axiom.onnx");
const PORT = Number(process.env.PORT || 7860);
const ALLOWED_ORIGIN = (process.env.AXIOM_ALLOWED_ORIGIN || "https://mrrandomguy-websim.github.io").replace(/\/$/, "");
const CONTEXT_LENGTH = Number(process.env.AXIOM_CONTEXT_LENGTH || 128);
const MAX_NEW_TOKENS = 160;
const PAD_ID = 256;
const BOS_ID = 257;
const EOS_ID = 258;
let session = null;
let modelError = null;

async function loadModel() {
  try {
    session = await ort.InferenceSession.create(MODEL_PATH, {
      executionProviders: ["cpu"],
      graphOptimizationLevel: "all"
    });
    modelError = null;
    console.log("Axiom ONNX model loaded.");
  } catch (error) {
    modelError = error.message;
    console.error("Could not load Axiom ONNX model:", modelError);
  }
}

function sendJson(response, status, data, origin) {
  response.writeHead(status, {
    "Content-Type": "application/json; charset=utf-8",
    "Cache-Control": "no-store",
    ...(origin === ALLOWED_ORIGIN ? {
      "Access-Control-Allow-Origin": origin,
      "Access-Control-Allow-Methods": "GET, POST, OPTIONS",
      "Access-Control-Allow-Headers": "Content-Type",
      "Vary": "Origin"
    } : {})
  });
  response.end(JSON.stringify(data));
}

function sampleToken(logits, temperature) {
  const scaled = new Float64Array(logits.length);
  let max = -Infinity;
  for (let i = 0; i < logits.length; i++) {
    if (i === PAD_ID || i === BOS_ID) continue;
    scaled[i] = logits[i] / temperature;
    if (scaled[i] > max) max = scaled[i];
  }
  let total = 0;
  for (let i = 0; i < scaled.length; i++) {
    if (i === PAD_ID || i === BOS_ID) {
      scaled[i] = 0;
      continue;
    }
    scaled[i] = Math.exp(scaled[i] - max);
    total += scaled[i];
  }
  let pick = Math.random() * total;
  for (let i = 0; i < scaled.length; i++) {
    pick -= scaled[i];
    if (pick <= 0) return i;
  }
  return EOS_ID;
}

async function generate(prompt) {
  const promptTokens = Array.from(new TextEncoder().encode(prompt));
  const generated = [];
  let tokens = promptTokens.length ? promptTokens : [BOS_ID];

  for (let step = 0; step < MAX_NEW_TOKENS; step++) {
    const context = tokens.slice(-CONTEXT_LENGTH);
    const input = new ort.Tensor("int64", BigInt64Array.from(context, value => BigInt(value)), [1, context.length]);
    const result = await session.run({ token_ids: input });
    const output = result.logits;
    const sequenceLength = output.dims[1];
    const vocabSize = output.dims[2];
    const offset = (sequenceLength - 1) * vocabSize;
    const logits = output.data.slice(offset, offset + vocabSize);
    const next = sampleToken(logits, 0.8);
    if (next === EOS_ID) break;
    generated.push(next);
    tokens.push(next);
  }

  return new TextDecoder().decode(Uint8Array.from(generated));
}

const server = http.createServer(async (request, response) => {
  const origin = (request.headers.origin || "").replace(/\/$/, "");
  if (request.method === "OPTIONS") {
    response.writeHead(204, origin === ALLOWED_ORIGIN ? {
      "Access-Control-Allow-Origin": origin,
      "Access-Control-Allow-Methods": "GET, POST, OPTIONS",
      "Access-Control-Allow-Headers": "Content-Type",
      "Access-Control-Max-Age": "86400",
      "Vary": "Origin"
    } : {});
    response.end();
    return;
  }

  const url = new URL(request.url, "http://localhost");
  if (request.method === "GET" && url.pathname === "/api/status") {
    sendJson(response, 200, {
      ready: Boolean(session),
      loaded: Boolean(session),
      engine: "ONNX Runtime",
      error: session ? null : modelError || "Model file has not been loaded."
    }, origin);
    return;
  }

  if (request.method === "POST" && url.pathname === "/api/chat") {
    if (!session) {
      sendJson(response, 503, { error: modelError || "Axiom's ONNX model is not available." }, origin);
      return;
    }
    try {
      let body = "";
      for await (const chunk of request) {
        body += chunk;
        if (body.length > 16384) throw new Error("Message is too large.");
      }
      const payload = JSON.parse(body || "{}");
      const message = String(payload.message || "").trim();
      if (!message) {
        sendJson(response, 400, { error: "Type a message first." }, origin);
        return;
      }
      const reply = await generate(message);
      sendJson(response, 200, { reply }, origin);
    } catch (error) {
      sendJson(response, 400, { error: error.message || "Axiom could not respond." }, origin);
    }
    return;
  }

  sendJson(response, 404, { error: "Not found." }, origin);
});

await loadModel();
server.listen(PORT, "0.0.0.0", () => {
  console.log(`Axiom ONNX API listening on port ${PORT}`);
});
