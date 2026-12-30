/* Axiom — small GPT-2-style decoder-only Transformer.
   Trained from scratch and stored locally in this browser. */
const SEQ_LEN = 64;
const MAX_SAMPLES = 3000;
const MODEL_DIM = 64;
const NUM_HEADS = 4;
const NUM_BLOCKS = 2;
const MODEL_KEY = "axiom-gpt-transformer-v3";
const VOCAB_KEY = "axiom-gpt-tokenizer-v3";

const PAD = "<pad>";
const UNK = "<unk>";
const EOS = "<eos>";

let model = null;
let vocabulary = [];
let tokenToId = new Map();
let bpeMerges = [];
let busy = false;

const $ = id => document.getElementById(id);
const status = message => { $("status").textContent = message; };

function setTokenizer(tokens, merges) {
  vocabulary = tokens;
  bpeMerges = merges;
  tokenToId = new Map(tokens.map((token, index) => [token, index]));
}

function splitWords(text) {
  return text.toLowerCase().match(/[a-z0-9]+(?:['’][a-z]+)?|[^\s]/g) || [];
}

function mergeWord(word, merges) {
  let pieces = [...word, "</w>"];
  for (const [left, right] of merges) {
    const merged = [];
    for (let i = 0; i < pieces.length; i++) {
      if (i < pieces.length - 1 && pieces[i] === left && pieces[i + 1] === right) {
        merged.push(left + right);
        i++;
      } else {
        merged.push(pieces[i]);
      }
    }
    pieces = merged;
  }
  return pieces;
}

function trainBpe(text, mergeLimit = 300) {
  const words = splitWords(text);
  const sequences = words.map(word => [...word, "</w>"]);
  const merges = [];

  for (let round = 0; round < mergeLimit; round++) {
    const pairCounts = new Map();
    for (const sequence of sequences) {
      for (let i = 0; i < sequence.length - 1; i++) {
        const key = JSON.stringify([sequence[i], sequence[i + 1]]);
        pairCounts.set(key, (pairCounts.get(key) || 0) + 1);
      }
    }
    let bestPair = null;
    let bestCount = 1;
    for (const [key, count] of pairCounts) {
      if (count > bestCount) {
        bestCount = count;
        bestPair = JSON.parse(key);
      }
    }
    if (!bestPair) break;

    const [left, right] = bestPair;
    for (let s = 0; s < sequences.length; s++) {
      const sequence = sequences[s];
      const merged = [];
      for (let i = 0; i < sequence.length; i++) {
        if (i < sequence.length - 1 && sequence[i] === left && sequence[i + 1] === right) {
          merged.push(left + right);
          i++;
        } else {
          merged.push(sequence[i]);
        }
      }
      sequences[s] = merged;
    }
    merges.push(bestPair);
  }

  const learnedTokens = new Set();
  for (const sequence of sequences) for (const token of sequence) learnedTokens.add(token);
  return {merges, vocabulary: [PAD, UNK, EOS, ...learnedTokens]};
}

function encodeText(text, includeFinalEos = true) {
  const ids = [];
  const lines = text.toLowerCase().replace(/\r/g, "").split("\n");
  for (let lineIndex = 0; lineIndex < lines.length; lineIndex++) {
    for (const word of splitWords(lines[lineIndex])) {
      for (const token of mergeWord(word, bpeMerges)) {
        ids.push(tokenToId.has(token) ? tokenToId.get(token) : tokenToId.get(UNK));
      }
    }
    if (lineIndex < lines.length - 1 || includeFinalEos) ids.push(tokenToId.get(EOS));
  }
  return ids;
}

function decodeTokens(ids) {
  let text = "";
  for (const id of ids) {
    const token = vocabulary[id];
    if (!token || token === PAD || token === UNK) continue;
    if (token === EOS) break;
    if (token.endsWith("</w>")) text += token.slice(0, -4) + " ";
    else text += token;
  }
  return text
    .replace(/\s+([.,!?;:%)\]])/g, "$1")
    .replace(/([(\\[])\s+/g, "$1")
    .replace(/\s+(['’])/g, "$1")
    .replace(/\s{2,}/g, " ")
    .trim();
}

class PositionEmbedding extends tf.layers.Layer {
  constructor(config = {}) {
    super(config);
    this.sequenceLength = config.sequenceLength || SEQ_LEN;
    this.modelDim = config.modelDim || MODEL_DIM;
  }
  build() {
    this.positionWeights = this.addWeight(
      "position_embeddings",
      [this.sequenceLength, this.modelDim],
      "float32",
      tf.initializers.randomNormal({stddev: 0.02})
    );
    this.built = true;
  }
  call(inputs) {
    return tf.add(inputs, tf.expandDims(this.positionWeights.read(), 0));
  }
  computeOutputShape(inputShape) { return inputShape; }
  getConfig() {
    return {...super.getConfig(), sequenceLength: this.sequenceLength, modelDim: this.modelDim};
  }
}
PositionEmbedding.className = "AxiomPositionEmbedding";
tf.serialization.registerClass(PositionEmbedding);

class CausalSelfAttention extends tf.layers.Layer {
  constructor(config = {}) {
    super(config);
    this.modelDim = config.modelDim || MODEL_DIM;
    this.numHeads = config.numHeads || NUM_HEADS;
    this.sequenceLength = config.sequenceLength || SEQ_LEN;
    if (this.modelDim % this.numHeads !== 0) throw new Error("Model dimension must divide evenly into attention heads.");
    this.headDim = this.modelDim / this.numHeads;
  }
  build() {
    this.qkvKernel = this.addWeight("qkv_kernel", [this.modelDim, this.modelDim * 3], "float32", tf.initializers.glorotUniform());
    this.qkvBias = this.addWeight("qkv_bias", [this.modelDim * 3], "float32", tf.initializers.zeros());
    this.outputKernel = this.addWeight("output_kernel", [this.modelDim, this.modelDim], "float32", tf.initializers.glorotUniform());
    this.outputBias = this.addWeight("output_bias", [this.modelDim], "float32", tf.initializers.zeros());
    this.built = true;
  }
  call(inputs) {
    const qkv = tf.add(tf.matMul(inputs, this.qkvKernel.read()), this.qkvBias.read());
    const [query, key, value] = tf.split(qkv, 3, -1);
    const splitHeads = tensor => tf.transpose(
      tf.reshape(tensor, [-1, this.sequenceLength, this.numHeads, this.headDim]),
      [0, 2, 1, 3]
    );
    const q = splitHeads(query);
    const k = splitHeads(key);
    const v = splitHeads(value);

    let scores = tf.div(
      tf.matMul(q, k, false, true),
      Math.sqrt(this.headDim)
    );
    const positions = tf.range(0, this.sequenceLength, 1, "int32");
    const causalMask = tf.expandDims(
      tf.lessEqual(tf.expandDims(positions, 0), tf.expandDims(positions, 1)),
      0
    );
    const mask = tf.expandDims(causalMask, 0);
    scores = tf.where(mask, scores, tf.fill(scores.shape, -1e9));

    const attention = tf.softmax(scores, -1);
    const combined = tf.reshape(
      tf.transpose(tf.matMul(attention, v), [0, 2, 1, 3]),
      [-1, this.sequenceLength, this.modelDim]
    );
    return tf.add(tf.matMul(combined, this.outputKernel.read()), this.outputBias.read());
  }
  computeOutputShape(inputShape) { return inputShape; }
  getConfig() {
    return {...super.getConfig(), modelDim: this.modelDim, numHeads: this.numHeads, sequenceLength: this.sequenceLength};
  }
}
CausalSelfAttention.className = "AxiomCausalSelfAttention";
tf.serialization.registerClass(CausalSelfAttention);

function buildModel(vocabSize) {
  const input = tf.input({shape: [SEQ_LEN], dtype: "int32", name: "token_ids"});
  let x = tf.layers.embedding({inputDim: vocabSize, outputDim: MODEL_DIM, name: "token_embeddings"}).apply(input);
  x = new PositionEmbedding({name: "position_embeddings"}).apply(x);

  for (let block = 0; block < NUM_BLOCKS; block++) {
    const attentionInput = tf.layers.layerNormalization({epsilon: 1e-5, name: "attention_norm_" + block}).apply(x);
    const attentionOutput = new CausalSelfAttention({name: "causal_attention_" + block}).apply(attentionInput);
    x = tf.layers.add({name: "attention_residual_" + block}).apply([x, attentionOutput]);

    const feedForwardInput = tf.layers.layerNormalization({epsilon: 1e-5, name: "feed_forward_norm_" + block}).apply(x);
    let feedForward = tf.layers.dense({units: MODEL_DIM * 4, activation: "relu", name: "feed_forward_expand_" + block}).apply(feedForwardInput);
    feedForward = tf.layers.dense({units: MODEL_DIM, name: "feed_forward_project_" + block}).apply(feedForward);
    x = tf.layers.add({name: "feed_forward_residual_" + block}).apply([x, feedForward]);
  }

  x = tf.layers.layerNormalization({epsilon: 1e-5, name: "final_norm"}).apply(x);
  const output = tf.layers.dense({units: vocabSize, activation: "softmax", name: "next_token"}).apply(x);
  const net = tf.model({inputs: input, outputs: output});
  net.compile({optimizer: tf.train.adam(0.0005), loss: "sparseCategoricalCrossentropy"});
  return net;
}

function makeTrainingTensors(text) {
  const ids = encodeText(text);
  const possible = ids.length - SEQ_LEN;
  const count = Math.min(possible, MAX_SAMPLES);
  if (count < 1) throw new Error("Add more conversation text. At least 65 tokens are needed.");

  const xs = new Int32Array(count * SEQ_LEN);
  const ys = new Int32Array(count * SEQ_LEN);
  const maxStart = ids.length - SEQ_LEN - 1;
  const stride = maxStart / Math.max(1, count - 1);
  for (let sample = 0; sample < count; sample++) {
    const start = Math.min(Math.round(sample * stride), maxStart);
    for (let step = 0; step < SEQ_LEN; step++) {
      xs[sample * SEQ_LEN + step] = ids[start + step];
      ys[sample * SEQ_LEN + step] = ids[start + step + 1];
    }
  }
  return {
    xs: tf.tensor2d(xs, [count, SEQ_LEN], "int32"),
    ys: tf.tensor3d(ys, [count, SEQ_LEN, 1], "int32"),
    count,
    tokenCount: ids.length
  };
}

async function train() {
  if (busy) return;
  const text = $("training-data").value.trim();
  if (text.length < 100) {
    status("Add more conversation examples before training.");
    return;
  }
  if (!window.tf) {
    status("TensorFlow.js did not load. Check your connection and reload.");
    return;
  }

  busy = true;
  $("train-button").disabled = true;
  $("chat-send").disabled = true;
  $("training-progress").value = 0;
  let tensors = null;

  try {
    await tf.ready();
    status("Building Axiom's subword vocabulary…");
    await tf.nextFrame();
    const learned = trainBpe(text);
    setTokenizer(learned.vocabulary, learned.merges);
    if (vocabulary.length < 12) throw new Error("The training text needs more varied words and characters.");

    tensors = makeTrainingTensors(text);
    const nextModel = buildModel(vocabulary.length);
    if (model) model.dispose();
    model = nextModel;

    status(\`Training Transformer on \${tensors.count.toLocaleString()} sequences · \${tensors.tokenCount.toLocaleString()} tokens…\`);
    const epochs = Math.max(1, Math.min(100, Number($("epochs").value) || 30));
    await model.fit(tensors.xs, tensors.ys, {
      epochs,
      batchSize: 16,
      shuffle: true,
      callbacks: {
        onEpochEnd: async (epoch, logs) => {
          $("training-progress").value = (epoch + 1) / epochs * 100;
          status(\`Epoch \${epoch + 1}/\${epochs} · loss \${Number(logs.loss).toFixed(4)}\`);
          await tf.nextFrame();
        }
      }
    });

    await model.save("indexeddb://" + MODEL_KEY);
    localStorage.setItem(VOCAB_KEY, JSON.stringify({vocabulary, bpeMerges}));
    $("chat-send").disabled = false;
    status("Training complete · GPT-style Transformer saved on this device");
    addMessage("Training finished. The Transformer is ready to chat.", "system");
  } catch (error) {
    status("Training error: " + error.message);
  } finally {
    if (tensors) {
      tensors.xs.dispose();
      tensors.ys.dispose();
    }
    busy = false;
    $("train-button").disabled = false;
  }
}

async function exportCheckpoint() {
  if (!model) {
    status("Train or load a model before exporting a checkpoint.");
    return;
  }
  try {
    status("Preparing Transformer checkpoint…");
    let artifacts = null;
    await model.save(tf.io.withSaveHandler(async saved => {
      artifacts = saved;
      return {modelArtifactsInfo: {
        dateSaved: new Date(),
        modelTopologyType: "JSON",
        modelTopologyBytes: new TextEncoder().encode(JSON.stringify(saved.modelTopology)).length,
        weightSpecsBytes: new TextEncoder().encode(JSON.stringify(saved.weightSpecs)).length,
        weightDataBytes: saved.weightData.byteLength
      }};
    }));
    if (!artifacts) throw new Error("Could not serialise the model.");
    const tokenizer = JSON.parse(localStorage.getItem(VOCAB_KEY) || "{}");
    const checkpoint = {
      format: "Axiom GPT-style Transformer checkpoint",
      version: 3,
      modelTopology: artifacts.modelTopology,
      weightSpecs: artifacts.weightSpecs,
      weightData: Array.from(new Uint8Array(artifacts.weightData)),
      vocabulary: tokenizer.vocabulary || vocabulary,
      bpeMerges: tokenizer.bpeMerges || bpeMerges
    };
    const blob = new Blob([JSON.stringify(checkpoint)], {type: "application/json"});
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = "axiom-transformer-checkpoint.json";
    link.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
    status("Transformer checkpoint exported");
  } catch (error) {
    status("Checkpoint export failed: " + error.message);
  }
}

async function importCheckpoint(file) {
  if (!file) return;
  try {
    status("Loading Transformer checkpoint…");
    const data = JSON.parse(await file.text());
    if (data.format !== "Axiom GPT-style Transformer checkpoint" || data.version !== 3 ||
        !Array.isArray(data.vocabulary) || !Array.isArray(data.bpeMerges) ||
        !data.modelTopology || !Array.isArray(data.weightSpecs) || !Array.isArray(data.weightData)) {
      throw new Error("This is not a compatible Transformer checkpoint. Train Axiom again or use a v3 checkpoint.");
    }
    const loaded = await tf.loadLayersModel(tf.io.fromMemory({
      modelTopology: data.modelTopology,
      weightSpecs: data.weightSpecs,
      weightData: new Uint8Array(data.weightData).buffer
    }));
    if (model) model.dispose();
    model = loaded;
    setTokenizer(data.vocabulary, data.bpeMerges);
    localStorage.setItem(VOCAB_KEY, JSON.stringify({vocabulary, bpeMerges}));
    await model.save("indexeddb://" + MODEL_KEY);
    $("chat-send").disabled = false;
    status("Transformer checkpoint loaded and saved");
    addMessage("Checkpoint loaded. The Transformer is ready to use.", "system");
  } catch (error) {
    status("Checkpoint import failed: " + error.message);
  } finally {
    $("checkpoint-file").value = "";
  }
}

async function loadSavedModel() {
  try {
    if (!window.tf) return;
    const saved = localStorage.getItem(VOCAB_KEY);
    if (!saved) return;
    const tokenizer = JSON.parse(saved);
    const loaded = await tf.loadLayersModel("indexeddb://" + MODEL_KEY);
    model = loaded;
    setTokenizer(tokenizer.vocabulary, tokenizer.bpeMerges);
    $("chat-send").disabled = false;
    status("Saved GPT-style Transformer loaded");
  } catch {
    status("No saved Transformer on this device · train the new model");
  }
}

function addMessage(text, role) {
  const welcome = $("conversation").querySelector(".welcome");
  if (welcome) welcome.remove();
  const item = document.createElement("div");
  item.className = "message " + role;
  item.textContent = text;
  $("conversation").appendChild(item);
  $("conversation").scrollTop = $("conversation").scrollHeight;
}

function sampleToken(probabilities, temperature = 0.8, topK = 8) {
  const ranked = probabilities
    .map((probability, id) => ({id, probability: Math.max(probability, 1e-9)}))
    .filter(item => item.id !== tokenToId.get(PAD) && item.id !== tokenToId.get(UNK))
    .sort((a, b) => b.probability - a.probability)
    .slice(0, topK);
  const weights = ranked.map(item => Math.pow(item.probability, 1 / temperature));
  const total = weights.reduce((sum, value) => sum + value, 0);
  let choice = Math.random() * total;
  for (let i = 0; i < ranked.length; i++) {
    choice -= weights[i];
    if (choice <= 0) return ranked[i].id;
  }
  return ranked[ranked.length - 1].id;
}

async function generate(prompt) {
  if (!model) throw new Error("Train or load the Transformer before chatting.");
  const context = encodeText(prompt, false).slice(-SEQ_LEN);
  const eosId = tokenToId.get(EOS);
  while (context.length < SEQ_LEN) context.unshift(tokenToId.get(PAD));

  const generated = [];
  for (let step = 0; step < 80; step++) {
    const input = tf.tensor2d([context], [1, SEQ_LEN], "int32");
    const output = model.predict(input);
    let values;
    try {
      values = await output.array();
    } finally {
      input.dispose();
      output.dispose();
    }
    const next = sampleToken(values[0][SEQ_LEN - 1], 0.8, 8);
    if (next === eosId) break;
    generated.push(next);
    context.shift();
    context.push(next);
  }
  return decodeTokens(generated) || "I don't know how to answer that yet.";
}

async function sendMessage(event) {
  event.preventDefault();
  const field = $("message");
  const prompt = field.value.trim();
  if (!prompt || busy) return;
  if (!model) {
    addMessage("Train Axiom or load a Transformer checkpoint before chatting.", "system");
    return;
  }
  addMessage(prompt, "user");
  field.value = "";
  $("chat-send").disabled = true;
  try {
    const reply = await generate("User: " + prompt + "\nAxiom:");
    addMessage(reply, "axiom");
  } catch (error) {
    addMessage(error.message, "system");
  } finally {
    $("chat-send").disabled = false;
  }
}

$("train-button").addEventListener("click", train);
$("load-training-text").addEventListener("click", () => $("training-text-file").click());
$("training-text-file").addEventListener("change", event => {
  const file = event.target.files && event.target.files[0];
  if (!file) return;
  if (!file.name.toLowerCase().endsWith(".txt") && file.type !== "text/plain") {
    status("Please choose a plain-text .txt file.");
    event.target.value = "";
    return;
  }
  const reader = new FileReader();
  reader.onload = () => {
    $("training-data").value = String(reader.result || "").replace(/^\uFEFF/, "");
    status(\`Loaded \${file.name} · \${$("training-data").value.length.toLocaleString()} characters\`);
    event.target.value = "";
  };
  reader.onerror = () => {
    status("Could not read that text file. Try another .txt file.");
    event.target.value = "";
  };
  reader.readAsText(file, "UTF-8");
});
$("save-checkpoint").addEventListener("click", exportCheckpoint);
$("load-checkpoint").addEventListener("click", () => $("checkpoint-file").click());
$("checkpoint-file").addEventListener("change", event => importCheckpoint(event.target.files[0]));
$("chat-form").addEventListener("submit", sendMessage);

async function loadStarterTraining() {
  try {
    if (!$("training-data").value.trim()) {
      const response = await fetch("./training/axiom-conversations.txt");
      if (response.ok) $("training-data").value = await response.text();
    }
  } catch {
    // The download link remains available if automatic loading is blocked.
  }
}

async function wakeNeuralEngine() {
  try {
    status("Starting TensorFlow.js…");
    await tf.ready();
    status("Neural engine ready · checking local model…");
    await loadSavedModel();
    if (!model) status("Neural engine ready · train Axiom to begin");
  } catch (error) {
    status("Neural engine failed to start: " + error.message);
  }
}

loadStarterTraining();
wakeNeuralEngine();
