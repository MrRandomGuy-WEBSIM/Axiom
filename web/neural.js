/* Axiom browser neural network — word-token LSTM.
   Training and generation run locally in this browser. */
const SEQ_LEN = 24;
const MAX_SAMPLES = 2400;
const MODEL_KEY = "axiom-browser-model-v2";
const VOCAB_KEY = "axiom-browser-vocab-v2";
const PAD = "<pad>";
const EOL = "<eol>";
const UNK = "<unk>";

let model = null;
let vocabulary = [];
let tokenToId = new Map();
let busy = false;

const $ = (id) => document.getElementById(id);
const status = (message) => { $("status").textContent = message; };

function setVocabulary(tokens) {
  vocabulary = tokens;
  tokenToId = new Map(tokens.map((token, index) => [token, index]));
}

function tokenize(text) {
  const prepared = text.toLowerCase().replace(/\r\n?/g, "\n").replace(/\n/g, ` ${EOL} `);
  return prepared.match(/<eol>|[a-z0-9]+(?:['’][a-z]+)?|[^\s]/g) || [];
}

function encodeTokens(tokens) {
  const unknownId = tokenToId.get(UNK);
  return tokens.map(token => tokenToId.has(token) ? tokenToId.get(token) : unknownId);
}

function decodeTokens(ids) {
  const words = ids.map(id => vocabulary[id] || "").filter(token => token && token !== PAD && token !== EOL);
  let result = "";
  for (const token of words) {
    if (/^[.,!?;:%)}\]]$/.test(token)) result = result.replace(/\s+$/, "") + token;
    else if (/^['’]$/.test(token)) result = result.replace(/\s+$/, "") + token;
    else if (/^[(\[]$/.test(token)) result += (result && !result.endsWith(" ") ? " " : "") + token;
    else result += (result && !result.endsWith(" ") ? " " : "") + token;
  }
  return result.trim();
}

function buildModel(vocabSize) {
  const net = tf.sequential();
  net.add(tf.layers.embedding({inputDim: vocabSize, outputDim: 48, inputLength: SEQ_LEN}));
  net.add(tf.layers.lstm({units: 64, returnSequences: true}));
  net.add(tf.layers.dense({units: vocabSize, activation: "softmax"}));
  net.compile({optimizer: tf.train.adam(0.002), loss: "sparseCategoricalCrossentropy"});
  return net;
}

function makeTrainingTensors(text) {
  const tokens = tokenize(text);
  const ids = encodeTokens(tokens);
  const possible = ids.length - SEQ_LEN;
  const count = Math.min(possible, MAX_SAMPLES);
  if (count < 1) throw new Error("Add more conversation examples. At least 25 words are needed.");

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
    ys: tf.tensor2d(ys, [count, SEQ_LEN], "int32"),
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
    const rawTokens = tokenize(text);
    const counts = new Map();
    for (const token of rawTokens) counts.set(token, (counts.get(token) || 0) + 1);
    const words = [...counts.keys()].filter(token => token !== PAD && token !== UNK);
    setVocabulary([PAD, UNK, ...words]);
    if (vocabulary.length < 12) throw new Error("The training text needs more varied words.");

    tensors = makeTrainingTensors(text);
    const nextModel = buildModel(vocabulary.length);
    if (model) model.dispose();
    model = nextModel;

    status(`Training on ${tensors.count.toLocaleString()} word sequences · ${tensors.tokenCount.toLocaleString()} tokens…`);
    const epochs = Math.max(1, Math.min(100, Number($("epochs").value) || 30));
    await model.fit(tensors.xs, tensors.ys, {
      epochs,
      batchSize: 16,
      shuffle: true,
      callbacks: {
        onEpochEnd: async (epoch, logs) => {
          $("training-progress").value = (epoch + 1) / epochs * 100;
          status(`Epoch ${epoch + 1}/${epochs} · loss ${Number(logs.loss).toFixed(4)}`);
          await tf.nextFrame();
        }
      }
    });

    await model.save("indexeddb://" + MODEL_KEY);
    localStorage.setItem(VOCAB_KEY, JSON.stringify(vocabulary));
    $("chat-send").disabled = false;
    status("Training complete · word model saved on this device");
    addMessage("Training finished. The word-based model is ready to chat.", "system");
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
    status("Preparing checkpoint file…");
    let artifactsForExport = null;
    await model.save(tf.io.withSaveHandler(async artifacts => {
      artifactsForExport = artifacts;
      return {
        modelArtifactsInfo: {
          dateSaved: new Date(),
          modelTopologyType: "JSON",
          modelTopologyBytes: new TextEncoder().encode(JSON.stringify(artifacts.modelTopology)).length,
          weightSpecsBytes: new TextEncoder().encode(JSON.stringify(artifacts.weightSpecs)).length,
          weightDataBytes: artifacts.weightData.byteLength
        }
      };
    }));
    if (!artifactsForExport) throw new Error("The model could not be serialised.");
    const checkpoint = {
      format: "Axiom word-model checkpoint",
      version: 2,
      modelTopology: artifactsForExport.modelTopology,
      weightSpecs: artifactsForExport.weightSpecs,
      weightData: Array.from(new Uint8Array(artifactsForExport.weightData)),
      vocabulary
    };
    const blob = new Blob([JSON.stringify(checkpoint)], {type: "application/json"});
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = "axiom-word-checkpoint.json";
    link.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
    status("Word-model checkpoint exported");
  } catch (error) {
    status("Checkpoint export failed: " + error.message);
  }
}

async function importCheckpoint(file) {
  if (!file) return;
  try {
    status("Loading checkpoint…");
    const data = JSON.parse(await file.text());
    if (data.format !== "Axiom word-model checkpoint" || data.version !== 2 ||
        !Array.isArray(data.vocabulary) || !data.modelTopology ||
        !Array.isArray(data.weightSpecs) || !Array.isArray(data.weightData)) {
      throw new Error("This is not a compatible Axiom word-model checkpoint. Train a new model or use a v2 checkpoint.");
    }
    const bytes = new Uint8Array(data.weightData);
    const loaded = await tf.loadLayersModel(tf.io.fromMemory({
      modelTopology: data.modelTopology,
      weightSpecs: data.weightSpecs,
      weightData: bytes.buffer
    }));
    if (model) model.dispose();
    model = loaded;
    setVocabulary(data.vocabulary);
    await model.save("indexeddb://" + MODEL_KEY);
    localStorage.setItem(VOCAB_KEY, JSON.stringify(vocabulary));
    $("chat-send").disabled = false;
    status("Word-model checkpoint loaded and saved");
    addMessage("Checkpoint loaded. The word model is ready to use.", "system");
  } catch (error) {
    status("Checkpoint import failed: " + error.message);
  } finally {
    $("checkpoint-file").value = "";
  }
}

async function loadSavedModel() {
  try {
    if (!window.tf) return;
    const savedVocabulary = localStorage.getItem(VOCAB_KEY);
    if (!savedVocabulary) return;
    const loaded = await tf.loadLayersModel("indexeddb://" + MODEL_KEY);
    model = loaded;
    setVocabulary(JSON.parse(savedVocabulary));
    $("chat-send").disabled = false;
    status("Saved word model loaded");
  } catch {
    status("No saved word model on this device · train the new model");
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

function sampleToken(probabilities, temperature = 0.75, topK = 5) {
  const ranked = probabilities
    .map((probability, id) => ({id, probability: Math.max(probability, 1e-9)}))
    .filter(item => item.id !== tokenToId.get(PAD))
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
  if (!model) throw new Error("Train or load a word model first.");
  const promptTokens = tokenize(prompt);
  const context = encodeTokens(promptTokens).slice(-SEQ_LEN);
  const paddingId = tokenToId.get(EOL) ?? 0;
  while (context.length < SEQ_LEN) context.unshift(paddingId);

  const generated = [];
  for (let step = 0; step < 60; step++) {
    const input = tf.tensor2d([context], [1, SEQ_LEN], "int32");
    const output = model.predict(input);
    let values;
    try {
      values = await output.array();
    } finally {
      input.dispose();
      output.dispose();
    }
    const next = sampleToken(values[0][SEQ_LEN - 1], 0.75, 5);
    if (next === tokenToId.get(EOL)) break;
    if (next === tokenToId.get(UNK)) continue;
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
    addMessage("Train Axiom or load a word-model checkpoint before chatting.", "system");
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
    status(`Loaded ${file.name} · ${$("training-data").value.length.toLocaleString()} characters`);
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

loadStarterTraining();
loadSavedModel();
