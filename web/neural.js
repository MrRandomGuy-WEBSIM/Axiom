/* Axiom browser neural network — pure JavaScript + TensorFlow.js.
   Character-level recurrent language model. Training data stays in this browser. */
const SEQ_LEN = 48;
const MAX_SAMPLES = 2400;
const MODEL_KEY = "axiom-browser-model";
let model = null;
let alphabet = [];
let charToId = new Map();
let busy = false;

const $ = (id) => document.getElementById(id);
const status = (message) => { $("status").textContent = message; };

function setVocabulary(chars) {
  alphabet = chars;
  charToId = new Map(chars.map((char, index) => [char, index]));
}
function encode(text) {
  return Array.from(text, char => charToId.has(char) ? charToId.get(char) : charToId.get(" ") ?? 0);
}
function decode(id) { return alphabet[id] ?? ""; }

function buildModel(vocabSize) {
  const net = tf.sequential();
  net.add(tf.layers.embedding({inputDim: vocabSize, outputDim: 32, inputLength: SEQ_LEN}));
  net.add(tf.layers.lstm({units: 48, returnSequences: true}));
  net.add(tf.layers.dense({units: vocabSize, activation: "softmax"}));
  net.compile({optimizer: tf.train.adam(0.003), loss: "sparseCategoricalCrossentropy"});
  return net;
}

function makeTrainingTensors(text) {
  const ids = encode(text);
  const count = Math.min(Math.floor((ids.length - SEQ_LEN - 1) / 3) + 1, MAX_SAMPLES);
  if (count < 1) throw new Error("Add more conversation text. At least 50 characters are needed.");
  const xs = new Int32Array(count * SEQ_LEN);
  const ys = new Int32Array(count * SEQ_LEN);
  const maxStart = ids.length - SEQ_LEN - 1;
  for (let sample = 0; sample < count; sample++) {
    const start = Math.min(sample * 3, maxStart);
    for (let step = 0; step < SEQ_LEN; step++) {
      xs[sample * SEQ_LEN + step] = ids[start + step];
      ys[sample * SEQ_LEN + step] = ids[start + step + 1];
    }
  }
  return {
    xs: tf.tensor2d(xs, [count, SEQ_LEN], "int32"),
    ys: tf.tensor2d(ys, [count, SEQ_LEN], "int32"),
    count
  };
}

async function train() {
  if (busy) return;
  const text = $("training-data").value.trim();
  if (text.length < 50) {
    status("Add at least 50 characters of conversation examples first.");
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
  try {
    await tf.ready();
    const chars = Array.from(new Set(text + " ")).sort();
    if (chars.length < 8) throw new Error("The training text needs more varied characters.");
    setVocabulary(chars);
    if (model) model.dispose();
    model = buildModel(alphabet.length);
    const tensors = makeTrainingTensors(text);
    status(`Training on ${tensors.count.toLocaleString()} character sequences…`);
    const epochs = Math.max(1, Math.min(30, Number($("epochs").value) || 8));
    await model.fit(tensors.xs, tensors.ys, {
      epochs, batchSize: 16, shuffle: true,
      callbacks: {
        onEpochEnd: async (epoch, logs) => {
          $("training-progress").value = (epoch + 1) / epochs * 100;
          status(`Epoch ${epoch + 1}/${epochs} · loss ${Number(logs.loss).toFixed(4)}`);
          await tf.nextFrame();
        }
      }
    });
    tensors.xs.dispose(); tensors.ys.dispose();
    await model.save("indexeddb://" + MODEL_KEY);
    localStorage.setItem("axiom-browser-vocab", JSON.stringify(alphabet));
    $("chat-send").disabled = false;
    status("Training complete · model saved on this device");
    addMessage("Training finished. I can now generate text from what I learned.", "system");
  } catch (error) {
    status("Training error: " + error.message);
  } finally {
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
    const saved = await model.save(tf.io.withSaveHandler(async artifacts => ({
      modelArtifactsInfo: {
        dateSaved: new Date(),
        modelTopologyType: "JSON",
        modelTopologyBytes: new TextEncoder().encode(JSON.stringify(artifacts.modelTopology)).length,
        weightSpecsBytes: new TextEncoder().encode(JSON.stringify(artifacts.weightSpecs)).length,
        weightDataBytes: artifacts.weightData.byteLength
      },
      modelTopology: artifacts.modelTopology,
      weightSpecs: artifacts.weightSpecs,
      weightData: Array.from(new Uint8Array(artifacts.weightData)),
      format: "Axiom browser checkpoint",
      version: 1,
      vocabulary: alphabet
    })));
    const checkpoint = {
      format: "Axiom browser checkpoint",
      version: 1,
      modelTopology: saved.modelTopology,
      weightSpecs: saved.weightSpecs,
      weightData: saved.weightData,
      vocabulary: saved.vocabulary
    };
    const blob = new Blob([JSON.stringify(checkpoint)], {type: "application/json"});
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = "axiom-checkpoint.json";
    link.click();
    URL.revokeObjectURL(url);
    status("Checkpoint exported as axiom-checkpoint.json");
  } catch (error) {
    status("Checkpoint export failed: " + error.message);
  }
}

async function importCheckpoint(file) {
  if (!file) return;
  try {
    status("Loading checkpoint…");
    const data = JSON.parse(await file.text());
    if (data.format !== "Axiom browser checkpoint" || !Array.isArray(data.vocabulary) ||
        !data.modelTopology || !Array.isArray(data.weightSpecs) || !Array.isArray(data.weightData)) {
      throw new Error("That file is not a valid Axiom checkpoint.");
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
    localStorage.setItem("axiom-browser-vocab", JSON.stringify(alphabet));
    $("chat-send").disabled = false;
    status("Checkpoint loaded and saved in this browser");
    addMessage("Checkpoint loaded. The saved model is ready to use.", "system");
  } catch (error) {
    status("Checkpoint import failed: " + error.message);
  } finally {
    $("checkpoint-file").value = "";
  }
}

async function loadSavedModel() {
  try {
    if (!window.tf) return;
    const savedVocab = localStorage.getItem("axiom-browser-vocab");
    if (!savedVocab) return;
    const vocab = JSON.parse(savedVocab);
    const loaded = await tf.loadLayersModel("indexeddb://" + MODEL_KEY);
    model = loaded;
    setVocabulary(vocab);
    $("chat-send").disabled = false;
    status("Saved browser model loaded");
  } catch {
    status("No saved model on this device · add data and train");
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

function softmaxSample(probabilities, temperature, topK = 5) {
  const ranked = probabilities
    .map((probability, id) => ({id, probability: Math.max(probability, 1e-9)}))
    .sort((a, b) => b.probability - a.probability)
    .slice(0, topK);
  const adjusted = ranked.map(item => Math.pow(item.probability, 1 / temperature));
  const total = adjusted.reduce((sum, value) => sum + value, 0);
  let choice = Math.random() * total;
  for (let i = 0; i < ranked.length; i++) {
    choice -= adjusted[i];
    if (choice <= 0) return ranked[i].id;
  }
  return ranked[ranked.length - 1].id;
}

async function generate(prompt) {
  if (!model) throw new Error("Train or load a model first.");
  const ids = encode(prompt);
  const spaceId = charToId.get(" ") ?? 0;
  const context = ids.slice(-SEQ_LEN);
  while (context.length < SEQ_LEN) context.unshift(spaceId);
  let result = "";
  for (let i = 0; i < 240; i++) {
    const input = tf.tensor2d([context], [1, SEQ_LEN], "int32");
    const output = model.predict(input);
    let values;
    try {
      values = await output.array();
    } finally {
      input.dispose();
      output.dispose();
    }
    const next = softmaxSample(values[0][SEQ_LEN - 1], 0.45, 5);
    const char = decode(next);
    result += char;
    context.shift();
    context.push(next);
    if (char === "\n" && result.length > 35) break;
    if (result.length >= 240) break;
  }
  return result.trim() || "I couldn't generate a reply.";
}

async function sendMessage(event) {
  event.preventDefault();
  const field = $("message");
  const prompt = field.value.trim();
  if (!prompt || busy) return;
  if (!model) {
    addMessage("Train Axiom or load a checkpoint before chatting.", "system");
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
    $("training-data").value = String(reader.result || "").replace(/^\\uFEFF/, "");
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
