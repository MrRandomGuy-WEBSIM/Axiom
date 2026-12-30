const form = document.getElementById("chat-form");
const input = document.getElementById("message");
const send = document.getElementById("send");
const conversation = document.getElementById("conversation");
const statusLabel = document.getElementById("status");
const apiBase = (window.AXIOM_API_BASE_URL || "").replace(/\/$/, "");

function apiUrl(path) {
  return apiBase + path;
}

function addMessage(text, role) {
  const welcome = conversation.querySelector(".welcome");
  if (welcome) welcome.remove();
  const node = document.createElement("div");
  node.className = "message " + role;
  node.textContent = text;
  conversation.appendChild(node);
  conversation.scrollTop = conversation.scrollHeight;
}

async function refreshStatus() {
  if (!apiBase) {
    statusLabel.textContent = "Backend not connected";
    return;
  }
  try {
    const response = await fetch(apiUrl("/api/status"));
    if (!response.ok) throw new Error("Status request failed");
    const state = await response.json();
    statusLabel.textContent = state.ready ? "Model ready · ONNX Runtime" : "Model unavailable";
  } catch {
    statusLabel.textContent = "Backend unavailable";
  }
}

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  const message = input.value.trim();
  if (!message || send.disabled) return;
  addMessage(message, "user");
  input.value = "";
  send.disabled = true;
  send.textContent = "…";
  try {
    if (!apiBase) {
      throw new Error("Axiom's ONNX Runtime backend has not been connected yet.");
    }
    const response = await fetch(apiUrl("/api/chat"), {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ message })
    });
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || "Axiom could not respond.");
    addMessage(data.reply || "(No text generated.)", "axiom");
  } catch (error) {
    addMessage(error.message, "axiom");
  } finally {
    send.disabled = false;
    send.textContent = "Send";
    input.focus();
  }
});

refreshStatus();
