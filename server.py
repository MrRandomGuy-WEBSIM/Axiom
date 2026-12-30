"""Local web server connecting the Axiom page to the Python model."""
from __future__ import annotations

from flask import Flask, jsonify, request, send_from_directory
from pathlib import Path

from inference.generate import AxiomGenerator

ROOT = Path(__file__).resolve().parent
app = Flask(__name__, static_folder=str(ROOT / "web"), static_url_path="")
generator = None


@app.get("/")
def home():
    return send_from_directory(ROOT / "web", "index.html")


@app.get("/api/status")
def status():
    checkpoint = ROOT / "checkpoints" / "axiom.pt"
    return jsonify({"ready": checkpoint.is_file(), "loaded": generator is not None})


@app.post("/api/chat")
def chat():
    global generator
    payload = request.get_json(silent=True) or {}
    prompt = str(payload.get("message", "")).strip()
    if not prompt:
        return jsonify({"error": "Type a message first."}), 400
    if generator is None:
        try:
            generator = AxiomGenerator()
        except FileNotFoundError as exc:
            return jsonify({"error": str(exc)}), 503
    try:
        answer = generator.generate(prompt)
        return jsonify({"reply": answer})
    except Exception as exc:
        app.logger.exception("Generation failed")
        return jsonify({"error": str(exc)}), 500


if __name__ == "__main__":
    print("Axiom local interface: http://127.0.0.1:5000")
    app.run(host="127.0.0.1", port=5000, debug=False)
